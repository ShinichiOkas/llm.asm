#!/usr/bin/env python3
"""
Zero-App Ephemeral OS — Stage 2.4 SFT Trainer (4x RTX 3090 DDP via accelerate).
Trains fresh from base MiniCPM5-2B BF16 on:
  - v2_patch/train_generate.jsonl (1,019 verified apps + 4 golden apps)
  - v2_patch/train_patch.jsonl    (1,006 QEMU-verified surgical PATCH pairs)
with completion_only_loss=True, max_length=3072, bf16, 3 epochs.
"""

import argparse
import json
import os
import time
import yaml

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")

import torch
from datasets import Dataset
from peft import LoraConfig
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer


SYSTEM_PROMPT_SHORT = (
    "You are Zero-App OS codegen. Emit ONLY pure compact x86-64 uasm (no comments, no prose, no <think>) "
    "for the 160x120 1-frame ABI: r15=fb_ptr(0x20400000), r14=640, r13d=input5(1L,2R,4U,8D,16A), "
    "r12d=ticks_ms, Arena=0x10100000(64KiB persistent), end with xor eax,eax; jmp exit."
)


def load_rows(gen_path: str, patch_path: str):
    rows = []
    if gen_path and os.path.exists(gen_path):
        with open(gen_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                code = r["uasm"].strip()
                assert "<think>" not in code and len(code) > 10
                rows.append({
                    "prompt": f"{SYSTEM_PROMPT_SHORT}\n\nTask: {r['prompt']}\n\n```uasm\n",
                    "completion": code + "\n```",
                })
    if patch_path and os.path.exists(patch_path):
        with open(patch_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pt = r["patch_text"].strip()
                assert "<think>" not in pt and "PATCH " in pt
                numbered = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(r["broken_uasm"].splitlines()))
                rows.append({
                    "prompt": (
                        f"{SYSTEM_PROMPT_SHORT}\n\nTask: {r['prompt']}\n\n"
                        f"Broken uasm:\n```uasm\n{numbered}\n```\n\n"
                        f"Observation: {r['observation']}\n\nPatch:\n```patch\n"
                    ),
                    "completion": pt + "\n```",
                })
    return rows


class MetricsCallback(TrainerCallback):
    def __init__(self, tb, metrics_jsonl: str, is_main: bool):
        self.tb = tb
        self.metrics_jsonl = metrics_jsonl
        self.is_main = is_main
        if is_main:
            os.makedirs(os.path.dirname(metrics_jsonl), exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self.is_main or not logs:
            return
        for k, v in logs.items():
            if isinstance(v, (int, float)) and self.tb:
                self.tb.add_scalar(f"v2_sft/{k}", float(v), state.global_step)
        if self.tb:
            self.tb.flush()
        entry = {"ts": time.time(), "stage": "v2_sft", "step": state.global_step}
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                entry[k] = round(float(v), 5)
        with open(self.metrics_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train/config_v2_sft.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tcfg = cfg["training"]
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = (local_rank == 0)
    os.environ["TENSORBOARD_LOGGING_DIR"] = tcfg["logging_dir"]

    train_rows = load_rows(cfg["dataset"]["train_generate_jsonl"], cfg["dataset"]["train_patch_jsonl"])
    val_rows = load_rows(cfg["dataset"]["val_generate_jsonl"], cfg["dataset"]["val_patch_jsonl"])

    golden_descs = {
        "mandelbrot": "160x120 Q10 Mandelbrot fractal (32 iters). Arrows pan real/imag viewport smoothly.",
        "falling_sand": "80x60 falling sand (2x2 px) on 160x120 with gravity and diagonal slide. Arrows move cursor, Action pours sand.",
        "snake": "Classic Snake on 40x30 (4x4 tiles). Arrows steer without 180 reversal, eating food grows length, wall/self crash exits.",
        "arkanoid": "Arkanoid on 160x120: 5 rows x 10 bricks, paddle moved Left/Right, Q8.8 ball breaks bricks and bounces off paddle.",
    }
    for gname, gdesc in golden_descs.items():
        gp = f"/mnt/nvme/projects/zero-app-os/apps160/{gname}.uasm"
        if os.path.exists(gp):
            train_rows.append({
                "prompt": f"{SYSTEM_PROMPT_SHORT}\n\nTask: {gdesc}\n\n```uasm\n",
                "completion": open(gp, encoding="utf-8").read().strip() + "\n```",
            })

    if is_main:
        print(f"[v2_sft] Train={len(train_rows)}, Val={len(val_rows)}, world_size={world_size}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    train_ds = Dataset.from_list(train_rows).shuffle(seed=tcfg["seed"])
    val_ds = Dataset.from_list(val_rows) if val_rows else None

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name_or_path"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model_kwargs = {
        "dtype": torch.bfloat16,
        "attn_implementation": cfg["model"].get("attn_implementation", "sdpa"),
    }
    if world_size == 1:
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name_or_path"], **model_kwargs)
    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )

    tb = SummaryWriter(log_dir=tcfg["logging_dir"]) if is_main else None
    sft_args = SFTConfig(
        output_dir=tcfg["output_dir"],
        report_to=["tensorboard"] if is_main else [],
        num_train_epochs=tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=float(tcfg["learning_rate"]),
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        warmup_steps=float(tcfg["warmup_ratio"]),
        bf16=True,
        gradient_checkpointing=cfg["hardware"]["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        logging_steps=tcfg["logging_steps"],
        eval_strategy="steps" if val_ds else "no",
        eval_steps=tcfg["eval_steps"],
        save_steps=tcfg["save_steps"],
        save_total_limit=2,
        max_length=cfg["dataset"]["max_seq_len"],
        completion_only_loss=cfg["dataset"]["response_only_loss"],
        seed=tcfg["seed"],
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        peft_config=lora_cfg,
        callbacks=[MetricsCallback(tb, tcfg["metrics_jsonl"], is_main)],
    )
    trainer.train()
    if is_main:
        trainer.save_model(tcfg["output_dir"])
        tok.save_pretrained(tcfg["output_dir"])
        print(f"[v2_sft] DONE! Saved SFT adapter to {tcfg['output_dir']}", flush=True)
    if tb:
        tb.close()


if __name__ == "__main__":
    main()
