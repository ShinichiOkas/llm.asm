#!/usr/bin/env python3
"""
Zero-App Ephemeral OS — Stage 2.4 4-GPU GRPO Trainer (4x RTX 3090 + 16 QEMU KVM slots).
Mixes both `train_generate` (0-shot uasm) and `train_patch` (surgical PATCH) prompts.
"""

import argparse
import json
import os
import re
import sys
import random
import time
import yaml

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import torch
from datasets import Dataset
from peft import PeftModel
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from qemu_validator import QemuValidatorPool, DEFAULT_IDLE_TAPE, DEFAULT_ACTIVE_TAPE
from v2_patch_lib import (
    SYSTEM_PROMPT_SHORT,
    PatchError,
    apply_uasm_patches,
    build_patch_prompt,
    extract_uasm,
    format_patch_blocks,
    parse_and_normalize_patches,
)


def extract_completion_uasm(text: str) -> str:
    text_clean = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    if "```" in text_clean:
        if text_clean.lstrip().startswith("```"):
            m = re.search(r"```(?:uasm|asm)?\s*\n(.*?)(?:```|$)", text_clean, flags=re.DOTALL | re.IGNORECASE)
            code = m.group(1) if m else text_clean.split("```", 1)[0]
        else:
            code = text_clean.split("```", 1)[0]
    else:
        code = text_clean
    lines = [ln.split(";", 1)[0].strip() for ln in code.splitlines()]
    return "\n".join(ln for ln in lines if ln and not ln.startswith(("#", "//", "```"))) + "\n"


def extract_completion_patch(text: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).lstrip()
    if s.startswith("```"):
        nl = s.find("\n")
        s = s[nl + 1:] if nl != -1 else ""
    if "```" in s:
        s = s.split("```", 1)[0]
    return s.strip() + "\n" if s.strip() else ""


def parse_broken_from_prompt(prompt: str) -> str:
    m = re.search(r"Broken uasm:\n```uasm\n(.*?)\n```", prompt, flags=re.DOTALL)
    if not m:
        return ""
    lines = []
    for ln in m.group(1).splitlines():
        lines.append(re.sub(r"^\d+:\s*", "", ln))
    return "\n".join(lines) + "\n"


class GrpoMetricsCallback(TrainerCallback):
    def __init__(self, tb, metrics_jsonl: str, is_main: bool):
        self.tb = tb
        self.metrics_jsonl = metrics_jsonl
        self.is_main = is_main

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self.is_main or not logs:
            return
        entry = {"ts": time.time(), "stage": "v2_grpo_trainer", "step": state.global_step}
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                entry[k] = round(float(v), 5)
                if self.tb:
                    self.tb.add_scalar(f"v2_grpo/{k}", float(v), state.global_step)
        if self.tb:
            self.tb.flush()
        with open(self.metrics_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def make_qemu_reward_fn(pool, tb, metrics_jsonl: str, renders_dir: str, capture_every: int, is_main: bool):
    state = {"step": 0}
    if is_main:
        os.makedirs(renders_dir, exist_ok=True)
        os.makedirs(os.path.dirname(metrics_jsonl), exist_ok=True)

    def reward_fn(completions, prompts=None, **kwargs):
        state["step"] += 1
        step = state["step"]
        capture = is_main and (step % capture_every == 0)

        kinds = kwargs.get("kind")
        broken_list = kwargs.get("broken_uasm")

        n_comp = len(completions)
        meta = []
        eval_items = []
        eval_indices = []

        for idx, comp in enumerate(completions):
            text = comp if isinstance(comp, str) else comp[0].get("content", "")
            prompt_str = prompts[idx] if prompts is not None else ""
            kind = kinds[idx] if kinds is not None else ("patch" if "Patch:\n```patch" in prompt_str else "gen")
            broken = broken_list[idx] if broken_list is not None else (parse_broken_from_prompt(prompt_str) if kind == "patch" else "")
            has_think = ("<think>" in text)
            has_fence = ("```" in text)

            if kind == "patch":
                patch_raw = extract_completion_patch(text)
                n_plines = len([l for l in patch_raw.splitlines() if l.strip()])
                valid_patch = False
                patched_src = ""
                if patch_raw and broken and n_plines <= 45:
                    try:
                        _, blocks = parse_and_normalize_patches(broken, patch_raw)
                        if 1 <= len(blocks) <= 6:
                            patched_src = apply_uasm_patches(broken, format_patch_blocks(blocks))
                            valid_patch = bool(patched_src.strip())
                    except PatchError:
                        valid_patch = False
                if valid_patch:
                    meta.append(("patch_eval", has_think, has_fence, n_plines))
                    eval_indices.append(idx)
                    eval_items.append({
                        "src": patched_src,
                        "n_frames": 60,
                        "idle_tape": DEFAULT_IDLE_TAPE,
                        "active_tape": DEFAULT_ACTIVE_TAPE,
                        "png_path": None,
                    })
                else:
                    meta.append(("patch_invalid", has_think, has_fence, n_plines))
            else:
                code = extract_completion_uasm(text)
                n_clines = len([l for l in code.splitlines() if l.strip()])
                meta.append(("gen_eval", has_think, has_fence, n_clines))
                eval_indices.append(idx)
                png = os.path.join(renders_dir, f"v2_grpo_step{step:04d}_c{idx}.png") if (capture and len(eval_items) < 2) else None
                eval_items.append({
                    "src": code,
                    "n_frames": 60,
                    "idle_tape": DEFAULT_IDLE_TAPE,
                    "active_tape": DEFAULT_ACTIVE_TAPE,
                    "png_path": png,
                })

        eval_results = pool.evaluate_batch(eval_items) if eval_items else []
        ev_by_idx = {idx: ev for idx, ev in zip(eval_indices, eval_results)}

        rewards = [0.0] * n_comp
        gen_pass, gen_n = 0, 0
        pat_pass, pat_n, pat_inv = 0, 0, 0
        asm_errs, faults, timeouts = 0, 0, 0

        for idx in range(n_comp):
            tag, has_think, has_fence, n_lines = meta[idx]
            if tag == "patch_invalid":
                pat_n += 1
                pat_inv += 1
                rewards[idx] = -1.2 if has_think else -1.0
                continue

            ev = ev_by_idx[idx]
            if ev.status == "asm_err":
                asm_errs += 1
            elif ev.status == "timeout":
                timeouts += 1
                faults += 1
            elif ev.status in ("fault", "abi_err"):
                faults += 1

            if tag == "patch_eval":
                pat_n += 1
                if ev.passed:
                    pat_pass += 1
                    rew = 1.0
                    if n_lines <= 12:
                        rew += 0.05
                    elif n_lines > 25:
                        rew -= 0.15
                else:
                    rew = max(-0.85, float(ev.reward) - 0.15)
                if has_think:
                    rew -= 0.50
                rewards[idx] = round(float(rew), 4)
            else:
                gen_n += 1
                if ev.passed:
                    gen_pass += 1
                rew = float(ev.reward)
                if ev.status == "timeout":
                    rew = min(rew, -0.90)
                if (not has_fence) or (n_lines > 260):
                    rew -= 0.40
                if has_think:
                    rew -= 0.50
                rewards[idx] = round(float(rew), 4)

        if is_main:
            mean_rew = sum(rewards) / max(1, n_comp)
            gp_rate = gen_pass / max(1, gen_n) if gen_n else 0.0
            pp_rate = pat_pass / max(1, pat_n) if pat_n else 0.0
            tb.add_scalar("train/reward", mean_rew, step)
            if gen_n:
                tb.add_scalar("train/gen_pass", gp_rate, step)
            if pat_n:
                tb.add_scalar("train/patch_pass", pp_rate, step)
                tb.add_scalar("train/patch_invalid_rate", pat_inv / pat_n, step)
            tb.add_scalar("train/asm_err_rate", asm_errs / max(1, n_comp), step)
            tb.add_scalar("train/fault_rate", faults / max(1, n_comp), step)
            tb.flush()

            rec = {
                "ts": time.time(),
                "stage": "v2_grpo",
                "step": step,
                "reward": round(mean_rew, 4),
                "gen_n": gen_n,
                "gen_pass_rate": round(gp_rate, 4) if gen_n else None,
                "patch_n": pat_n,
                "patch_pass_rate": round(pp_rate, 4) if pat_n else None,
                "patch_invalid": pat_inv,
                "asm_err_rate": round(asm_errs / max(1, n_comp), 4),
                "fault_rate": round(faults / max(1, n_comp), 4),
                "timeout_n": timeouts,
            }
            with open(metrics_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[v2_grpo step {step}] rew={mean_rew:+.3f} | gen={gen_pass}/{gen_n} | pat={pat_pass}/{pat_n} (inv={pat_inv}) | asm={asm_errs} flt={faults} to={timeouts}",
                flush=True,
            )
        return rewards

    return reward_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train/config_v2_grpo.yaml")
    ap.add_argument("--resume-from-checkpoint")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (local_rank == 0)
    os.environ["TENSORBOARD_LOGGING_DIR"] = cfg["logging"]["tensorboard_dir"]

    rows = []
    gen_path = cfg["dataset"]["train_generate_jsonl"]
    pat_path = cfg["dataset"]["train_patch_jsonl"]
    if os.path.exists(gen_path):
        with open(gen_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows.append({
                        "prompt": f"{SYSTEM_PROMPT_SHORT}\n\nTask: {r['prompt']}\n\n```uasm\n",
                        "kind": "gen",
                        "broken_uasm": "",
                    })
    if os.path.exists(pat_path):
        with open(pat_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows.append({
                        "prompt": build_patch_prompt(r["prompt"], r["broken_uasm"], r["observation"]),
                        "kind": "patch",
                        "broken_uasm": r["broken_uasm"],
                    })

    gen_rows = [r for r in rows if r["kind"] == "gen"]
    pat_rows = [r for r in rows if r["kind"] == "patch"]
    rng = random.Random(cfg["grpo"]["seed"])
    rng.shuffle(gen_rows)
    rng.shuffle(pat_rows)
    interleaved = []
    gi, pi = 0, 0
    while gi + 4 <= len(gen_rows) and pi + 4 <= len(pat_rows):
        interleaved.extend(gen_rows[gi:gi+4])
        interleaved.extend(pat_rows[pi:pi+4])
        gi += 4
        pi += 4
    rows = interleaved
    if is_main:
        print(f"[v2_grpo] Loaded {len(rows)} interleaved 4-blocks (gen={gi}, patch={pi}) | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    tok = AutoTokenizer.from_pretrained(cfg["model"]["sft_checkpoint_or_base"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["sft_checkpoint_or_base"], dtype=torch.bfloat16)
    adapter_path = cfg["model"]["adapter_path"]
    if adapter_path and os.path.exists(adapter_path):
        if is_main:
            print(f"[v2_grpo] Loading trainable LoRA adapter from {adapter_path}", flush=True)
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)

    tb = SummaryWriter(log_dir=cfg["logging"]["tensorboard_dir"]) if is_main else None
    pool = QemuValidatorPool(
        cfg["qemu_oracle"]["kernel_path"],
        n_workers=cfg["qemu_oracle"]["workers_per_rank"],
        enable_qmp=is_main,
    )
    try:
        reward_fn = make_qemu_reward_fn(
            pool, tb, cfg["logging"]["metrics_jsonl"],
            cfg["qemu_oracle"]["renders_dir"],
            cfg["qemu_oracle"]["capture_renders_every_steps"],
            is_main,
        )
        gcfg = cfg["grpo"]
        grpo_args = GRPOConfig(
            output_dir=cfg["logging"]["output_dir"],
            report_to=["tensorboard"] if is_main else [],
            num_generations=gcfg["num_generations"],
            temperature=gcfg["temperature"],
            max_completion_length=gcfg["max_completion_length"],
            learning_rate=float(gcfg["learning_rate"]),
            beta=gcfg["beta"],
            epsilon=gcfg["epsilon"],
            per_device_train_batch_size=gcfg["per_device_train_batch_size"],
            gradient_accumulation_steps=gcfg["gradient_accumulation_steps"],
            generation_batch_size=gcfg.get("generation_batch_size", 16),
            max_steps=gcfg["max_steps"],
            bf16=True,
            gradient_checkpointing=cfg["hardware"]["gradient_checkpointing"],
            gradient_checkpointing_kwargs={"use_reentrant": False},
            ddp_find_unused_parameters=False,
            logging_steps=gcfg["logging_steps"],
            save_steps=gcfg["save_steps"],
            save_total_limit=gcfg.get("save_total_limit", 5),
            shuffle_dataset=False,
            seed=gcfg["seed"],
        )
        trainer = GRPOTrainer(
            model=model,
            processing_class=tok,
            reward_funcs=[reward_fn],
            args=grpo_args,
            train_dataset=Dataset.from_list(rows),
            callbacks=[GrpoMetricsCallback(tb, cfg["logging"]["metrics_jsonl"], is_main)],
        )
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        if is_main:
            trainer.save_model(cfg["logging"]["output_dir"])
            tok.save_pretrained(cfg["logging"]["output_dir"])
            print(f"[v2_grpo] DONE! Saved GRPO checkpoint to {cfg['logging']['output_dir']}", flush=True)
    finally:
        pool.close()
        if tb:
            tb.close()


if __name__ == "__main__":
    main()
