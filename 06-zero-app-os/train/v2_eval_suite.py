#!/usr/bin/env python3
"""
Zero-App Ephemeral OS — Stage 2.4 Held-Out Evaluation Suite (v1 vs v2-SFT vs v2-GRPO).
Evaluates:
  1. `test_prompts.jsonl` (32 unseen apps):
     - 0-shot compile_ok, 0-shot full_pass
     - Closed-loop up to 6 surgical PATCH steps (`closed_loop_pass@6`, avg patch steps, avg patch tokens)
  2. `test_patch.jsonl` (53 unseen bugs across all 7 failure classes):
     - `patch@1` overall and per failure class (`asm_err`, `de_divzero`, `pf_arena_guard`,
       `pf_fb_guard`, `pf_null_deref`, `static_blank`, `ud_fallthrough`).
"""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_suite import extract_uasm
from qemu_validator import QemuValidatorPool, DEFAULT_IDLE_TAPE, DEFAULT_ACTIVE_TAPE
from v2_patch_lib import (
    SYSTEM_PROMPT_SHORT,
    PatchError,
    apply_uasm_patches,
    build_patch_prompt,
    format_obs,
    format_patch_blocks,
    number_lines,
    parse_and_normalize_patches,
)


def extract_patch(text: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).lstrip()
    if s.startswith("```"):
        nl = s.find("\n")
        s = s[nl + 1:] if nl != -1 else ""
    if "```" in s:
        s = s.split("```", 1)[0]
    return s.strip() + "\n" if s.strip() else ""


def generate_batched(model, tok, prompts, max_new_tokens: int, batch_size: int = 8):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=3200).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                use_cache=True,
            )
        for j in range(len(batch)):
            comp_ids = gen[j, in_len:]
            txt = tok.decode(comp_ids, skip_special_tokens=True)
            outs.append((txt, int((comp_ids != tok.pad_token_id).sum().item())))
    return outs


def evaluate_batch(pool, items):
    results = pool.evaluate_batch(items)
    for result in results:
        if result.status == "infra_err":
            raise RuntimeError(f"QEMU validator infrastructure error: {result.err_msg}")
    return results


def build_v1_repair_prompt(task: str, broken: str, obs: str) -> str:
    numbered = number_lines(broken)
    return (
        f"{SYSTEM_PROMPT_SHORT}\n\nTask: {task}\n\n"
        f"Broken uasm:\n```uasm\n{numbered}\n```\n\n"
        f"Observation: {obs}\n\nFixed uasm:\n```uasm\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-model", default="/mnt/ssd/models/minicpm5-2b/bf16")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--mode", choices=["patch", "full_rewrite"], default="patch")
    ap.add_argument("--test-prompts", default="/mnt/ssd/data/zero-app-os/v2_patch/test_prompts.jsonl")
    ap.add_argument("--test-patch", default="/mnt/ssd/data/zero-app-os/v2_patch/test_patch.jsonl")
    ap.add_argument("--kernel", default="/mnt/nvme/projects/zero-app-os/build/zero-app-os.elf")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--renders-dir", default=None)
    ap.add_argument("--max-gen-tokens", type=int, default=2048)
    ap.add_argument("--max-patch-tokens", type=int, default=384)
    ap.add_argument("--max-patch-steps", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--qemu-workers", type=int, default=16)
    args = ap.parse_args()

    if args.adapter and not Path(args.adapter, "adapter_config.json").is_file():
        ap.error(f"Adapter checkpoint missing: {args.adapter}")
    if not 0 <= args.max_patch_steps <= 6:
        ap.error("--max-patch-steps must be between 0 and 6")

    t0 = time.time()
    print(f"[v2_eval:{args.tag}] Loading model (adapter={args.adapter}, mode={args.mode})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()

    gen_tasks = [json.loads(l) for l in open(args.test_prompts, encoding="utf-8") if l.strip()]
    pat_tasks = [json.loads(l) for l in open(args.test_patch, encoding="utf-8") if l.strip()]

    if not gen_tasks or not pat_tasks:
        ap.error("Both generation and patch input files must contain cases")
    print(f"[v2_eval:{args.tag}] Evaluating {len(gen_tasks)} generation and {len(pat_tasks)} patch cases", flush=True)

    # 1. Generate 0-shot apps
    gen_prompts = [f"{SYSTEM_PROMPT_SHORT}\n\nTask: {t['prompt']}\n\n```uasm\n" for t in gen_tasks]
    gen_outs = generate_batched(model, tok, gen_prompts, max_new_tokens=args.max_gen_tokens, batch_size=args.batch_size)

    if args.renders_dir:
        os.makedirs(args.renders_dir, exist_ok=True)

    pool = QemuValidatorPool(args.kernel, n_workers=args.qemu_workers, enable_qmp=bool(args.renders_dir))
    try:
        # Evaluate 0-shot
        cur_codes = [extract_uasm(raw) for raw, _ in gen_outs]
        g0_items = []
        for idx, (t, code) in enumerate(zip(gen_tasks, cur_codes)):
            png = os.path.join(args.renders_dir, f"{args.tag}_{t['id']}_0shot.png") if (args.renders_dir and idx < 8) else None
            g0_items.append({"src": code, "n_frames": 60, "idle_tape": DEFAULT_IDLE_TAPE, "active_tape": DEFAULT_ACTIVE_TAPE, "png_path": png})
        g0_res = evaluate_batch(pool, g0_items)

        # Closed-loop repair up to max_patch_steps!
        final_res = list(g0_res)
        steps_used = [0] * len(gen_tasks)
        patch_toks_all = []
        patch_err_obs = [""] * len(gen_tasks)

        for step_k in range(1, args.max_patch_steps + 1):
            pending = [i for i, r in enumerate(final_res) if not r.passed and cur_codes[i].strip()]
            if not pending:
                break
            print(f"[v2_eval:{args.tag}] repair step {step_k}: {len(pending)} pending", flush=True)
            rep_prompts = []
            for i in pending:
                obs = patch_err_obs[i] if patch_err_obs[i] else format_obs(final_res[i])
                if args.mode == "patch":
                    rep_prompts.append(build_patch_prompt(gen_tasks[i]["prompt"], cur_codes[i], obs))
                else:
                    rep_prompts.append(build_v1_repair_prompt(gen_tasks[i]["prompt"], cur_codes[i], obs))
            max_tok = args.max_patch_tokens if args.mode == "patch" else args.max_gen_tokens
            rep_outs = generate_batched(model, tok, rep_prompts, max_new_tokens=max_tok, batch_size=args.batch_size)

            to_eval_idx = []
            to_eval_items = []
            for i, (raw_rep, ntok) in zip(pending, rep_outs):
                steps_used[i] = step_k
                patch_toks_all.append(ntok)
                patch_err_obs[i] = ""
                if args.mode == "patch":
                    p_txt = extract_patch(raw_rep)
                    try:
                        _, bl = parse_and_normalize_patches(cur_codes[i], p_txt)
                        new_code = apply_uasm_patches(cur_codes[i], format_patch_blocks(bl))
                        cur_codes[i] = new_code
                        to_eval_idx.append(i)
                        to_eval_items.append({"src": new_code, "n_frames": 60, "idle_tape": DEFAULT_IDLE_TAPE, "active_tape": DEFAULT_ACTIVE_TAPE})
                    except PatchError:
                        patch_err_obs[i] = "PATCH FORMAT ERROR: invalid PATCH header or out-of-range lines. Emit 1-based PATCH <start> <end> ... END."
                else:
                    new_code = extract_uasm(raw_rep)
                    if new_code.strip():
                        cur_codes[i] = new_code
                        to_eval_idx.append(i)
                        to_eval_items.append({"src": new_code, "n_frames": 60, "idle_tape": DEFAULT_IDLE_TAPE, "active_tape": DEFAULT_ACTIVE_TAPE})

            if to_eval_items:
                step_evs = evaluate_batch(pool, to_eval_items)
                for i, ev in zip(to_eval_idx, step_evs):
                    final_res[i] = ev

        # 2. Evaluate 53 unseen bugs in test_patch.jsonl (`patch@1`)
        if args.mode == "patch":
            p_prompts = [build_patch_prompt(r["prompt"], r["broken_uasm"], r["observation"]) for r in pat_tasks]
            p_outs = generate_batched(model, tok, p_prompts, max_new_tokens=args.max_patch_tokens, batch_size=args.batch_size)
        else:
            p_prompts = [build_v1_repair_prompt(r["prompt"], r["broken_uasm"], r["observation"]) for r in pat_tasks]
            p_outs = generate_batched(model, tok, p_prompts, max_new_tokens=args.max_gen_tokens, batch_size=args.batch_size)

        p_eval_items = []
        p_valid = []
        p_tok_lens = []
        for r, (raw_p, ntok) in zip(pat_tasks, p_outs):
            p_tok_lens.append(ntok)
            if args.mode == "patch":
                pt = extract_patch(raw_p)
                try:
                    _, bl = parse_and_normalize_patches(r["broken_uasm"], pt)
                    fixed = apply_uasm_patches(r["broken_uasm"], format_patch_blocks(bl))
                    p_valid.append(True)
                except PatchError:
                    fixed = ""
                    p_valid.append(False)
            else:
                fixed = extract_uasm(raw_p)
                p_valid.append(bool(fixed.strip()))
            p_eval_items.append({"src": fixed, "n_frames": 60, "idle_tape": DEFAULT_IDLE_TAPE, "active_tape": DEFAULT_ACTIVE_TAPE})

        p_evs = evaluate_batch(pool, p_eval_items)
    finally:
        pool.close()

    n_g = len(gen_tasks)
    n_p = len(pat_tasks)
    compile_ok_n = sum(r.status != "asm_err" for r in g0_res)
    attempted_steps = [steps for steps in steps_used if steps]
    repaired_only_steps = [steps_used[i] for i in range(len(gen_tasks)) if (not g0_res[i].passed) and final_res[i].passed]

    by_class = {}
    for r, ev in zip(pat_tasks, p_evs):
        fc = r["failure_class"]
        d = by_class.setdefault(fc, {"total": 0, "passed": 0})
        d["total"] += 1
        if ev.passed:
            d["passed"] += 1
    for fc, d in by_class.items():
        d["rate"] = round(d["passed"] / d["total"], 4)

    summary = {
        "tag": args.tag,
        "adapter": args.adapter,
        "mode": args.mode,
        "n_test_prompts": len(gen_tasks),
        "zero_shot_compile_ok_n": compile_ok_n,
        "zero_shot_compile_ok": round(compile_ok_n / n_g, 4),
        "zero_shot_full_pass_n": sum(1 for r in g0_res if r.passed),
        "zero_shot_full_pass": round(sum(1 for r in g0_res if r.passed) / n_g, 4),
        "zero_shot_mean_reward": round(sum(r.reward for r in g0_res) / n_g, 4),
        "closed_loop_pass_n": sum(1 for r in final_res if r.passed),
        f"closed_loop_pass_at_{args.max_patch_steps}": round(sum(1 for r in final_res if r.passed) / n_g, 4),
        "closed_loop_repaired_n": len(repaired_only_steps),
        "patch_step_budget": args.max_patch_steps,
        "avg_patch_steps_on_attempted": round(sum(attempted_steps) / len(attempted_steps), 2) if attempted_steps else 0.0,
        "avg_patch_steps_on_recovered": round(sum(repaired_only_steps) / len(repaired_only_steps), 2) if repaired_only_steps else 0.0,
        "avg_patch_tokens_in_loop": round(sum(patch_toks_all) / len(patch_toks_all), 1) if patch_toks_all else 0.0,
        "n_test_patch": len(pat_tasks),
        "patch_at_1_n": sum(1 for ev in p_evs if ev.passed),
        "patch_at_1": round(sum(1 for ev in p_evs if ev.passed) / n_p, 4),
        "patch_valid_syntax_rate": round(sum(1 for v in p_valid if v) / n_p, 4),
        "patch_avg_tokens": round(sum(p_tok_lens) / len(p_tok_lens), 1) if p_tok_lens else 0.0,
        "patch_by_failure_class": dict(sorted(by_class.items())),
        "elapsed_s": round(time.time() - t0, 1),
    }

    output = Path(args.out_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    details = output.with_name(output.stem + "-cases.json")
    details.write_text(json.dumps({
        "generate": [
            {"id": task["id"], "zero_shot": asdict(zero), "final": asdict(final), "steps": steps}
            for task, zero, final, steps in zip(gen_tasks, g0_res, final_res, steps_used)
        ],
        "patch": [
            {"id": task["id"], "failure_class": task["failure_class"], "valid": valid, "tokens": tokens, **asdict(result)}
            for task, valid, tokens, result in zip(pat_tasks, p_valid, p_tok_lens, p_evs)
        ],
    }, indent=2) + "\n", encoding="utf-8")
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== V2 EVAL SUMMARY [{args.tag.upper()}] ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
