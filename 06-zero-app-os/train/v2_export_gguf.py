#!/usr/bin/env python3
"""
Merge winning Stage 2.4 LoRA adapter into MiniCPM5-2B BF16 -> bf16_v2,
convert to Q8_0 GGUF -> minicpm5-2b-zeroapp-v2-q8_0.gguf,
and pack into .zappm -> minicpm5-2b-zeroapp-v2-q8_0.zappm.
Keeps all v1 artifacts untouched!
"""

import argparse
import os
import shutil
import subprocess

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="/mnt/ssd/models/minicpm5-2b/bf16")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out-root", default="/mnt/ssd/models/minicpm5-2b-zeroapp")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--convert-py", default="/mnt/nvme/engines/llama-cpp/llama.cpp-inkling2-b12590-mix-d0b2b99/convert_hf_to_gguf.py")
    ap.add_argument("--convert-venv-py", default="/mnt/nvme/projects/beznogim-recall/.venv/bin/python")
    ap.add_argument("--pack-py", default="/mnt/nvme/projects/zero-app-os/scripts/pack_zapp_model.py")
    args = ap.parse_args()

    bf16_dir = os.path.join(args.out_root, f"bf16_{args.tag}")
    gguf_dir = os.path.join(args.out_root, "gguf")
    os.makedirs(bf16_dir, exist_ok=True)
    os.makedirs(gguf_dir, exist_ok=True)

    print(f"[v2_export] Loading base {args.base_model} + merging LoRA {args.adapter}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(bf16_dir, safe_serialization=True)
    tok.save_pretrained(bf16_dir)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = os.path.join(args.base_model, fn)
        dst = os.path.join(bf16_dir, fn)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    print(f"[v2_export] Merged BF16 saved to {bf16_dir}", flush=True)

    q8_gguf = os.path.join(gguf_dir, f"minicpm5-2b-zeroapp-{args.tag}-q8_0.gguf")
    zappm_out = os.path.join(args.out_root, f"minicpm5-2b-zeroapp-{args.tag}-q8_0.zappm")

    print(f"[v2_export] Converting BF16 -> Q8_0 GGUF: {q8_gguf}...", flush=True)
    subprocess.run([args.convert_venv_py, args.convert_py, bf16_dir, "--outfile", q8_gguf, "--outtype", "q8_0"], check=True)

    print(f"[v2_export] Packing Q8_0 GGUF -> {zappm_out}...", flush=True)
    subprocess.run(["/mnt/nvme/projects/ring1-kernel-surgeon/.venv/bin/python", args.pack_py, "--gguf", q8_gguf, "--tok-dir", bf16_dir, "--out", zappm_out, "--patch-trained"], check=True)
    print(f"[v2_export] DONE! {q8_gguf} & {zappm_out}", flush=True)


if __name__ == "__main__":
    main()
