#!/usr/bin/env python3
"""
Build an importance matrix (llama.cpp "imatrix" idea) for Q4_0 export:
mean x^2 of every input channel of every projection group, collected by the
NumPy BF16 reference forward pass (scripts/eval_quant.py) over a calibration
set (scripts/calib: chat turns in the Qwen3 template + plain documents).
export_weights.py --imatrix weights each block's scale search by it, so the
channels that carry large activations are quantized more accurately. The file
format stays plain Q4_0; only the choice of scales changes.

usage: scripts/make_imatrix.py --bf16-dir models/qwen3-0.6b-bf16 \
         --tok-model models/qwen3-0.6b-q8_0.asmbin --out scripts/imatrix/qwen3-0.6b.npz
"""
import argparse
from itertools import chain
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_quant import Bf16Ref, tokenize  # noqa: E402
from atomic_output import atomic_output  # noqa: E402

IM_START, IM_END, USER, ASSISTANT, NL, NL2, THINK, THINK_END = 151644, 151645, 872, 77091, 198, 271, 151667, 151668


def paragraphs(source):
    """Stream the same nonblank strings as text.split("\n\n"), including odd LF runs."""
    lines = []
    for line in source:
        if line == "\n" and lines:
            paragraph = "".join(lines)[:-1]
            lines.clear()
            if paragraph.strip():
                yield paragraph
        else:
            lines.append(line)
    tail = "".join(lines)
    if tail.strip():
        yield tail


def calib_sequences(binp, tok_model, calib_dir):
    chat_path = os.path.join(calib_dir, "chat.json")
    chats = []
    if os.path.exists(chat_path):
        with open(chat_path, encoding="utf-8") as f:
            chats = json.load(f)
    for c in chats:  # <|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n
        u = tokenize(binp, tok_model, c["user"])
        a = tokenize(binp, tok_model, c["assistant"])
        yield ([IM_START, USER, NL] + u + [IM_END, NL, IM_START, ASSISTANT, NL, THINK, NL2, THINK_END, NL2]
               + a + [IM_END, NL])
    del chats
    for name in sorted(os.listdir(calib_dir)):
        if name.endswith(".txt"):
            with open(os.path.join(calib_dir, name), encoding="utf-8") as f:
                for para in paragraphs(f):
                    tokens = tokenize(binp, tok_model, para)
                    if tokens:
                        yield tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--tok-model", required=True, help="any .asmbin (used only for its tokenizer)")
    ap.add_argument("--calib-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib"))
    ap.add_argument("--bin", default="build/asm-llm")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    np.seterr(over="ignore")
    seqs = iter(calib_sequences(a.bin, a.tok_model, a.calib_dir))
    first = next(seqs, None)
    if first is None:
        ap.error("calibration corpus contains no tokens; add chat.json or nonempty .txt documents")
    with Bf16Ref(a.bf16_dir) as ref:
        ref.stats = {}
        ntok = 0
        for count, s in enumerate(chain([first], seqs), 1):
            ref.logits(s, compute_logits=False)
            ntok += len(s)
            print(f"  seq {count}: {len(s)} tokens", flush=True)
        out = {k: (v / ntok).astype(np.float32) for k, v in ref.stats.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out_path = a.out if a.out.endswith(".npz") else a.out + ".npz"
    for key, values in out.items():
        if not np.isfinite(values).all():
            ap.error(f"{key}: calibration mean squares are not finite in FP32")
    with atomic_output(out_path) as f:
        np.savez_compressed(f, ntokens=np.int64(ntok), **out)
    print(f"imatrix: {len(out)} tensors from {ntok} tokens ({count} sequences) -> {out_path}")


if __name__ == "__main__":
    main()
