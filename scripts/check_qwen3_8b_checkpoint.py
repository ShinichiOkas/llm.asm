#!/usr/bin/env python3
"""Read-only structural preflight for an official Qwen3-8B HF checkpoint.

Reads config/index/Safetensors headers and tokenizer metadata only. It does not
load tensor payloads, quantize weights, or create an output file.
"""
import argparse
import json
import os
import shutil
import sys

from export_weights import (
    Checkpoint,
    ExportError,
    asmbin_size,
    build_tokenizer_blob,
    qwen3_projection_shapes,
    read_config,
)


def expected_tensors(c):
    dim, hd, vocab = c["dim"], c["head_dim"], c["vocab_size"]
    expected = {
        "model.embed_tokens.weight": (vocab, dim),
        "lm_head.weight": (vocab, dim),
        "model.norm.weight": (dim,),
    }
    for layer in range(c["n_layers"]):
        p = f"model.layers.{layer}."
        expected[p + "input_layernorm.weight"] = (dim,)
        expected[p + "self_attn.q_norm.weight"] = (hd,)
        expected[p + "self_attn.k_norm.weight"] = (hd,)
        expected[p + "post_attention_layernorm.weight"] = (dim,)
        for suffix, shape, _bit, _group in qwen3_projection_shapes(c):
            expected[p + suffix] = shape
    return expected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--output", help="planned .asmbin path; used only for free-space reporting")
    args = ap.parse_args()
    model_dir = os.path.abspath(args.model_dir)

    c = read_config(model_dir)
    required_config = {
        "dim": 4096, "hidden_dim": 12288, "n_layers": 36,
        "n_heads": 32, "n_kv_heads": 8, "head_dim": 128,
        "vocab_size": 151936,
    }
    for key, value in required_config.items():
        if c[key] != value:
            raise ExportError(f"unexpected Qwen3-8B config {key}={c[key]} (expected {value})")
    if c["tied"]:
        raise ExportError("Qwen3-8B must have untied embeddings / a separate lm_head")

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    tokenizer_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(index_path):
        raise ExportError(f"missing {index_path}")
    if not os.path.isfile(tokenizer_path):
        raise ExportError(f"missing {tokenizer_path}")

    ck = Checkpoint(model_dir)
    try:
        expected = expected_tensors(c)
        missing = sorted(set(expected) - set(ck.tensors))
        if missing:
            raise ExportError("missing expected tensors: " + ", ".join(missing[:12]))
        wrong = []
        non_bf16 = []
        for name, shape in expected.items():
            _path, dtype, actual_shape, _start, _end = ck.tensors[name]
            if actual_shape != shape:
                wrong.append(f"{name}: {actual_shape} != {shape}")
            if dtype != "BF16":
                non_bf16.append(f"{name}: {dtype}")
        if wrong:
            raise ExportError("tensor shape mismatches: " + "; ".join(wrong[:12]))
        if non_bf16:
            raise ExportError("official BF16 checkpoint contains unexpected dtypes: " + "; ".join(non_bf16[:12]))

        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ExportError("Safetensors index has no object-valued weight_map")
        indexed_shards = sorted(set(weight_map.values()))
        actual_shards = sorted(os.path.basename(p) for p in ck.files)
        if indexed_shards != actual_shards:
            raise ExportError(f"index shard set differs: index={indexed_shards}, files={actual_shards}")

        with open(tokenizer_path, "r", encoding="utf-8") as f:
            tokenizer = json.load(f)
        vocab = tokenizer.get("model", {}).get("vocab", {})
        added = tokenizer.get("added_tokens", [])
        merges = tokenizer.get("model", {}).get("merges", [])
        if not isinstance(vocab, dict) or not isinstance(added, list):
            raise ExportError("tokenizer.json has an unexpected vocab/added_tokens structure")
        token_ids = list(vocab.values()) + [item["id"] for item in added]
        if not token_ids or min(token_ids) < 0 or max(token_ids) >= c["vocab_size"]:
            raise ExportError("tokenizer contains token IDs outside config vocab_size")
        tok_blob = build_tokenizer_blob(tokenizer_path, c["vocab_size"])
        output_bytes = asmbin_size(c, len(tok_blob), scale_dtype="fp16")
        input_bytes = sum(os.path.getsize(p) for p in ck.files)
        output_path = os.path.abspath(args.output) if args.output else None
        disk = shutil.disk_usage(os.path.dirname(output_path) if output_path else model_dir)

        print("PASS official Qwen3-8B config and untied lm_head")
        print(f"PASS {len(expected)} required tensor names and shapes")
        print("PASS all required tensors are BF16")
        print(f"PASS index maps {len(weight_map)} tensors across {len(actual_shards)} shards")
        print(f"PASS tokenizer IDs within vocab_size={c['vocab_size']} "
              f"(base={len(vocab)}, added={len(added)}, merges={len(merges)})")
        print(f"Input shards : {input_bytes:,} bytes ({input_bytes / 1024**3:.2f} GiB)")
        print(f"Output Q8_0  : {output_bytes:,} bytes ({output_bytes / 1024**3:.2f} GiB)")
        print(f"Free space   : {disk.free:,} bytes ({disk.free / 1024**3:.2f} GiB)")
        print(f"Chunk buffer : {8 * 1024 * 1024 * 4:,} bytes (32 MiB raw float32; intermediates add overhead)")
        if disk.free < output_bytes + 5 * 1024**3:
            print("WARNING: less than 5 GiB would remain after writing the output")
        else:
            print("PASS output fits with at least 5 GiB disk headroom")
        print("PREFLIGHT PASS — no tensor payloads were read and no output was written")
    finally:
        ck.close()


if __name__ == "__main__":
    try:
        main()
    except (ExportError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
