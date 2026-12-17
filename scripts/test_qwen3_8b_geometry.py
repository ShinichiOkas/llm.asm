#!/usr/bin/env python3
"""Compact Qwen3-8B geometry contract tests; no checkpoint weights required.

These tests deliberately validate configuration, projection shapes, Q8_0 row
strides, layer layout and the untied LM-head size without generating the
multi-gigabyte synthetic tensors that a full export would require.
"""

import importlib.util
import json
import os
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "export_weights", os.path.join(HERE, "export_weights.py"))
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


def check(name, condition, detail=""):
    if not condition:
        raise AssertionError(f"FAIL {name}: {detail}")
    print(f"PASS {name}")


def align64(value):
    return (value + 63) & ~63


def main():
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_act": "silu",
        "attention_bias": False,
        "rope_scaling": None,
        "use_sliding_window": False,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "max_position_embeddings": 40960,
    }
    with tempfile.TemporaryDirectory(prefix="qwen3-8b-geometry-") as tmp:
        with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f)
        c = EXPORT.read_config(tmp)

    check("official Qwen3-8B dimensions",
          (c["dim"], c["hidden_dim"], c["n_layers"], c["n_heads"],
           c["n_kv_heads"], c["head_dim"], c["vocab_size"]) ==
          (4096, 12288, 36, 32, 8, 128, 151936))
    check("untied embeddings retained", c["tied"] is False)
    check("GQA ratio is four", c["n_heads"] // c["n_kv_heads"] == 4)

    expected = (
        ("self_attn.q_proj.weight", (4096, 4096), 0, "qkv"),
        ("self_attn.k_proj.weight", (1024, 4096), 1, "qkv"),
        ("self_attn.v_proj.weight", (1024, 4096), 2, "qkv"),
        ("self_attn.o_proj.weight", (4096, 4096), 3, "o"),
        ("mlp.gate_proj.weight", (12288, 4096), 4, "gate_up"),
        ("mlp.up_proj.weight", (12288, 4096), 5, "gate_up"),
        ("mlp.down_proj.weight", (4096, 12288), 6, "down"),
    )
    actual = EXPORT.qwen3_projection_shapes(c)
    check("seven projection tensor shapes and fused order", actual == expected,
          f"actual={actual!r}")

    row = lambda k: k + k // 16  # Q8_0 with FP16 scales: K int8 + K/32 FP16
    check("Q8_0 row strides", (row(1024), row(4096), row(12288)) ==
          (1088, 4352, 13056))

    # Independently derive one layer: four FP32 norm vectors followed by the
    # seven Q8_0 matrices in exporter order. All row strides are 64-aligned.
    norm_bytes = 4 * (2 * c["dim"] + 2 * c["head_dim"])
    projection_bytes = sum(rows * row(cols) for _, (rows, cols), _, _ in expected)
    layer_stride = align64(norm_bytes + projection_bytes)
    check("one-layer stride is 64-byte aligned",
          layer_stride % 64 == 0 and layer_stride == norm_bytes + projection_bytes,
          f"stride={layer_stride}")

    # Compare production size accounting with an independently assembled
    # layout, including the separate untied Q8_0 LM head at the end.
    vocab = c["vocab_size"]
    tok_len = 0
    expected_size = align64(128 + tok_len)
    expected_size = align64(expected_size) + vocab * row(c["dim"])
    expected_size = align64(expected_size) + c["n_layers"] * layer_stride
    expected_size = align64(align64(expected_size) + 4 * c["dim"])
    expected_size = align64(expected_size + vocab * row(c["dim"]))
    actual_size = EXPORT.asmbin_size(c, tok_len, "fp16")
    check("untied Q8_0 .asmbin size includes distinct LM head",
          actual_size == expected_size,
          f"production={actual_size} independently-derived={expected_size}")

    tied = dict(c, tied=True)
    tied_size = EXPORT.asmbin_size(tied, tok_len, "fp16")
    check("untied LM head adds exactly one aligned vocabulary matrix",
          actual_size - tied_size == align64(vocab * row(c["dim"])),
          f"untied={actual_size} tied={tied_size}")

    print()
    print("ALL PASS")


if __name__ == "__main__":
    main()
