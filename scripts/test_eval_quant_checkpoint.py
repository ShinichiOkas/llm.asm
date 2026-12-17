#!/usr/bin/env python3
"""Regression checks for the checkpoint reader used by evaluation and imatrix."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from eval_quant import Bf16Ref


def checkpoint(root, dtype="BF16", shards=1, tied=True):
    """A small identity transformer: only the embedding and output head act."""
    root.mkdir()
    dim, vocab = 64, 8
    config = dict(hidden_size=dim, intermediate_size=64, num_hidden_layers=1,
                  num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                  vocab_size=vocab, rms_norm_eps=1e-6, rope_theta=10000.0,
                  tie_word_embeddings=tied)
    (root / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(17)
    tensors = {
        "model.embed_tokens.weight": rng.uniform(-0.5, 0.5, (vocab, dim)).astype(np.float32),
        "model.norm.weight": np.ones(dim, np.float32),
    }
    prefix = "model.layers.0."
    for name, size in (("input_layernorm", dim), ("post_attention_layernorm", dim),
                       ("self_attn.q_norm", 32), ("self_attn.k_norm", 32)):
        tensors[prefix + name + ".weight"] = np.ones(size, np.float32)
    for name, shape in (("self_attn.q_proj", (64, dim)), ("self_attn.k_proj", (32, dim)),
                        ("self_attn.v_proj", (32, dim)), ("self_attn.o_proj", (dim, 64)),
                        ("mlp.gate_proj", (64, dim)), ("mlp.up_proj", (64, dim)),
                        ("mlp.down_proj", (dim, 64))):
        tensors[prefix + name + ".weight"] = np.zeros(shape, np.float32)
    if not tied:
        tensors["lm_head.weight"] = -2 * tensors["model.embed_tokens.weight"]

    expected, weight_map = {}, {}
    items = list(tensors.items())
    for shard in range(shards):
        name = "model.safetensors" if shards == 1 else f"model-{shard + 1:05d}-of-{shards:05d}.safetensors"
        header, blocks, offset = {}, [], 0
        for key, value in items[shard::shards]:
            if dtype == "BF16":
                stored = (value.view(np.uint32) >> 16).astype("<u2")
                expected[key] = (stored.astype(np.uint32) << 16).view(np.float32)
            else:
                stored = value.astype("<f2" if dtype == "F16" else "<f4")
                expected[key] = stored.astype(np.float32)
            raw = stored.tobytes()
            header[key] = dict(dtype=dtype, shape=list(value.shape), data_offsets=[offset, offset + len(raw)])
            blocks.append(raw)
            offset += len(raw)
            weight_map[key] = name
        raw_header = json.dumps(header).encode()
        (root / name).write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + b"".join(blocks))
    if shards > 1:
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return config, expected


class CheckpointReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_single_and_sharded_checkpoints_match_analytic_logits(self):
        for dtype in ("BF16", "F16", "F32"):
            for shards in (1, 3):
                for tied in (True, False):
                    with self.subTest(dtype=dtype, shards=shards, tied=tied):
                        path = self.root / f"{dtype}-{shards}-{tied}"
                        config, tensors = checkpoint(path, dtype, shards, tied)
                        with Bf16Ref(str(path)) as ref:
                            ref.stats = {}
                            got = ref.logits([5, 1, 5])
                            embed = tensors["model.embed_tokens.weight"][[5, 1, 5]]
                            norm = (embed / np.sqrt(np.mean(embed.astype(np.float64) ** 2, axis=1,
                                                          keepdims=True) + config["rms_norm_eps"])).astype(np.float32)
                            output = tensors["model.embed_tokens.weight" if tied else "lm_head.weight"]
                            np.testing.assert_allclose(got, norm @ output.T, rtol=1e-6, atol=1e-6)
                            np.testing.assert_allclose(ref.stats["0.qkv"], np.sum(norm.astype(np.float64) ** 2, axis=0))
                            self.assertEqual(set(ref.stats), {"0.qkv", "0.o", "0.gate_up", "0.down"})

    def test_context_manager_closes_open_shards(self):
        path = self.root / "sharded"
        checkpoint(path, shards=3)
        with Bf16Ref(str(path)) as ref:
            ref.logits([1, 2])
            handles = list(ref.checkpoint._fh.values())
            self.assertEqual(len(handles), 3)
        self.assertTrue(all(handle.closed for handle in handles))

    def test_fake_quant_runs_with_current_reader(self):
        path = self.root / "fake-quant"
        checkpoint(path, dtype="F32", shards=2)
        with Bf16Ref(str(path), fake_quant="q8_0") as ref:
            with np.errstate(divide="ignore"):
                got = ref.logits([1, 2])
        self.assertEqual(got.shape, (2, 8))
        self.assertTrue(np.isfinite(got).all())


if __name__ == "__main__":
    unittest.main()
