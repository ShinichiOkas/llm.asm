#!/usr/bin/env python3
"""Calibration needs projection activations, not a full vocabulary of logits."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import eval_quant as eq
import make_imatrix as imatrix


class ArrayCheckpoint:
    def __init__(self, tensors):
        self.tensors = tensors
        self.reads = []

    def shape(self, name):
        return self.tensors[name].shape

    def read_rows_f32(self, name, start, end):
        self.reads.append(name)
        return self.tensors[name][start:end]

    def read_f32(self, name):
        return self.read_rows_f32(name, 0, self.shape(name)[0])

    def close(self):
        pass


class MemoryReference(eq.Bf16Ref):
    """Supply decoded weights directly, independently of checkpoint file loading."""
    def __init__(self):
        dim, vocab = 64, 257
        self.cfg = dict(hidden_size=dim, vocab_size=vocab, num_attention_heads=2,
                        num_key_value_heads=1, head_dim=32, num_hidden_layers=1,
                        rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True)
        self.fq, self.stats = None, {}
        rng = np.random.default_rng(21)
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
            tensors[prefix + name + ".weight"] = rng.uniform(-0.05, 0.05, shape).astype(np.float32)
        self.checkpoint = ArrayCheckpoint(tensors)

    def t(self, name):
        return self.checkpoint.read_f32(name)

    @staticmethod
    def f32(weights):
        # The legacy reference decodes after t(); these in-memory weights are already FP32.
        return weights

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.checkpoint.close()


class ActivationCalibrationTests(unittest.TestCase):
    def test_calibration_cli_skips_vocabulary_allocation_and_preserves_statistics(self):
        sequences = [[1, 3, 5, 1, 7], [2, 6, 4, 2]]
        expected = MemoryReference()
        for tokens in sequences:
            expected.logits(tokens)
        ntokens = sum(map(len, sequences))
        reference = MemoryReference()
        allocations = []
        allocate = np.empty

        def track_allocation(shape, *args, **kwargs):
            if isinstance(shape, tuple) and len(shape) == 2 and shape[1] == reference.cfg["vocab_size"]:
                allocations.append(shape)
            return allocate(shape, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "imatrix.npz"
            argv = ["make_imatrix.py", "--bf16-dir", "unused", "--tok-model", "unused", "--out", str(output)]
            with patch("sys.argv", argv), patch.object(imatrix, "Bf16Ref", return_value=reference), \
                    patch.object(imatrix, "calib_sequences", return_value=sequences), \
                    patch.object(np, "empty", track_allocation), contextlib.redirect_stdout(io.StringIO()):
                imatrix.main()
            with np.load(output) as result:
                self.assertEqual(int(result["ntokens"]), ntokens)
                self.assertEqual(set(result.files), {"ntokens", *expected.stats})
                for name, value in expected.stats.items():
                    np.testing.assert_array_equal(result[name], (value / ntokens).astype(np.float32))
        self.assertEqual(allocations, [], "calibration allocated full-vocabulary logits that it discards")
        self.assertNotIn("model.norm.weight", reference.checkpoint.reads)

    def test_adjacent_embedding_rows_share_one_read_without_reading_gaps(self):
        ref = MemoryReference()
        tokens = [7, 1, 3, 2, 7, 8, 1]
        with patch.object(ref.checkpoint, "read_rows_f32", wraps=ref.checkpoint.read_rows_f32) as read:
            ref.logits(tokens, compute_logits=False)
        name = "model.embed_tokens.weight"
        self.assertEqual([c.args[1:] for c in read.call_args_list if c.args[0] == name],
                         [(1, 4), (7, 9)])
        emb = ref.checkpoint.tensors[name][tokens]
        norm = (emb / np.sqrt(np.mean(emb.astype(np.float64) ** 2, axis=1, keepdims=True)
                              + ref.cfg["rms_norm_eps"])).astype(np.float32)
        np.testing.assert_array_equal(ref.stats["0.qkv"], np.sum(norm.astype(np.float64) ** 2, axis=0))

    def test_activation_only_pass_matches_full_forward_statistics(self):
        reference = MemoryReference()
        tokens = [3, 1, 3]
        logits = reference.logits(tokens)
        self.assertEqual(logits.shape, (3, reference.cfg["vocab_size"]))
        self.assertTrue(np.isfinite(logits).all())
        expected = reference.stats
        reference.stats = {}
        reference.checkpoint.reads.clear()
        self.assertIsNone(reference.logits(tokens, compute_logits=False))
        self.assertEqual(set(reference.stats), set(expected))
        for name in expected:
            np.testing.assert_array_equal(reference.stats[name], expected[name])
        self.assertNotIn("model.norm.weight", reference.checkpoint.reads)


if __name__ == "__main__":
    unittest.main()
