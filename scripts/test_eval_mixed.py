"""Match the quantization policy of dense exports in the checkpoint reference."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import eval_quant as eq
from test_eval_quant_checkpoint import checkpoint


class MixedTests(unittest.TestCase):
    def test_keep_groups_bypass_importance_lookup(self):
        w = np.random.default_rng(19).normal(size=(4, 64)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "importance.npz"
            np.savez(archive, **{"0.down": np.ones(64, np.float32)})
            fq = eq.make_fq("q4_0", archive, {"qkv", "gate_up", "o"})
            for part in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up"):
                np.testing.assert_array_equal(fq(w, f"model.layers.0.{part}_proj"), eq._fq_q8(w))
            self.assertFalse(np.array_equal(fq(w, "model.layers.0.mlp.down_proj"), eq._fq_q8(w)))

    def test_fp32_scales_survive_fp16_underflow(self):
        w = np.full((2, 64), 1e-9, dtype=np.float32)
        fq = eq.make_fq("q8_0", scale_dtype="fp32")
        np.testing.assert_allclose(fq(w, "unused"), w, rtol=1e-6, atol=0)

    def test_q4_tied_head_and_unique_embedding_rows(self):
        with tempfile.TemporaryDirectory() as td, np.errstate(divide="ignore"):
            root = Path(td) / "tiny"
            cfg, tensors = checkpoint(root, dtype="F32")
            with eq.Bf16Ref(root, "q8_0", embed_quant="q4_0") as ref:
                with patch.object(ref, "embed", wraps=ref.embed) as embed:
                    got = ref.logits([1, 2, 1])
                    self.assertEqual([call.args[0].shape[0] for call in embed.call_args_list], [2, 8])
            weights = tensors["model.embed_tokens.weight"]
            rows = eq.ew.dequantize_q4_0_rows(eq.ew.quantize_matrix_q4_0_row_split(weights), 8, 64)
            h = rows[[1, 2, 1]].astype(np.float64)
            h /= np.sqrt(np.mean(h**2, axis=1, keepdims=True) + cfg["rms_norm_eps"])
            np.testing.assert_allclose(got, h.astype(np.float32) @ rows.T, atol=1e-6)

    def test_untied_q4_embedding_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "tiny"
            checkpoint(root, tied=False)
            with self.assertRaisesRegex(ValueError, "tied embeddings"):
                eq.Bf16Ref(root, "q4_0", embed_quant="q4_0")

    def test_incompatible_options_fail_before_loading_weights(self):
        for flags in (["--ref-q8-keep", "oops"], ["--ref-imatrix", "unused"],
                      ["--ref-fake-quant", "q4_k", "--ref-scale-dtype", "fp32"]):
            argv = ["eval", "--bf16-dir", "unused", "--models", "m", "--texts", "t", *flags]
            with patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    eq.main()
                self.assertEqual(error.exception.code, 2)
