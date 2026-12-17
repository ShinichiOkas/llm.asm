#!/usr/bin/env python3
"""Export headers and scale requirements must follow the effective quantization."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import export_weights as ew
import make_synth_hf as synth


ALL_GROUPS = ("qkv", "o", "gate_up", "down")


class EffectiveQuantLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.model = cls.root / "model"
        shape = dict(dim=64, hidden=256, layers=1, heads=2, kv_heads=1, head_dim=32)
        with mock.patch.dict(synth.SHAPES, {"mixed-test": shape}), \
                mock.patch.object(sys, "argv", ["make_synth_hf", "--out", str(cls.model), "--shape", "mixed-test"]), \
                contextlib.redirect_stderr(io.StringIO()):
            synth.main()

    def export(self, name, **options):
        path = self.root / f"{name}.asmbin"
        with contextlib.redirect_stdout(io.StringIO()):
            ew.export_model(str(self.model), str(path), **options)
        return path.read_bytes()

    def test_all_kept_groups_are_identical_to_q8(self):
        for scale in ("fp16", "fp32"):
            expected = self.export(f"q8-{scale}", scale_dtype=scale)
            for quant in ("q4_0", "q4_k"):
                with self.subTest(scale=scale, quant=quant):
                    actual = self.export(f"kept-{quant}-{scale}", quant=quant,
                                         q8_keep=ALL_GROUPS, scale_dtype=scale)
                    self.assertEqual(actual, expected)

    def test_embedding_only_q4k_request_has_no_q4k_flag(self):
        expected = self.export("embedding-q8", embed_quant="q4_0")
        actual = self.export("embedding-kept", quant="q4_k", embed_quant="q4_0", q8_keep=ALL_GROUPS)
        self.assertEqual(actual, expected)

    def test_active_q4k_projection_still_requires_256_columns(self):
        with self.assertRaisesRegex(ew.ExportError, "multiple of 256"):
            self.export("invalid-q4k", quant="q4_k", q8_keep=("o", "gate_up", "down"))
        self.assertFalse((self.root / "invalid-q4k.asmbin").exists())


if __name__ == "__main__":
    unittest.main()
