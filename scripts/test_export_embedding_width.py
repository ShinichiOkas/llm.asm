#!/usr/bin/env python3
"""Q4_0 embeddings use 64-column pairs even beside Q4_K projections."""
import contextlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import export_weights as ew
import make_synth_hf as synth


class EmbeddingBlockWidthTests(unittest.TestCase):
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

    def test_q4_embedding_keeps_its_64_column_layout_with_q4k_projections(self):
        # Only down_proj is Q4_K (K=256); the Q4_0 embedding has K=64.
        actual = self.export("mixed", quant="q4_k", embed_quant="q4_0",
                             q8_keep=("qkv", "o", "gate_up"))
        version = struct.unpack_from("<I", actual, 4)[0]
        flags = struct.unpack_from("<I", actual, 60)[0]
        mask = struct.unpack_from("<I", actual, 120)[0]
        self.assertEqual(version, ew.VERSION_V4)
        self.assertEqual(mask, 0x40)
        self.assertEqual(flags & (ew.FLAG_Q4K | ew.FLAG_Q4_EMBED | ew.FLAG_Q4_LAYERS),
                         ew.FLAG_Q4K | ew.FLAG_Q4_EMBED | ew.FLAG_Q4_LAYERS)
        offset = struct.unpack_from("<Q", actual, 72)[0]
        ck = ew.Checkpoint(str(self.model))
        try:
            row = ck.read_rows_f32("model.embed_tokens.weight", 0, 1)
        finally:
            ck.close()
        expected = ew.quantize_matrix_q4_0_row_split(row)
        self.assertEqual(actual[offset:offset + len(expected)], expected)

    def test_active_q4k_projection_still_requires_256_columns(self):
        with self.assertRaisesRegex(ew.ExportError, "multiple of 256"):
            self.export("invalid-q4k", quant="q4_k", q8_keep=("o", "gate_up", "down"))
        self.assertFalse((self.root / "invalid-q4k.asmbin").exists())


if __name__ == "__main__":
    unittest.main()
