"""Reject damaged Qwen3.5 exports using a compact checkpoint."""
import contextlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import export_weights as ew
from test_export_qwen35_streaming import make_checkpoint


class CorruptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.model = Path(tmp.name) / "model"
        cls.output = Path(tmp.name) / "weights.asmbin"
        make_checkpoint(cls.model, tied=False, gate=True)
        with contextlib.redirect_stdout(io.StringIO()):
            ew.export_model_v3(str(cls.model), str(cls.output))
        cls.clean = cls.output.read_bytes()

    def setUp(self):
        self.data = bytearray(self.clean)
        self.tb = struct.unpack_from("<Q", self.data, 64)[0]
        self.b2t, self.offsets, self.pieces, self.ht = struct.unpack_from("<4Q", self.data, self.tb)

    def verify(self, error=None):
        self.output.write_bytes(self.data)
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("verify_export_qwen35.py")),
                                 "--model-dir", str(self.model), "--asmbin", str(self.output)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, int(error is not None), result.stdout + result.stderr)
        self.assertIn(error or "RESULT: PASS", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_clean(self):
        self.verify()

    def test_short_header(self):
        del self.data[80:]
        self.verify("truncated v3 header")

    def test_missing_embedding_rows(self):
        struct.pack_into("<I", self.data, 32, 500)
        self.verify("vocabulary size vs config")

    def test_numerical_config(self):
        for offset in (40, 44):
            self.data[offset] ^= 1
            self.verify("normalization epsilon or RoPE theta")
            self.data[offset] ^= 1

    def test_v4_embedding_flag(self):
        self.data[60] |= 16
        self.verify("invalid Qwen3.5 base flags")

    def test_reserved_extension(self):
        self.data[172] = 1
        self.verify("reserved v3 header bytes")

    def test_short_table(self):
        struct.pack_into("<Q", self.data, 128, len(self.data) - 64)
        self.verify("invalid descriptor table extent")

    def test_unknown_layer_type(self):
        table = struct.unpack_from("<Q", self.data, 128)[0]
        self.data[table] = 3
        self.verify("layer 0 type vs config")

    def test_tensor_inside_tokenizer(self):
        final = struct.unpack_from("<Q", self.data, 96)[0]
        target = self.tb + self.ht + 1024
        self.data[target:target + 512] = self.data[final:final + 512]
        struct.pack_into("<Q", self.data, 96, target)
        self.verify("overlap tokenizer")
