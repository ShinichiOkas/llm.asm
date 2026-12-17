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
        path = cls.model / "tokenizer.json"
        tok = json.loads(path.read_text())
        tok["model"]["vocab"]["ab"] = 264
        tok["model"]["merges"] = ["a b"]
        path.write_text(json.dumps(tok))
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

    def test_overlapping_sections(self):
        struct.pack_into("<Q", self.data, self.tb, self.offsets)
        self.verify("invalid tokenizer section bounds")

    def test_backward_span(self):
        struct.pack_into("<I", self.data, self.tb + self.offsets + 8, 0)
        self.verify("invalid token byte offsets")

    def test_think_start(self):
        struct.pack_into("<I", self.data, 188, 0)
        self.verify("tokenizer id think_start")

    def test_byte_mapping(self):
        self.data[self.tb + self.b2t] ^= 1
        self.verify("byte-to-token mapping")

    def test_exhausted_probe(self):
        vocab = json.loads((self.model / "tokenizer.json").read_text())["model"]["vocab"]
        key = (vocab["a"] << 32) | vocab["b"]
        slot = ((key * ew.FIB_MULT) & 0xffffffffffffffff) >> (64 - ew.HT_BITS)
        for i in range(ew.MAX_MERGE_PROBES):
            off = self.tb + self.ht + ((slot + i) & ew.HT_MASK) * 16
            struct.pack_into("<QII", self.data, off, key + 1, 264, 0)
        self.verify("1 merge-table lookups wrong")

    def test_phantom_merge(self):
        for i in (0, 1):
            off = self.tb + self.ht + 16 * i
            if struct.unpack_from("<I", self.data, off + 12)[0] == 0xffffffff:
                struct.pack_into("<QII", self.data, off, 1, 0, 1)
                break
        self.verify("merge table occupancy")

    def test_ordinary_piece(self):
        self.data[self.tb + self.pieces] ^= 1
        self.verify("decoded token bytes differ at id 0")
