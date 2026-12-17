import json
from pathlib import Path
import struct
import tempfile
import unittest

from export_weights import Checkpoint, ExportError


class RowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.safetensors"
        self.write([2, 1])
        self.ck = Checkpoint(tmp.name)
        self.addCleanup(self.ck.close)

    def write(self, shape):
        header = json.dumps({"x": {"dtype": "F32", "shape": shape, "data_offsets": [0, 8]},
                             "y": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]}}).encode()
        self.path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<3f", 1, 2, 3))

    def test_adjacent_tensor(self):
        for bounds in ((0, 3), (-1, 1), (2, 1)):
            with self.assertRaisesRegex(ExportError, "invalid row range"):
                self.ck.read_rows_f32("x", *bounds)
        self.assertEqual(self.ck.read_rows_f32("x", 2, 2).shape, (0, 1))

    def test_truncated_after_index(self):
        self.path.write_bytes(self.path.read_bytes()[:-6])
        with self.assertRaisesRegex(ExportError, "tensor x: short read"):
            self.ck.read_rows_f32("x", 0, 2)

    def test_stride_overflow(self):
        self.write([2, 274177, 67280421310721])
        ck = Checkpoint(str(self.path.parent))
        self.addCleanup(ck.close)
        with self.assertRaisesRegex(ExportError, "data size"):
            ck.read_rows_f32("x", 0, 1)
