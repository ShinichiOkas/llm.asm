#!/usr/bin/env python3
"""Exercise tied and untied output projections in the .asmbin NumPy reference."""
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from verify_ref import AsmBinModel


def model_bytes(version, tied):
    """One identity transformer layer with a known, distinct output matrix."""
    dim, vocab = 32, 4
    buf = bytearray(128)

    def put(data):
        buf.extend(b"\0" * (-len(buf) % 64))
        off = len(buf)
        buf.extend(data)
        return off

    def q8(rows, first=None):
        q = np.zeros((rows, dim), np.int8)
        if first is not None:
            q[:, 0] = first
        scale = struct.pack("<e" if version == 2 else "<f", 1.0)
        return b"".join(row.tobytes() + scale for row in q)

    tok = bytearray(1216)
    struct.pack_into("<4Q", tok, 0, 64, 1088, 1152, 1200)
    struct.pack_into("<5I", tok, 1088, 0, 1, 2, 3, 4)
    tok[1152:1156] = b"abcd"
    struct.pack_into("<QII", tok, 1200, 0, 0, 0xFFFFFFFF)
    off_tok = put(tok)
    off_emb = put(q8(vocab, [1, 2, 3, 4]))
    norm = np.ones(dim, "<f4").tobytes()
    off_layers = put(norm * 4)
    for _ in range(7):
        put(q8(dim))
    buf.extend(b"\0" * (-len(buf) % 64))
    stride = len(buf) - off_layers
    off_norm = put(norm)
    off_head = 0 if tied else put(q8(vocab, [-1, -2, -3, -4]))
    buf.extend(b"\0" * (-len(buf) % 64))
    flags = (1 if tied else 0) | 2 | (4 if version == 2 else 0)
    header = struct.pack("<4s9I2f4I7QI4s", b"ASML", version, dim, dim, 1, 1, 1, dim, vocab, 16,
                         1e-6, 10000.0, 2, 3, 0, flags, off_tok, off_emb, off_layers, stride,
                         off_norm, len(buf), off_head, 0, b"\0" * 4)
    buf[:128] = header
    return buf


class ReferenceOutputHeadTests(unittest.TestCase):
    def test_logits_use_the_header_selected_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            for version in (1, 2):
                for tied in (True, False):
                    with self.subTest(version=version, tied=tied):
                        path = Path(directory) / f"v{version}-{tied}.asmbin"
                        path.write_bytes(model_bytes(version, tied))
                        model = AsmBinModel(str(path))
                        try:
                            kc = np.zeros((1, 4, 1, 32), np.float32)
                            vc = np.zeros_like(kc)
                            for pos, token in enumerate((0, 1, 3)):
                                got = model.forward_token(token, pos, kc, vc)
                                value = np.float32(token + 1)
                                normalized = value / np.sqrt(value * value / np.float32(32) + np.float32(1e-6))
                                expected = normalized * np.arange(1, 5, dtype=np.float32) * (1 if tied else -1)
                                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
                        finally:
                            # This also catches forgotten memoryview aliases for the new head.
                            model.close()


if __name__ == "__main__":
    unittest.main()
