"""Check Q4K row packing against deterministic pre-change bytes."""
import hashlib
import unittest

import numpy as np

import export_weights as ew


class PackingTests(unittest.TestCase):
    def test_wire_bytes(self):
        # Integer-derived weights include zeros, signed ties and a strided input.
        x = np.arange(7 * 512).reshape(7, 512)
        w = (((x * 37) % 257 - 128) / 128).astype(np.float32)[:, ::2]
        w[0] = 0
        w[1, :32] = -0.5
        original = w.copy()
        imp = np.arange(256, dtype=np.float32) / 256
        data = ew.quantize_matrix_q4k_row_split(w)
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "06048dd3ab3a0da5990bbf7c9ef0ce68e7cc3971b6b06f644f0dc181985e0858")
        data = ew.quantize_matrix_q4k_row_split(w, imp=imp)
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "9c4d89adec5e0476f9d201eaec1dec8dc5cf51e550d315896d7875d3ea4ea5ab")
        np.testing.assert_array_equal(w, original)


if __name__ == "__main__":
    unittest.main()
