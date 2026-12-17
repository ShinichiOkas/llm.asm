"""Finite FP32 block scales must not require a representable reciprocal."""
import hashlib
import unittest

import numpy as np
import export_weights as ew


class SubnormalQ8Tests(unittest.TestCase):
    def test_tiny_blocks_keep_relative_codes(self):
        weights = np.resize(np.array([0., 1., .5, -.5, -1.], np.float32), (4, 64))
        boundary = np.float32(1.0 / np.finfo(np.float32).max) * np.float32(127)
        weights *= np.array([1e-38, 1e-39, 1e-40, boundary], np.float32)[:, None]
        with np.errstate(over="raise", invalid="raise"):
            raw = ew.quantize_matrix_q8_0_row_split(weights, "fp32")
        rows = np.frombuffer(raw, np.uint8).reshape(4, 72)
        scales = rows[:, 64:].copy().view("<f4").reshape(4, 2)
        codes = rows[:, :64].view(np.int8).reshape(4, 2, 32)
        blocks = weights.reshape(4, 2, 32)
        expected = np.clip(np.rint(blocks / scales[:, :, None]), -127, 127).astype(np.int8)
        np.testing.assert_array_equal(codes, expected)
        self.assertTrue(np.all(codes[blocks == 0] == 0))
        self.assertTrue(np.all(np.abs(codes[(np.abs(blocks) > 0) & (np.abs(blocks) < np.max(np.abs(blocks), axis=2, keepdims=True))]) < 127))

    def test_normal_fp32_wire_bytes_are_unchanged(self):
        values = np.arange(7 * 512).reshape(7, 512)
        weights = (((values * 37) % 257 - 128) / 128).astype(np.float32)[:, ::2]
        weights[0] = 0
        weights[1, :32] = -.5
        with np.errstate(divide="ignore"):
            raw = ew.quantize_matrix_q8_0_row_split(weights, "fp32")
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "fbe320593baee0922009074a554d0abb9f8a5c7faeab3a69aeabcbdf98749fa8")


if __name__ == "__main__":
    unittest.main()
