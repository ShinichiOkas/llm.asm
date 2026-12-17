"""Exercise mapped Q8 rows and the reference block reduction."""
import unittest

import numpy as np

from verify_ref import AsmBinModel


class ReferenceTests(unittest.TestCase):
    def test_strided_scales_and_block_products(self):
        rng = np.random.default_rng(71)
        rows, cols = 1027, 1024
        x = rng.standard_normal(cols, dtype=np.float32)
        for dtype in ("<f2", "<f4"):
            model = AsmBinModel.__new__(AsmBinModel)
            model.fp16_scales = dtype == "<f2"
            model.scale_bytes = np.dtype(dtype).itemsize
            raw = np.empty((rows, cols + cols // 32 * model.scale_bytes), np.uint8)
            raw[:, :cols] = rng.integers(0, 256, (rows, cols), dtype=np.uint8)
            raw[:, cols:].view(dtype)[:] = rng.uniform(-1, 1, (rows, cols // 32))
            model.buf = memoryview(raw).toreadonly()
            q, scales = model._view_q8_0(0, rows, cols)
            self.assertTrue(np.shares_memory(scales, raw))
            blocks = q.reshape(rows, -1, 32).astype(np.float32)
            dots = np.einsum("mnb,nb->mn", blocks, x.reshape(-1, 32), optimize=True)
            expected = (dots * raw[:, cols:].view(dtype).astype(np.float32)).sum(axis=1)
            np.testing.assert_array_equal(model.matvec_q8_f32(q, scales, x), expected)


if __name__ == "__main__":
    unittest.main()
