"""Quantizers must refuse numerical values their wire format cannot store."""
import unittest

import numpy as np
import export_weights as ew


class FiniteQuantizationTests(unittest.TestCase):
    quantizers = (ew.quantize_matrix_q8_0_row_split, ew.quantize_matrix_q4_0_row_split,
                  ew.quantize_matrix_q4k_row_split)

    def test_nonfinite_weights_are_rejected(self):
        for quantize in self.quantizers:
            for bad in (np.nan, np.inf, -np.inf):
                with self.subTest(quantizer=quantize.__name__, value=bad):
                    weights = np.ones((1, 256), np.float32)
                    weights[0, 127] = bad
                    with self.assertRaisesRegex(ew.ExportError, "finite"):
                        quantize(weights)

    def test_unrepresentable_fp16_scales_are_rejected(self):
        weights = np.linspace(-1e10, 1e10, 256, dtype=np.float32)[None, :]
        for quantize in self.quantizers:
            with self.subTest(quantizer=quantize.__name__):
                with self.assertRaisesRegex(ew.ExportError, "finite|FP16"):
                    quantize(weights)

    def test_nonfinite_importance_is_not_silently_ignored(self):
        for quantize in self.quantizers[1:]:
            for bad in (np.nan, np.inf, -np.inf):
                with self.subTest(quantizer=quantize.__name__, value=bad):
                    importance = np.ones(256, np.float32)
                    importance[7] = bad
                    with self.assertRaisesRegex(ew.ExportError, "finite"):
                        quantize(np.ones((1, 256), np.float32), imp=importance)

    def test_zero_and_ordinary_weights_remain_finite(self):
        weights = np.arange(256, dtype=np.float32)[None, :] / 128 - 1
        for quantize, decode in ((ew.quantize_matrix_q4_0_row_split, ew.dequantize_q4_0_rows),
                                 (ew.quantize_matrix_q4k_row_split, ew.dequantize_q4k_rows)):
            self.assertTrue(np.isfinite(decode(quantize(weights), 1, 256)).all())
            np.testing.assert_array_equal(decode(quantize(weights * 0), 1, 256), weights * 0)


if __name__ == "__main__":
    unittest.main()
