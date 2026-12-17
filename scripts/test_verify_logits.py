"""The reference comparison should produce meaningful scores or an explicit error."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import verify_ref as vr


class LogitComparisonTests(unittest.TestCase):
    def test_opposite_extremes_do_not_overflow_fp32_subtraction(self):
        a = np.array([np.finfo(np.float32).max, 1], np.float32)
        with np.errstate(all="raise"):
            maximum, mean, cosine = vr.metrics(a, -a)
        self.assertEqual(maximum, 2 * float(a[0]))
        self.assertEqual(mean, float(a[0]))
        self.assertAlmostEqual(cosine, -1.0)

    def test_mean_of_large_errors_does_not_overflow(self):
        a = np.full(32, 1e38, np.float32)
        self.assertEqual(vr.metrics(a, np.zeros_like(a))[1], float(a[0]))

    def test_zero_norm_matches_training_reference_convention(self):
        z = np.zeros(3, np.float32)
        with np.errstate(all="raise"):
            self.assertEqual(vr.metrics(z, z), (0.0, 0.0, 1.0))
            self.assertEqual(vr.metrics(z, z + 1), (1.0, 1.0, 0.0))
            self.assertEqual(vr.metrics(z + 1, z), (1.0, 1.0, 0.0))

    def test_reject_invalid_vector_geometry_before_broadcast(self):
        for a, b in ((np.zeros(1), np.zeros(2)), (np.zeros(0), np.zeros(0)),
                     (np.zeros((2, 1)), np.zeros((2, 1)))):
            with self.assertRaisesRegex(ValueError, "logit shapes"):
                vr.metrics(a, b)

    def test_nonfinite_logits_identify_operand_and_token(self):
        for value in (np.nan, np.inf, -np.inf):
            a = np.array([0, value, 1], np.float32)
            b = np.ones_like(a)
            with self.assertRaisesRegex(ValueError, "left.*token 1"):
                vr.metrics(a, b)
            with self.assertRaisesRegex(ValueError, "right.*token 1"):
                vr.metrics(b, a)

    def test_exact_dump_length_including_partial_words(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "logits"
            raw = np.array([1, -2], "<f4").tobytes()
            for payload in (raw[:-1], raw + b"x", raw + b"xxxx"):
                path.write_bytes(payload)
                with self.assertRaisesRegex(ValueError, "expected 8 bytes"):
                    vr.read_logits(path, 2)
            path.write_bytes(raw)
            np.testing.assert_array_equal(vr.read_logits(path, 2), [1, -2])
