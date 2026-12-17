"""Finite low temperatures must not overflow the categorical distribution."""
import ctypes
import math
import unittest
import test_sampling_cdf as harness


class TemperatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness.SamplingCDFTests.setUpClass.__func__(cls)

    def test_small_positive_temperatures_remain_normalized(self):
        for name, fn in self.builds.items():
            for temp in (1e-38, 1e-40):
                for logits in ([2., 3.], [2., 3.] * 9):
                    with self.subTest(build=name, temp=temp, size=len(logits)):
                        values = (ctypes.c_float * len(logits))(*logits)
                        probs = (ctypes.c_float * len(logits))()
                        rng = ctypes.c_uint64(42)
                        selected = fn(values, probs, len(logits), temp, 1., ctypes.byref(rng), 0)
                        self.assertTrue(all(math.isfinite(p) and p >= 0 for p in probs))
                        self.assertAlmostEqual(sum(probs), 1., places=6)
                        self.assertEqual(logits[selected], 3.)
                        self.assertTrue(all(probs[i] == 0 for i, v in enumerate(logits) if v == 2.))

    def test_regular_temperature_matches_stable_softmax(self):
        logits = [100., 99., 98., 97.] * 3
        for name, fn in self.builds.items():
            with self.subTest(build=name):
                values = (ctypes.c_float * len(logits))(*logits)
                probs = (ctypes.c_float * len(logits))()
                rng = ctypes.c_uint64(42)
                fn(values, probs, len(logits), .7, 1., ctypes.byref(rng), 0)
                weights = [math.exp((v - 100.) / .7) for v in logits]
                for got, want in zip(probs, weights):
                    self.assertAlmostEqual(got, want / sum(weights), places=6)


if __name__ == "__main__":
    unittest.main()
