"""FP64 exponential reconstruction must handle both ends of its range."""
import ctypes
import math
from pathlib import Path
import unittest
import test_sampling_cdf as harness


class ExpRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness.SamplingCDFTests.setUpClass.__func__(cls)

    def test_finite_and_saturated_results(self):
        values = [-1000., -746., -745., -744., -710., -709., -708.4, -1., 0., 1.,
                  100., 709., 709.5, 709.78, 710., 1000.]
        for name in self.builds:
            fn = ctypes.CDLL(str(Path(self.temp.name) / (name + ".so"))).exp_f64
            fn.argtypes, fn.restype = [ctypes.c_double], ctypes.c_double
            for value in values:
                with self.subTest(build=name, value=value):
                    expected = math.exp(value) if value < 710 else math.inf
                    got = fn(value)
                    if expected == 0 or math.isinf(expected):
                        self.assertEqual(got, expected)
                    else:
                        self.assertGreater(got, 0.)
                        self.assertLessEqual(abs(got - expected),
                                             max(expected * 2e-12, math.ulp(expected)))


if __name__ == "__main__":
    unittest.main()
