"""The FP64 logarithm must retain the exponent of subnormal inputs."""
import ctypes
import math
from pathlib import Path
import unittest
import test_sampling_cdf as harness


class LogSubnormalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness.SamplingCDFTests.setUpClass.__func__(cls)

    def test_positive_finite_domain(self):
        values = [math.ldexp(1., -1074), math.ldexp(3., -1074),
                  math.nextafter(math.ldexp(1., -1022), 0.),
                  math.ldexp(1., -1022), .5, 1., 1.5, 2., 10000.]
        for name in self.builds:
            fn = ctypes.CDLL(str(Path(self.temp.name) / (name + ".so"))).log_f64
            fn.argtypes, fn.restype = [ctypes.c_double], ctypes.c_double
            for value in values:
                with self.subTest(build=name, value=value):
                    self.assertAlmostEqual(fn(value), math.log(value), delta=1e-11)


if __name__ == "__main__":
    unittest.main()
