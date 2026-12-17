"""Top-k must distinguish small but unequal tail probabilities."""
import unittest
import test_sampling_cdf as harness


class TopKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness.SamplingCDFTests.setUpClass.__func__(cls)

    sample = harness.SamplingCDFTests.sample

    def test_skewed_top_two_drops_smaller_tail(self):
        for name, fn in self.builds.items():
            for peak in (20., 40., 80.):
                with self.subTest(build=name, peak=peak):
                    _, probs = self.sample(fn, [0., 1., peak, -1.], 0, top_k=2)
                    self.assertEqual(probs[0], 0.)
                    self.assertEqual(probs[3], 0.)
                    self.assertGreater(probs[1], 0.)
                    self.assertGreater(probs[2], 0.)
                    self.assertAlmostEqual(sum(probs), 1., places=6)

    def test_cutoff_ties_are_retained(self):
        for name, fn in self.builds.items():
            with self.subTest(build=name):
                _, probs = self.sample(fn, [20., 0., 0., -1.], 0, top_k=2)
                self.assertEqual(probs[3], 0.)
                self.assertGreater(probs[1], 0.)
                self.assertEqual(probs[1], probs[2])


if __name__ == "__main__":
    unittest.main()
