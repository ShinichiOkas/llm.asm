"""Check host-side calibration without CUDA."""

import math
import unittest

import numpy as np

from spec_sass.potts_surrogate import PottsSurrogateOptimizer, _spearman_corr


class TestPottsCalibration(unittest.TestCase):
    def test_spearman_averages_ties(self):
        self.assertAlmostEqual(_spearman_corr(np.array([1., 1., 3.]), np.arange(3)),
                               math.sqrt(3) / 2)
        self.assertEqual(_spearman_corr(np.ones(5), np.arange(5)), 0.)

    def test_small_calibration_scores_every_sample_with_fold_local_scaling(self):
        opt = PottsSurrogateOptimizer(None, None, 0)
        x = np.array([1., 2., 5., 17., 250.])
        y = 30 + 2 * x
        opt.X_feats = x.reshape(-1, 1)
        opt.y_us = y

        # Independent scalar ridge calculation. For standardized scalar x,
        # the least-squares slope shrinks by n_train/(n_train + lambda).
        perm = np.random.default_rng(42).permutation(len(x))
        predicted = np.empty_like(y)
        lam = 0.5  # The data are strictly linear, so the smallest penalty wins.
        for val, train in ((perm[::2], perm[1::2]), (perm[1::2], perm[::2])):
            predicted[val] = y[train].mean() + (
                2 * len(train) / (len(train) + lam) * (x[val] - x[train].mean())
            )
        rho, r, mae = opt._fit_ridge()
        self.assertEqual(opt.ridge_lambda, lam)
        self.assertAlmostEqual(mae, np.abs(y - predicted).mean())
        self.assertAlmostEqual(r, np.corrcoef(y, predicted)[0, 1])
        rank = [sum(other < value for other in predicted) for value in predicted]
        self.assertAlmostEqual(rho, np.corrcoef(np.arange(len(y)), rank)[0, 1])
        np.testing.assert_allclose(opt.theta, [2 * len(x) / (len(x) + lam)])
        self.assertAlmostEqual(opt.bias, y.mean() - 2 * len(x) / (len(x) + lam) * x.mean())

    def test_too_few_exact_measurements_has_a_diagnostic(self):
        opt = PottsSurrogateOptimizer(None, None, 0)
        for n in (0, 1):
            with self.subTest(n=n):
                opt.X_feats = [np.ones(24)] * n
                opt.y_us = [1.] * n
                with self.assertRaisesRegex(ValueError, "at least two exact measurements"):
                    opt._fit_ridge()


if __name__ == "__main__":
    unittest.main()
