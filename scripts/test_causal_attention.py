"""Compare the evaluation attention path with the dense causal equation."""
import unittest

import numpy as np

from eval_quant import causal_attention


class AttentionTests(unittest.TestCase):
    def test_causal_heads(self):
        rng = np.random.default_rng(31)
        for n in (1, 127, 128, 129, 385):
            q, k, v = rng.standard_normal((3, n, 2, 32), dtype=np.float32)[:, :, 1]
            mask = np.triu(np.full((n, n), -np.inf, np.float32), 1)
            scores = (q @ k.T) / np.float32(np.sqrt(32)) + mask
            probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            actual = causal_attention(q, k, v)
            np.testing.assert_allclose(actual, probabilities @ v, rtol=1e-5, atol=2e-6)
            np.testing.assert_array_equal(actual[0], v[0])


if __name__ == "__main__":
    unittest.main()
