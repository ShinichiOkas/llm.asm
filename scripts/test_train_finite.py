"""Stop diverged training before reporting success or replacing a checkpoint."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"


class FiniteTrainingTests(unittest.TestCase):
    def train(self, lr):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        data, output = root / "data", root / "checkpoint"
        data.write_bytes(b"abcd " * 200)
        output.write_bytes(b"previous good checkpoint")
        result = subprocess.run([BINARY, "--data", data, "--layers", "1", "--dim", "16",
                                 "--heads", "1", "--hidden", "16", "--seq", "8", "--batch", "1",
                                 "--steps", "3", "--warmup", "0", "--lr", lr, "-t", "1",
                                 "--eval-every", "0", "--sample-every", "0", "--plain", "--save", output],
                                capture_output=True, timeout=10)
        return result, output

    def test_finite_but_divergent_learning_rate_fails(self):
        result, output = self.train("1e10")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(b"nonfinite training loss", result.stderr)
        self.assertEqual(output.read_bytes(), b"previous good checkpoint")

    def test_normal_training_still_saves_finite_weights(self):
        result, output = self.train(".001")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(np.isfinite(np.fromfile(output, dtype="<f4", offset=576)).all())


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
