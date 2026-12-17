#!/usr/bin/env python3
"""Exercise batch window boundaries through the Mini-GPT CLI."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "corpus"
        self.dump = self.root / "debug"

    def train(self, *args):
        return subprocess.run(
            [BINARY, "--data", self.data, "--layers", "1", "--dim", "16",
             "--heads", "1", "--hidden", "16", "--steps", "1", "--batch", "1",
             "-t", "1", "--sample-every", "0", "--plain", *args],
            capture_output=True, timeout=10,
        )

    def batch(self, name):
        data = (self.dump / name).read_bytes()
        return [value for value, in struct.iter_unpack("<I", data)]

    def test_last_window(self):
        self.data.write_bytes(bytes(range(20)))  # 18 training bytes, two starts
        result = self.train("--seq", "16", "--batch", "16", "--dump-debug", self.dump)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(self.batch("batch_x.bin")[::16]), {0, 1})
        self.assertEqual(set(self.batch("batch_y.bin")[15::16]), {16, 17})

    def test_single_training_window(self):
        self.data.write_bytes(bytes(range(20)))
        result = self.train("--seq", "17", "--dump-debug", self.dump)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.batch("batch_y.bin"), list(range(1, 18)))

    def test_short_splits(self):
        self.data.write_bytes(bytes(range(20)))
        for seq, evaluate, expected in [(0, 1, 3), (18, 0, 3), (2, 1, 3), (2, 0, 0), (1, 1, 0)]:
            with self.subTest(seq=seq, evaluate=evaluate):
                result = self.train("--seq", str(seq), "--eval-every", str(evaluate))
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_zero_window_rejected_before_startup_sampling(self):
        self.data.write_bytes(b"ab" * 32)
        for seq, batch in ((0, 1), (1, 0)):
            with self.subTest(seq=seq, batch=batch):
                result = self.train(
                    "--seq", str(seq), "--batch", str(batch), "--eval-every", "0",
                    "--sample-every", "1", "--sample-tokens", "0",
                )
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn(b"--batch and --seq must be positive", result.stderr)
                self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
