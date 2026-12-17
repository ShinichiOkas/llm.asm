#!/usr/bin/env python3
"""Check that Mini-GPT consumes entire unsigned decimal training options."""

from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"


class IntegerArgumentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.data = root / "corpus"
        self.data.write_bytes(b"abaacabbcba\n" * 32)
        self.save = root / "model.ckpt"

    def train(self, *args):
        return subprocess.run(
            [BINARY, "--data", self.data, "--layers", "1", "--dim", "16",
             "--heads", "1", "--hidden", "16", "--steps", "2", "--seq", "4",
             "--batch", "1", "-t", "1", "--eval-every", "0", "--sample-every", "0",
             "--plain", "--save-state", "--save", self.save, *args],
            capture_output=True, timeout=15,
        )

    def test_bad_integer_cannot_produce_a_checkpoint(self):
        for option, operand in (("--steps", ("2k",)), ("--steps", ("18446744073709551618",)),
                                ("--seed", ("-7",)), ("--eval-every", ("off",)),
                                ("--sample-every", ("",)), ("--batch", ())):
            with self.subTest(option=option, operand=operand):
                result = self.train(option, *operand)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(b"expected an unsigned decimal integer for " + option.encode(),
                              result.stderr)
                self.assertFalse(self.save.exists())

    def test_leading_zeroes_and_uint64_max_keep_the_same_trajectory(self):
        result = self.train("--seed", "18446744073709551615")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(re.findall(rb"^step (\d+)/2", result.stdout, re.M), [b"1", b"2"])
        self.assertNotIn(b"val_loss=", result.stdout)  # --eval-every 0
        direct = self.save.read_bytes()
        self.assertEqual(struct.unpack_from("<Q", direct, 32), (2,))
        result = self.train("--steps", "0002", "--seed", "00018446744073709551615")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.save.read_bytes() == direct, "different checkpoint after padded operands")


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
