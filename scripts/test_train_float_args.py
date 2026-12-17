#!/usr/bin/env python3
"""Check float arguments through the Mini-GPT CLI."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"


class FloatArgumentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "corpus"
        self.data.write_bytes(b"abcd " * 32)

    def train(self, *args):
        dump = Path(tempfile.mkdtemp(dir=self.root)) / "debug"
        result = subprocess.run(
            [BINARY, "--data", self.data, "--layers", "1", "--dim", "16",
             "--heads", "1", "--hidden", "16", "--seq", "16", "--steps", "1",
             "--batch", "1", "-t", "1", "--eval-every", "0", "--sample-every", "0",
             "--plain", "--dump-debug", dump, *args],
            capture_output=True, timeout=10,
        )
        return result, dump

    def assert_rejected(self, option, *value):
        result, dump = self.train(option, *value)
        self.assertGreater(result.returncode, 0, result.stderr)
        self.assertIn(option.encode(), result.stderr)
        self.assertIn(b"finite", result.stderr)
        self.assertFalse(dump.exists())

    def test_learning_rate_in_debug_dump(self):
        for literal, expected in [
            ("0.0002", 0.0002), ("2e-4", 0.0002), ("+2e-4", 0.0002),
            (".2E-003", 0.0002), ("-.2E+1", -2.0), ("2.e0", 2.0), ("2", 2.0),
            ("0e1000", 0.0), ("-0", -0.0), ("1e-401", 0.0), ("1e-45", 1e-45),
        ]:
            with self.subTest(literal=literal):
                result, dump = self.train("--lr", literal)
                self.assertEqual(result.returncode, 0, result.stderr)
                actual = (dump / "meta.bin").read_bytes()[40:44]
                self.assertEqual(actual, struct.pack("<f", expected))

    def test_equivalent_decimals_at_range_limits(self):
        overflow_midpoint = (1 << 128) - (1 << 103)
        for literal, bits in [
            ("3.4028235677973366e38", 0x7f7fffff),
            ("0.000034028235677973366e43", 0x7f7fffff),
            (str(overflow_midpoint - 1), 0x7f7fffff),
            ("-" + str(overflow_midpoint - 1), 0xff7fffff),
            ("1" + "0" * 430 + "e-430", 0x3f800000),
            ("0." + "0" * 430 + "1e431", 0x3f800000),
        ]:
            with self.subTest(literal=literal):
                result, dump = self.train("--lr", literal)
                self.assertEqual(result.returncode, 0, result.stderr)
                actual = (dump / "meta.bin").read_bytes()[40:44]
                self.assertEqual(actual, struct.pack("<I", bits))
        for literal in (str(overflow_midpoint), str(overflow_midpoint + 1), "-" + str(overflow_midpoint)):
            with self.subTest(literal=literal):
                self.assert_rejected("--lr", literal)

    def test_rounding_midpoints(self):
        for literal, bits in [
            ("7.006492321624085355e-46", 0x00000001),
            ("0.0999999977648258209228515625", 0x3dcccccc),
            ("0.09999999776482582093", 0x3dcccccd),
            ("8388617.4999999999999999999", 0x4b000009),
            ("8388617.5", 0x4b00000a),
        ]:
            with self.subTest(literal=literal):
                result, dump = self.train("--lr", literal)
                self.assertEqual(result.returncode, 0, result.stderr)
                actual = (dump / "meta.bin").read_bytes()[40:44]
                self.assertEqual(actual, struct.pack("<I", bits))

    def test_invalid_learning_rate(self):
        for literal in (
            "", ".", "-.e4", "e-4", "+", "--2", "1.2.3", "1oops", "2e-4oops",
            "2e", "2e-", "2e+", " 2", "2 ", "nan", "-inf", "1e39", "-1e39", "1e-401oops",
        ):
            with self.subTest(literal=literal):
                self.assert_rejected("--lr", literal)

    def test_missing_learning_rate(self):
        self.assert_rejected("--lr")

    def test_other_float_options_reject_trailing_input(self):
        for option in ("--wd", "--grad-clip", "--temp", "--topp"):
            with self.subTest(option=option):
                self.assert_rejected(option, "0.5oops")


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
