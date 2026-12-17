#!/usr/bin/env python3
"""Check Phase 1 CLI behavior: python3 scripts/test_inference_cli.py [build/asm-llm]."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_model_check import make_asmbin


BINARY = Path(__file__).resolve().parents[1] / "build/asm-llm"


class InferenceCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.cwd = Path(directory.name)

    def run_cli(self, *args):
        return subprocess.run([BINARY, *args], cwd=self.cwd, capture_output=True, timeout=30)

    def assert_cli_error(self, args, message):
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, b"")
        self.assertIn(message, result.stderr)

    def test_help(self):
        for args in (("-h",), ("-m", "missing.asmbin", "--help")):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(b"Usage: asm-llm", result.stdout)
                self.assertEqual(result.stderr, b"")

    def test_unknown_option_and_operand(self):
        for arg, message in (("--bogus", b"unknown option: --bogus"),
                             ("extra", b"unexpected argument: extra")):
            with self.subTest(arg=arg):
                self.assert_cli_error(("-m", "missing.asmbin", arg), message)

    def test_missing_values(self):
        for flag in ("-m", "-p", "-n", "-t", "-c", "--tokens", "--temp", "--topp",
                     "--seed", "--dump-logits", "--dump-all-logits"):
            with self.subTest(flag=flag):
                self.assert_cli_error((flag,), f"missing value for {flag}".encode())

    def test_no_model_option(self):
        self.assert_cli_error((), b"Usage: asm-llm")

    def test_model_load_failure(self):
        result = self.run_cli("-m", "missing.asmbin")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"failed to load .asmbin model", result.stderr)

    def test_model_and_prompt_can_look_like_options(self):
        (self.cwd / "--help").write_bytes(make_asmbin(2))
        result = self.run_cli("-m", "--help", "--raw", "-p", "-n", "-n", "1",
                              "-t", "1", "--print-tokens")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"PROMPT_TOKENS:45,110", result.stderr.splitlines())


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
