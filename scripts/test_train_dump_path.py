#!/usr/bin/env python3
"""Check --dump-debug directory lengths and output errors through the Mini-GPT CLI."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"


class DumpPathTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "corpus"
        self.data.write_bytes(bytes(range(64)) * 4)

    def dump_dir(self, length):
        # Nested parents so the path stays valid with 255-byte name limits
        path = self.root
        while len(str(path)) + 1 + 200 < length:
            path = path / ("p" * 200)
        path.mkdir(parents=True, exist_ok=True)
        path = path / ("d" * (length - len(str(path)) - 1))
        self.assertEqual(len(str(path)), length)
        return path

    def train(self, dump):
        return subprocess.run(
            [BINARY, "--data", self.data, "--layers", "1", "--dim", "16",
             "--heads", "1", "--hidden", "16", "--seq", "16", "--steps", "1",
             "--batch", "1", "-t", "1", "--plain", "--dump-debug", dump],
            capture_output=True, timeout=10,
        )

    def test_longest_accepted_path(self):
        dump = self.dump_dir(493)
        result = self.train(dump)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((dump / "final_weights.bin").is_file())

    def test_longer_path_is_rejected(self):
        result = self.train(self.dump_dir(600))
        self.assertEqual(result.returncode, 8, result.stderr)
        self.assertIn(b"--dump-debug path", result.stderr)

    def check_dump_failure(self, dump, failing_path):
        result = self.train(dump)
        self.assertEqual(result.returncode, 5, result.stdout)
        self.assertEqual(result.stderr,
                         b"error: --dump-debug failed to write " + bytes(failing_path) + b"\n")
        self.assertNotIn(b"[asm-gpt-train] done:", result.stdout)

    def test_conflict_stops_dump_at_each_stage(self):
        for target, later in (("meta.bin", "init_weights.bin"),
                              ("step0_grads.bin", "losses.bin"),
                              ("lrs.bin", "final_weights.bin")):
            with self.subTest(target=target):
                dump = self.root / target
                conflict = dump / target
                conflict.mkdir(parents=True)
                marker = conflict / "keep"
                marker.write_bytes(b"existing output")
                self.check_dump_failure(dump, conflict)
                self.assertEqual(marker.read_bytes(), b"existing output")
                self.assertFalse((dump / later).exists())

    def test_missing_parent_is_reported(self):
        dump = self.root / "missing" / "dump"
        self.check_dump_failure(dump, dump)
        self.assertFalse(dump.exists())

    @unittest.skipUnless(Path("/dev/full").exists(), "requires /dev/full")
    def test_failed_write_is_reported(self):
        dump = self.root / "dump"
        dump.mkdir()
        target = dump / "losses.bin"
        target.symlink_to("/dev/full")
        self.check_dump_failure(dump, target)
        self.assertFalse((dump / "lrs.bin").exists())


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
