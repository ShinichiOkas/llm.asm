"""A failed ordinary --save must retain the previous complete checkpoint."""
from pathlib import Path
import resource
import signal
import stat
import subprocess
import sys
import tempfile
import unittest

BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"


class PlainCheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.data.write_bytes(b"abcd " * 200)
        self.output = self.root / "checkpoint"
        self.command = [BINARY, "--data", self.data, "--layers", "1", "--dim", "16",
                        "--heads", "1", "--hidden", "16", "--seq", "8", "--batch", "1",
                        "--warmup", "0", "-t", "1", "--eval-every", "0",
                        "--sample-every", "0", "--plain", "--save", self.output]
        result = subprocess.run([*self.command, "--steps", "1"], capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_failed_replacement_preserves_bytes_and_cleans_temp(self):
        original = self.output.read_bytes()
        def fail_write():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (len(original) - 1, len(original) - 1))
        result = subprocess.run([*self.command, "--steps", "2"], capture_output=True,
                                timeout=10, preexec_fn=fail_write)
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertEqual(self.output.read_bytes(), original)
        self.assertEqual(set(self.root.iterdir()), {self.data, self.output})

    def test_success_retains_existing_access_mode(self):
        original = self.output.read_bytes()
        self.output.chmod(0o640)
        result = subprocess.run([*self.command, "--steps", "2"], capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotEqual(self.output.read_bytes(), original)
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o640)
        self.assertEqual(set(self.root.iterdir()), {self.data, self.output})


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
