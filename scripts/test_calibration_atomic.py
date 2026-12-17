"""An interrupted imatrix write must retain the previous calibration."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import make_imatrix as mi


class Reference:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def logits(self, tokens, *, compute_logits):
        if compute_logits:
            raise AssertionError("unexpected vocabulary projection")
        self.stats["0.qkv"] = np.array([2., 8.])


class AtomicCalibrationTests(unittest.TestCase):
    def run_main(self, output):
        argv = ["make_imatrix", "--bf16-dir", "model", "--tok-model", "tok", "--out", str(output)]
        with patch("sys.argv", argv), patch.object(mi, "calib_sequences", return_value=[[1, 2]]), \
             patch.object(mi, "Bf16Ref", return_value=Reference()), contextlib.redirect_stdout(io.StringIO()):
            mi.main()

    def test_unrepresentable_statistics_preserve_existing_archive(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "stats.npz"
            output.write_bytes(b"previous")
            for value in (np.inf, np.nan, 1e100):
                def invalid(ref, tokens, **kwargs):
                    ref.stats["0.down"] = np.array([value])
                with patch.object(Reference, "logits", invalid), contextlib.redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit):
                        self.run_main(output)
                self.assertIn("0.down", err.getvalue())
                self.assertEqual(output.read_bytes(), b"previous")

    def test_failed_write_preserves_previous_artifact(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "existing.npz"
            output.write_bytes(b"previous calibration")
            def fail(file, **arrays):
                if hasattr(file, "write"):
                    file.write(b"partial")
                else:
                    Path(file).write_bytes(b"partial")
                raise OSError("simulated storage failure")
            with patch.object(mi.np, "savez_compressed", side_effect=fail):
                with self.assertRaisesRegex(OSError, "storage failure"):
                    self.run_main(output)
            self.assertEqual(output.read_bytes(), b"previous calibration")
            self.assertEqual(list(Path(td).iterdir()), [output])

    def test_success_preserves_numpy_npz_suffix_behavior(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "stats"
            self.run_main(output)
            with np.load(str(output) + ".npz") as result:
                self.assertEqual(int(result["ntokens"]), 2)
                np.testing.assert_array_equal(result["0.qkv"], [1., 4.])
            self.assertEqual(len(list(Path(td).iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
