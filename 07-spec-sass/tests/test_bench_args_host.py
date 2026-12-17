import io
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import demo_spec_sass


class TestBenchArgsHost(unittest.TestCase):
    def test_rejects_widths_without_positive_whole_q4k_blocks(self):
        for k in (384, 0, -256):
            with self.subTest(k=k), patch.object(sys, "argv", ["demo_spec_sass.py", "--bench-k", str(k)]):
                with patch.object(demo_spec_sass, "run_demo") as run, redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as error:
                        demo_spec_sass.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--bench-k must be a positive multiple of 256", err.getvalue())
                run.assert_not_called()

    def test_forwards_default_and_aligned_widths(self):
        for flags, k in (([], 4096), (["--bench-k", "256"], 256), (["--bench-k", "768"], 768)):
            with self.subTest(k=k), patch.object(sys, "argv", ["demo_spec_sass.py", *flags]):
                with patch.object(demo_spec_sass, "run_demo", return_value=0) as run:
                    self.assertEqual(demo_spec_sass.main(), 0)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0].bench_k, k)


if __name__ == "__main__":
    unittest.main()
