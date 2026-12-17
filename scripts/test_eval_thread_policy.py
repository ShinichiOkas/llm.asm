"""The evaluator must leave default CPU sizing to the inference engine."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import eval_quant as eq


class Reference:
    cfg = {"vocab_size": 3}
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def logits(self, tokens): return np.zeros((len(tokens), 3), np.float32)


class ThreadPolicyTests(unittest.TestCase):
    def check_threads(self, options, expected):
        with tempfile.TemporaryDirectory() as td:
            text = Path(td) / "text.txt"
            text.write_text("example")
            argv = ["eval_quant", "--bf16-dir", "checkpoint", "--models", "model.asmbin",
                    "--texts", str(text), *options]
            commands = []
            def engine(command, **kwargs):
                commands.append(command)
                path = command[command.index("--dump-all-logits") + 1]
                np.zeros((2, 3), np.float32).tofile(path)
            with patch("sys.argv", argv), patch.object(eq, "Bf16Ref", return_value=Reference()), \
                 patch.object(eq, "tokenize", return_value=[0, 1]), \
                 patch.object(eq.subprocess, "run", side_effect=engine), \
                 contextlib.redirect_stdout(io.StringIO()):
                eq.main()
            command, = commands
            if expected is None:
                self.assertNotIn("-t", command)
            else:
                self.assertEqual(command[command.index("-t") + 1], str(expected))

    def test_default_uses_engine_policy(self):
        self.check_threads([], None)

    def test_explicit_override_is_preserved(self):
        self.check_threads(["--threads", "2"], 2)


if __name__ == "__main__":
    unittest.main()
