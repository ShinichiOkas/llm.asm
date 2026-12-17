"""Evaluation must count prediction pairs, not fail on unscorable texts."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import eval_quant as eq
import make_imatrix as mi


class Reference:
    cfg = {"vocab_size": 3}
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def logits(self, tokens):
        return np.zeros((len(tokens), 3), np.float32)


class ShortTextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.engine = self.root / "engine"
        # Exercise the real tokenize() subprocess/parsing path. Like the engine,
        # this process rejects an empty raw prompt rather than returning no IDs.
        self.engine.write_text(f"#!{sys.executable}\n" + """import sys
text = sys.argv[sys.argv.index('-p') + 1]
if text == '':
    print('error: empty prompt', file=sys.stderr)
    sys.exit(3)
ids = {'one': '1', 'valid': '0,1,2', ' ': '1'}[text]
print('PROMPT_TOKENS:' + ids, file=sys.stderr)
""")
        self.engine.chmod(0o755)

    def run_eval(self, texts):
        paths = []
        for i, text in enumerate(texts):
            path = self.root / f"text{i}.txt"
            path.write_text(text)
            paths.append(str(path))
        result = self.root / "result.json"
        argv = ["eval_quant", "--bf16-dir", "checkpoint", "--models", "model.asmbin",
                "--texts", *paths, "--json", str(result), "--bin", str(self.engine)]
        with patch("sys.argv", argv), patch.object(eq, "Bf16Ref", return_value=Reference()), \
             patch.object(eq, "asm_logits", side_effect=lambda b, m, t, n, v: np.zeros((len(t), v), np.float32)) as forward, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            eq.main()
        return json.loads(result.read_text()), forward

    def test_bad_metrics_preserve_the_last_report(self):
        report = self.root / "result.json"
        for value in (np.nan, np.inf, -1e4):
            with self.subTest(value=value):
                logits = np.zeros((3, 3), np.float32)
                logits[0, 1] = value
                report.write_text("previous")
                with patch.object(Reference, "logits", return_value=logits), self.assertRaises(SystemExit):
                    self.run_eval(["valid"])
                self.assertEqual(report.read_text(), "previous")

    def test_short_texts_are_skipped_before_forward(self):
        report, forward = self.run_eval(["", "one", "valid"])
        self.assertEqual(report["predictions"], 2)
        self.assertEqual(len(report["per_text"]), 1)
        self.assertAlmostEqual(report["summary"]["bf16-ref"]["ppl"], 3.0)
        self.assertEqual(forward.call_count, 1)

    def test_no_prediction_pairs_is_a_clear_cli_error(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_eval(["one", ""])
        self.assertEqual(caught.exception.code, 2)
        self.assertFalse((Path(self.temp.name) / "result.json").exists())

    def test_empty_tokenization_does_not_launch_an_engine(self):
        missing_engine = str(self.root / "missing-engine")
        self.assertEqual(eq.tokenize(missing_engine, "unused-model", ""), [])

    def test_whitespace_is_still_sent_to_tokenizer(self):
        self.assertEqual(eq.tokenize(str(self.engine), "model.asmbin", " "), [1])

    def test_empty_calibration_chat_turns_keep_template_tokens(self):
        (self.root / "chat.json").write_text(json.dumps([{"user": "", "assistant": ""}]))
        seqs = list(mi.calib_sequences(str(self.root / "missing-engine"), "unused-model", str(self.root)))
        self.assertEqual(seqs, [[mi.IM_START, mi.USER, mi.NL, mi.IM_END, mi.NL,
                                mi.IM_START, mi.ASSISTANT, mi.NL, mi.THINK, mi.NL2,
                                mi.THINK_END, mi.NL2, mi.IM_END, mi.NL]])


if __name__ == "__main__":
    unittest.main()
