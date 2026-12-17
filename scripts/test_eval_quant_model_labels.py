#!/usr/bin/env python3
"""Evaluation results must retain the identity of every input model."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import eval_quant as eq


class Reference:
    cfg = {"vocab_size": 3}

    def __init__(self, *args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def logits(self, tokens):
        return np.tile([0.0, 2.0, 1.0], (len(tokens), 1))


class ModelIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.text = self.root / "sample.txt"
        self.text.write_text("A short test.")
        self.output = self.root / "results.json"

    def evaluate(self, models):
        argv = ["eval_quant.py", "--bf16-dir", "unused", "--models", *models,
                "--texts", str(self.text), "--json", str(self.output)]
        distributions = {models[0]: [0.0, 2.0, 1.0], models[-1]: [3.0, 0.0, 0.0]}

        def logits(binp, model, tokens, threads, vocab):
            return np.tile(distributions[model], (len(tokens), 1))

        with patch("sys.argv", argv), patch.object(eq, "Bf16Ref", Reference), \
                patch.object(eq, "tokenize", return_value=[0, 1, 2]), \
                patch.object(eq, "asm_logits", side_effect=logits), contextlib.redirect_stdout(io.StringIO()):
            eq.main()
        return json.loads(self.output.read_text())

    def test_same_basename_models_keep_separate_metrics(self):
        models = [str(self.root / "q8" / "model.asmbin"), str(self.root / "q4" / "model.asmbin")]
        result = self.evaluate(models)
        self.assertEqual(set(result["summary"]), {"bf16-ref", *models})
        self.assertEqual(result["predictions"], 2)
        self.assertAlmostEqual(result["summary"][models[0]]["kl_ref"], 0.0)
        self.assertGreater(result["summary"][models[1]]["kl_ref"], 1.0)
        for model, logits in zip(models, ([0.0, 2.0, 1.0], [3.0, 0.0, 0.0])):
            expected = float(np.exp(-eq.log_softmax(np.asarray(logits))[[1, 2]].mean()))
            self.assertAlmostEqual(result["summary"][model]["ppl"], expected)
            self.assertAlmostEqual(result["per_text"][0][model]["ppl"], expected)

    def test_unique_names_remain_compact(self):
        models = [str(self.root / "q8.asmbin"), str(self.root / "q4.asmbin")]
        result = self.evaluate(models)
        self.assertEqual(set(result["summary"]), {"bf16-ref", "q8.asmbin", "q4.asmbin"})

    def test_reserved_labels_do_not_overwrite_reference_or_text_metadata(self):
        for name in ("bf16-ref", "text", "tokens"):
            with self.subTest(name=name):
                model = str(self.root / name)
                result = self.evaluate([model])
                self.assertEqual(set(result["summary"]), {"bf16-ref", model})
                self.assertEqual(result["per_text"][0]["text"], self.text.name)
                self.assertEqual(result["per_text"][0]["tokens"], 3)

    def test_duplicate_paths_fail_before_loading_checkpoint(self):
        model = str(self.root / "model.asmbin")
        argv = ["eval_quant.py", "--bf16-dir", "unused", "--models", model,
                f"{self.root}/./model.asmbin", "--texts", str(self.text)]
        with patch("sys.argv", argv), patch.object(eq, "Bf16Ref") as ref, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            eq.main()
        self.assertEqual(error.exception.code, 2)
        ref.assert_not_called()


if __name__ == "__main__":
    unittest.main()
