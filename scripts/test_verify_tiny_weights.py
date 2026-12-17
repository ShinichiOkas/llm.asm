"""End-to-end validation of a supported Qwen3.5 export variant."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import export_weights as ew
from test_export_qwen35_streaming import make_checkpoint


class TinyWeightVerifierTests(unittest.TestCase):
    def check_model(self, scale="fp16", gate=True, quant="q8_0", merges=True, tiny=False):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "checkpoint"
            _, tensors = make_checkpoint(model, tied=False, gate=gate)
            if merges:
                path = model / "tokenizer.json"
                tokenizer = json.loads(path.read_text())
                tokenizer["model"]["vocab"]["ab"] = 264
                tokenizer["model"]["merges"] = ["a b"]
                path.write_text(json.dumps(tokenizer))
            if tiny:
                ck = ew.Checkpoint(str(model))
                with (model / "model.safetensors").open("r+b") as f:
                    for name, tensor in tensors.items():
                        if tensor.ndim == 2:
                            start = ck._get(name)[-2]
                            f.seek(start)
                            f.write((tensor * np.float32(1e-8)).astype("<f4").tobytes())
                ck.close()
            output = root / "model.asmbin"
            with contextlib.redirect_stdout(io.StringIO()):
                ew.export_model_v3(str(model), str(output), quant=quant, scale_dtype=scale)
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("verify_export_qwen35.py")),
                                     "--model-dir", str(model), "--asmbin", str(output)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("RESULT: PASS", result.stdout)

    def test_supported_export(self):
        self.check_model(tiny=True)
        self.check_model()


if __name__ == "__main__":
    unittest.main()
