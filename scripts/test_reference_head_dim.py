"""Exercise optional Hugging Face head_dim with real checkpoint forwards."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eval_quant import Bf16Ref
from test_eval_quant_checkpoint import checkpoint


class HeadDimensionTests(unittest.TestCase):
    def test_missing_and_null_head_dimension_match_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "checkpoint"
            config, _ = checkpoint(root, dtype="F32", shards=2, tied=False)
            with Bf16Ref(str(root)) as ref:
                expected = ref.logits([1, 3, 2])
            for value in ("missing", None):
                with self.subTest(value=value):
                    cfg = dict(config)
                    if value == "missing":
                        del cfg["head_dim"]
                    else:
                        cfg["head_dim"] = value
                    (root / "config.json").write_text(json.dumps(cfg))
                    with Bf16Ref(str(root)) as ref:
                        np.testing.assert_array_equal(ref.logits([1, 3, 2]), expected)


if __name__ == "__main__":
    unittest.main()
