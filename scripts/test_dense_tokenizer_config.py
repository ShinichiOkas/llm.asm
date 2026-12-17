"""Dense exports must retain extra special tokens in tokenizer_config.json."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import export_weights as ew
import make_synth_hf as fixture
from verify_ref import AsmBinModel


class DenseAddedTokenTests(unittest.TestCase):
    def test_invalid_ids_cannot_alias_or_escape_the_embedding_table(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tokenizer.json"
            config = Path(td) / "tokenizer_config.json"
            size = fixture.VOCAB_SIZE
            for source in ("vocab", "added_tokens", "added_tokens_decoder"):
                for tid in (-1, size):
                    with self.subTest(source=source, tid=tid):
                        data = fixture.make_tokenizer()
                        decoder = {}
                        if source == "vocab":
                            data["model"]["vocab"]["a"] = tid
                        elif source == "added_tokens":
                            data["added_tokens"][0]["id"] = tid
                        else:
                            decoder[str(tid)] = {"content": "bad"}
                        path.write_text(json.dumps(data))
                        config.write_text(json.dumps({"added_tokens_decoder": decoder}))
                        with self.assertRaisesRegex(ew.ExportError, source):
                            ew.build_tokenizer_blob(str(path), size, str(config))

    def test_extra_specials_survive_dense_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model, output = root / "checkpoint", root / "model.asmbin"
            with patch("sys.argv", ["make_synth_hf", "--out", str(model), "--shape", "tiny"]), \
                 contextlib.redirect_stderr(io.StringIO()):
                fixture.main()
            extra = "<|extra_audio|>"
            (model / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {
                "151700": {"content": extra}, "151644": {"content": "must not override"}
            }}))
            with contextlib.redirect_stdout(io.StringIO()):
                ew.export_model(str(model), str(output))
            ref = AsmBinModel(str(output))
            try:
                self.assertEqual(ref.decode([151700]), extra)
                self.assertEqual(ref.decode([151644]), "<|im_start|>")
            finally:
                ref.close()


if __name__ == "__main__":
    unittest.main()
