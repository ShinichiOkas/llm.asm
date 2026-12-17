"""Matching token output cannot make a failed emulator run pass verification."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import verify_qwen35 as verify


class EmulatorStatusTests(unittest.TestCase):
    def run_verifier(self, status):
        golden = {"prompt_token_ids": [1, 2], "generated_token_ids": [3, 4],
                  "first_eos_index_in_generated": 2,
                  "prompt_text": "<|im_start|>user\nhello<|im_end|>"}
        process = subprocess.CompletedProcess(["qemu"], status,
                                              stdout=b"PROMPT_TOKENS:1,2\nGEN_TOKENS:3,4\n",
                                              stderr=b"emulator diagnostic")
        with patch("sys.argv", ["verify_qwen35", "--no-build", "--smp", "1"]), \
             patch.object(Path, "read_text", return_value=json.dumps(golden)), \
             patch.object(verify.subprocess, "run", return_value=process), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as caught:
                verify.main()
        return caught.exception.code, output.getvalue()

    def test_matching_tokens_from_failed_process_are_rejected(self):
        for status in (1, -15):
            with self.subTest(status=status):
                code, output = self.run_verifier(status)
                self.assertEqual(code, 1, output)
                self.assertIn("emulator diagnostic", output)

    def test_successful_process_still_passes(self):
        code, output = self.run_verifier(0)
        self.assertEqual(code, 0, output)


if __name__ == "__main__":
    unittest.main()
