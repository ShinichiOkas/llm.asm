import builtins
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import merge_safetensors as merge
from test_merge_safetensors import write_shard


class MergeIOTests(unittest.TestCase):
    def test_invalid_headers_preserve_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "in", Path(tmp) / "out"
            dest.write_bytes(b"original")
            for data in (b"short", b"\xff" * 8, struct.pack("<Q", 1) + b"{"):
                source.write_bytes(data)
                with patch("sys.argv", ["merge", str(dest), str(source)]), redirect_stderr(StringIO()):
                    self.assertEqual(merge.main(), 2)
                self.assertEqual(dest.read_bytes(), b"original")

    def test_grouped_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "in", Path(tmp) / "out"
            write_shard(source, b'{"x":{"dtype":"U8","shape":[3],"data_offsets":[3,6]},'
                                b'"y":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}', b"abcdef")
            with patch("sys.argv", ["merge", str(dest), str(source)]), patch.object(merge, "CHUNK", 2), \
                    patch.object(merge, "open", wraps=builtins.open) as opened:
                self.assertEqual(merge.main(), 0)
            self.assertEqual(sum(c.args[0] == str(source) for c in opened.call_args_list), 2)
            self.assertTrue(dest.read_bytes().endswith(b"defabc"))
