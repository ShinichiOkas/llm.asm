import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

repo = pathlib.Path(__file__).resolve().parents[1]
tool = repo / 'tools/tlog2txt.py'

class TestTokenLogCLI(unittest.TestCase):
    def test_empty_dump(self):
        with tempfile.TemporaryDirectory() as directory:
            files = pathlib.Path(directory)
            model = files / 'one-token.asmbin'
            header = bytearray(128)
            struct.pack_into('<4sI', header, 0, b'ASML', 2)
            struct.pack_into('<I', header, 32, 1)
            struct.pack_into('<Q', header, 64, len(header))
            tokenizer = struct.pack('<QQQQ', 64, 64, 72, 73) + bytes(32)
            model.write_bytes(header + tokenizer + struct.pack('<II', 0, 1) + b'A')
            def run(log, stdin=None):
                return subprocess.run([sys.executable, str(tool), str(model), str(log), '--raw'],
                                      input=stdin, capture_output=True)
            dump = files / 'dump.txt'
            dump.write_bytes(b'\n')
            inputs = [(dump, None, b''), ('-', b'\n', b''),
                      ('-', b'0,0\n', b'AA'),
                      ('-', struct.pack('<4sIII', b'TLG1', 1, 0, 0), b'')]
            for log, stdin, expected in inputs:
                with self.subTest(log=log, stdin=stdin):
                    p = run(log, stdin)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    self.assertEqual(p.stdout, expected)
            bad = run('-', b'not a log\n')
            self.assertNotEqual(bad.returncode, 0)

if __name__ == '__main__':
    unittest.main()
