"""Tap comparisons are a verification gate, including missing/nonfinite data."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


def tap(value=1., layer="E", lowercase=False):
    bits64 = format(struct.unpack("<Q", struct.pack("<d", 8 * value))[0], "016X")
    bits32 = format(struct.unpack("<I", struct.pack("<f", value))[0], "08X")
    line = f"TAP l={layer} p=0 t=7 sum={bits64} abs={bits64} sq={bits64} f8=" + ",".join([bits32] * 8)
    return line.lower().replace("tap l=e", "TAP l=E").replace("tap l=f", "TAP l=F").replace("tap l=0", "TAP l=0") if lowercase else line


class TapValidationTests(unittest.TestCase):
    def compare(self, text, options=()):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            serial, reference = root / "serial.log", root / "reference.json"
            serial.write_text(text)
            stats = dict(sum=8., abs=8., sq=8., first8=[1.] * 8)
            reference.write_text(json.dumps({"taps": [{"pos": 0, "embed": stats,
                                                       "layers": [stats], "final_norm": stats}]}))
            return subprocess.run([sys.executable, str(Path(__file__).with_name("diff_taps.py")),
                                   *options, str(serial), str(reference)], capture_output=True, text=True)

    def test_complete_matching_taps_pass_with_option_before_paths(self):
        r = self.compare("\n".join(tap(layer=l, lowercase=True) for l in ("E", "0", "F")), ["--tol", ".001"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("common 3", r.stdout)

    def test_numerical_mismatch_fails(self):
        r = self.compare("\n".join(tap(value=2., layer=l) for l in ("E", "0", "F")))
        self.assertNotEqual(r.returncode, 0, r.stdout)

    def test_missing_or_empty_taps_fail(self):
        for log in ("", tap()):
            with self.subTest(log=log):
                r = self.compare(log)
                self.assertNotEqual(r.returncode, 0, r.stdout)

    def test_nonfinite_taps_fail(self):
        r = self.compare("\n".join(tap(value=float("nan"), layer=l) for l in ("E", "0", "F")))
        self.assertNotEqual(r.returncode, 0, r.stdout)


if __name__ == "__main__":
    unittest.main()
