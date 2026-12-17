#!/usr/bin/env python3
"""Check categorical sampling boundaries in the three x86 math builds.

Requires NASM and ld; set NASM to select an assembler. No model is needed.
"""
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MASK = (1 << 64) - 1


def seed_for_fraction(numerator):
    """Invert xorshift64* so the next sample is exactly numerator / 2**24."""
    word = (numerator << 40) | 1
    word = word * pow(0x2545F4914F6CDD1D, -1, 1 << 64) & MASK
    for shift, left in ((27, False), (25, True), (12, False)):
        value = word
        for _ in range(64 // shift + 1):
            value = word ^ ((value << shift & MASK) if left else value >> shift)
        word = value
    return word


class SamplingCDFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.builds = {}
        root = Path(cls.temp.name)
        wrapper = root / "binding.asm"
        wrapper.write_text("bits 64\nsection .text\nglobal sample\nextern sample_top_p\n"
                           "sample:\n mov r9, r8\n jmp sample_top_p wrt ..plt\n"
                           "section .note.GNU-stack noalloc noexec nowrite progbits\n")
        nasm = os.environ.get("NASM", "nasm")
        subprocess.run([nasm, "-f", "elf64", str(wrapper), "-o", str(root / "binding.o")], check=True)
        for name, flags in (("avx2", []), ("avx1", ["-DAVX1=1"]), ("sse2", ["-DSSE2=1"])):
            obj, lib = root / f"{name}.o", root / f"{name}.so"
            subprocess.run([nasm, "-f", "elf64", "-I" + str(ROOT / "shared") + "/", *flags,
                            str(ROOT / "shared/math.asm"), "-o", str(obj)], check=True)
            subprocess.run(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", str(root / "binding.o"),
                            str(obj), "-o", str(lib)], check=True)
            fn = ctypes.CDLL(str(lib)).sample
            fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                           ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64]
            fn.restype = ctypes.c_uint64
            cls.builds[name] = fn

    def sample(self, fn, logits, numerator, top_k=0, top_p=1.0):
        values = (ctypes.c_float * len(logits))(*logits)
        probs = (ctypes.c_float * len(logits))()
        state = ctypes.c_uint64(seed_for_fraction(numerator))
        selected = fn(values, probs, len(logits), 1.0, top_p, ctypes.byref(state), top_k)
        return selected, list(probs)

    def test_zero_draw_cannot_select_a_zero_probability(self):
        for name, fn in self.builds.items():
            for logits, top_k in (([-1000, 0, -1000], 0), ([0, 3, 2, 1], 1)):
                with self.subTest(build=name, top_k=top_k):
                    selected, probs = self.sample(fn, logits, 0, top_k=top_k)
                    self.assertEqual(selected, 1)
                    self.assertEqual(probs[0], 0)

    def test_exact_cdf_boundary_belongs_to_the_next_interval(self):
        for name, fn in self.builds.items():
            for top_p in (1.0, 0.5):
                with self.subTest(build=name, top_p=top_p):
                    selected, probs = self.sample(fn, [0, 0], 1 << 23, top_p=top_p)
                    self.assertEqual(probs, [0.5, 0.5])
                    self.assertEqual(selected, 1)

    def test_rounding_fallback_stays_in_the_nonzero_support(self):
        for name, fn in self.builds.items():
            for count in (7, 12, 19, 31, 100):
                with self.subTest(build=name, count=count):
                    selected, probs = self.sample(fn, [0] * count + [-1000] * 3, (1 << 24) - 1)
                    self.assertLess(selected, count)
                    self.assertGreater(probs[selected], 0)

    def test_draws_inside_equal_probability_intervals_are_unchanged(self):
        for name, fn in self.builds.items():
            for index in range(4):
                with self.subTest(build=name, interval=index):
                    selected, _ = self.sample(fn, [0] * 4, index * (1 << 22) + (1 << 21))
                    self.assertEqual(selected, index)


if __name__ == "__main__":
    unittest.main()
