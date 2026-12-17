#!/usr/bin/env python3
"""Unit tests for 02-baremetal-os/runtime.asm sys_mmap_anon overflow checks."""

import ctypes
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
UINT64_MAX = (1 << 64) - 1

STUB_ASM = """\
bits 64
default rel
section .text
global console_write
global timer_ns
console_write:
    ret
timer_ns:
    xor eax, eax
    ret
section .bss
global _kernel_end
_kernel_end:
    resb 64
"""


def build_runtime_so(tmpdir: pathlib.Path) -> pathlib.Path:
    runtime_o = tmpdir / "runtime.o"
    stub_asm = tmpdir / "stub.asm"
    stub_o = tmpdir / "stub.o"
    so_path = tmpdir / "libruntime.so"
    stub_asm.write_text(STUB_ASM)

    subprocess.run(
        [
            "nasm", "-f", "elf64", "-DSSE2=1",
            f"-I{ROOT / 'shared'}/",
            f"-I{ROOT / '02-baremetal-os'}/",
            str(ROOT / "02-baremetal-os" / "runtime.asm"),
            "-o", str(runtime_o),
        ],
        check=True,
    )
    subprocess.run(
        ["nasm", "-f", "elf64", str(stub_asm), "-o", str(stub_o)],
        check=True,
    )
    subprocess.run(
        ["ld", "-shared", "-Bsymbolic", "-z", "noexecstack",
         str(runtime_o), str(stub_o), "-o", str(so_path)],
        check=True,
    )
    return so_path


def run_case(so_path: pathlib.Path, size: int, heap_cur_override=None):
    """Run one sys_mmap_anon call in a child process so OOB zeroing fails cleanly."""
    code = f"""
import ctypes, sys
lib = ctypes.CDLL({str(so_path)!r})
lib.sys_mmap_anon.argtypes = [ctypes.c_uint64]
lib.sys_mmap_anon.restype = ctypes.c_uint64

arena = (ctypes.c_uint8 * 4224)()
for i in range(len(arena)):
    arena[i] = 0xA5
base = (ctypes.addressof(arena) + 63) & ~63
end = base + 4096

g_base = ctypes.c_uint64.in_dll(lib, "g_heap_base")
g_cur = ctypes.c_uint64.in_dll(lib, "g_heap_cur")
g_end = ctypes.c_uint64.in_dll(lib, "g_heap_end")
g_base.value = base
g_cur.value = {heap_cur_override!r} if {heap_cur_override is not None!r} else base
g_end.value = end

before = g_cur.value
ret = lib.sys_mmap_anon({size})
after = g_cur.value
zeroed = all(ctypes.c_uint8.from_address(ret + i).value == 0 for i in range(64)) if ret == base else False
print(f"{{ret}} {{before}} {{after}} {{base}} {{int(zeroed)}}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=5,
    )
    return proc


class TestOsMmapAnon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.so_path = build_runtime_so(pathlib.Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_normal_allocation_and_oom(self):
        proc = run_case(self.so_path, 64)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        ret, before, after, base, zeroed = map(int, proc.stdout.strip().split())
        self.assertEqual(ret, base)
        self.assertEqual(after, base + 64)
        self.assertEqual(zeroed, 1)

        proc = run_case(self.so_path, 8192)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        ret, before, after, _, _ = map(int, proc.stdout.strip().split())
        self.assertEqual(ret, UINT64_MAX)
        self.assertEqual(after, before)

    def test_size_align_wraparound_returns_oom(self):
        # size + 63 wraps to 0..62, which aligns down to 0 without carry check
        for bad_size in (UINT64_MAX - 15, UINT64_MAX - 62, UINT64_MAX):
            with self.subTest(bad_size=hex(bad_size)):
                proc = run_case(self.so_path, bad_size)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                ret, before, after, _, _ = map(int, proc.stdout.strip().split())
                self.assertEqual(ret, UINT64_MAX, f"expected -1 (OOM), got {hex(ret)}")
                self.assertEqual(after, before)

    def test_ptr_plus_size_wraparound_returns_oom(self):
        # aligned_ptr + aligned_size wraps below g_heap_end without carry check
        for bad_size in (1 << 64) - 0x10000, (1 << 64) - 64:
            with self.subTest(bad_size=hex(bad_size)):
                proc = run_case(self.so_path, bad_size)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                ret, before, after, _, _ = map(int, proc.stdout.strip().split())
                self.assertEqual(ret, UINT64_MAX, f"expected -1 (OOM), got {hex(ret)}")
                self.assertEqual(after, before)

    def test_heap_cur_align_wraparound_returns_oom(self):
        proc = run_case(self.so_path, 64, heap_cur_override=UINT64_MAX - 15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        ret, before, after, _, _ = map(int, proc.stdout.strip().split())
        self.assertEqual(ret, UINT64_MAX, f"expected -1 (OOM), got {hex(ret)}")
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
