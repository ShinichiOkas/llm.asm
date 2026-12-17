"""Unit tests for -f FILE prompt loading (load_text_file and CLI error paths).

Usage:
    python3 test_prompt_file.py <test-prompt-file.so> [engine-binary ...]
"""
import ctypes as C
import os
import subprocess
import sys
import tempfile
import time


def run_lib_tests(so_path):
    lib = C.CDLL(so_path)
    lib.load_text_file.argtypes = [C.c_char_p]
    lib.load_text_file.restype = C.c_void_p
    lib.sys_munmap.argtypes = [C.c_void_p, C.c_uint64]
    lib.sys_munmap.restype = C.c_int64

    def load_and_check(path, expected):
        ptr = lib.load_text_file(os.fsencode(path))
        if expected is None:
            assert not ptr, f"expected NULL for {path!r}, got {ptr:#x}"
            return
        assert ptr, f"expected non-NULL for {path!r}"
        try:
            got = C.string_at(ptr, len(expected) + 1)
            assert got == expected + b"\x00", (
                f"content mismatch for {path!r}: len {len(got)} vs {len(expected) + 1}"
            )
        finally:
            rc = lib.sys_munmap(ptr, len(expected) + 1)
            assert rc == 0, f"sys_munmap failed: {rc}"

    with tempfile.TemporaryDirectory(prefix="llm_asm_pf_") as td:
        # 1. Regular UTF-8 file with newlines
        p_reg = os.path.join(td, "prompt.txt")
        data_reg = "Explain x86-64 assembly.\nLine 2: привет, 世界!\n".encode("utf-8")
        with open(p_reg, "wb") as f:
            f.write(data_reg)
        load_and_check(p_reg, data_reg)

        # 2. Empty regular file (0 bytes -> valid NUL-terminated empty string)
        p_empty = os.path.join(td, "empty.txt")
        with open(p_empty, "wb"):
            pass
        load_and_check(p_empty, b"")

        # 3. Large prompt (> 128 KiB Linux argv single-string limit)
        p_big = os.path.join(td, "big.txt")
        data_big = (b"0123456789abcdef" * 12800) + b"END"  # 204,803 bytes
        with open(p_big, "wb") as f:
            f.write(data_big)
        load_and_check(p_big, data_big)

        # 4. Symlink to regular file
        p_sym = os.path.join(td, "link.txt")
        os.symlink(p_reg, p_sym)
        load_and_check(p_sym, data_reg)

        # 5. Missing file
        load_and_check(os.path.join(td, "does_not_exist.txt"), None)

        # 6. Directory
        load_and_check(td, None)

        # 7. Character device (/dev/null)
        load_and_check("/dev/null", None)

        # 8. FIFO with no writer must return NULL immediately without blocking
        p_fifo = os.path.join(td, "pipe.fifo")
        os.mkfifo(p_fifo)
        t0 = time.monotonic()
        load_and_check(p_fifo, None)
        dt = time.monotonic() - t0
        assert dt < 1.0, f"FIFO load_text_file took too long: {dt:.2f}s"

        # 9. Symlink to FIFO must also be rejected non-blockingly
        p_sym_fifo = os.path.join(td, "link.fifo")
        os.symlink(p_fifo, p_sym_fifo)
        t0 = time.monotonic()
        load_and_check(p_sym_fifo, None)
        dt = time.monotonic() - t0
        assert dt < 1.0, f"FIFO symlink load_text_file took too long: {dt:.2f}s"


def run_cli_tests(bin_path):
    with tempfile.TemporaryDirectory(prefix="llm_asm_cli_") as td:
        p_reg = os.path.join(td, "ok.txt")
        with open(p_reg, "wb") as f:
            f.write(b"hello prompt")
        p_fifo = os.path.join(td, "pipe.fifo")
        os.mkfifo(p_fifo)

        # 1. Missing argument to -f -> usage, exit 1
        r = subprocess.run([bin_path, "-f"], capture_output=True, text=True, timeout=5)
        assert r.returncode == 1 and "Usage:" in r.stderr, (r.returncode, r.stderr)
        assert "[-p TEXT | -f FILE]" in r.stderr, r.stderr

        # 2. Missing file -> explicit file error message (not usage), exit 1
        p_miss = os.path.join(td, "missing.txt")
        r = subprocess.run([bin_path, "-f", p_miss], capture_output=True, text=True, timeout=5)
        assert r.returncode == 1, r.returncode
        assert "[FAIL] Cannot read prompt file:" in r.stderr, r.stderr
        assert p_miss in r.stderr, r.stderr
        assert "Usage:" not in r.stderr, r.stderr

        # 3. Directory -> explicit file error message, exit 1
        r = subprocess.run([bin_path, "-f", td], capture_output=True, text=True, timeout=5)
        assert r.returncode == 1 and "[FAIL] Cannot read prompt file:" in r.stderr, (r.returncode, r.stderr)

        # 4. FIFO with no writer -> immediate explicit file error, no hang
        t0 = time.monotonic()
        r = subprocess.run([bin_path, "-f", p_fifo], capture_output=True, text=True, timeout=5)
        dt = time.monotonic() - t0
        assert r.returncode == 1 and "[FAIL] Cannot read prompt file:" in r.stderr, (r.returncode, r.stderr)
        assert dt < 2.0, f"CLI hung on FIFO: {dt:.2f}s"

        # 5. Valid regular file (without -m) -> loads cleanly and reaches missing -m usage check
        r = subprocess.run([bin_path, "-f", p_reg], capture_output=True, text=True, timeout=5)
        assert r.returncode == 1 and "Usage:" in r.stderr, (r.returncode, r.stderr)
        assert "Cannot read prompt file" not in r.stderr, r.stderr


def main():
    if len(sys.argv) < 2:
        sys.exit(f"usage: {sys.argv[0]} <test-prompt-file.so> [engine-binary ...]")
    if sys.argv[1] != "-":
        run_lib_tests(sys.argv[1])
    for bin_path in sys.argv[2:]:
        run_cli_tests(bin_path)
    print(f"[PASS] test_prompt_file: all checks passed ({', '.join(sys.argv[1:])})")


if __name__ == "__main__":
    main()
