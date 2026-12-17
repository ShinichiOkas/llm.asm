"""Compare SM120 RMSNorm outputs byte for byte with make test-rms-pack."""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35-moe/tests"))
from sass_emu import Kernels, Memory


def run(kernels, name, threads, x, w, fill):
    mem = Memory()
    src, weight = mem.alloc(x.nbytes), mem.alloc(w.nbytes)
    mem.put(src, x)
    mem.put(weight, w)
    sizes = (4096, 1024, 256)
    dst = [mem.alloc(size) for size in sizes]
    for ptr, size in zip(dst, sizes):
        mem.write(ptr, bytes([fill]) * size)
    args = struct.pack("<QQQIff4xQQ", dst[0], src, weight, 1024, 1e-6, 1/1024, *dst[1:])
    kernels.launch(name, (1,), threads, args, mem, shmem=0x400, regs=40)
    return [mem.read(ptr, size) for ptr, size in zip(dst, sizes)]


def main(disasm, symbols):
    kernels = Kernels(disasm, symbols)
    rng = np.random.default_rng(120)
    x = rng.standard_normal(1024).astype(np.float32)
    w = rng.standard_normal(1024).astype(np.float32)
    cancellation = np.tile(np.array([4096, 0.0001, -4096, 0.0001], np.float32), 256)
    for case, values, weights in (
        ("zero", np.zeros_like(x), w),
        ("random", x, w),
        ("small", x * 0.0001, w),
        ("cancellation", np.ones_like(x), cancellation),
    ):
        expected = run(kernels, "k_rmsnorm_q8_1", 1024, values, weights, 0x55)
        actual = run(kernels, "k_rmsnorm_q8_1_pack", 256, values, weights, 0xaa)
        for field, ref, got in zip(("xb", "xq", "d/s_x8"), expected, actual):
            np.testing.assert_array_equal(np.frombuffer(got, np.uint8), np.frombuffer(ref, np.uint8),
                                          err_msg=f"{case} {field}")
        print(f"PASS {case}: xb, xq, d/s_x8")


if __name__ == "__main__":
    main(*sys.argv[1:])
