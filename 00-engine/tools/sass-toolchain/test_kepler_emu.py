"""Tests for kepler_emu.py, the SM37 (Kepler GK210, Tesla K80) emulator.

Without tools: the FP32 helpers against exact rational arithmetic, the smoke
kernel (hello_sm37.sass), and the errors the emulator must raise.

With PTXAS_SM37 (CUDA 11.4 ptxas): ptxas compiles sm37_semantics.ptx and the
reference kernels in sm37_reference.ptx; the emulator runs the SASS and each
result is compared with NumPy's evaluation of the PTX. That checks the
emulator's reading of every instruction ptxas chose, and each kernel must
contain the instructions it is meant to cover.

    PTXAS_SM37=/path/to/cuda-11.4/bin/ptxas python3 -B -m unittest -v test_kepler_emu
"""
from fractions import Fraction
import functools
import math
import os
import pathlib
import struct
import subprocess
import tempfile
import unittest

import numpy as np

import kepler
import kepler_emu as ke

HERE = pathlib.Path(__file__).resolve().parent
PTXAS = os.environ.get("PTXAS_SM37")
F32 = np.float32
M32 = 0xffffffff


# ---------------------------------------------------------------- exact FP32

def round_to_f32(q):
    """A rational to the nearest FP32 value, ties to even (inf on overflow)."""
    if q == 0:
        return 0.0
    sign = -1 if q < 0 else 1
    q = abs(q)
    e = math.floor(math.log2(q))
    while Fraction(2) ** e > q:
        e -= 1
    while Fraction(2) ** (e + 1) <= q:
        e += 1
    ulp = Fraction(2) ** (max(e, -126) - 23)
    n = q / ulp
    r = math.floor(n)
    if n - r > Fraction(1, 2) or (n - r == Fraction(1, 2) and r % 2):
        r += 1
    v = r * ulp
    if v >= Fraction(2) ** 128:
        return sign * math.inf
    return sign * float(v)


def exact_fma(a, b, c):
    a, b, c = float(a), float(b), float(c)
    if not all(map(math.isfinite, (a, b, c))):
        with np.errstate(invalid="ignore"):
            return F32(np.float64(a) * np.float64(b) + np.float64(c))
    q = Fraction(a) * Fraction(b) + Fraction(c)
    if q == 0:
        # IEEE: exact zero sums are +0 unless both terms are -0.
        prod_neg = (math.copysign(1, a) * math.copysign(1, b)) < 0
        return F32(-0.0) if prod_neg and math.copysign(1, c) < 0 else F32(0.0)
    return F32(round_to_f32(q))


def bits(x):
    return np.asarray(x, F32).view(np.uint32)


def fbits(u):
    return np.asarray(u, np.uint32).view(F32)


def special_floats():
    vals = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, -3.0, 100.0, -100.0, 1e30, -1e-30,
            np.inf, -np.inf, np.nan, 3.4028235e38, -3.4028235e38, 1.17549435e-38,
            -1.17549435e-38, 1e-45, -1e-45, 1e-40, -3e-39, 0.1, math.pi, 2.0 ** 31,
            -(2.0 ** 31) - 256, 4.5e9, -0.75, 1e10, 16777217.0, 2.0 ** 24]
    return np.array(vals, F32)


def random_floats(rng, n):
    exp = rng.integers(-45, 45, n)
    with np.errstate(over="ignore"):
        v = (rng.standard_normal(n) * 10.0 ** exp).astype(F32)
    raw = rng.integers(0, 2 ** 32, n // 4, dtype=np.uint32).view(F32)
    return np.concatenate([v[: n - len(raw)], raw])


def flush(x):
    x = np.asarray(x, F32).copy()
    x[(x != 0) & (np.abs(x) < F32(1.17549435e-38))] *= F32(0)
    return x


def same_floats(got, want, zero_sign=True):
    """Bitwise, except that any NaN matches any NaN (the hardware writes one
    canonical NaN) and, when zero_sign is False, +0 matches -0."""
    got, want = np.asarray(got, F32), np.asarray(want, F32)
    both_nan = np.isnan(got) & np.isnan(want)
    eq = (bits(got) == bits(want)) | both_nan
    if not zero_sign:
        eq |= (got == 0) & (want == 0)
    return eq


class HelperTests(unittest.TestCase):
    def test_fma_is_one_rounding(self):
        # 24929 * 673 = 2^24 + 1, halfway between two FP32 values. A tiny
        # addend decides the rounding; float64 alone would lose it.
        a, b = bits(F32(24929)), bits(F32(673))
        for c, want in [(2.0 ** -30, 2 ** 24 + 2), (-(2.0 ** -30), 2 ** 24), (0.0, 2 ** 24)]:
            got = fbits(ke.fma_f32(a[None], b[None], bits(F32(c))[None]))[0]
            self.assertEqual(float(got), float(want))

    def test_fma_matches_exact_arithmetic(self):
        rng = np.random.default_rng(7)
        s = special_floats()
        a = np.concatenate([np.repeat(s, len(s)), random_floats(rng, 3000)])
        b = np.concatenate([np.tile(s, len(s)), random_floats(rng, 3000)])
        c = np.concatenate([rng.permutation(np.repeat(s, len(s))), random_floats(rng, 3000)])
        # Products that cancel the addend exercise the exactness most.
        with np.errstate(over="ignore", invalid="ignore"):
            c[-1000:] = -(a[-1000:] * b[-1000:])
        got = fbits(ke.fma_f32(bits(a), bits(b), bits(c)))
        want = np.array([exact_fma(x, y, z) for x, y, z in zip(a, b, c)], F32)
        bad = ~same_floats(got, want)
        self.assertFalse(bad.any(), f"{a[bad][:3]} {b[bad][:3]} {c[bad][:3]} -> {got[bad][:3]} != {want[bad][:3]}")


# ---------------------------------------------------------------- SASS snippets

def run_sass(text, grid=(1,), block=(32,), params=b"", shared=0, mem=None, **kw):
    emu = ke.Emulator(mem)
    emu.run(kepler.assemble(text), grid, block, params, shared=shared, **kw)
    return emu


class EmulatorTests(unittest.TestCase):
    def test_smoke_kernel(self):
        code = kepler.assemble((HERE / "hello_sm37.sass").read_text())
        emu = ke.Emulator()
        out = emu.mem.alloc(4 * 256 * 64)   # crosses a 4 GiB boundary
        emu.run(code, (64,), (256,), struct.pack("<QI", out, 7))
        self.assertTrue(np.array_equal(emu.mem.get(out, np.uint32, 256 * 64),
                                       np.arange(256 * 64, dtype=np.uint32) * 3 + 7))
        self.assertGreater(out + 4 * 256 * 64, 0x4_0000_0000)
        self.assertLess(out, 0x4_0000_0000)

    def test_divergent_loop_rejoins(self):
        # Each thread adds tid to R4 tid times, then all store.
        mem = ke.Memory()
        out = mem.alloc(4 * 32)
        run_sass("""
            MOV R1, c[0x0][0x44]                 | sched=0x00
            S2R R0, SR_TID.X                     | sched=0x00
            MOV R4, RZ                           | sched=0x00
            MOV R5, RZ                           | sched=0x00
      loop: ISETP.GE.U32.AND P0, PT, R5, R0, PT  | sched=0x00
        @P0 BRA done                             | sched=0x00
            IADD R4, R4, R0                      | sched=0x00
            IADD32I R5, R5, 0x1                  | sched=0x00
            BRA loop                             | sched=0x00
      done: ISCADD R2.CC, R0, c[0x0][0x140], 0x2 | sched=0x00
            IADD.X R3, RZ, c[0x0][0x144]         | sched=0x00
            ST.E [R2], R4                        | sched=0x00
            EXIT                                 | sched=0x00
        """, params=struct.pack("<Q", out), mem=mem)
        t = np.arange(32, dtype=np.uint32)
        self.assertTrue(np.array_equal(mem.get(out, np.uint32, 32), t * t))

    def test_nested_warp_joins_release_lanes_together(self):
        # Put the taken arms after their join addresses, so the lowest-PC
        # scheduler would otherwise run each shuffle too early. Re-enter
        # the same two SSY instructions to exercise fresh dynamic frames.
        emu = run_sass("""
            S2R R0, SR_LANEID                       | sched=0x00
            ISETP.GE.U32.AND P0, PT, R0, 0x10, PT    | sched=0x00
            MOV R3, RZ                             | sched=0x00
       again: SSY outer_join                         | sched=0x00
        @P0 BRA outer_other                          | sched=0x00
            ISETP.GE.U32.AND P1, PT, R0, 0x8, PT     | sched=0x00
            SSY inner_join                          | sched=0x00
        @P1 BRA inner_other                          | sched=0x00
            NOP.S                                   | sched=0x00
 inner_join: SHFL.BFLY PT, R1, R0, 0x8, 0xf           | sched=0x00
            NOP.S                                   | sched=0x00
 outer_join: SHFL.BFLY PT, R2, R0, 0x10, 0x1f         | sched=0x00
            IADD32I R3, R3, 0x1                     | sched=0x00
            ISETP.LT.U32.AND P2, PT, R3, 0x3, PT    | sched=0x00
        @P2 BRA again                               | sched=0x00
            EXIT                                    | sched=0x00
inner_other: NOP.S                                   | sched=0x00
outer_other: NOP.S                                   | sched=0x00
        """, grid=(2,), block=(64,))
        lanes = np.tile(np.arange(32, dtype=np.uint32), 4)
        low = lanes < 16
        np.testing.assert_array_equal(emu.R[1, low], lanes[low] ^ 8)
        np.testing.assert_array_equal(emu.defined[1], low)
        np.testing.assert_array_equal(emu.R[2], lanes ^ 16)
        np.testing.assert_array_equal(emu.R[3], np.full(len(lanes), 3))

    def test_warp_join_releases_after_other_lanes_exit(self):
        emu = run_sass("""
            S2R R0, SR_LANEID                       | sched=0x00
            ISETP.GE.U32.AND P0, PT, R0, 0x10, PT    | sched=0x00
            SSY joined                              | sched=0x00
        @P0 BRA leave                               | sched=0x00
            NOP.S                                   | sched=0x00
     joined: SHFL.BFLY PT, R1, R0, 0x8, 0xf           | sched=0x00
            EXIT                                    | sched=0x00
      leave: EXIT                                    | sched=0x00
        """)
        np.testing.assert_array_equal(emu.R[1, :16], np.arange(16) ^ 8)
        self.assertTrue(emu.defined[1, :16].all())
        self.assertFalse(emu.defined[1, 16:].any())

    def test_memory_access_respects_allocated_end(self):
        mem = ke.Memory(size=64)
        start = mem.alloc(16)
        data = np.arange(4, dtype=np.uint8).reshape(1, 4)
        mem.store([start + 12], data, "store")
        np.testing.assert_array_equal(mem.load([start + 12], 4, "load"), data)
        with self.assertRaisesRegex(ke.EmulatorError, "outside allocated memory"):
            mem.load([start + 16], 4, "load")
        with self.assertRaisesRegex(ke.EmulatorError, "outside allocated memory"):
            mem.load([start], 32, "load")

    def check_error(self, text, pattern, **kw):
        with self.assertRaisesRegex(ke.EmulatorError, pattern):
            run_sass(text, **kw)

    def test_uninitialized_register(self):
        self.check_error("""
            IADD R2, R3, R4 | sched=0x00
            EXIT            | sched=0x00
        """, "R3 is read before it is written")

    def test_out_of_bounds_store(self):
        self.check_error("""
            MOV R2, RZ  | sched=0x00
            MOV R3, RZ  | sched=0x00
            ST.E [R2], RZ | sched=0x00
            EXIT        | sched=0x00
        """, "outside allocated memory")

    def test_unaligned_load(self):
        mem = ke.Memory()
        buf = mem.alloc(64)
        self.check_error("""
            MOV R2, c[0x0][0x140]  | sched=0x00
            MOV R3, c[0x0][0x144]  | sched=0x00
            LD.E R4, [R2+0x2]      | sched=0x00
            EXIT                   | sched=0x00
        """, "unaligned 4-byte access", params=struct.pack("<Q", buf), mem=mem)

    def test_shuffle_from_inactive_thread(self):
        self.check_error("""
            S2R R0, SR_TID.X                       | sched=0x00
            ISETP.LT.U32.AND P0, PT, R0, 0x10, PT  | sched=0x00
        @P0 SHFL.DOWN PT, R1, R0, 0x10, 0x1f       | sched=0x00
            EXIT                                   | sched=0x00
        """, "not active")

    def test_threads_at_different_barriers(self):
        self.check_error("""
            S2R R0, SR_TID.X                       | sched=0x00
            ISETP.LT.U32.AND P0, PT, R0, 0x10, PT  | sched=0x00
        @P0 BRA other                              | sched=0x00
            BAR.SYNC 0x0                           | sched=0x00
            EXIT                                   | sched=0x00
     other: BAR.SYNC 0x0                           | sched=0x00
            EXIT                                   | sched=0x00
        """, "different barriers")

    def test_threads_may_exit_before_a_barrier(self):
        mem = ke.Memory()
        out = mem.alloc(4 * 64)
        run_sass("""
            S2R R0, SR_TID.X                       | sched=0x00
            ISETP.LT.U32.AND P0, PT, R0, 0x28, PT  | sched=0x00
        @P0 EXIT                                   | sched=0x00
            BAR.SYNC 0x0                           | sched=0x00
            ISCADD R2.CC, R0, c[0x0][0x140], 0x2   | sched=0x00
            IADD.X R3, RZ, c[0x0][0x144]           | sched=0x00
            ST.E [R2], R0                          | sched=0x00
            EXIT                                   | sched=0x00
        """, block=(64,), params=struct.pack("<Q", out), mem=mem)
        got = mem.get(out, np.uint32, 64)
        self.assertTrue(np.array_equal(got[40:], np.arange(40, 64)))
        self.assertFalse(got[:40].any())

    def test_no_exit(self):
        self.check_error("""
      spin: BRA spin | sched=0x00
        """, "no exit after", max_steps=1000)

    def test_unmodelled_flag(self):
        self.check_error("""
            MOV32I R0, 0x3f800000          | sched=0x00
            FADD R1.CC, R0, R0             | sched=0x00
            EXIT                           | sched=0x00
        """, "not modelled")


# ---------------------------------------------------------------- ptxas oracle

@functools.lru_cache(maxsize=None)
def compile_ptx(name):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "k.cubin")
        subprocess.run([PTXAS, "-arch=sm_37", str(HERE / name), "-o", out],
                       check=True, capture_output=True)
        return ke.load_cubin(pathlib.Path(out).read_bytes())


def instruction_names(kernel):
    names = set()
    for g in range(0, len(kernel.code), 64):
        if int.from_bytes(kernel.code[g:g + 8], "little") >> 58 != 0b10:
            break   # the group ptxas leaves without a control word
        for inst in kepler.instructions(kernel.code[g:g + 64], g):
            names.add(ke.Op.from_instruction(inst).name)
    return names


def launch(kernel, grid, block, params, mem):
    emu = ke.Emulator(mem)
    emu.run(kernel.code, grid, block, params, shared=kernel.shared, banks=kernel.banks)
    return emu


def int_inputs(rng, n):
    s = np.array([0, 1, M32, 2, 0x7fffffff, 0x80000000, 0xffff, 0x8000, 0x7f, 0x80, 0xff,
                  31, 32, 33, 63, 64, 100, 0x7ffff, 0x80000001, 1000], np.uint32)
    a = np.concatenate([np.repeat(s, len(s)), rng.integers(0, 2 ** 32, n, dtype=np.uint32)])[:n]
    b = np.concatenate([np.tile(s, len(s)), rng.integers(0, 2 ** 32, n, dtype=np.uint32)])[:n]
    fl = special_floats().view(np.uint32)
    c = np.concatenate([np.tile(fl, n // len(fl) + 1)[: n // 2],
                        rng.integers(0, 2 ** 32, n, dtype=np.uint32)])[:n]
    b[-8:] = 0x1234   # equal to the k parameter
    return a, b, c


def prmt(a, b, sel):
    src = (b.astype(np.uint64) << np.uint64(32)) | a
    out = np.zeros(len(a), np.uint64)
    for k in range(4):
        nib = (sel >> (4 * k)) & 0xf
        byte = (src >> np.uint64(8 * (nib & 7))) & np.uint64(0xff)
        if nib & 8:
            byte = np.where(byte & np.uint64(0x80), np.uint64(0xff), np.uint64(0))
        out |= byte << np.uint64(8 * k)
    return out


def int_model(a, b, c, k):
    n = len(a)
    A, B, C = (v.astype(np.uint64) for v in (a, b, c))
    sa, sb = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    M = np.uint64(M32)
    out = np.zeros((n, 64), np.uint64)
    lo = lambda v: np.asarray(v).astype(np.uint64) & M
    out[:, 0] = lo(A + B)
    out[:, 1] = lo(A - B)
    x = A | (B << np.uint64(32))
    y = C | (A << np.uint64(32))
    s, d = x + y, x - y
    out[:, 2], out[:, 3] = lo(s), s >> np.uint64(32)
    out[:, 4], out[:, 5] = lo(d), d >> np.uint64(32)
    out[:, 6] = lo(A * B + C)
    out[:, 7] = lo(((sa * sb) >> 32).astype(np.uint64) + C)
    out[:, 8] = lo(((A * B) >> np.uint64(32)) + C)
    out[:, 9] = lo((sa * sb) >> 32)
    out[:, 10] = (A * B) >> np.uint64(32)
    w = (sa * sb).astype(np.uint64)
    out[:, 11], out[:, 12] = lo(w), w >> np.uint64(32)
    w = A * B
    out[:, 13], out[:, 14] = lo(w), w >> np.uint64(32)
    out[:, 15], out[:, 16], out[:, 17] = A & B, A | B, A ^ B
    out[:, 18], out[:, 19] = lo(~A), A & lo(~B)
    sh = B & np.uint64(63)
    big = sh >= 32
    out[:, 20] = np.where(big, 0, lo(A << np.minimum(sh, 31)))
    out[:, 21] = np.where(big, 0, A >> np.minimum(sh, 31))
    out[:, 22] = lo(sa >> np.minimum(sh, 31).astype(np.int64))
    out[:, 23], out[:, 24], out[:, 25] = lo(A << np.uint64(5)), lo(sa >> 7), A >> np.uint64(31)
    out[:, 26] = lo((B << np.uint64(7)) | (A >> np.uint64(25)))
    out[:, 27] = lo((A >> np.uint64(13)) | (B << np.uint64(19)))
    out[:, 28] = [bin(int(v)).count("1") for v in a]
    out[:, 29], out[:, 30], out[:, 31] = prmt(a, b, 0x7531), prmt(a, b, 0x9810), prmt(a, b, 0x0f4e)
    out[:, 32], out[:, 33] = lo(np.minimum(sa, sb)), lo(np.maximum(sa, sb))
    out[:, 34], out[:, 35] = np.minimum(A, B), np.maximum(A, B)
    out[:, 36], out[:, 37] = lo(np.minimum(sa, 100)), np.maximum(A, np.uint64(0x7ffff))
    cmp = [sa < sb, sa <= sb, sa > sb, sa >= sb, sa == sb, sa != sb, A < B, A <= B, A > B, A >= B]
    p2, p3 = sa < 0, B > 1000
    cmp += [p2 & p3, p2 | p3, p2 ^ p3]
    out[:, 38] = sum(v.astype(np.uint64) << np.uint64(j) for j, v in enumerate(cmp))
    f = lambda v: bits(np.asarray(v, np.float64).astype(F32)).astype(np.uint64)
    out[:, 39], out[:, 40] = f(sa), f(A)
    out[:, 41], out[:, 42] = f((a & 0xffff).astype(np.uint16).view(np.int16)), f(a & 0xffff)
    out[:, 43], out[:, 44] = f((a & 0xff).astype(np.uint8).view(np.int8)), f(a & 0xff)
    out[:, 45] = f(((a >> 8) & 0xff).astype(np.uint8).view(np.int8))
    out[:, 46] = f((a >> 16) & 0xff)
    cf = fbits(c).astype(np.float64)
    t = np.trunc(np.where(np.isnan(cf), 0, cf))
    out[:, 47] = lo(np.clip(t, -2 ** 31, 2 ** 31 - 1).astype(np.int64))
    out[:, 48] = np.clip(t, 0, 2 ** 32 - 1).astype(np.uint64)
    out[:, 49], out[:, 50] = lo(A + 0x12345), lo(A + 0x12345678)
    out[:, 51], out[:, 52] = A & np.uint64(0x0ff0f0ff), lo((A << np.uint64(3)) + B)
    out[:, 53], out[:, 54] = lo(np.uint64(k) - A), lo(A * np.uint64(1000))
    out[:, 55], out[:, 56], out[:, 57] = lo(A * B), lo(A + np.uint64(k)), lo(A * np.uint64(k))
    out[:, 58] = A ^ np.uint64(0xfffffffe)
    out[:, 59] = np.where(B != k, A, C)
    # Launch geometry, for the grid (n / 128) x 1 x 1 of blocks 128 x 1 x 1.
    out[:, 60], out[:, 61], out[:, 62] = n // 128, 0x10001, 0x10001
    out[:, 63] = np.arange(n) % 32
    return out.astype(np.uint32)


def ulps(got, want):
    """FP32 distance in units in the last place (0 for matching NaNs or infinities)."""
    g = bits(got).astype(np.int64)
    w = bits(want).astype(np.int64)
    g = np.where(g & 0x80000000, 0x80000000 - g, g)
    w = np.where(w & 0x80000000, 0x80000000 - w, w)
    d = np.abs(g - w)
    return np.where(np.isnan(got) & np.isnan(want), 0, d)


def fp_model(a, b, c, k):
    n = len(a)
    f64 = lambda v: np.asarray(v, F32).astype(np.float64)
    r32 = lambda v: np.asarray(v, np.float64).astype(F32)
    fma = lambda x, y, z: np.array([exact_fma(p, q, r) for p, q, r in zip(x, y, z)], F32)
    out = np.zeros((n, 33), F32)
    with np.errstate(all="ignore"):
        out[:, 0] = fma(a, np.ones(n, F32), b)
        out[:, 1] = fma(a, np.ones(n, F32), -b)
        out[:, 2] = r32(f64(a) * f64(b))
        out[:, 3] = fma(a, b, c)
        out[:, 4] = fma(-a, b, -c)
        fa, fb, fc = flush(a), flush(b), flush(c)
        out[:, 5] = flush(fma(fa, np.ones(n, F32), fb))
        out[:, 6] = flush(r32(f64(fa) * f64(fb)))
        out[:, 7] = flush(fma(fa, fb, fc))
        out[:, 8] = fma(np.abs(a), np.ones(n, F32), -np.abs(b))
        out[:, 9] = r32(f64(a) * 0.5)
        out[:, 10] = r32(f64(a) * float(fbits(np.uint32(0x3F123456))))
        out[:, 11] = fma(a, np.ones(n, F32), np.ones(n, F32))
        out[:, 12] = fma(a, np.full(n, 3, F32), c)
        out[:, 13] = np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.minimum(a, b)))
        out[:, 14] = np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.maximum(a, b)))
        out[:, 15] = flush(np.where(np.isnan(fa), fb, np.where(np.isnan(fb), fa, np.minimum(fa, fb))))
        out[:, 16] = fma(a, b, np.full(n, k, F32))
        out[:, 17] = r32(f64(a) * float(k))
        out[:, 18] = fma(a, np.ones(n, F32), np.full(n, -10, F32))
        out[:, 19], out[:, 20] = np.abs(a), -a
        out[:, 21] = np.where(a > b, a, c)
        un = np.isnan(a) | np.isnan(b)
        cmp = [a < b, a == b, a <= b, a > b, (a != b) & ~un, a >= b, ~un, un,
               (a < b) | un, (a == b) | un, (a <= b) | un, (a > b) | un, (a != b) | un,
               (a >= b) | un, a < -1, a > 0]
        out[:, 22] = fbits(sum(v.astype(np.uint32) << np.uint32(j) for j, v in enumerate(cmp)))
        x = f64(fa)
        fns = [lambda v: 1 / v, lambda v: 1 / np.sqrt(v), np.exp2, np.log2, np.sin, np.cos]
        for j, fn in enumerate(fns):
            out[:, 23 + j] = flush(r32(fn(x)))
        x = f64(a)
        for j, fn in enumerate([lambda v: 1 / v, lambda v: 1 / np.sqrt(v), np.exp2, np.log2]):
            out[:, 29 + j] = r32(fn(x))
    return out


def shfl_model(v, lane_b, mode, b, c):
    """PTX shfl for one warp: (values, predicates)."""
    lane = np.arange(32)
    bval = (lane_b.astype(np.int64) if b is None else np.full(32, b)) & 31
    cval, segmask = c & 31, (c >> 8) & 31
    max_lane = (lane & segmask) | (cval & ~segmask & 31)
    min_lane = lane & segmask
    if mode == "up":
        j = lane - bval
        ok = j >= max_lane
    elif mode == "down":
        j = lane + bval
        ok = j <= max_lane
    elif mode == "bfly":
        j = lane ^ bval
        ok = j <= max_lane
    else:
        j = min_lane | (bval & ~segmask & 31)
        ok = j <= max_lane
    return v[np.where(ok, j, lane)], ok


SHUFFLES = [("up", 1, 0), ("up", 3, 0x1000), ("up", None, 0x1800), ("down", 1, 0x1f),
            ("down", 17, 0x1f), ("down", 3, 0x101f), ("down", None, 0x181f),
            ("bfly", 1, 0x1f), ("bfly", 16, 0x1f), ("bfly", 5, 0x101f), ("bfly", None, 0x181f),
            ("idx", 0, 0x1f), ("idx", 21, 0x1f), ("idx", 6, 0x101f), ("idx", None, 0x181f)]


@unittest.skipUnless(PTXAS, "set PTXAS_SM37 to CUDA 11.4 ptxas")
class PtxasOracleTests(unittest.TestCase):
    """The emulator runs what ptxas compiles; NumPy evaluates the PTX."""

    def kernel(self, name, *needs):
        k = compile_ptx("sm37_semantics.ptx")[name]
        names = instruction_names(k)
        missing = [n for n in needs if n not in names]
        self.assertFalse(missing, f"{name}: ptxas did not use {missing}")
        return k

    def test_int_ops(self):
        k = self.kernel("int_ops", "IADD.X", "ISUB", "IMAD.HI", "IMAD.U32.U32.HI", "IMUL.HI",
                        "IMUL32I", "LOP.PASS_B", "SHF.L", "SHF.R", "SHR", "SHR.U32", "POPC", "PRMT",
                        "IMNMX", "IMNMX.U32", "ISET.LT.AND", "ISET.GE.U32.AND", "ISETP.LT.XOR",
                        "I2F.F32.S8", "I2F.F32.S16", "F2I.S32.F32.TRUNC", "F2I.U32.F32.TRUNC",
                        "IADD32I", "LOP32I.AND", "SEL")
        rng = np.random.default_rng(11)
        n = 512
        a, b, c = int_inputs(rng, n)
        mem = ke.Memory()
        pa, pb, pc = mem.put(a), mem.put(b), mem.put(c)
        out = mem.alloc(256 * n)
        launch(k, (n // 128,), (128,), struct.pack("<QQQQI", out, pa, pb, pc, 0x1234), mem)
        got = mem.get(out, np.uint32, 64 * n).reshape(n, 64)
        want = int_model(a, b, c, 0x1234)
        bad = np.argwhere(got != want)
        self.assertFalse(len(bad), "\n".join(
            f"result {j} for a={a[i]:#x} b={b[i]:#x} c={c[i]:#x}: {got[i, j]:#x} != {want[i, j]:#x}"
            for i, j in bad[:10]))

    def test_half_bits(self):
        k = self.kernel("half_bits", "F2F.F32.F16", "BFI")
        texts = [inst.text() for g in range(0, len(k.code), 64)
                 if int.from_bytes(k.code[g:g + 8], "little") >> 58 == 0b10
                 for inst in kepler.instructions(k.code[g:g + 64], g)]
        self.assertTrue(any(t.startswith("F2F") and ".H1" in t for t in texts),
                        "ptxas did not convert a high half")
        rng = np.random.default_rng(14)
        halves = np.array([0, 0x8000, 1, 0x83ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
                           0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xfe00, 0x3555, 0x0200], np.uint32)
        n = 512
        a = np.concatenate([(np.repeat(halves, len(halves)) << 16) | np.tile(halves, len(halves)),
                            rng.integers(0, 2 ** 32, n, dtype=np.uint32)])[:n].astype(np.uint32)
        b = rng.integers(0, 2 ** 32, n, dtype=np.uint32)
        mem = ke.Memory()
        pa, pb = mem.put(a), mem.put(b)
        out = mem.alloc(32 * n)
        launch(k, (n // 128,), (128,), struct.pack("<QQQ", out, pa, pb), mem)
        got = mem.get(out, np.uint32, 8 * n).reshape(n, 8)

        def half(h):
            return h.astype(np.uint16).view(np.float16).astype(F32)

        for j, h in ((0, a & 0xffff), (1, a >> 16)):
            ok = same_floats(got[:, j].view(F32), half(h))
            bad = np.nonzero(~ok)[0]
            self.assertFalse(len(bad), f"half {j}: {a[bad[:3]]} -> {got[bad[:3], j]}")

        def bfi(pos, width):
            mask = ((1 << width) - 1) << pos & M32
            return (b & ~np.uint32(mask)) | ((a << np.uint32(pos)) & np.uint32(mask))

        want = [bfi(2, 3), a, bfi(31, 1), bfi(12, 13), bfi(0, 7)]
        for j, w in enumerate(want, start=2):
            bad = np.nonzero(got[:, j] != w)[0]
            self.assertFalse(len(bad), f"bfi {j}: a={a[bad[:3]]} b={b[bad[:3]]}")

    def test_fp_ops(self):
        k = self.kernel("fp_ops", "FADD", "FADD.FTZ", "FMUL", "FMUL.FTZ", "FFMA", "FFMA.FTZ",
                        "FMUL32I", "FMNMX", "FMNMX.FTZ", "FSET.NAN.AND", "FSET.GEU.AND", "FSETP.GT.AND",
                        "FCMP.LEU", "MUFU.RCP", "MUFU.RSQ", "MUFU.EX2", "MUFU.LG2", "MUFU.SIN",
                        "MUFU.COS", "RRO.EX2", "RRO.SINCOS")
        rng = np.random.default_rng(12)
        s = special_floats()
        n = 2048
        a = np.concatenate([np.repeat(s, len(s)), random_floats(rng, n)])[:n]
        b = np.concatenate([np.tile(s, len(s)), random_floats(rng, n)])[:n]
        c = np.concatenate([rng.permutation(np.repeat(s, len(s))), random_floats(rng, n)])[:n]
        kval = F32(-1.25)
        mem = ke.Memory(size=1 << 22)
        pa, pb, pc = mem.put(a), mem.put(b), mem.put(c)
        out = mem.alloc(256 * n)
        launch(k, (n // 128,), (128,), struct.pack("<QQQQf", out, pa, pb, pc, kval), mem)
        got = mem.get(out, F32, 64 * n).reshape(n, 64)[:, :33]
        want = fp_model(a, b, c, kval)
        exact = list(range(23))
        for j in exact:
            ok = same_floats(got[:, j], want[:, j], zero_sign=j not in (13, 14, 15))
            if j == 22:
                ok = bits(got[:, j]) == bits(want[:, j])
            bad = np.nonzero(~ok)[0]
            self.assertFalse(len(bad), f"result {j}: a={a[bad[:3]]} b={b[bad[:3]]} c={c[bad[:3]]} "
                                       f"-> {got[bad[:3], j]} != {want[bad[:3], j]}")
        # MUFU: the emulator computes each function exactly, so the only
        # differences are the roundings inside ptxas's sequences.
        for j in range(23, 33):
            d = ulps(got[:, j], want[:, j])
            with np.errstate(invalid="ignore"):   # inf - inf
                close = (d <= 2) | (np.abs(got[:, j].astype(np.float64) - want[:, j]) < 2.0 ** -22)
            bad = np.nonzero(~close)[0]
            self.assertFalse(len(bad), f"result {j}: a={a[bad[:3]]} -> {got[bad[:3], j]} != {want[bad[:3], j]}")

    def test_memory(self):
        k = self.kernel("mem_ops", "LD.E.U8", "LD.E.S8", "LD.E.U16", "LD.E.S16", "LD.E.64",
                        "LD.E.128", "LDG.E.128.T", "LDG.E.64.P", "LDG.E.S16.T", "LDG.E.U8.T",
                        "LDS.U8", "LDS.S16", "LDS.64", "LDS.128", "STS.U8", "STS.U16", "STS.64",
                        "STS.128", "ST.E.U8", "ST.E.U16", "ST.E.64", "ST.E.128", "BAR.SYNC")
        rng = np.random.default_rng(13)
        n, block = 512, 64
        src = rng.integers(0, 256, 64 * n, dtype=np.uint8)
        mem = ke.Memory()
        pin = mem.put(src)
        out = mem.alloc(64 * n)
        launch(k, (n // block,), (block,), struct.pack("<QQ", out, pin), mem)
        got = mem.get(out, np.uint8, 64 * n).reshape(n, 64)
        row = src.reshape(n, 64)
        u = lambda r, o, fmt: struct.unpack_from(fmt, row[r].tobytes(), o)[0]
        for i in range(n):
            t = i % block
            j = i - t + (t + 1) % block
            want = bytearray(64)
            struct.pack_into("<B", want, 0, u(j, 1, "<B"))
            struct.pack_into("<B", want, 1, u(i, 3, "<B"))
            struct.pack_into("<h", want, 2, u(j, 2, "<b"))
            struct.pack_into("<I", want, 4, u(j, 4, "<H"))
            struct.pack_into("<iI", want, 8, u(j, 6, "<h"), u(j, 8, "<I"))
            struct.pack_into("<4I", want, 16, *struct.unpack_from("<4I", row[j].tobytes(), 16)[:2],
                             *struct.unpack_from("<2I", row[j].tobytes(), 32))
            struct.pack_into("<I", want, 32, u(j, 40, "<I"))
            struct.pack_into("<h", want, 36, u(i, 10, "<h"))
            struct.pack_into("<h", want, 38, u(i, 2, "<b"))
            struct.pack_into("<2I", want, 40, *struct.unpack_from("<2I", row[i].tobytes(), 24))
            struct.pack_into("<Q", want, 48, u(j, 56, "<Q"))
            total = sum(struct.unpack_from("<4I", row[i].tobytes(), 48)) + u(i, 44, "<I")
            struct.pack_into("<I", want, 56, total & M32)
            struct.pack_into("<I", want, 60, u(i, 1, "<B"))
            self.assertEqual(got[i].tobytes().hex(), bytes(want).hex(), f"thread {i}")

    def test_shuffles(self):
        k = self.kernel("shfl_ops", "SHFL.UP", "SHFL.DOWN", "SHFL.BFLY", "SHFL.IDX")
        rng = np.random.default_rng(14)
        n = 256
        v = rng.integers(0, 2 ** 32, n, dtype=np.uint32)
        mem = ke.Memory()
        pin = mem.put(v)
        out = mem.alloc(128 * n)
        launch(k, (n // 128,), (128,), struct.pack("<QQ", out, pin), mem)
        got = mem.get(out, np.uint32, 32 * n).reshape(n, 32)
        for w in range(n // 32):
            vals = v[32 * w:32 * w + 32]
            preds = np.zeros(32, np.uint32)
            for j, (mode, b, c) in enumerate(SHUFFLES):
                d, p = shfl_model(vals, vals & 31, mode, b, c)
                self.assertTrue(np.array_equal(got[32 * w:32 * w + 32, j], d), f"warp {w}: {mode} {b} {c:#x}")
                preds |= p.astype(np.uint32) << np.uint32(j)
            self.assertTrue(np.array_equal(got[32 * w:32 * w + 32, 15], preds), f"warp {w}: predicates")

    def test_control_flow(self):
        k = self.kernel("flow", "BAR.SYNC", "BRA", "ICMP.EQ", "SSY")
        rng = np.random.default_rng(15)
        n, block = 512, 128
        v = rng.integers(0, 2 ** 32, n, dtype=np.uint32)
        mem = ke.Memory()
        pin = mem.put(v)
        out = mem.alloc(16 * n)
        launch(k, (n // block,), (block,), struct.pack("<QQ", out, pin), mem)
        got = mem.get(out, np.uint32, 4 * n).reshape(n, 4)
        for i in range(n):
            x, j = 1, 0
            while j < (v[i] & 15):
                x = (x * 3 + j) & M32
                if x & 1024:
                    break
                j += 1
            branch = 0x333 if not v[i] & 16 else (0x222 if not v[i] & 32 else 0x111)
            want = [x, branch, 0, 0]
            if not v[i] & 64:
                t = i % block
                nb = i + 1
                want[2] = int(v[nb]) if t + 1 < block and not v[nb] & 64 else 0
                want[3] = 1
            self.assertEqual(list(got[i]), want, f"thread {i}, input {v[i]:#x}")

    def test_reference_kernels(self):
        ks = compile_ptx("sm37_reference.ptx")
        rng = np.random.default_rng(16)

        # gemv_q8: int8 unpack, FFMA, a loop with a ragged tail, shuffles,
        # shared memory and a barrier.
        n, blocks = 1000, 3
        w = rng.integers(0, 2 ** 32, n, dtype=np.uint32)
        x = rng.standard_normal(4 * n).astype(F32)
        mem = ke.Memory()
        out, pw, px = mem.alloc(4 * blocks), mem.put(w), mem.put(x)
        scale = F32(0.37)
        launch(ks["gemv_q8"], (blocks,), (192,), struct.pack("<QQQIf", out, pw, px, n, scale), mem)
        s8 = lambda q: q - 256 if q > 127 else q
        acc = np.zeros(192, F32)
        for t in range(192):
            sacc = F32(0)
            for r in range(t, n, 192):
                q = int(w[r]).to_bytes(4, "little")
                for wt, xv in zip((s8(q[0]), s8(q[1]), s8(q[3]), q[2]), x[4 * r:4 * r + 4]):
                    sacc = exact_fma(F32(wt), xv, sacc)
            acc[t] = sacc
        lane = np.arange(32)
        total = None
        for wp in range(6):
            vv = acc[32 * wp:32 * wp + 32].copy()
            for off in (16, 8):
                vv = vv + vv[np.where(lane + off <= 31, lane + off, lane)]
            vv = vv + vv[lane ^ 4]
            vv = vv + vv[np.where(lane >= 2, lane - 2, lane)]
            vv = vv + vv
            total = vv[0] if total is None else F32(total + vv[0])
        self.assertTrue(np.array_equal(mem.get(out, F32, blocks), np.full(blocks, F32(total * scale))))

        # ldg: every load size and cache operator.
        mem = ke.Memory()
        src = rng.integers(0, 256, 128, dtype=np.uint8)
        pin, out = mem.put(src), mem.alloc(32)
        launch(ks["ldg"], (1,), (1,), struct.pack("<QQ", out, pin), mem)
        raw = src.tobytes()
        f = lambda o: np.frombuffer(raw, F32, 1, o)[0]
        acc = f(0)
        for o in (4, 80, 84, 88, 92, 96):
            acc = F32(acc + f(o))
        q = struct.unpack_from("<Q", raw, 64)[0] & M32
        r = (struct.unpack_from("<b", raw, 8)[0] + struct.unpack_from("<h", raw, 16)[0]
             + struct.unpack_from("<H", raw, 24)[0] + raw[32]
             + sum(struct.unpack_from("<4I", raw, 48)) + q) & M32
        got = mem.get(out, np.uint8, 24).tobytes()
        want = struct.pack("<fIH", acc, r, r & 0xffff)
        self.assertEqual(got[:10], want)
        self.assertEqual(got[12:], struct.pack("<III", r, r, q))

        # misc and decode_set: approximations and contracted FP32 arithmetic
        # make an exact model impractical; they must run, and run the same
        # way twice.
        for name, params, grid, block in [
                ("misc", lambda o, i: struct.pack("<QQIf", o, i, 64, 1e-5), (1,), (64,)),
                ("decode_set", lambda o, i: struct.pack("<QQIf", o, i, 320, 0.5), (3,), (128,))]:
            results = []
            for _ in range(2):
                mem = ke.Memory()
                pin = mem.put(np.abs(rng.standard_normal(4096)).astype(F32) + F32(0.5)) \
                    if not results else mem.put(inputs)
                inputs = mem.get(pin, F32, 4096)
                out = mem.alloc(64 * 512)
                launch(ks[name], grid, block, params(out, pin), mem)
                results.append(mem.get(out, np.uint32, 16 * 512))
            self.assertTrue(np.array_equal(results[0], results[1]), name)


if __name__ == "__main__":
    unittest.main()
