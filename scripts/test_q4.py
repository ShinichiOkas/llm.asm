#!/usr/bin/env python3
"""Unit test for the Q4_0 and Q4_K assembly kernels (build/test_q4) against NumPy.

For several (M, K) shapes (including K % 128 == 64 tails and odd row splits):
  - quantize_x_q8_0 codes/scales must match a NumPy emulation exactly,
  - matmul_q4_0_range must match the exact integer-dot reference to float
    rounding (rel err < 1e-5), and agree bit-for-bit across row partitions,
  - dequant_row_q4_0 must match scripts/export_weights.dequantize_q4_0_rows
    exactly,
  - and the result is compared to the FP32 x . W (dequantized) product to show
    the activation-quantization error is what it is for Q8_0.
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew  # noqa: E402


def quant_x_ref(x):
    K = x.size
    b = x.reshape(K // 32, 32).astype(np.float32)
    amax = np.max(np.abs(b), axis=1).astype(np.float32)
    xs = (amax * np.float32(0.007874015748031496)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.rint((b * inv[:, None]).astype(np.float32))  # cvtps2dq: round half to even
    q = np.clip(q, -127, 127).astype(np.int8)
    return q.reshape(K), xs


def run_case(cmd, M, K, split, rng, wtype=1, scale=0.02, *, avx1=False, zero_x_block=False):
    w = (rng.standard_normal((M, K)) * scale).astype(np.float32)
    w[:, rng.integers(0, K, 3)] *= 10  # a few outlier columns
    x = rng.standard_normal(K).astype(np.float32)
    x[rng.integers(0, K, 4)] *= 20
    if zero_x_block:
        x[:32] = 0
    if wtype == 1:
        wb = ew.quantize_matrix_q4_0_row_split(w)
    else:
        wb = ew.quantize_matrix_q4k_row_split(w)
    inp = struct.pack("<QQQQ", M, K, split, wtype) + x.tobytes() + wb
    r = subprocess.run(cmd, input=inp, capture_output=True, check=True, timeout=30)
    o = r.stdout
    n = 0

    def take(nbytes):
        nonlocal n
        v = o[n : n + nbytes]
        n += nbytes
        return v

    out1 = np.frombuffer(take(4 * M), np.float32)
    out2 = np.frombuffer(take(4 * M), np.float32)
    xs = np.frombuffer(take(K // 8), np.float32)
    xsum = np.frombuffer(take(K // 8), np.float32) if not avx1 else None
    xq = np.frombuffer(take(K), np.int8)
    dq = np.frombuffer(take(4 * M * K), np.float32).reshape(M, K) if wtype == 1 else None
    assert n == len(o), f"output size {len(o)} != {n}"

    xq_ref, xs_ref = quant_x_ref(x)
    ok_xq = np.array_equal(xq, xq_ref) and np.array_equal(xs, xs_ref)
    if xsum is not None:
        xsum_ref = xs_ref * xq_ref.reshape(K // 32, 32).sum(axis=1).astype(np.float32)
        ok_xq = ok_xq and np.array_equal(xsum, xsum_ref)
    if wtype == 1:
        dq_ref = ew.dequantize_q4_0_rows(wb, M, K)
        ok_dq = np.array_equal(dq, dq_ref)
        # exact integer reference: sum_b d_w[b] * xs[b] * sum_j q_w * q_x
        a = np.frombuffer(wb, np.uint8).reshape(M, K // 2 + K // 16)
        d = a[:, K // 2 :].copy().view("<f2").astype(np.float64).reshape(M, K // 32)
        qw = np.rint(dq_ref.astype(np.float64) / np.where(d == 0, 1, d).repeat(32, axis=1)).reshape(M, K // 32, 32)
        idot = np.einsum("mbj,bj->mb", qw, xq_ref.reshape(K // 32, 32).astype(np.float64))
        ref = np.sum(d * xs_ref.astype(np.float64)[None, :] * idot, axis=1)
    else:
        ok_dq = True  # no asm dequant for Q4_K (not used for the embedding)
        dq_ref = ew.dequantize_q4k_rows(wb, M, K)
        # dequantized weights x dequantized activations (exact up to fp rounding)
        xd = (xq_ref.reshape(K // 32, 32).astype(np.float64) * xs_ref.astype(np.float64)[:, None]).reshape(K)
        ref = dq_ref.astype(np.float64) @ xd
    rel = np.max(np.abs(out1 - ref)) / (np.max(np.abs(ref)) + 1e-30)
    ok_mm = rel < 1e-5
    ok_split = np.array_equal(out1.view(np.uint32), out2.view(np.uint32))
    fp = dq_ref.astype(np.float64) @ x.astype(np.float64)
    act_err = np.max(np.abs(out1 - fp)) / (np.max(np.abs(fp)) + 1e-30)
    w_err = np.sqrt(np.mean((dq_ref - w) ** 2) / np.mean(w ** 2))
    ok = ok_xq and ok_dq and ok_mm and ok_split
    print(f"[{'PASS' if ok else 'FAIL'}] {'Q4_0' if wtype == 1 else 'Q4_K'} M={M:5d} K={K:5d} split={split:4d}  xq/xs exact={ok_xq}  dequant exact={ok_dq}  "
          f"matmul rel_err={rel:.2e}  split bit-exact={ok_split}  "
          f"(vs fp32 act: {act_err:.2e}, Q4 weight rel-rmse {w_err:.4f})")
    return ok


def check_block_cancellation(cmd):
    K = 192
    x = np.ones(K, dtype=np.float32)
    rows = []
    for block in (0, 5):  # one block in the four-block loop, one in the tail
        packed = bytearray(b"\x88" * (K // 2))
        shift = 4 * (block % 2)
        for col, code in ((0, -8), (4, 2), (8, 6)):
            packed[32 * (block // 2) + col] ^= ((code + 8) ^ 8) << shift
        scales = [0.0] * (K // 32)
        scales[block] = 0.3
        rows.append(bytes(packed) + struct.pack(f"<{K // 32}e", *scales))
    inp = struct.pack("<QQQQ", 2, K, 1, 1) + x.tobytes() + b"".join(rows)
    out = subprocess.run(cmd, input=inp, capture_output=True, check=True, timeout=30).stdout
    dots = struct.unpack_from("<4f", out)  # full and split ranges
    # The three products cancel exactly as integers before scaling by 0.3 in fp16.
    # Scaling each group of four products first leaves a nonzero fp32 residual.
    ok = all(dot == 0.0 for dot in dots)
    print(f"[{'PASS' if ok else 'FAIL'}] Q4_0 exact block cancellation (body and tail): {dots}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/test_q4")
    ap.add_argument("--avx1", action="store_true", help="test the AVX1 build (Q4_0 only)")
    ap.add_argument("--sse2", action="store_true", help="test the SSE2 build (Q4_0 only)")
    ap.add_argument("--runner", default="", help="command prefix, e.g. 'qemu-x86_64 -cpu SandyBridge'")
    a = ap.parse_args()
    cmd = [*shlex.split(a.runner), a.bin]
    a.avx1 = a.avx1 or a.sse2  # same output format: Q4_0 only, no xsum
    rng = np.random.default_rng(1234)
    cases = [(8, 64, 3), (7, 192, 5), (33, 1024, 17), (64, 2048, 1), (61, 3072, 30), (16, 6144, 9), (5, 9728, 2), (3, 16384, 1)]
    ok = all([run_case(cmd, M, K, s, rng, avx1=a.avx1) for M, K, s in cases])
    if not a.avx1:
        cases_k = [(8, 256, 3), (33, 1024, 17), (64, 2048, 1), (61, 3072, 30), (16, 6144, 9), (5, 9728, 2), (3, 16384, 1)]
        ok = all([run_case(cmd, M, K, s, rng, 2) for M, K, s in cases_k]) and ok
    # The fp16 weight scales in this case are subnormal; the first x block is zero.
    ok = run_case(cmd, 3, 64, 1, rng, scale=2**-20, avx1=a.avx1, zero_x_block=True) and ok
    ok = check_block_cancellation(cmd) and ok
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
