"""P21 prefill checks: run the assembled SM120 kernels in tests/sass_emu.py and compare
each P21 kernel with the kernel it replaces, bit for bit where the arithmetic allows it.

    # disassemble once (needs nvdisasm; any host), as for check_p20_prefill.py:
    objcopy -O binary -j .rodata build/kernels.o build/k.bin
    nvdisasm -b SM120 -raw build/k.bin > build/k.dis
    nm -ng --defined-only build/kernels.o | grep ' R ' > build/k.syms
    python3 tests/check_p21_prefill.py build            # all checks
    python3 tests/check_p21_prefill.py build moe16      # a subset
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass_emu as emu  # noqa: E402
import sim_moe_hmma_sm120 as sim  # noqa: E402
from check_p20_prefill import at, gguf_tensor, load  # noqa: E402

F16_REGS = 77          # k_moe_grouped_*_f16: R0..R77 (k_regs = 78)
F16_SHMEM = 0x3800


def f16(a):
    """FP32 -> FP16, round to nearest even (F2FP.F16.F32)."""
    return np.asarray(a, np.float32).astype(np.float16)


# ---------------------------------------------------------------- MoE FP16X
def moe16_case(k, counts, rng, q5_down=True, ff=64, dim=512, topk=2):
    """FP32 Gate/Up + Down kernels on FP32 X vs the FP16X kernels on F2FP(X).
    Returns (Y16 == F2FP(Y32), moe_out16 == moe_out32) as bit-equality flags plus
    the count of compared values."""
    experts = len(counts)
    expert_of_slot = np.concatenate([np.full(c, e) for e, c in enumerate(counts)]).astype(int)
    rng.shuffle(expert_of_slot)
    total = len(expert_of_slot)
    B = total // topk
    cnt, off, sorted_slot, table = sim.bucket(expert_of_slot, experts)
    sorted_tok = sorted_slot // topk
    sorted_prob = rng.uniform(0.0, 1.0, total).astype(np.float32)
    mem = emu.Memory()

    def buf(arr):
        arr = np.ascontiguousarray(arr)
        va = mem.alloc(arr.nbytes + 64)
        mem.put(va, arr)
        return va

    desc = np.array(table, np.uint32).reshape(-1, 4)
    exp_off = buf(np.concatenate([np.zeros(512, np.uint32), desc.ravel()]))
    exp_cnt = buf(cnt.astype(np.uint32))
    tok_va = buf(sorted_tok.astype(np.uint32))
    slot_va = buf(sorted_slot.astype(np.uint32))
    prob_va = buf(sorted_prob)
    # Real-valued X (not FP16-exact), so the F2FP rounding is exercised; small enough
    # that Y stays inside the FP16 range (both paths overflow alike past it).
    X = (rng.standard_normal((B, dim)) * 0.25).astype(np.float32)
    Wg = sim.make_blocks(rng, experts * ff, dim, False)
    Wu = sim.make_blocks(rng, experts * ff, dim, False)
    wg, wu = buf(Wg), buf(Wu)
    row = Wg.shape[1]
    ys = {}
    for f16x in (False, True):
        xv = buf(f16(X) if f16x else X)
        y = buf(np.full((total, ff), np.nan, np.float16 if f16x else np.float32))
        p = at({0x00: ("q", y), 0x08: ("q", wg), 0x10: ("q", xv), 0x18: ("q", wu),
                0x20: ("q", exp_cnt), 0x28: ("q", exp_off), 0x30: ("q", tok_va),
                0x38: ("i", ff), 0x3c: ("i", dim), 0x40: ("i", row)})
        name = "k_moe_grouped_q4k_hmma_sm120" + ("_f16" if f16x else "")
        k.launch(name, (ff // 32, len(table), 1), 128, p, mem,
                 shmem=F16_SHMEM if f16x else 0x3000, regs=F16_REGS if f16x else 255)
        ys[f16x] = mem.get(y, np.float16 if f16x else np.float32, total * ff).reshape(total, ff)
    gu_same = np.array_equal(f16(ys[False]).view(np.uint16), ys[True].view(np.uint16))
    gu_finite = bool(np.isfinite(ys[True]).all())
    if not (gu_same and gu_finite):
        bad = f16(ys[False]).view(np.uint16) != ys[True].view(np.uint16)
        print(f"    GU: {int(bad.sum())} differ, {int((~np.isfinite(ys[True])).sum())} non-finite, "
              f"first {np.argwhere(bad)[:4].tolist()}")
    # Down on the Gate/Up output: FP32 sup into the FP32 kernel, its FP16 copy into _f16.
    sup32 = ys[False]
    Wd = sim.make_blocks(rng, experts * dim, 512, q5_down)        # two super-blocks
    kd = Wd.shape[1] // (sim.Q5K_BYTES if q5_down else sim.Q4K_BYTES) * 256
    if kd != ff:
        sup32 = np.concatenate([sup32, (rng.standard_normal((total, kd - ff)) * 0.5).astype(np.float32)], 1)
    wd = buf(Wd)
    outs = {}
    for f16x in (False, True):
        sv = buf(f16(sup32) if f16x else sup32)
        y = buf(np.full((total, dim), np.nan, np.float32))
        p = at({0x00: ("q", y), 0x08: ("q", wd), 0x10: ("q", sv), 0x18: ("q", slot_va),
                0x20: ("q", exp_cnt), 0x28: ("q", exp_off), 0x30: ("q", prob_va),
                0x38: ("i", dim), 0x3c: ("i", kd), 0x40: ("i", Wd.shape[1])})
        base = "k_moe_grouped_q5k_hmma_sm120" if q5_down else "k_moe_grouped_q4k_down_hmma_sm120"
        k.launch(base + ("_f16" if f16x else ""), (dim // 64, len(table), 1), 128, p, mem,
                 shmem=F16_SHMEM if f16x else 0x3000, regs=F16_REGS if f16x else 255)
        outs[f16x] = mem.get(y, np.float32, total * dim).reshape(total, dim)
    dn_same = np.array_equal(outs[False].view(np.uint32), outs[True].view(np.uint32))
    dn_finite = bool(np.isfinite(outs[True]).all())
    if not (dn_same and dn_finite):
        bad = outs[False].view(np.uint32) != outs[True].view(np.uint32)
        print(f"    Down: {int(bad.sum())} differ, {int((~np.isfinite(outs[True])).sum())} non-finite, "
              f"first {np.argwhere(bad)[:4].tolist()}")
    return gu_same and gu_finite, dn_same and dn_finite, total * ff, total * dim


def check_moe16(k, args):
    rng = np.random.default_rng(2101)
    ok = True
    # ff = 256 so the Down GEMM's K is one Q5_K/Q4_K super-block of the Gate/Up output.
    cases = [("cnt <= 16 (narrow)", [1, 7, 16, 0], True, 512),
             ("17 <= cnt <= 32", [17, 24, 32, 3], True, 512),
             ("cnt > 32 (two passes)", [33, 64, 5, 2], True, 512),
             ("Q4_K down", [40, 9, 30, 1], False, 512),
             ("K = 1024 (4 super-blocks)", [6, 20], True, 1024)]
    for name, counts, q5, dim in cases:
        t0 = time.time()
        gu, dn, ngu, ndn = moe16_case(k, counts, rng, q5_down=q5, ff=256, dim=dim)
        good = gu and dn
        ok &= good
        print(f"  moe16 {name:26s} Y16 == F2FP(Y32) {gu} ({ngu})  {'Q5_K' if q5 else 'Q4_K'} down "
              f"out16 == out32 {dn} ({ndn})  {'ok' if good else 'FAIL'} ({time.time() - t0:.1f}s)")
    return ok


# ---------------------------------------------------------------- RMSNorm FP16 copy
def check_rms16(k, args):
    """k_rmsnorm_quant_q8_batch with x16_va: y, q8, scales as without it, and the copy
    == F2FP(y) bit for bit; x16_va = 0 writes nothing."""
    rng = np.random.default_rng(2102)
    ok = True
    dim = 2048
    for B in (16, 37):
        bpad = (B + 127) & ~127
        x = (rng.standard_normal((B, dim)) * rng.uniform(0.1, 30.0, (B, 1))).astype(np.float32)
        x[5, 100] = 1e4
        w = rng.uniform(-2.0, 2.0, dim).astype(np.float32)
        out = {}
        for with16 in (False, True):
            mem = emu.Memory()
            xv, wv = mem.alloc(x.nbytes), mem.alloc(w.nbytes)
            mem.put(xv, x)
            mem.put(wv, w)
            yv = mem.alloc(x.nbytes)
            qv, sv = mem.alloc(bpad * dim), mem.alloc(bpad * dim // 8)
            st = mem.alloc(64)
            mem.put(st, np.array([0, 0, 0, 0, B, 0, 0, 0], np.uint32))
            x16 = mem.alloc(bpad * dim * 2 + 64)
            mem.put(x16, np.full(bpad * dim, 0x7E00, np.uint16))       # NaN canary
            p = {0x00: ("q", xv), 0x08: ("q", wv), 0x10: ("q", yv), 0x18: ("i", dim),
                 0x1c: ("f", 1e-6), 0x20: ("f", 1.0 / dim), 0x28: ("q", qv), 0x30: ("q", sv),
                 0x38: ("q", st), 0x40: ("q", x16 if with16 else 0)}
            k.launch("k_rmsnorm_quant_q8_batch", (bpad,), 256, at(p), mem, shmem=0x400, regs=57)
            out[with16] = (mem.get(yv, np.uint32, B * dim), mem.get(qv, np.uint8, bpad * dim),
                           mem.get(sv, np.uint32, bpad * dim // 32), mem.get(x16, np.uint16, bpad * dim))
        same = all(np.array_equal(a, b) for a, b in zip(out[False][:3], out[True][:3]))
        y = out[True][0].view(np.float32).reshape(B, dim)
        copy = np.array_equal(out[True][3][:B * dim], f16(y).view(np.uint16).ravel())
        untouched = bool((out[True][3][B * dim:] == 0x7E00).all() and (out[False][3] == 0x7E00).all())
        good = same and copy and untouched
        ok &= good
        print(f"  rms16 B={B:3d}: y/q8/scale unchanged {same}  x16 == F2FP(y) {copy}  "
              f"no stray writes {untouched}  {'ok' if good else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- router FP16 X
def check_router16(k, args):
    """k_gemm_f16wx_hmma_sk on F2FP(X) == k_gemm_f16w_hmma_sk on X bit for bit (split-K
    8 and 4); real ffn_gate_inp.weight with --gguf, else synthetic."""
    rng = np.random.default_rng(2103)
    B = 80                                   # two B tiles, the second partial
    if args.gguf:
        W = gguf_tensor(args.gguf, "blk.%d.ffn_gate_inp.weight" % args.router_layer)
        src = f"blk.{args.router_layer}.ffn_gate_inp.weight"
    else:
        W = (rng.standard_normal((256, 2048)) * 0.02).astype(np.float32)
        src = "synthetic"
    M, K = W.shape
    X = (rng.standard_normal((B, K)) * rng.uniform(0.3, 3.0, (1, K))).astype(np.float32)
    mem = emu.Memory()

    def buf(a):
        va = mem.alloc(a.nbytes + 64)
        mem.put(va, np.ascontiguousarray(a))
        return va
    w16, xv, x16 = buf(f16(W)), buf(X), buf(f16(X))
    part, ctr = mem.alloc(8 << 20), mem.alloc(16384)
    mem.put(ctr, np.zeros(4096, np.uint32))
    ok = True
    for sk in (8, 4):
        ys = {}
        for name, x in (("k_gemm_f16w_hmma_sk", xv), ("k_gemm_f16wx_hmma_sk", x16)):
            y = buf(np.full((B, M), np.nan, np.float32))
            p = {0x00: ("q", y), 0x08: ("q", w16), 0x10: ("q", x), 0x18: ("q", 0), 0x20: ("i", M),
                 0x24: ("i", K), 0x28: ("i", 2 * K), 0x2c: ("i", 0), 0x30: ("i", B), 0x38: ("i", K // sk),
                 0x3c: ("i", sk - 1), 0x40: ("q", part), 0x48: ("q", ctr)}
            k.launch(name, (M // 64, (B + 63) // 64, sk), 128, at(p), mem, shmem=0x4000)
            ys[name] = mem.get(y, np.float32, B * M).reshape(B, M)
        same = np.array_equal(ys["k_gemm_f16w_hmma_sk"].view(np.uint32), ys["k_gemm_f16wx_hmma_sk"].view(np.uint32))
        finite = bool(np.isfinite(ys["k_gemm_f16wx_hmma_sk"]).all())
        good = same and finite
        ok &= good
        print(f"  router16 {src} [{M}x{K}] B={B} split-K {sk}: Y f16wx == f16w {same}  finite {finite}  "
              f"{'ok' if good else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- multi-segment IMMA
def check_multi(k, args):
    """k_gemm_imma_64x128_multi_q8_0 over 2 and 3 segments == k_gemm_imma_64x128_q8_0
    on each segment alone, bit for bit (a partial last B tile included)."""
    from check_p20_prefill import Rig, planar
    rng = np.random.default_rng(2104)
    ok = True
    for B, Ms in ((200, (256, 128)), (136, (128, 192, 64))):
        K = 512
        rig = Rig(k, B, K, rng)
        ws = [planar(rng, M, K) for M in Ms]
        wv = [rig.buf(w) for w in ws]
        row = ws[0].shape[1]
        alone, multi = [], []
        for w, M in zip(wv, Ms):
            y = rig.buf(np.full((B, M), np.nan, np.float32))
            p = {0x00: ("q", y), 0x08: ("q", w), 0x10: ("q", rig.q), 0x18: ("q", rig.sc), 0x20: ("q", rig.st),
                 0x28: ("i", M), 0x2c: ("i", K), 0x30: ("i", row), 0x34: ("i", 0)}
            k.launch("k_gemm_imma_64x128_q8_0", ((B + 127) // 128, M // 64), 256, at(p), rig.mem, shmem=0x7800)
            alone.append(rig.mem.get(y, np.uint32, B * M))
        ys = [rig.buf(np.full((B, M), np.nan, np.float32)) for M in Ms]
        tiles = np.cumsum([0] + [M // 64 for M in Ms])
        t2 = tiles[2] if len(Ms) == 3 else tiles[-1]
        p = {0x00: ("q", ys[0]), 0x08: ("q", wv[0]), 0x10: ("q", rig.q), 0x18: ("q", rig.sc), 0x20: ("q", rig.st),
             0x28: ("i", Ms[0]), 0x2c: ("i", K), 0x30: ("i", row), 0x34: ("i", 0),
             0x38: ("i", int(tiles[1])), 0x3c: ("i", int(t2)),
             0x40: ("q", ys[1]), 0x48: ("q", wv[1]), 0x50: ("i", Ms[1])}
        if len(Ms) == 3:
            p.update({0x58: ("q", ys[2]), 0x60: ("q", wv[2]), 0x68: ("i", Ms[2])})
        k.launch("k_gemm_imma_64x128_multi_q8_0", ((B + 127) // 128, int(tiles[-1])), 256, at(p), rig.mem,
                 shmem=0x7800, regs=125)
        multi = [rig.mem.get(y, np.uint32, B * M) for y, M in zip(ys, Ms)]
        same = [np.array_equal(a, b) for a, b in zip(alone, multi)]
        errs = [rig.rel_err(y, w) for y, w in zip(ys, ws)]
        good = all(same) and max(errs) < 1e-6
        ok &= good
        print(f"  multi B={B} K={K} M={Ms}: per-segment Y == 64x128 alone {same}  rel err {max(errs):.2g}  "
              f"{'ok' if good else 'FAIL'}")
    return ok


CHECKS = {"moe16": check_moe16, "rms16": check_rms16, "router16": check_router16, "multi": check_multi}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build")
    ap.add_argument("checks", nargs="*")
    ap.add_argument("--gguf", help="Qwen3.5-35B-A3B GGUF for the router check")
    ap.add_argument("--router-layer", type=int, default=0)
    args = ap.parse_args()
    k = load(args.build)
    ok = True
    for name in args.checks or list(CHECKS):
        print(name)
        ok &= CHECKS[name](k, args)
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
