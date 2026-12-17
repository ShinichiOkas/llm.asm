"""P23 prefill checks: run the assembled SM120 kernels in tests/sass_emu.py and compare
each P23 kernel with the kernels it replaces, bit for bit.

    # disassemble once (needs nvdisasm; any host), as for check_p22_prefill.py:
    objcopy -O binary -j .rodata build/kernels.o build/k.bin
    nvdisasm -b SM120 -raw build/k.bin > build/k.dis
    nm -ng --defined-only build/kernels.o | grep ' R ' > build/k.syms
    python3 tests/check_p23_prefill.py build --ref-build ref            # all checks
    python3 tests/check_p23_prefill.py build l2pol --ref-build ref      # a subset

--ref-build is a -DNO_P23 -DNO_P22_MOE_SMEM5 -DP22_MOE_DN_CFG26 build (k.bin, k.dis,
k.syms): the P22 kernels with the MoE settings P23 makes default. --gguf points at
Qwen3.5-35B-A3B-Q4_K_M.gguf for the checks on real weights.
"""
import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_p21_prefill as p21  # noqa: E402
import sass_emu as emu  # noqa: E402
from check_p20_prefill import at, load  # noqa: E402


# ---------------------------------------------------------------- Cut 1: L2 policies
LDG_LO_DESC = 0xFF << 32                     # uniform descriptor register, lo[39:32]
LDG_HI_CACHE = 0x00300030                    # .EF (bit 20 clear), .EL (bit 21), .LTC* (bits 5:4)


def kernel_slots(build):
    """{kernel: [(pc, lo, hi, text)]} from k.bin, k.dis and k.syms."""
    raw = open(os.path.join(build, "k.bin"), "rb").read()
    text = {}
    for line in open(os.path.join(build, "k.dis")):
        m = re.match(r"\s*/\*([0-9a-f]+)\*/\s*(.*?)\s*;", line)
        if m:
            text[int(m[1], 16)] = m[2]
    syms = sorted((int(f[0], 16), f[2]) for f in (ln.split() for ln in open(os.path.join(build, "k.syms")))
                  if len(f) == 3 and f[2].startswith("k_"))
    out = {}
    for (start, name), (end, _) in zip(syms, syms[1:] + [(len(raw), None)]):
        out[name] = [(pc, int.from_bytes(raw[pc:pc + 8], "little"), int.from_bytes(raw[pc + 8:pc + 16], "little"),
                      text[pc]) for pc in range(start, end, 16)]
    return out


def normalise(slots):
    """Drop UMOV and NOP, clear the LDG descriptor and cache bits, and turn branch
    targets into indices of the kept instructions."""
    kept = [s for s in slots if not re.match(r"(UMOV|NOP)\b", s[3])]
    index = {}
    k = 0
    for pc, _, _, t in slots:
        index[pc] = k
        if not re.match(r"(UMOV|NOP)\b", t):
            k += 1
    out = []
    for pc, lo, hi, t in kept:
        body = re.sub(r"^@!?U?P\w+\s+", "", t)
        if body.startswith("LDG") and "STRONG" not in body:
            lo &= ~LDG_LO_DESC
            hi &= ~LDG_HI_CACHE
        if body.startswith("BRA"):
            tgt = int(body.split()[-1], 16)
            out.append(("BRA", lo & 0xF0FF, hi & ~0x3FFFF, index.get(tgt, -1)))
        else:
            out.append((lo, hi))
    return out


def check_l2pol(k, args):
    """Cut 1 changes the instruction stream only in its LDGs' descriptor and cache
    fields and the four UMOVs at each entry: every kernel equals the reference build's
    bit for bit after dropping UMOV/NOP, clearing those fields and mapping branch
    targets to instruction indices. Every entry starts with S_INIT_L2_POLICIES, every
    plain LDG names UR8 (or UR4 with .EL on the MoE X loads)."""
    if not args.ref_build:
        print("  l2pol: needs --ref-build  FAIL")
        return False
    new, ref = kernel_slots(args.build), kernel_slots(args.ref_build)
    ok = True
    init = ["UMOV UR8, 0x0", "UMOV UR9, 0x12f00000", "UMOV UR4, 0x0", "UMOV UR5, 0x14f00000"]
    bad_entry = [n for n, s in new.items() if [x[3] for x in s[:4]] != init]
    ldgs = [x[3] for s in new.values() for x in s if re.search(r"\bLDG\.", x[3]) and "STRONG" not in x[3]]
    bad_ldg = [t for t in ldgs if not (re.search(r"\bLDG\.E\.EF[.\s].*desc\[UR8\]", t)
                                       or re.search(r"\bLDG\.E\.EL\.128 .*desc\[UR4\]", t))]
    el = sum("desc[UR4]" in t for t in ldgs)
    no256 = sum(".EF.128 " in t for t in ldgs)
    good = not bad_entry and not bad_ldg
    ok &= good
    print(f"  l2pol entries: {len(new) - len(bad_entry)}/{len(new)} start with the policy UMOVs; "
          f"{len(ldgs) - len(bad_ldg)}/{len(ldgs)} plain LDGs on desc[UR8].EF or desc[UR4].EL "
          f"({el} EL, {no256} EF.128 without LTC256B)  {'ok' if good else 'FAIL'}")
    p23_only = {"k_rmsnorm_swiglu_heads_q8_batch", "k_gemm_f16wx_hmma_router", "k_flash256_half_4w"}
    names = sorted((set(new) | set(ref)) - p23_only)
    diff = [n for n in names if n not in new or n not in ref or normalise(new[n]) != normalise(ref[n])]
    good = not diff
    ok &= good
    print(f"  l2pol {len(names)} kernels == reference outside LDG cache fields and entry UMOVs: "
          f"{len(names) - len(diff)}/{len(names)} {diff[:6]}  {'ok' if good else 'FAIL'}")
    return ok


def check_moe23(k, args):
    """The FP16X grouped MoE kernels with L2 policies (two B tiles, shmem 0x3800) ==
    the FP32 kernels bit for bit: narrow, wide, two passes, Q4_K down, four super-blocks."""
    p21.F16_SHMEM = 0x3800
    return p21.check_moe16(k, args)


# ---------------------------------------------------------------- Cut 2: norm + Q8_0
def check_rms23(k, args):
    """k_rmsnorm_swiglu_heads_q8_batch == k_rmsnorm_swiglu_heads + k_quant_q8_batch bit
    for bit: snorm, the Q8_0 bytes and the block scales, on blk.<ssm-layer>.ssm_norm.weight
    (real with --gguf), 32 heads; a full 128-row batch and one with batch_B = 123, whose
    rows 123..127 must pack zeros as the quantizer pads them."""
    rng = np.random.default_rng(2302)
    if args.gguf:
        from check_p20_prefill import gguf_tensor
        w = gguf_tensor(args.gguf, "blk.%d.ssm_norm.weight" % args.ssm_layer).ravel()
        src = f"blk.{args.ssm_layer}.ssm_norm.weight"
    else:
        w = rng.uniform(0.2, 2.0, 128).astype(np.float32)
        src = "synthetic"
    assert w.shape == (128,)
    ok = True
    hv, T = 32, 128
    vw = hv * 128
    for batch_b in (T, 123):
        sout = (rng.standard_normal((T, vw)) * rng.uniform(0.01, 3.0, (T, 1))).astype(np.float32)
        sout[7, 5 * 128:6 * 128] = 0.0             # an all-zero head: rsqrt(eps), zero block
        sz = (rng.standard_normal((T, vw)) * 2).astype(np.float32)
        res = {}
        for fused in (False, True):
            mem = emu.Memory()

            def buf(a):
                va = mem.alloc(a.nbytes + 64)
                mem.put(va, np.ascontiguousarray(a))
                return va
            sv, wv, zv = buf(sout), buf(w), buf(sz)
            nv = buf(np.full((T, vw), np.nan, np.float32))
            qv = buf(np.full(T * vw, 0x5a, np.uint8))
            scv = buf(np.full(T * vw // 32, np.nan, np.float32))
            st = buf(np.array([0, 0, 0, 0, batch_b, 0, 0, 0], np.uint32))
            p = {0x00: ("q", sv), 0x08: ("q", wv), 0x10: ("q", zv), 0x18: ("q", nv), 0x20: ("i", vw),
                 0x24: ("f", 1e-6)}
            if fused:
                p.update({0x28: ("q", qv), 0x30: ("q", scv), 0x38: ("q", st + 8)})
                k.launch("k_rmsnorm_swiglu_heads_q8_batch", (hv, T), 128, at(p), mem, shmem=0x400, regs=35)
            else:
                k.launch("k_rmsnorm_swiglu_heads", (hv, T), 128, at(p), mem, shmem=0x400, regs=31)
                k.launch("k_quant_q8_batch", (T,), 256,
                         at({0x00: ("q", qv), 0x08: ("q", scv), 0x10: ("q", nv), 0x18: ("q", st + 8),
                             0x20: ("i", vw)}), mem, shmem=0x400, regs=31)
            res[fused] = (mem.get(nv, np.uint32, T * vw), mem.get(qv, np.uint8, T * vw),
                          mem.get(scv, np.uint32, T * vw // 32))
        same = [np.array_equal(a, b) for a, b in zip(res[False], res[True])]
        pad = not res[True][1].reshape(T, vw)[batch_b:].any() and not res[True][2].reshape(T, -1)[batch_b:].any()
        good = all(same) and pad
        ok &= good
        print(f"  rms23 {src} heads={hv} T={T} batch_B={batch_b}: snorm {same[0]} q8 {same[1]} scales {same[2]} "
              f"padding zero {pad}  {'ok' if good else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- Cut 3: router, no split-K
def check_router23(k, args):
    """k_gemm_f16wx_hmma_router == k_gemm_f16wx_hmma_sk (split-K 4 at k_slice 512, 8 at
    256) for sroute and == k_gemv_f32_4w for ssroute, bit for bit, on blk.<layer>.
    ffn_gate_inp.weight (FP16 copy, round to nearest even as router_f16_weights) and
    ffn_gate_inp_shexp.weight (real with --gguf), B = 64 (two token tiles)."""
    rng = np.random.default_rng(2303)
    B, M, K = 64, 256, 2048
    if args.gguf:
        from check_p20_prefill import gguf_tensor
        W = gguf_tensor(args.gguf, "blk.%d.ffn_gate_inp.weight" % args.layer)
        w1 = gguf_tensor(args.gguf, "blk.%d.ffn_gate_inp_shexp.weight" % args.layer).ravel()
        src = f"blk.{args.layer}.ffn_gate_inp(_shexp).weight"
    else:
        W = (rng.standard_normal((M, K)) * 0.02).astype(np.float32)
        w1 = (rng.standard_normal(K) * 0.02).astype(np.float32)
        src = "synthetic"
    assert W.shape == (M, K) and w1.shape == (K,)
    X = (rng.standard_normal((B, K)) * rng.uniform(0.3, 3.0, (1, K))).astype(np.float32)
    mem = emu.Memory()

    def buf(a):
        va = mem.alloc(a.nbytes + 64)
        mem.put(va, np.ascontiguousarray(a))
        return va
    w16, x16, xv, w1v = buf(p21.f16(W)), buf(p21.f16(X)), buf(X), buf(w1)
    part, ctr = mem.alloc(8 << 20), mem.alloc(16384)
    mem.put(ctr, np.zeros(4096, np.uint32))
    # ssroute: k_gemv_f32_4w with w1 as a one-row w0
    g_ref = buf(np.full(B, np.nan, np.float32))
    k.launch("k_gemv_f32_4w", (1, B), 128, at({0x00: ("q", w1v), 0x08: ("q", xv), 0x10: ("q", g_ref), 0x18: ("i", 1),
                                              0x1c: ("i", K), 0x20: ("i", 4 * K)}), mem, shmem=0x400, regs=47)
    g_ref = mem.get(g_ref, np.uint32, B)
    ok = True
    for sk in (4, 8):
        y_ref = buf(np.full((B, M), np.nan, np.float32))
        p = {0x00: ("q", y_ref), 0x08: ("q", w16), 0x10: ("q", x16), 0x18: ("q", 0), 0x20: ("i", M),
             0x24: ("i", K), 0x28: ("i", 2 * K), 0x2c: ("i", 0), 0x30: ("i", B), 0x38: ("i", K // sk),
             0x3c: ("i", sk - 1), 0x40: ("q", part), 0x48: ("q", ctr)}
        k.launch("k_gemm_f16wx_hmma_sk", (M // 64, (B + 63) // 64, sk), 128, at(p), mem, shmem=0x4000)
        y = buf(np.full((B, M), np.nan, np.float32))
        g = buf(np.full(B, np.nan, np.float32))
        p = {0x00: ("q", y), 0x08: ("q", w16), 0x10: ("q", x16), 0x18: ("q", w1v), 0x20: ("q", xv),
             0x28: ("q", g), 0x30: ("i", K // sk)}
        k.launch("k_gemm_f16wx_hmma_router", (M // 32 + 1, B // 32), 128, at(p), mem, shmem=0x10000, regs=127)
        yr, yn = mem.get(y_ref, np.uint32, B * M), mem.get(y, np.uint32, B * M)
        gn = mem.get(g, np.uint32, B)
        same_y, same_g = np.array_equal(yr, yn), np.array_equal(g_ref, gn)
        ref64 = p21.f16(X).astype(np.float64) @ p21.f16(W).astype(np.float64).T
        err = float(np.max(np.abs(yn.view(np.float32).reshape(B, M) - ref64)) / np.max(np.abs(ref64)))
        good = same_y and same_g and err < 1e-5
        ok &= good
        print(f"  router23 {src} B={B} k_slice={K // sk}: sroute == split-K {sk} {same_y}  ssroute == "
              f"k_gemv_f32_4w {same_g}  rel err {err:.2g}  {'ok' if good else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- Cut 4: flash, 4 warps
def check_flash23(k, args):
    """k_flash256_half_4w == k_flash256_half (and k_flash256_half_pf) bit for bit: one
    to five 16-query tiles (warps past B, a partial second CTA), positions 0..96, GQA 4
    and the 35B's 16 query / 2 KV heads. The K and V caches end on an unmapped page, so
    a load past the CTA's last tile faults in the emulator."""
    rng = np.random.default_rng(2304)
    ok = True
    cases = [(16, 0, 4, 1), (48, 16, 4, 1), (64, 96, 4, 1), (80, 32, 4, 1), (32, 0, 16, 2)]
    for B, P, nhead, nkv in cases:
        shift = (nhead // nkv).bit_length() - 1
        qwidth, kvwidth = nhead * 512, nkv * 256
        keys = P + B
        r = np.random.default_rng(B * 1000 + P + nhead)
        q = (r.standard_normal((B, 3 * qwidth)) * 0.5).astype(np.float32)
        kc = (r.standard_normal((keys, kvwidth)) * 0.5).astype(np.float16)
        vc = r.standard_normal((keys, kvwidth)).astype(np.float16)
        outs = {}
        for name, block, gy, shmem, regs in (("k_flash256_half", 32, (B + 15) // 16, 2048, 191),
                                             ("k_flash256_half_pf", 32, (B + 15) // 16, 2048, 223),
                                             ("k_flash256_half_4w", 128, (B + 63) // 64, 0x6800, 223)):
            mem = emu.Memory()

            def buf(arr):
                arr = np.ascontiguousarray(arr)
                va = mem.alloc(arr.nbytes + 64)
                mem.put(va, arr)
                return va

            def tail_buf(arr):
                # the buffer ends exactly at a page end; the next page is never written
                arr = np.ascontiguousarray(arr)
                pages = -(-arr.nbytes // emu.Memory.PAGE)
                base = mem.alloc((pages + 2) * emu.Memory.PAGE, align=emu.Memory.PAGE)
                va = base + pages * emu.Memory.PAGE - arr.nbytes
                mem.put(va, arr)
                return va
            qv, gv = buf(q), buf(q[:, ::-1].copy())
            kv, vv = tail_buf(kc), tail_buf(vc)
            out = buf(np.full((B, 3 * qwidth), np.nan, np.float32))
            st = buf(np.zeros(16, np.uint32))
            p = at({0x00: ("q", qv), 0x08: ("q", kv), 0x10: ("q", vv), 0x18: ("q", gv), 0x20: ("q", out),
                    0x28: ("q", st), 0x30: ("i", nhead), 0x34: ("i", nkv), 0x38: ("i", shift),
                    0x3c: ("f", 1.0 / 16.0), 0x40: ("i", B), 0x44: ("i", qwidth), 0x48: ("i", kvwidth),
                    0x4c: ("i", P)})
            k.launch(name, (nhead, gy, 4), block, p, mem, shmem=shmem, regs=regs)
            outs[name] = mem.get(out, np.uint32, B * 3 * qwidth)
        a = outs["k_flash256_half"]
        written = int((a != np.array([0x7fc00000], np.uint32)[0]).sum())
        same = np.array_equal(a, outs["k_flash256_half_4w"])
        same_pf = np.array_equal(outs["k_flash256_half_pf"], outs["k_flash256_half_4w"])
        good = same and same_pf and written > 0
        ok &= good
        print(f"  flash23 B={B} position={P} heads {nhead}/{nkv}: 4w == k_flash256_half {same}, == pf {same_pf} "
              f"({written} values written)  {'ok' if good else 'FAIL'}")
    return ok


CHECKS = {"l2pol": check_l2pol, "moe23": check_moe23, "rms23": check_rms23, "router23": check_router23,
          "flash23": check_flash23}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build")
    ap.add_argument("checks", nargs="*")
    ap.add_argument("--ref-build", help="disassembled -DNO_P23 -DNO_P22_MOE_SMEM5 -DP22_MOE_DN_CFG26 build")
    ap.add_argument("--gguf", help="Qwen3.5-35B-A3B-Q4_K_M.gguf for the checks on real weights")
    ap.add_argument("--ssm-layer", type=int, default=0, help="DeltaNet layer for the norm check")
    ap.add_argument("--layer", type=int, default=3, help="layer for the router and attention checks")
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
