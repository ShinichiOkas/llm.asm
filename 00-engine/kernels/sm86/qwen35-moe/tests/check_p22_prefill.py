"""P22 prefill checks: run the assembled SM120 kernels in tests/sass_emu.py and compare
each P22 kernel with the kernel it replaces, bit for bit where the arithmetic allows it.

    # disassemble once (needs nvdisasm; any host), as for check_p21_prefill.py:
    objcopy -O binary -j .rodata build/kernels.o build/k.bin
    nvdisasm -b SM120 -raw build/k.bin > build/k.dis
    nm -ng --defined-only build/kernels.o | grep ' R ' > build/k.syms
    python3 tests/check_p22_prefill.py build            # all checks
    python3 tests/check_p22_prefill.py build moe22      # a subset
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_p21_prefill as p21  # noqa: E402
from check_p20_prefill import Rig, at, load, planar  # noqa: E402

P22_MOE_SHMEM = 0x2880     # two A stages, one B tile, the 16-byte CTA record


# ---------------------------------------------------------------- MoE SMEM5 + SCALE
def check_moe22(k, args):
    """The FP16X grouped MoE kernels (one B tile, CTA record, MZ_SCALE_NIB) against the
    FP32 kernels bit for bit, in exactly P22_MOE_SHMEM bytes of shared memory and under
    the R77 ceiling: narrow, wide, two passes, Q4_K down, four super-blocks."""
    p21.F16_SHMEM = P22_MOE_SHMEM
    return p21.check_moe16(k, args)


# ---------------------------------------------------------------- shared down / split-K
NEG_LOG2E = np.array([0xbfb8aa3b], np.uint32).view(np.float32)[0]


def sigmoid_emu(s):
    """sigmoid as the reduce issues it: FMUL by -log2 e, MUFU.EX2, FADD 1, MUFU.RCP."""
    t = (s.astype(np.float64) * np.float64(NEG_LOG2E)).astype(np.float32)
    e = np.exp2(t.astype(np.float64)).astype(np.float32)
    e1 = (e.astype(np.float64) + 1.0).astype(np.float32)
    return (1.0 / e1.astype(np.float64)).astype(np.float32)


def sk_launch(k, rig, name, w_va, M, row, y_va, flags, scale_va, splits, iters):
    p = {0x00: ("q", y_va), 0x08: ("q", w_va), 0x10: ("q", rig.q), 0x18: ("q", rig.sc),
         0x20: ("q", rig.st), 0x28: ("i", M), 0x2c: ("i", rig.K), 0x30: ("i", row), 0x34: ("i", flags),
         0x38: ("i", iters), 0x3c: ("i", splits - 1), 0x40: ("q", rig.part), 0x48: ("q", rig.ctr),
         0x50: ("q", scale_va)}
    k.launch(name, ((rig.B + 127) // 128, M // 64, splits), 256, at(p), rig.mem, shmem=0x7800, regs=119)


def check_sk22(k, args):
    """k_gemm_imma_64x128_sig_q8_0 (one split, sigmoid and residual in the tile epilogue)
    == the split-K reduce at one split with a zero P[1], bit for bit, for flags 1, 2, 3;
    the N-way reduce at 4 splits == ((P0 + P1) + P2) + P3 then sigmoid and + Y from the
    partials it stored, bit for bit; with --ref-build, the N-way kernel at 2 splits ==
    the P21 kernel bit for bit."""
    rng = np.random.default_rng(2201)
    ok = True
    ref_k = load(args.ref_build) if args.ref_build else None
    for B, M, K in ((136, 128, 1024), (200, 192, 512)):
        rig = Rig(k, B, K, rng)
        w = planar(rng, M, K)
        wv = rig.buf(w)
        row = w.shape[1]
        y0 = (rng.standard_normal((B, M)) * 4).astype(np.float32)
        sc = (rng.standard_normal(B) * 3).astype(np.float32)
        sv = rig.buf(sc)
        part_rows = 512 * M
        for flags in (1, 2, 3):
            outs = {}
            for name in ("sk1", "sig"):
                y = rig.buf(y0)
                rig.mem.put(rig.part, np.zeros(2 * part_rows, np.float32))
                if name == "sig":
                    sk_launch(k, rig, "k_gemm_imma_64x128_sig_q8_0", wv, M, row, y, flags, sv, 1, K // 64)
                else:
                    sk_launch(k, rig, "k_gemm_imma_64x128_sk_q8_0", wv, M, row, y, flags, sv, 1, K // 64)
                outs[name] = rig.mem.get(y, np.uint32, B * M)
            same = np.array_equal(outs["sk1"], outs["sig"])
            yr = rig.mem.get(y, np.float32, B * M).reshape(B, M).astype(np.float64)
            r = rig.ref(w)
            if flags & 2:
                r = r / (1.0 + np.exp(-sc.astype(np.float64)))[:, None]
            if flags & 1:
                r = r + y0
            err = float(np.max(np.abs(yr - r)) / np.max(np.abs(r)))
            good = same and err < 1e-5
            ok &= good
            print(f"  sig B={B} M={M} K={K} flags={flags}: == reduce at one split {same}  rel err {err:.2g}  "
                  f"{'ok' if good else 'FAIL'}")
        # Four splits: Y from the partials it stored, in split order.
        for flags in (1, 3):
            y = rig.buf(y0)
            sk_launch(k, rig, "k_gemm_imma_64x128_sk_q8_0", wv, M, row, y, flags, sv, 4, K // 256)
            got = rig.mem.get(y, np.float32, B * M).reshape(B, M)
            P = np.stack([rig.mem.get(rig.part + z * part_rows * 4, np.float32, B * M).reshape(B, M)
                          for z in range(4)])
            acc = ((P[0] + P[1]) + P[2]) + P[3]
            if flags & 2:
                acc = (acc.astype(np.float64) * sigmoid_emu(sc)[:, None]).astype(np.float32)
            exp = (acc + y0) if flags & 1 else acc
            same = np.array_equal(got.view(np.uint32), exp.view(np.uint32))
            r = rig.ref(w)
            if flags & 2:
                r = r / (1.0 + np.exp(-sc.astype(np.float64)))[:, None]
            r = r + y0
            err = float(np.max(np.abs(got - r)) / np.max(np.abs(r)))
            good = same and err < 1e-5
            ok &= good
            print(f"  sk4 B={B} M={M} K={K} flags={flags}: == ((P0+P1)+P2)+P3 {same}  rel err {err:.2g}  "
                  f"{'ok' if good else 'FAIL'}")
        if ref_k is not None:
            got = {}
            for kk, tag in ((k, "p22"), (ref_k, "p21")):
                y = rig.buf(y0)
                # flags 1: the P21 reduce's sigmoid loads read R53 while a load into R53
                # is pending, which the emulator (loads complete at issue) cannot run.
                sk_launch(kk, rig, "k_gemm_imma_64x128_sk_q8_0", wv, M, row, y, 1, sv, 2, K // 128)
                got[tag] = rig.mem.get(y, np.uint32, B * M)
            same = np.array_equal(got["p22"], got["p21"])
            ok &= same
            print(f"  sk2 B={B} M={M} K={K} flags=1: N-way reduce == P21 kernel {same}  {'ok' if same else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- flash prefetch
def check_flash22(k, args):
    """k_flash256_half_pf == k_flash256_half bit for bit (one and several 16-key tiles,
    GQA 4). The K and V caches end on an unmapped page, so a load past the CTA's last
    tile faults in the emulator."""
    import sass_emu as emu
    rng = np.random.default_rng(2203)
    ok = True
    for B, P in ((16, 0), (32, 96), (48, 16)):
        nhead, nkv, shift = 4, 1, 2
        qwidth, kvwidth = nhead * 512, nkv * 256
        keys = P + B
        outs = {}
        for name, regs in (("k_flash256_half", 191), ("k_flash256_half_pf", 223)):
            mem = emu.Memory()

            def buf(arr):
                arr = np.ascontiguousarray(arr)
                va = mem.alloc(arr.nbytes + 64)
                mem.put(va, arr)
                return va

            def tail_buf(arr):
                # the buffer ends exactly at a page end; the next page is never written
                arr = np.ascontiguousarray(arr)
                assert arr.nbytes <= emu.Memory.PAGE
                base = mem.alloc(3 * emu.Memory.PAGE, align=emu.Memory.PAGE)
                va = base + emu.Memory.PAGE - arr.nbytes
                mem.put(va, arr)
                return va
            r = np.random.default_rng(B * 1000 + P)
            q = (r.standard_normal((B, 3 * qwidth)) * 0.5).astype(np.float32)
            kc = (r.standard_normal((keys, kvwidth)) * 0.5).astype(np.float16)
            vc = r.standard_normal((keys, kvwidth)).astype(np.float16)
            qv, gv = buf(q), buf(q[:, ::-1].copy())
            kv, vv = tail_buf(kc), tail_buf(vc)
            out = buf(np.full((B, 3 * qwidth), np.nan, np.float32))
            st = buf(np.zeros(16, np.uint32))
            p = at({0x00: ("q", qv), 0x08: ("q", kv), 0x10: ("q", vv), 0x18: ("q", gv), 0x20: ("q", out),
                    0x28: ("q", st), 0x30: ("i", nhead), 0x34: ("i", nkv), 0x38: ("i", shift),
                    0x3c: ("f", 1.0 / 16.0), 0x40: ("i", B), 0x44: ("i", qwidth), 0x48: ("i", kvwidth),
                    0x4c: ("i", P)})
            k.launch(name, (nhead, (B + 15) // 16, 4), 32, p, mem, shmem=2048, regs=regs)
            outs[name] = mem.get(out, np.uint32, B * 3 * qwidth)
        a, b = outs["k_flash256_half"], outs["k_flash256_half_pf"]
        written = int((a != np.array([0x7fc00000], np.uint32)[0]).sum())
        same = np.array_equal(a, b)
        ok &= same and written > 0
        print(f"  flash B={B} position={P}: pf == k_flash256_half {same} ({written} values written)  "
              f"{'ok' if same and written else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- bucket p3 rank
def check_bucket22(k, args):
    """k_moe_bucket_fast_p1..p3 with the branch-free p3 rank == stable per-expert
    bucketing at pp512 (4096 slots, 32 full blocks) and at 37 tokens (a partial
    last block), with crowded experts so ranks reach 127."""
    import sass_emu as emu
    rng = np.random.default_rng(2204)
    ok = True
    experts, topk = 256, 8
    for B in (512, 37):
        total = B * topk
        ids = np.stack([rng.choice(experts, topk, replace=False) for _ in range(B)]).ravel().astype(np.uint32)
        ids[:128 * 8:8] = 7                       # one expert in every token of the first blocks
        ids[3::topk] = np.where(np.arange(B) % 3 == 0, 200, ids[3::topk])
        prob = rng.uniform(0, 1, total).astype(np.float32)
        nblk = (total + 127) // 128
        mem = emu.Memory()

        def buf(a):
            va = mem.alloc(a.nbytes + 64)
            mem.put(va, np.ascontiguousarray(a))
            return va
        sids, sprob = buf(ids), buf(prob)
        part = mem.alloc(8 << 20)
        cnt_va, off_va = buf(np.zeros(1024, np.uint32)), buf(np.zeros(2560, np.uint32))
        tok_va, slot_va, pr_va = (buf(np.full(total, 0xFFFFFFFF, np.uint32)) for _ in range(3))
        k.launch("k_moe_bucket_fast_p1", (nblk,), 128, at({0x00: ("q", sids), 0x08: ("q", part), 0x10: ("i", total)}),
                 mem)
        k.launch("k_moe_bucket_fast_p2", (1,), 256, at({0x00: ("q", part), 0x08: ("q", cnt_va), 0x10: ("q", off_va),
                                                         0x18: ("i", experts), 0x1c: ("i", nblk)}), mem, shmem=2048)
        magic = (0x100000000 + topk - 1) // topk
        k.launch("k_moe_bucket_fast_p3", (nblk,), 128,
                 at({0x00: ("q", sids), 0x08: ("q", sprob), 0x10: ("q", part), 0x18: ("q", off_va),
                     0x20: ("q", tok_va), 0x28: ("q", slot_va), 0x30: ("q", pr_va), 0x38: ("i", total),
                     0x3c: ("i", topk), 0x40: ("i", magic)}), mem, shmem=0x400)
        cnt = np.bincount(ids, minlength=experts)
        order = np.concatenate([np.nonzero(ids == e)[0] for e in range(experts)])
        good = (np.array_equal(mem.get(cnt_va, np.uint32, experts), cnt)
                and np.array_equal(mem.get(slot_va, np.uint32, total), order)
                and np.array_equal(mem.get(tok_va, np.uint32, total), order // topk)
                and np.array_equal(mem.get(pr_va, np.float32, total), prob[order]))
        ok &= good
        print(f"  bucket {total} slots (max count {cnt.max()}): sorted tok/slot/prob == stable reference "
              f"{'ok' if good else 'FAIL'}")
    return ok


def check_route22(k, args):
    """k_moe_router_topk_bkt + k_moe_bucket_fast_p2z + p3 == k_moe_router_topk_256 +
    k_moe_bucket_fast_p1 + p2 + p3: ids, probabilities, counts, offsets, tile table
    and sorted tok/slot/prob bit for bit; the histogram is zero again after p2z, and
    a second layer on the same histogram matches too."""
    import sass_emu as emu
    rng = np.random.default_rng(2205)
    ok = True
    experts, topk = 256, 8
    for B in (128, 37):
        total = B * topk
        nblk = (total + 127) // 128
        mem = emu.Memory()

        def buf(a):
            va = mem.alloc(a.nbytes + 64)
            mem.put(va, np.ascontiguousarray(a))
            return va
        hist = buf(np.zeros(32 * 256, np.uint32))
        part = mem.alloc(8 << 20)
        for layer in range(2):
            logits = rng.standard_normal((B, experts)).astype(np.float32)
            logits[:, 9] += 2.0                       # a crowded expert
            lv = buf(logits)
            res = {}
            for fused in (False, True):
                ids, prob = buf(np.zeros(total, np.uint32)), buf(np.zeros(total, np.float32))
                cnt_va, off_va = buf(np.zeros(1024, np.uint32)), buf(np.zeros(2560, np.uint32))
                tok_va, slot_va, pr_va = (buf(np.full(total, 0xFFFFFFFF, np.uint32)) for _ in range(3))
                rp = {0x00: ("q", lv), 0x08: ("q", ids), 0x10: ("q", prob), 0x18: ("i", experts),
                      0x1c: ("i", topk), 0x20: ("f", 1.0)}
                if fused:
                    rp[0x28] = ("q", hist)
                    k.launch("k_moe_router_topk_bkt", (B,), 256, at(rp), mem, shmem=1024, regs=31)
                    k.launch("k_moe_bucket_fast_p2z", (1,), 256,
                             at({0x00: ("q", hist), 0x08: ("q", cnt_va), 0x10: ("q", off_va), 0x18: ("i", experts),
                                 0x1c: ("i", nblk), 0x20: ("q", part)}), mem, shmem=2048, regs=31)
                else:
                    k.launch("k_moe_router_topk_256", (B,), 256, at(rp), mem, shmem=1024, regs=31)
                    k.launch("k_moe_bucket_fast_p1", (nblk,), 128,
                             at({0x00: ("q", ids), 0x08: ("q", part), 0x10: ("i", total)}), mem)
                    k.launch("k_moe_bucket_fast_p2", (1,), 256,
                             at({0x00: ("q", part), 0x08: ("q", cnt_va), 0x10: ("q", off_va), 0x18: ("i", experts),
                                 0x1c: ("i", nblk)}), mem, shmem=2048)
                magic = (0x100000000 + topk - 1) // topk
                k.launch("k_moe_bucket_fast_p3", (nblk,), 128,
                         at({0x00: ("q", ids), 0x08: ("q", prob), 0x10: ("q", part), 0x18: ("q", off_va),
                             0x20: ("q", tok_va), 0x28: ("q", slot_va), 0x30: ("q", pr_va), 0x38: ("i", total),
                             0x3c: ("i", topk), 0x40: ("i", magic)}), mem, shmem=0x400)
                res[fused] = [mem.get(ids, np.uint32, total), mem.get(prob, np.uint32, total),
                              mem.get(cnt_va, np.uint32, experts), mem.get(off_va, np.uint32, 2560),
                              mem.get(tok_va, np.uint32, total), mem.get(slot_va, np.uint32, total),
                              mem.get(pr_va, np.uint32, total)]
            same = all(np.array_equal(a, b) for a, b in zip(res[False], res[True]))
            zero = not mem.get(hist, np.uint32, 32 * 256).any()
            top = np.argsort(-logits, axis=1, kind="stable")[:, :topk].ravel()
            same &= np.array_equal(res[True][0], top.astype(np.uint32))
            good = same and zero
            ok &= good
            print(f"  route B={B} layer {layer}: fused == router + p1 + p2 {same}  hist zero after {zero}  "
                  f"{'ok' if good else 'FAIL'}")
    return ok


CHECKS = {"moe22": check_moe22, "sk22": check_sk22, "flash22": check_flash22, "bucket22": check_bucket22,
          "route22": check_route22}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build")
    ap.add_argument("checks", nargs="*")
    ap.add_argument("--ref-build", help="disassembled -DNO_P22 build for the bit-for-bit P21 comparisons")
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
