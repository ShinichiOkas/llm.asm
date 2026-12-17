"""P20 prefill checks: run the assembled SM120 kernels in tests/sass_emu.py and compare
them with their references, bit for bit where the arithmetic allows it.

    # disassemble once (needs nvdisasm; any host):
    objcopy -O binary -j .rodata build/kernels.o build/k.bin
    nvdisasm -b SM120 -raw build/k.bin > build/k.dis
    nm -ng --defined-only build/kernels.o | grep ' R ' > build/k.syms
    python3 tests/check_p20_prefill.py build            # all checks
    python3 tests/check_p20_prefill.py build moe rmsq   # a subset

A second build dir (--ref) lets a check compare a kernel with the same kernel of another
build, e.g. the unrolled MoE GEMM against the -DNO_P20_MOE_UNROLL loop.
"""
import argparse
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass_emu as emu  # noqa: E402
import sim_moe_hmma_sm120 as sim  # noqa: E402


def load(build):
    return emu.Kernels(os.path.join(build, "k.dis"), os.path.join(build, "k.syms"))


def pk(*fields):
    """Pack c0 params: ("q", va) / ("i", int) / ("f", float) in order, naturally aligned."""
    out = bytearray()
    for kind, v in fields:
        size = 8 if kind == "q" else 4
        while len(out) % size:
            out += b"\0"
        out += struct.pack("<" + {"q": "Q", "i": "I", "f": "f"}[kind], v)
    return bytes(out)


def at(params):
    """Params from {offset_from_0x160: (kind, value)}."""
    out = bytearray(max(o for o in params) + 8)
    for o, (kind, v) in params.items():
        struct.pack_into("<" + {"q": "Q", "i": "I", "f": "f"}[kind], out, o, v)
    return bytes(out)


# ---------------------------------------------------------------- MoE grouped HMMA
def hmma_dot(W, x):
    """W @ x with the HMMA chain's FP32 rounding after every 16-wide K step."""
    acc = np.zeros(W.shape[0], np.float32)
    for k0 in range(0, W.shape[1], 16):
        acc = (acc.astype(np.float64) + W[:, k0:k0 + 16] @ x[k0:k0 + 16]).astype(np.float32)
    return acc


def moe_case(k, name_gu, name_dn, counts, rng, q5_down=True, ff=64, dim=512, kd=512, topk=2):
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

    # Gate/Up
    Wg = sim.make_blocks(rng, experts * ff, dim, False)
    Wu = sim.make_blocks(rng, experts * ff, dim, False)
    X = rng.integers(-8, 9, (B, dim)).astype(np.float32)
    row = Wg.shape[1]
    y_gu = buf(np.full((total, ff), np.nan, np.float32))
    p = at({0x00: ("q", y_gu), 0x08: ("q", buf(Wg)), 0x10: ("q", buf(X)), 0x18: ("q", buf(Wu)),
            0x20: ("q", exp_cnt), 0x28: ("q", exp_off), 0x30: ("q", tok_va),
            0x38: ("i", ff), 0x3c: ("i", dim), 0x40: ("i", row)})
    k.launch(name_gu, (ff // 32, len(table), 1), 128, p, mem, shmem=0x3000)
    got = mem.get(y_gu, np.float32, total * ff).reshape(total, ff).astype(np.float64)
    Dg = np.array([sim.ref_dequant_row(Wg[r], dim, False) for r in range(experts * ff)]).reshape(experts, ff, dim)
    Du = np.array([sim.ref_dequant_row(Wu[r], dim, False) for r in range(experts * ff)]).reshape(experts, ff, dim)
    gu_err = 0.0
    for idx in range(total):
        e = expert_of_slot[sorted_slot[idx]]
        x16 = X[sorted_tok[idx]].astype(np.float16).astype(np.float64)
        g, u = hmma_dot(Dg[e], x16), hmma_dot(Du[e], x16)
        # the kernel's silu: g * rcp(1 + ex2(clamp(-g*log2e))) in FP32 steps
        t = np.clip(g * np.float32(-1.4426950216293335), np.float32(-80), np.float32(80))
        den = (np.exp2(t.astype(np.float64)).astype(np.float32) + np.float32(1)).astype(np.float32)
        s = (g * (1.0 / den.astype(np.float64)).astype(np.float32)).astype(np.float32)
        ref = (u * s).astype(np.float32)
        gu_err = max(gu_err, float(np.max(np.abs(got[idx] - ref))))
    # Down
    sup = rng.integers(-8, 9, (total, kd)).astype(np.float32)
    Wd = sim.make_blocks(rng, experts * dim, kd, q5_down)
    y_dn = buf(np.full((total, dim), np.nan, np.float32))
    p = at({0x00: ("q", y_dn), 0x08: ("q", buf(Wd)), 0x10: ("q", buf(sup)), 0x18: ("q", slot_va),
            0x20: ("q", exp_cnt), 0x28: ("q", exp_off), 0x30: ("q", prob_va),
            0x38: ("i", dim), 0x3c: ("i", kd), 0x40: ("i", Wd.shape[1])})
    k.launch(name_dn, (dim // 64, len(table), 1), 128, p, mem, shmem=0x3000)
    got = mem.get(y_dn, np.float32, total * dim).reshape(total, dim).astype(np.float64)
    Dd = np.array([sim.ref_dequant_row(Wd[r], kd, q5_down) for r in range(experts * dim)]).reshape(experts, dim, kd)
    dn_err = 0.0
    for idx in range(total):
        slot = sorted_slot[idx]
        e = expert_of_slot[slot]
        acc = hmma_dot(Dd[e], sup[idx].astype(np.float16).astype(np.float64))
        ref = (acc * sorted_prob[idx]).astype(np.float32)
        dn_err = max(dn_err, float(np.max(np.abs(got[slot] - ref))))
    return gu_err, dn_err


def check_moe(k, ref, args):
    rng = np.random.default_rng(1234)
    ok = True
    cases = [("cnt <= 16 (narrow)", [1, 7, 16, 0], True),
             ("17 <= cnt <= 32", [17, 24, 32, 3], True),
             ("cnt > 32 (two passes)", [33, 64, 5, 2], True),
             ("Q4_K down", [40, 9, 30, 1], False),
             ("K = 1024 (4 super-blocks)", [6, 20], True)]
    for name, counts, q5 in cases:
        t0 = time.time()
        dn = "k_moe_grouped_q5k_hmma_sm120" if q5 else "k_moe_grouped_q4k_down_hmma_sm120"
        dim = 1024 if "1024" in name else 512
        gu_err, dn_err = moe_case(k, "k_moe_grouped_q4k_hmma_sm120", dn, counts, rng, q5_down=q5,
                                  dim=dim, kd=max(args.moe_kd, dim))
        good = gu_err == 0.0 and dn_err == 0.0
        ok &= good
        print(f"  moe {name:24s} GU max|err|={gu_err:.3g}  {'Q5_K' if q5 else 'Q4_K'} down max|err|={dn_err:.3g}"
              f"  {'ok' if good else 'FAIL'} ({time.time() - t0:.1f}s)")
    return ok


# ---------------------------------------------------------------- RMSNorm + Q8 quant
def check_rmsq(k, ref, args):
    """k_rmsnorm_quant_q8_batch == k_rmsnorm_256 then k_quant_q8_batch, bit for bit:
    y, the Q8 bytes and scales, and the zeroed padding rows b >= B."""
    rng = np.random.default_rng(7)
    ok = True
    dim = 2048
    for B in (16, 37):
        bpad = (B + 127) & ~127
        x = (rng.standard_normal((B, dim)) * rng.uniform(0.1, 30.0, (B, 1))).astype(np.float32)
        x[3, 64:96] = 0.0                       # an all-zero block (amax = 0)
        x[5, 100] = 1e4                         # one large outlier
        w = rng.uniform(-2.0, 2.0, dim).astype(np.float32)
        eps, inv = np.float32(1e-6), np.float32(1.0 / dim)
        out = {}
        for fused in (False, True):
            mem = emu.Memory()
            xv, wv = mem.alloc(x.nbytes), mem.alloc(w.nbytes)
            mem.put(xv, x)
            mem.put(wv, w)
            yv = mem.alloc(x.nbytes)
            mem.put(yv, np.full(x.shape, np.nan, np.float32))
            qv, sv = mem.alloc(bpad * dim), mem.alloc(bpad * dim // 8)
            mem.put(qv, rng.integers(0, 256, bpad * dim, dtype=np.uint8))   # stale bytes
            mem.put(sv, np.full(bpad * dim // 32, 7.0, np.float32))
            st = mem.alloc(64)
            mem.put(st, np.array([0, 0, 0, 0, B, 0, 0, 0], np.uint32))      # B at +16
            norm = {0x00: ("q", xv), 0x08: ("q", wv), 0x10: ("q", yv), 0x18: ("i", dim),
                    0x1c: ("f", float(eps)), 0x20: ("f", float(inv))}
            if fused:
                norm.update({0x28: ("q", qv), 0x30: ("q", sv), 0x38: ("q", st)})
                k.launch("k_rmsnorm_quant_q8_batch", (bpad,), 256, at(norm), mem, shmem=0x400)
            else:
                k.launch("k_rmsnorm_256", (B,), 256, at(norm), mem, shmem=0x400)
                qp = {0x00: ("q", qv), 0x08: ("q", sv), 0x10: ("q", yv), 0x18: ("q", st), 0x20: ("i", dim)}
                k.launch("k_quant_q8_batch", (bpad,), 256, at(qp), mem, shmem=0x400)
            out[fused] = (mem.get(yv, np.uint32, B * dim), mem.get(qv, np.uint8, bpad * dim),
                          mem.get(sv, np.uint32, bpad * dim // 32))
        same = [np.array_equal(a, b) for a, b in zip(out[False], out[True])]
        q = out[True][1].reshape(bpad, dim).view(np.int8)
        pad_zero = not q[B:].any() and not out[True][2].reshape(bpad, -1)[B:].any()
        good = all(same) and pad_zero
        ok &= good
        print(f"  rmsq B={B:3d}: y {'==' if same[0] else '!='}  q8 {'==' if same[1] else '!='}  "
              f"scale {'==' if same[2] else '!='}  pad rows zero={pad_zero}  {'ok' if good else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- Q8_0 IMMA helpers
def planar(rng, rows, K):
    """k_q8_planar rows: K signed bytes, then K / 32 FP16 scales."""
    q = rng.integers(-127, 128, (rows, K), dtype=np.int64).astype(np.int8)
    d = rng.uniform(1e-4, 4e-3, (rows, K // 32)).astype(np.float16)
    return np.concatenate([q.view(np.uint8), d.view(np.uint8)], axis=1)


class Rig:
    """Device buffers for the Q8_0 IMMA GEMMs: packed X, state (B at +16), split-K scratch."""

    def __init__(self, k, B, K, rng):
        self.k, self.B, self.K = k, B, K
        self.bpad = (B + 127) & ~127
        self.mem = mem = emu.Memory()
        self.q = mem.alloc(self.bpad * K)
        self.sc = mem.alloc(self.bpad * K // 8)
        self.st = mem.alloc(64)
        mem.put(self.st, np.array([0, 0, 0, 0, B, 0, 0, 0], np.uint32))
        self.part = mem.alloc(8 << 20)
        self.ctr = mem.alloc(16384)
        mem.put(self.ctr, np.zeros(4096, np.uint32))
        self.x = rng.standard_normal((B, K)).astype(np.float32)
        xv = self.buf(self.x)
        k.launch("k_quant_q8_batch", (self.bpad,), 256,
                 at({0x00: ("q", self.q), 0x08: ("q", self.sc), 0x10: ("q", xv), 0x18: ("q", self.st),
                     0x20: ("i", K)}), mem, shmem=0x400)

    def buf(self, arr):
        arr = np.ascontiguousarray(arr)
        va = self.mem.alloc(arr.nbytes + 64)
        self.mem.put(va, arr)
        return va

    def ref(self, w):
        """float64 Y = W x on the packed operands (planar rows w)."""
        K = self.K
        xq = self.mem.get(self.q, np.int8, self.B * K).reshape(self.B, K).astype(np.float64)
        xs = self.mem.get(self.sc, np.float32, self.B * K // 32).reshape(self.B, K // 32).astype(np.float64)
        wq = w[:, :K].view(np.int8).astype(np.float64)
        wd = w[:, K:].copy().view(np.float16).astype(np.float64)
        return (xq * np.repeat(xs, 32, 1)) @ (wq * np.repeat(wd, 32, 1)).T

    def rel_err(self, y_va, w):
        y = self.mem.get(y_va, np.float32, self.B * w.shape[0]).reshape(self.B, -1).astype(np.float64)
        r = self.ref(w)
        return float(np.max(np.abs(y - r)) / np.max(np.abs(r)))

    def gemm(self, kernel, w_va, M, row, y_va, flags=0):
        """emit_fast_gemv's IMMA launches: 16x16 split-K 4, 64x128 split-K 2 or 64x64."""
        p = {0x00: ("q", y_va), 0x08: ("q", w_va), 0x10: ("q", self.q), 0x18: ("q", self.sc),
             0x20: ("q", self.st), 0x28: ("i", M), 0x2c: ("i", self.K), 0x30: ("i", row), 0x34: ("i", flags)}
        if kernel == "64x64":
            self.k.launch("k_gemm_imma_q8_0", ((self.B + 63) // 64, M // 64), 256, at(p), self.mem, shmem=0x4800)
        elif kernel == "sk4":
            self.k.launch("k_gemm_imma_16x16_sk4_q8_0", (M // 16, (self.B + 15) // 16), 128, at(p), self.mem,
                          shmem=0x2400)
        else:
            p.update({0x38: ("i", self.K // 128), 0x3c: ("i", 1), 0x40: ("q", self.part),
                      0x48: ("q", self.ctr), 0x50: ("q", 0)})
            self.k.launch("k_gemm_imma_64x128_sk_q8_0", ((self.B + 127) // 128, M // 64, 2), 256, at(p),
                          self.mem, shmem=0x7800)


# ---------------------------------------------------------------- alpha | beta
def check_ab(k, ref, args):
    return all(_check_ab(k, B) for B in (64, 65, 95, 127))


def _check_ab(k, B):
    """One M = 2 Hv GEMM on the stacked alpha | beta view, then the WY gates kernel
    reading ab_va, == two M = Hv GEMMs and the gates kernel on sa, sb."""
    rng = np.random.default_rng(11)
    K, hv = 512, 32
    rig = Rig(k, B, K, rng)
    wa, wb = planar(rng, hv, K), planar(rng, hv, K)
    row = wa.shape[1]
    acoef = rng.uniform(-8.0, -0.5, hv).astype(np.float32)
    dt = rng.uniform(-2.0, 2.0, hv).astype(np.float32)
    av, dv = rig.buf(acoef), rig.buf(dt)
    out = {}
    for fused in (False, True):
        sa, sb = rig.buf(np.full((B, hv), np.nan, np.float32)), rig.buf(np.full((B, hv), np.nan, np.float32))
        lg = rig.buf(np.full((B, hv), np.nan, np.float32))
        ab = 0
        if fused:
            ab = rig.buf(np.full((B, 2 * hv), np.nan, np.float32))
            rig.gemm("sk4", rig.buf(np.concatenate([wa, wb])), 2 * hv, row, ab)
        else:
            rig.gemm("sk4", rig.buf(wa), hv, row, sa)
            rig.gemm("sk4", rig.buf(wb), hv, row, sb)
        p = {0x00: ("q", sa), 0x08: ("q", sb), 0x10: ("q", av), 0x18: ("q", dv), 0x20: ("i", B * hv),
             0x24: ("i", hv - 1), 0x28: ("q", lg), 0x30: ("q", ab)}
        k.launch("k_delta_gates_log_precompute", ((B * hv + 127) // 128,), 128, at(p), rig.mem)
        if fused:
            err = rig.rel_err(ab, np.concatenate([wa, wb]))
        out[fused] = [rig.mem.get(v, np.uint32, B * hv) for v in (sa, sb, lg)]
    same = [np.array_equal(a, b) for a, b in zip(out[False], out[True])]
    finite = all(np.isfinite(o.view(np.float32)).all() for o in out[True])
    good = all(same) and finite and err < 1e-5
    print(f"  ab B={B} K={K} Hv={hv}: g {'==' if same[0] else '!='}  beta_sig {'==' if same[1] else '!='}  "
          f"log2 g {'==' if same[2] else '!='}  finite={finite}  GEMM rel err {err:.2g}  {'ok' if good else 'FAIL'}")
    return good


# ---------------------------------------------------------------- shared Gate | Up
def check_sgu(k, ref, args):
    """Stacked Gate | Up split-K GEMM + k_swiglu_quant_q8_batch == Gate and Up GEMMs,
    k_swiglu_batch_f32 and k_quant_q8_batch: the down projection's Q8_0 input."""
    rng = np.random.default_rng(13)
    B, K, H = 100, 512, 256
    rig = Rig(k, B, K, rng)
    wg, wu = planar(rng, H, K), planar(rng, H, K)
    row = wg.shape[1]
    out = {}
    for fused in (False, True):
        q, sc = rig.mem.alloc(rig.bpad * H), rig.mem.alloc(rig.bpad * H // 8)
        rig.mem.put(q, rng.integers(0, 256, rig.bpad * H, dtype=np.uint8))
        rig.mem.put(sc, np.full(rig.bpad * H // 32, 3.0, np.float32))
        qp = {0x00: ("q", q), 0x08: ("q", sc), 0x18: ("q", rig.st), 0x20: ("i", H)}
        if fused:
            y = rig.buf(np.full((B, 2 * H), np.nan, np.float32))
            rig.gemm("sk2", rig.buf(np.concatenate([wg, wu])), 2 * H, row, y)
            err = rig.rel_err(y, np.concatenate([wg, wu]))
            qp[0x10] = ("q", y)
            k.launch("k_swiglu_quant_q8_batch", (rig.bpad,), 256, at(qp), rig.mem, shmem=0x400)
        else:
            g = rig.buf(np.full((B, H), np.nan, np.float32))
            u = rig.buf(np.full((B, H), np.nan, np.float32))
            rig.gemm("sk2", rig.buf(wg), H, row, g)
            rig.gemm("sk2", rig.buf(wu), H, row, u)
            k.launch("k_swiglu_batch_f32", ((H + 1023) // 1024, B), 256,
                     at({0x00: ("q", g), 0x08: ("q", g), 0x10: ("q", u), 0x18: ("i", H)}), rig.mem, shmem=0x400)
            qp[0x10] = ("q", g)
            k.launch("k_quant_q8_batch", (rig.bpad,), 256, at(qp), rig.mem, shmem=0x400)
        out[fused] = (rig.mem.get(q, np.uint8, rig.bpad * H), rig.mem.get(sc, np.uint32, rig.bpad * H // 32))
    same = [np.array_equal(a, b) for a, b in zip(out[False], out[True])]
    nz = int(np.count_nonzero(out[True][0][:B * H]))
    good = all(same) and nz > B * H // 2 and err < 1e-5
    print(f"  sgu B={B} K={K} H={H}: q8 {'==' if same[0] else '!='}  scale {'==' if same[1] else '!='}  "
          f"nonzero bytes {nz}/{B * H}  GEMM rel err {err:.2g}  {'ok' if good else 'FAIL'}")
    return good


# ---------------------------------------------------------------- 64x64 for split-K shapes
def check_imma64(k, ref, args):
    """The 64x64 IMMA tile that P20 picks over the split-K 64x128 pair (no mul_sigmoid),
    with the residual add, against float64 and against the split-K result."""
    rng = np.random.default_rng(17)
    B, K, M = 128, 1024, 256
    rig = Rig(k, B, K, rng)
    w = planar(rng, M, K)
    wv = rig.buf(w)
    res = rng.standard_normal((B, M)).astype(np.float32)
    ys = {}
    for kern in ("sk2", "64x64"):
        y = rig.buf(res)
        rig.gemm(kern, wv, M, w.shape[1], y, flags=1)
        ys[kern] = rig.mem.get(y, np.float32, B * M).reshape(B, M).astype(np.float64)
    r = rig.ref(w) + res
    e64 = float(np.max(np.abs(ys["64x64"] - r)) / np.max(np.abs(r)))
    esk = float(np.max(np.abs(ys["sk2"] - r)) / np.max(np.abs(r)))
    dif = float(np.max(np.abs(ys["64x64"] - ys["sk2"])) / np.max(np.abs(r)))
    good = e64 < 1e-6 and esk < 1e-6
    print(f"  imma64 B={B} K={K} M={M} +res: 64x64 rel err {e64:.2g}, split-K {esk:.2g}, "
          f"64x64 vs split-K {dif:.2g} (summation order)  {'ok' if good else 'FAIL'}")
    return good


# ---------------------------------------------------------------- FP16 router
def gguf_tensor(path, name):
    """One F32 tensor of a GGUF v3 file as [n, k] float32 (minimal reader)."""
    import mmap
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert mm[:4] == b"GGUF"
    off = 8
    nt, nkv = struct.unpack_from("<QQ", mm, off)
    off += 16

    def rstr(o):
        n = struct.unpack_from("<Q", mm, o)[0]
        return mm[o + 8:o + 8 + n].decode(), o + 8 + n
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def rval(t, o):
        if t == 8:
            return rstr(o)
        if t == 9:
            et, n = struct.unpack_from("<IQ", mm, o)
            o += 12
            vals = []
            for _ in range(n):
                v, o = rval(et, o)
                vals.append(v)
            return vals, o
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t]
        return struct.unpack_from("<" + fmt, mm, o)[0], o + sizes[t]
    align = 32
    for _ in range(nkv):
        key, off = rstr(off)
        t = struct.unpack_from("<I", mm, off)[0]
        v, off = rval(t, off + 4)
        if key == "general.alignment":
            align = v
    infos = {}
    for _ in range(nt):
        tn, off = rstr(off)
        nd = struct.unpack_from("<I", mm, off)[0]
        dims = struct.unpack_from("<%dQ" % nd, mm, off + 4)
        off += 4 + 8 * nd
        typ, toff = struct.unpack_from("<IQ", mm, off)
        off += 12
        infos[tn] = (dims, typ, toff)
    base = (off + align - 1) // align * align
    dims, typ, toff = infos[name]
    assert typ == 0, (name, typ)
    k, n = dims[0], (dims[1] if len(dims) > 1 else 1)
    return np.frombuffer(mm[base + toff:base + toff + 4 * k * n], np.float32).reshape(n, k).copy()


def check_router(k, ref, args):
    """k_f32_to_f16 + k_gemm_f16w_hmma_sk == k_gemm_f32_hmma_sk bit for bit (split-K 8,
    as the router launch), and the error against a float64 GEMM of the F32 weights:
    real ffn_gate_inp.weight with --gguf, else synthetic."""
    rng = np.random.default_rng(19)
    B = 64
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
    wv, xv = buf(W), buf(X)
    part, ctr = mem.alloc(8 << 20), mem.alloc(16384)
    mem.put(ctr, np.zeros(4096, np.uint32))
    w16 = mem.alloc(M * K * 2)
    k.launch("k_f32_to_f16", ((M * K + 2047) // 2048,), 256, at({0x00: ("q", w16), 0x08: ("q", wv), 0x10: ("i", M * K)}),
             mem)
    conv = mem.get(w16, np.float16, M * K).reshape(M, K)
    conv_ok = np.array_equal(conv.view(np.uint16), W.astype(np.float16).view(np.uint16))
    ys = {}
    for name, w, row in (("k_gemm_f32_hmma_sk", wv, 4 * K), ("k_gemm_f16w_hmma_sk", w16, 2 * K)):
        y = buf(np.full((B, M), np.nan, np.float32))
        p = {0x00: ("q", y), 0x08: ("q", w), 0x10: ("q", xv), 0x18: ("q", 0), 0x20: ("i", M), 0x24: ("i", K),
             0x28: ("i", row), 0x2c: ("i", 0), 0x30: ("i", B), 0x38: ("i", K // 8), 0x3c: ("i", 7),
             0x40: ("q", part), 0x48: ("q", ctr)}
        k.launch(name, (M // 64, (B + 63) // 64, 8), 128, at(p), mem, shmem=0x4000)
        ys[name] = mem.get(y, np.float32, B * M).reshape(B, M)
    same = np.array_equal(ys["k_gemm_f32_hmma_sk"].view(np.uint32), ys["k_gemm_f16w_hmma_sk"].view(np.uint32))
    r = X.astype(np.float64) @ W.astype(np.float64).T
    err = float(np.max(np.abs(ys["k_gemm_f16w_hmma_sk"] - r)) / np.max(np.abs(r)))
    good = same and conv_ok and err < 5e-4
    print(f"  router {src} [{M}x{K}] B={B}: FP16 copy == F2FP {conv_ok}  Y f16w == f32 kernel {same}  "
          f"max|err| / max|Y| vs F32 float64 {err:.2g} (limit 5e-4)  {'ok' if good else 'FAIL'}")
    return good


# ---------------------------------------------------------------- scatter-add, bucketing
def check_scatter(k, ref, args):
    """k_moe_scatter_add_t8 == k_moe_scatter_add (topk 8), adding to sx and overwriting."""
    rng = np.random.default_rng(23)
    B, dim, topk = 6, 1024, 8
    ok = True
    for overwrite in (0, 1):
        sx = rng.standard_normal((B, dim)).astype(np.float32)
        mo = rng.standard_normal((B * topk, dim)).astype(np.float32) * np.float32(3.0)
        outs = []
        for name in ("k_moe_scatter_add", "k_moe_scatter_add_t8"):
            mem = emu.Memory()
            sv, mv = mem.alloc(sx.nbytes), mem.alloc(mo.nbytes)
            mem.put(sv, sx)
            mem.put(mv, mo)
            p = {0x00: ("q", sv), 0x08: ("q", mv), 0x10: ("i", dim), 0x14: ("i", topk), 0x18: ("i", overwrite)}
            k.launch(name, ((dim + 511) // 512, B), 128, at(p), mem, shmem=0x400)
            outs.append(mem.get(sv, np.uint32, B * dim))
        same = np.array_equal(*outs)
        ok &= same
        print(f"  scatter B={B} dim={dim} topk={topk} {'overwrite' if overwrite else 'add_res'}: "
              f"t8 {'==' if same else '!='} k_moe_scatter_add  {'ok' if same else 'FAIL'}")
    return ok


def check_bucket(k, ref, args):
    """k_moe_bucket_fast_p1..p3 (p3 with CCTL.IVALL and cached loads) == stable
    per-expert bucketing: counts, offsets, sorted token, slot and probability."""
    rng = np.random.default_rng(29)
    experts, topk, B = 256, 8, 96
    total = B * topk
    ids = np.stack([rng.choice(experts, topk, replace=False) for _ in range(B)]).ravel().astype(np.uint32)
    ids[::7] = 5                                    # a crowded expert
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
    k.launch("k_moe_bucket_fast_p1", (nblk,), 128, at({0x00: ("q", sids), 0x08: ("q", part), 0x10: ("i", total)}), mem)
    k.launch("k_moe_bucket_fast_p2", (1,), 256, at({0x00: ("q", part), 0x08: ("q", cnt_va), 0x10: ("q", off_va),
                                                     0x18: ("i", experts), 0x1c: ("i", nblk)}), mem, shmem=2048)
    magic = (0x100000000 + topk - 1) // topk
    k.launch("k_moe_bucket_fast_p3", (nblk,), 128,
             at({0x00: ("q", sids), 0x08: ("q", sprob), 0x10: ("q", part), 0x18: ("q", off_va),
                 0x20: ("q", tok_va), 0x28: ("q", slot_va), 0x30: ("q", pr_va), 0x38: ("i", total),
                 0x3c: ("i", topk), 0x40: ("i", magic)}), mem, shmem=0x400)
    cnt = np.bincount(ids, minlength=experts)
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    order = np.concatenate([np.nonzero(ids == e)[0] for e in range(experts)])
    good = (np.array_equal(mem.get(cnt_va, np.uint32, experts), cnt)
            and np.array_equal(mem.get(off_va, np.uint32, experts), off)
            and np.array_equal(mem.get(slot_va, np.uint32, total), order)
            and np.array_equal(mem.get(tok_va, np.uint32, total), order // topk)
            and np.array_equal(mem.get(pr_va, np.float32, total), prob[order]))
    print(f"  bucket {total} slots, {experts} experts: counts, offsets, sorted tok/slot/prob "
          f"{'==' if good else '!='} stable reference  {'ok' if good else 'FAIL'}")
    return good


CHECKS = {"moe": check_moe, "rmsq": check_rmsq, "ab": check_ab, "sgu": check_sgu, "imma64": check_imma64,
          "router": check_router, "scatter": check_scatter, "bucket": check_bucket}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build")
    ap.add_argument("checks", nargs="*")
    ap.add_argument("--ref", help="second build dir for kernel-vs-kernel checks")
    ap.add_argument("--moe-kd", type=int, default=512)
    ap.add_argument("--gguf", help="Qwen3.5-35B-A3B GGUF for the FP16 router check")
    ap.add_argument("--router-layer", type=int, default=0)
    args = ap.parse_args()
    k = load(args.build)
    ref = load(args.ref) if args.ref else None
    ok = True
    for name in args.checks or list(CHECKS):
        print(name)
        ok &= CHECKS[name](k, ref, args)
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
