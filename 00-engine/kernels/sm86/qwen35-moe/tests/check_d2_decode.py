"""CPU checks for the SM120 D2 decode kernels (kernels_sm120.asm, -DNO_D2_*).

uv run --with numpy --with gguf python3 tests/check_d2_decode.py [Qwen3.5-35B-A3B-Q4_K_M.gguf]

1. k_router_gemv2048_rank: the in-kernel top-8 (butterfly + 8-warp tree of RTR_PICK,
   then mask) against k_router_rank256's count rule, bit for bit, on ties and signed zeros.
2. k_router_norm_gemv2048_rank: the folded RMSNorm (router lane layout) against
   k_norm_quant256's dim == 2048 path, bit for bit, on real residual-shaped inputs.
3. k_moe_down_q5k_shared_accum: the shared row's preload offsets decode the planar
   Q8_0 row, and the fused residual adds equal the two-QMD sequence bit for bit.
4. k_gemv_q8_dp4a_k4096: the four trips' load offsets decode a planar K=4096 row.
Steps 3 and 4 use real tensors when the GGUF is given.
"""
import sys

import numpy as np

f32 = np.float32


def fma(a, b, c):
    # a*b is exact in float64 for float32 inputs; one rounding to float32 after the add.
    return f32(np.float64(a) * np.float64(b) + np.float64(c))


def bits(x):
    return np.asarray(x, dtype=f32).view(np.uint32)


# ---------------------------------------------------------------- 1. router top-8
def rank256(s):
    ids, vals = [None] * 8, [None] * 8
    for i in range(256):
        v = s[i]
        cnt = sum(1 for j in range(256) if j != i and ((s[j] >= v) if j < i else (s[j] > v)))
        if cnt < 8:
            ids[cnt], vals[cnt] = i, v
    return ids, vals


def pick(b, bid, c, cid):
    p0, p1, p2 = c > b, c == b, cid < bid
    tv, ti = (c, cid) if p2 else (b, bid)
    tv, ti = (tv, ti) if p1 else (b, bid)
    return (c, cid) if p0 else (tv, ti)


def rank_kernel(s):
    v = s.copy()
    ids, vals = [], []
    for _ in range(8):
        pairs = []
        for w in range(8):
            lv = [v[w * 32 + l] for l in range(32)]
            li = [w * 32 + l for l in range(32)]
            for d in (16, 8, 4, 2, 1):
                nv, ni = [], []
                for l in range(32):
                    a = pick(lv[l], li[l], lv[l ^ d], li[l ^ d])
                    nv.append(a[0]); ni.append(a[1])
                lv, li = nv, ni
            pairs.append((lv[0], li[0]))
        p = [pick(*pairs[2 * k], *pairs[2 * k + 1]) for k in range(4)]
        q = [pick(*p[0], *p[1]), pick(*p[2], *p[3])]
        gv, gi = pick(*q[0], *q[1])
        ids.append(gi); vals.append(gv)
        v[gi] = f32(-np.inf)
    return ids, vals


def check_router(rng):
    cases = [rng.standard_normal(256).astype(f32),
             rng.choice(np.array([-1.0, -0.0, 0.0, 0.5, 2.0], dtype=f32), 256),
             np.full(256, f32(3.0)),
             np.where(rng.random(256) < 0.5, f32(0.0), f32(-0.0)).astype(f32)]
    for _ in range(40):
        x = rng.standard_normal(256).astype(f32)
        x[rng.integers(0, 256, 30)] = x[rng.integers(0, 256)]
        cases.append(x)
    for s in cases:
        a, b = rank256(s), rank_kernel(s)
        assert a[0] == b[0] and np.array_equal(bits(a[1]), bits(b[1])), (a, b)
    print(f"router rank: {len(cases)} cases, sids and sprob bit-identical to k_router_rank256")


# ---------------------------------------------------------------- 2. folded norm
def norm_quant256(x, w, eps, inv_dim):
    # k_norm_quant256 dim == 2048: thread t owns x[4t..4t+3] and x[1024+4t..]; 8 warps.
    part = []
    for t in range(256):
        e = [x[4 * t + i] for i in range(4)] + [x[1024 + 4 * t + i] for i in range(4)]
        r13 = f32(e[0] * e[0]); r14 = f32(e[1] * e[1])
        r13 = fma(e[2], e[2], r13); r14 = fma(e[3], e[3], r14)
        r13 = fma(e[4], e[4], r13); r14 = fma(e[5], e[5], r14)
        r13 = fma(e[6], e[6], r13); r14 = fma(e[7], e[7], r14)
        part.append(f32(r13 + r14))
    warp = []
    for wp in range(8):
        lv = part[wp * 32:(wp + 1) * 32]
        for d in (16, 8, 4, 2, 1):
            lv = [f32(lv[l] + lv[l ^ d]) for l in range(32)]
        warp.append(lv[0])
    s = f32(f32(f32(warp[0] + warp[1]) + f32(warp[2] + warp[3])) + f32(f32(warp[4] + warp[5]) + f32(warp[6] + warp[7])))
    inv = f32(1.0 / np.sqrt(np.float64(fma(s, inv_dim, eps))))  # MUFU.RSQ stand-in, same on both sides
    return np.array([f32(f32(x[i] * inv) * w[i]) for i in range(2048)], dtype=f32), inv


def router_fold(x, w, eps, inv_dim):
    # k_router_norm_gemv2048_rank: thread t loads x at t*16 B and t*16+4096 B (same lanes).
    xs = x.reshape(2, 256, 4)
    ws = w.reshape(2, 256, 4)
    part = []
    for t in range(256):
        e = list(xs[0, t]) + list(xs[1, t])
        r12 = f32(e[0] * e[0]); r13 = f32(e[1] * e[1])
        r12 = fma(e[2], e[2], r12); r13 = fma(e[3], e[3], r13)
        r12 = fma(e[4], e[4], r12); r13 = fma(e[5], e[5], r13)
        r12 = fma(e[6], e[6], r12); r13 = fma(e[7], e[7], r13)
        part.append(f32(r12 + r13))
    warp = []
    for wp in range(8):
        lv = part[wp * 32:(wp + 1) * 32]
        for d in (16, 8, 4, 2, 1):
            lv = [f32(lv[l] + lv[l ^ d]) for l in range(32)]
        warp.append(lv[0])
    r12 = f32(warp[0] + warp[1]); r13 = f32(warp[2] + warp[3]); r12 = f32(r12 + r13)
    r13 = f32(warp[4] + warp[5]); r2 = f32(warp[6] + warp[7]); r13 = f32(r13 + r2)
    s = f32(r12 + r13)
    inv = f32(1.0 / np.sqrt(np.float64(fma(s, inv_dim, eps))))
    out = np.empty((2, 256, 4), dtype=f32)
    for h in range(2):
        for t in range(256):
            for i in range(4):
                out[h, t, i] = f32(f32(xs[h, t, i] * inv) * ws[h, t, i])
    return out.reshape(2048), inv


def check_normfold(rng, w=None):
    for k in range(3):
        x = (rng.standard_normal(2048) * (10.0 ** k)).astype(f32)
        ww = w if w is not None else (1.0 + 0.1 * rng.standard_normal(2048)).astype(f32)
        a, ia = norm_quant256(x, ww, f32(1e-6), f32(1.0 / 2048))
        b, ib = router_fold(x, ww, f32(1e-6), f32(1.0 / 2048))
        assert bits(ia) == bits(ib) and np.array_equal(bits(a), bits(b))
    print("normfold: inv_rms and all 2048 normalized values bit-identical to k_norm_quant256 (3 scales)")


# ---------------------------------------------------------------- 3/4. planar Q8_0 rows
def planar_row(q8_row_bytes, k):
    # k_q8_planar: K int8 then K/32 fp16 scales, same row stride as GGUF Q8_0 (K/32*34).
    blk = np.frombuffer(q8_row_bytes, dtype=np.uint8).reshape(k // 32, 34)
    d = blk[:, :2].copy().view(np.float16).reshape(-1)
    q = blk[:, 2:].copy().view(np.int8).reshape(-1)
    out = np.zeros(k // 32 * 34, dtype=np.uint8)
    out[:k] = q.view(np.uint8)
    out[k:k + k // 16] = d.view(np.uint8)
    return out, q.astype(np.float64), d.astype(np.float64)


def check_shared_down(rng, row_bytes):
    k = 512
    plane, q, d = planar_row(row_bytes, k)
    x = rng.standard_normal(k).astype(f32)
    ref = float(np.sum(np.repeat(d, 32) * q * x.astype(np.float64)))
    r29 = [f32(0.0)] * 32
    for lane in range(32):
        acc = f32(0.0)
        for chunk in range(2):  # SHD_Q8_BLK 62/66/68 then 64/67/76
            qoff = lane * 8 + chunk * 256             # R84 (+0 / +256)
            doff = 512 + (lane >> 2) * 2 + chunk * 16  # R86 (+0 / +16)
            xoff = lane * 8 + chunk * 256              # R88 (+0 / +1024 B) floats
            v = plane[qoff:qoff + 8].view(np.int8).astype(f32)
            dd = f32(plane[doff:doff + 2].view(np.float16)[0])
            xx = x[xoff:xoff + 8]
            r35 = f32(v[0] * xx[0]); r36 = f32(v[1] * xx[1])
            r35 = fma(v[2], xx[2], r35); r36 = fma(v[3], xx[3], r36)
            r35 = fma(v[4], xx[4], r35); r36 = fma(v[5], xx[5], r36)
            r35 = fma(v[6], xx[6], r35); r36 = fma(v[7], xx[7], r36)
            acc = fma(f32(r35 + r36), dd, acc)
        r29[lane] = acc
    for dlt in (16, 8, 4, 2, 1):
        r29 = [f32(r29[l] + r29[l ^ dlt]) for l in range(32)]
    sh = r29[0]
    assert abs(float(sh) - ref) <= 1e-4 * max(1.0, abs(ref)), (sh, ref)
    # residual: two QMDs (routed add, then shared*sig add) vs the fused epilogue
    for _ in range(200):
        routed, y0, sig = rng.standard_normal(3).astype(f32)
        y1 = f32(routed + y0)
        two = f32(f32(sh * sig) + y1)
        fused_r37 = f32(routed + y0)
        fused = f32(f32(sh * sig) + fused_r37)
        assert bits(two) == bits(fused)
    print(f"shared down: planar offsets decode the row (dot {float(sh):.6f} vs {ref:.6f}); fused adds bit-identical")


def check_q8_k4096(rng, row_bytes):
    k = 4096
    plane, q, d = planar_row(row_bytes, k)
    xq = rng.integers(-127, 128, k).astype(np.int8)
    xd = (rng.random(k // 32) * 0.01 + 1e-3).astype(f32)
    ref = float(np.sum(np.repeat(d, 32) * q * np.repeat(xd.astype(np.float64), 32) * xq))
    r29 = [f32(0.0)] * 32
    for lane in range(32):
        acc = f32(0.0)
        for trip in range(4):
            woff = lane * 32 + trip * 1024           # R6 + trip*1024 (+16)
            doff = 4096 + lane * 2 + trip * 64       # R10 + trip*64
            blk = (lane * 32 + trip * 1024) // 32    # xsc: R26 = lane*8 + trip*256 bytes
            w = plane[woff:woff + 32].view(np.int8).astype(np.int64)
            x = xq[woff:woff + 32].astype(np.int64)
            dot = int(np.dot(w, x))
            dw = f32(plane[doff:doff + 2].view(np.float16)[0])
            acc = fma(f32(dot), f32(dw * xd[blk]), acc)
        r29[lane] = acc
    for dlt in (16, 8, 4, 2, 1):
        r29 = [f32(r29[l] + r29[l ^ dlt]) for l in range(32)]
    assert abs(float(r29[0]) - ref) <= 1e-4 * max(1.0, abs(ref)), (r29[0], ref)
    print(f"q8 k4096: four-trip offsets decode a K=4096 planar row (dot {float(r29[0]):.6f} vs {ref:.6f})")


def main():
    rng = np.random.default_rng(7)
    check_router(rng)
    w = sd = so = None
    if len(sys.argv) > 1:
        import gguf
        r = gguf.GGUFReader(sys.argv[1])
        t = {x.name: x for x in r.tensors}
        w = np.array(t["blk.0.post_attention_norm.weight"].data, dtype=f32).reshape(-1)
        sd = np.array(t["blk.0.ffn_down_shexp.weight"].data).reshape(2048, -1)
        so = np.array(t["blk.0.ssm_out.weight"].data).reshape(2048, -1)
    check_normfold(rng, w)
    sd_rows = [sd[i].tobytes() for i in (0, 777, 2047)] if sd is not None else []
    so_rows = [so[i].tobytes() for i in (0, 1234, 2047)] if so is not None else []
    if not sd_rows:
        sd_rows = [synthetic_q8(rng, 512)]
        so_rows = [synthetic_q8(rng, 4096)]
    for b in sd_rows:
        check_shared_down(rng, b)
    for b in so_rows:
        check_q8_k4096(rng, b)


def synthetic_q8(rng, k):
    out = np.zeros((k // 32, 34), dtype=np.uint8)
    out[:, :2] = (rng.random(k // 32) * 0.01).astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = rng.integers(-127, 128, (k // 32, 32)).astype(np.int8).view(np.uint8)
    return out.tobytes()


if __name__ == "__main__":
    main()
