"""NumPy replicas of the SM37 kernel pack, for test_kernels_sm37.py.

Each replica does the FP32 operations of its kernel in the kernel's order:
the same multiplies, adds and fused multiply-adds, rounded the same way, and
the same butterfly reductions across lanes and warps. The kernels' results on
the SM37 emulator (tools/sass-toolchain/kepler_emu.py) must equal these bit
for bit. The tests compare both with float64 sums as well, as a check of the
maths rather than of the order.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "tools" / "sass-toolchain"))
import kepler_emu as ke  # noqa: E402

F32 = np.float32


def f32(bits):
    return np.asarray(bits, np.uint32).view(F32)


def bits(x):
    return np.asarray(x, F32).view(np.uint32)


def fma(a, b, c):
    """a * b + c, rounded once, as FFMA."""
    return f32(ke.fma_f32(bits(a), bits(b), bits(c)))


def mul(a, b):
    return f32(ke.round_f32(np.asarray(a, F32).astype(np.float64) * np.asarray(b, F32)))


def add(a, b):
    return f32(ke.round_f32(np.asarray(a, F32).astype(np.float64) + np.asarray(b, F32)))


def rsqrt(x):
    """1 / sqrt(x), correctly rounded, as the emulator computes MUFU.RSQ. It
    also flushes denormals, which k_rmsnorm's input (a sum times inv_dim plus
    eps) never is. The K80's own MUFU.RSQ is approximate; the emulator does
    not model its error (tools/sass-toolchain/README.md)."""
    x = np.asarray(x, F32).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return f32(ke.round_f32(np.where(x == 0, np.copysign(np.inf, x), 1.0 / np.sqrt(x))))


def mufu(fn, x):
    """MUFU as the emulator computes it: the float64 function of the input
    with denormals flushed, rounded to FP32, with a denormal result flushed.
    The K80's own MUFU is approximate; its error has not been measured."""
    u = ke.flush(bits(x))
    x64 = f32(u).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        v = {"EX2": np.exp2, "RCP": lambda t: 1.0 / t,
             "SIN": np.sin, "COS": np.cos}[fn](x64)
    return f32(ke.flush(ke.canonical(ke.round_f32(v))))


def fmax(a, b):
    """max.f32: the larger, or the other operand when one is NaN."""
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.maximum(a, b))).astype(F32)


def fmin(a, b):
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, np.minimum(a, b))).astype(F32)


def butterfly(v, offsets, combine):
    """v[..., 32], one value per lane: v[l] = combine(v[l], v[l ^ off]) for
    each offset in turn, as SHFL.BFLY and an add."""
    lanes = np.arange(32)
    for off in offsets:
        v = combine(v, v[..., lanes ^ off])
    return v


def q8_rows(rng, rows, k):
    """Random Q8_0 rows as the kernels read them: k int8 weights, then one
    FP16 scale for each 32 of them. Returns (bytes [rows, k + k / 16], q, s)."""
    q = rng.integers(-128, 128, (rows, k), dtype=np.int8)
    s = (rng.standard_normal((rows, k // 32)) * 0.02).astype(np.float16)
    data = np.concatenate([q.view(np.uint8), s.view(np.uint8)], axis=1)
    return np.ascontiguousarray(data), q, s


def embed(q, s, token, dim):
    """k_embed_dequant: out[i] = q[token][i] * s[token][i / 32]."""
    w = q[token, :dim].astype(F32)
    sc = s[token, np.arange(dim) // 32].astype(F32)
    return mul(w, sc)


def rmsnorm(x, w, eps, inv_dim, threads=256):
    """k_rmsnorm: thread t sums x[4t..4t+3], then x[4t + 1024..], ... with one
    FMA each; each warp adds its 32 sums in a butterfly, then warp 0 adds the
    8 warp sums the same way."""
    dim = len(x)
    ss = np.zeros(threads, F32)
    for base in range(0, dim, 4 * threads):
        idx = base + 4 * np.arange(threads)
        live = idx < dim
        for j in range(4):
            v = np.where(live, x[np.minimum(idx + j, dim - 1)], F32(0))
            ss = np.where(live, fma(v, v, ss), ss)
    warps = butterfly(ss.reshape(threads // 32, 32), (16, 8, 4, 2, 1), add)[:, 0]
    total = butterfly(warps[np.arange(32) & 7], (4, 2, 1), add)[0]
    r = rsqrt(fma(total, inv_dim, eps))
    return mul(mul(x, r), w)


def matvec_lanes(q, s, x):
    """The per-lane sums of k_matvec_q8_0 before its butterfly: [rows, 32]."""
    rows, k = q.shape
    acc = np.zeros((rows, 32), F32)
    lanes = np.arange(32)
    for p in range(k // 256):
        kk = 256 * p + 8 * lanes[:, None] + np.arange(8)          # [32, 8]
        qv = q[:, kk].astype(F32)                                 # [rows, 32, 8]
        xv = x[kk]                                                # [32, 8]
        a = mul(qv[..., 0], xv[:, 0])
        b = mul(qv[..., 1], xv[:, 1])
        for j in range(2, 8, 2):
            a = fma(qv[..., j], xv[:, j], a)
            b = fma(qv[..., j + 1], xv[:, j + 1], b)
        scale = s[:, 8 * p + (lanes >> 2)].astype(F32)
        acc = fma(add(a, b), scale, acc)
    return acc


LOG2E_NEG = f32(0xbfb8aa3b)     # -log2(e), as the SM86 kernel rounds it


def silu(g):
    """g * 1 / (1 + 2^clamp(-g * log2(e), -80, 80)), as the SM86 kernel and
    k_matvec_swiglu_q8_0 compute it: one MUFU.EX2 and one MUFU.RCP."""
    t = fmin(fmax(mul(g, LOG2E_NEG), F32(-80.0)), F32(80.0))
    return mul(g, mufu("RCP", add(mufu("EX2", t), F32(1.0))))


def matvec_swiglu(qg, sg, qu, su, x):
    """k_matvec_swiglu_q8_0: silu(gate row . x) * (up row . x), each dot
    product as k_matvec_q8_0 forms it."""
    g = butterfly(matvec_lanes(qg, sg, x), (16, 8, 4, 2, 1), add)[:, 0]
    u = butterfly(matvec_lanes(qu, su, x), (16, 8, 4, 2, 1), add)[:, 0]
    return mul(silu(g), u)


def matvec(q, s, x, y_old=None):
    """k_matvec_q8_0: each pass, lane l takes the 8 weights from
    256 * pass + 8 * l; two partial sums, a and b, alternate over the 8
    products, and (a + b) * scale is added to the lane's sum with one FMA
    (matvec_lanes). The warp then adds its 32 sums; add_res adds the old y
    last."""
    y = butterfly(matvec_lanes(q, s, x), (16, 8, 4, 2, 1), add)[:, 0]
    return y if y_old is None else add(y, y_old)


def matvec_4w(q, s, x, y_old=None):
    """k_matvec_q8_0_4w: the row's K weights, in passes of 1024, are split
    between four warps, warp w taking 256 * w .. 256 * w + 255 of each pass;
    each lane's sum is formed as in k_matvec_q8_0. Each warp adds its 32
    sums in a butterfly; the four warp sums are added as (s0 + s1) + (s2 + s3),
    then the old y when add_res is set."""
    rows, k = q.shape
    warps = []
    for w in range(4):
        cols = (np.arange(k).reshape(-1, 4, 256)[:, w, :]).ravel()   # this warp's weights
        lanes = matvec_lanes(q[:, cols], s[:, cols[::32] // 32], x[cols])
        warps.append(butterfly(lanes, (16, 8, 4, 2, 1), add)[:, 0])
    y = add(add(warps[0], warps[1]), add(warps[2], warps[3]))
    return y if y_old is None else add(y, y_old)


LOG2E = f32(0x3fb8aa3b)          # log2(e), as the SM86 kernels round it
NEG_BIG = f32(0xf1800000)        # -1.267e30, the SM86 kernels' "-inf"


def norm_rope(x, w, cos, sin, has_norm, eps, inv_head_dim):
    """Phase 1 of k_fused_qk_rope_gqa for one head of 128: lane l holds
    a = x[2l], x[2l+1] and b = x[64+2l], x[65+2l]. Optional RMSNorm, the
    weight times r first, then NeoX RoPE. Returns the 128 values in order."""
    l2 = 2 * np.arange(32)
    a0, a1, b0, b1 = x[l2], x[l2 + 1], x[64 + l2], x[65 + l2]
    if has_norm:
        s1 = fma(b0, b0, mul(a0, a0))
        s2 = fma(b1, b1, mul(a1, a1))
        ss = butterfly(add(s1, s2), (16, 8, 4, 2, 1), add)[0]
        r = rsqrt(fma(ss, inv_head_dim, eps))
        a0, a1 = mul(a0, mul(w[l2], r)), mul(a1, mul(w[l2 + 1], r))
        b0, b1 = mul(b0, mul(w[64 + l2], r)), mul(b1, mul(w[65 + l2], r))
    c0, c1, s0, s1 = cos[l2], cos[l2 + 1], sin[l2], sin[l2 + 1]
    out = np.empty(128, F32)
    out[l2] = add(mul(a0, c0), -mul(b0, s0))
    out[l2 + 1] = add(mul(a1, c1), -mul(b1, s1))
    out[64 + l2] = fma(a0, s0, mul(b0, c0))
    out[65 + l2] = fma(a1, s1, mul(b1, c1))
    return out


def dot128(q4, k4):
    """q . k with lane l holding dims 4l..4l+3: two sums, then a butterfly."""
    s = add(fma(q4[:, 2], k4[:, 2], mul(q4[:, 0], k4[:, 0])),
            fma(q4[:, 3], k4[:, 3], mul(q4[:, 1], k4[:, 1])))
    return butterfly(s, (16, 8, 4, 2, 1), add)[0]


def softmax_weight(x, m):
    """2^(max(x - m, -80) * log2(e)), with one MUFU.EX2."""
    return mufu("EX2", mul(fmax(add(x, -m), F32(-80.0)), LOG2E))


def fused_qk_rope_gqa(q, k, v, q_norm, k_norm, k_cache, v_cache, cos, sin, pos,
                      gqa_recip, gqa_group, att_scale, eps, inv_head_dim, has_norm):
    """k_fused_qk_rope_gqa. q [n_heads, 128], k and v [n_kv, 128], caches
    [n_kv, max_seq, 128], cos and sin [max_seq, 64]. Returns att_out
    [n_heads, 128] and the caches after the primary heads' writes."""
    k_cache, v_cache = k_cache.copy(), v_cache.copy()
    n_heads = q.shape[0]
    kvh = (np.arange(n_heads) * gqa_recip & 0xffffffff) >> 16
    k_rot = {}
    out = np.empty((n_heads, 128), F32)
    for h in range(n_heads):
        g = kvh[h]
        qr = mul(norm_rope(q[h], q_norm, cos[pos], sin[pos], has_norm, eps, inv_head_dim), att_scale)
        kr = norm_rope(k[g], k_norm, cos[pos], sin[pos], has_norm, eps, inv_head_dim)
        if g * gqa_group == h:
            k_rot[g] = kr
        q4 = qr.reshape(32, 4)
        ms, ls, os = [], [], []
        for w in range(16):
            if w == 0:
                m, l, o = dot128(q4, kr.reshape(32, 4)), F32(1.0), v[g].reshape(32, 4).copy()
            else:
                m, l, o = NEG_BIG, F32(0.0), np.zeros((32, 4), F32)
            for t in range(w, pos, 16):
                s = dot128(q4, k_cache[g, t].reshape(32, 4))
                m2 = fmax(m, s)
                a, b = softmax_weight(m, m2), softmax_weight(s, m2)
                m, l = m2, fma(l, a, b)
                o = fma(b, v_cache[g, t].reshape(32, 4), mul(o, a))
            ms.append(m), ls.append(l), os.append(o)
        big_m = butterfly(np.array(ms, F32)[np.arange(32) & 15], (8, 4, 2, 1), fmax)[0]
        acc_l, acc_o = F32(0.0), np.zeros((32, 4), F32)
        for w in range(16):
            wt = softmax_weight(ms[w], big_m)
            acc_l = fma(ls[w], wt, acc_l)
            acc_o = fma(os[w], wt, acc_o)
        out[h] = mul(acc_o, mufu("RCP", acc_l)).ravel()
    for g, kr in k_rot.items():
        k_cache[g, pos], v_cache[g, pos] = kr, v[g]
    return out, k_cache, v_cache


def argmax(logits):
    """The index of the largest logit, the smallest such index on ties. NaN
    logits are skipped; if none is larger than -inf the result is 0."""
    v = np.where(np.isnan(logits), -np.inf, logits)
    if not len(v) or v.max() == -np.inf:
        return 0
    return int(np.flatnonzero(v == v.max())[0])


def argmax_blocks(logits, blocks=64, threads=256):
    """k_argmax_p1's output: block b's winner (value, index), or (-inf, 0).
    Thread t of block b reads logits[4n..4n+3] for n = threads * b + t, then
    n + threads * blocks, ..."""
    i = np.arange(len(logits))
    owner = (i // 4) % (threads * blocks) // threads
    vals, idxs = np.full(blocks, -np.inf, F32), np.zeros(blocks, np.uint32)
    for b in range(blocks):
        sel = i[owner == b]
        if len(sel):
            k = argmax(logits[sel])
            if logits[sel][k] > -np.inf:
                vals[b], idxs[b] = logits[sel][k], sel[k]
    return vals, idxs
