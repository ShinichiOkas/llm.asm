# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Chunkwise WY Gated DeltaNet prefill (SM120 k_delta_chunk_prep + k_delta_chunk_state)
against the token-by-token recurrence of k_delta128_prefill.

The model follows the kernels step for step: FP32 math where the kernels use FP32,
FP16 rounding at every FP16 store and HMMA operand, the 32-entry column permutation
of the chunk record, and the per-lane m16n8k16 fragment indexing of the state
kernel (4 warps x 32 lanes, partials reduced in warp order).

    uv run tests/test_delta_wy.py
    make test-wy-tail  # also emulate the SM120 kernels
"""
import sys

import numpy as np

C = 32          # chunk length
D = 128         # head dim (k and v)
INV_SQRT_D = np.float32(1.0 / np.sqrt(128.0))
f16, f32 = np.float16, np.float32

# Column order inside every 32-entry segment of a record row: position
# 8*tq + 4*s + e holds column 16*s + (2tq, 2tq+1, 2tq+8, 2tq+9)[e], so lane tq
# reads its two k16 steps of B fragments with one 128-bit load.
PERM = np.array([16 * s + (2 * tq, 2 * tq + 1, 2 * tq + 8, 2 * tq + 9)[e]
                 for tq in range(4) for s in range(2) for e in range(4)])
POS = np.argsort(PERM)          # column -> position


def pos_of(q):
    """Kernel 1's ALU form of POS (q = column within a 32-segment)."""
    s, r = q >> 4, q & 15
    tq = (r & 7) >> 1
    e = (r & 1) + ((r >> 3) << 1)
    return 8 * tq + 4 * s + e


assert all(pos_of(q) == POS[q] for q in range(32))

# Record layout per (head, chunk), bytes: W [32 i][128 k] f16, Qdec [32][128],
# KeT [128 k][32 i], UT [128 v][32 i], M [32 i][32 j], gtot f32 (+12 pad).
OFF_W, OFF_Q, OFF_KE, OFF_U, OFF_M, OFF_G = 0, 8192, 16384, 24576, 32768, 34816
REC = 34832


def ref_recurrence(q, k, v, g, beta, S, dtype):
    """k_delta128_prefill: S[h] is [128 v][128 k] (state layout)."""
    T, Hv = g.shape
    Hk = q.shape[1]
    S = S.astype(dtype).copy()
    out = np.zeros((T, Hv, D), dtype)
    for t in range(T):
        for h in range(Hv):
            kh = h & (Hk - 1)
            kt, qt = k[t, kh].astype(dtype), q[t, kh].astype(dtype)
            pred = (S[h] @ kt) * dtype(g[t, h])
            delta = (v[t, h].astype(dtype) - pred) * dtype(beta[t, h])
            S[h] = S[h] * dtype(g[t, h]) + delta[:, None] * kt[None, :]
            out[t, h] = (S[h] @ qt) * dtype(INV_SQRT_D)
    return out, S


def seq_dot(a, b):
    """FP32 FFMA chain over the last axis, index 0 first."""
    acc = np.zeros(np.broadcast_shapes(a.shape[:-1], b.shape[:-1]), f32)
    for d in range(a.shape[-1]):
        acc = (acc + a[..., d] * b[..., d]).astype(f32)
    return acc


def chunk_prep(q, k, v, lg, beta, Hk):
    """k_delta_chunk_prep for every (head, chunk): returns the record bytes."""
    T, Hv = lg.shape
    nC = T // C
    rec = np.zeros((Hv, nC, REC), np.uint8)
    for h in range(Hv):
        kh = h & (Hk - 1)
        for c in range(nC):
            t0 = c * C
            K = k[t0:t0 + C, kh].astype(f32)        # [i][d]
            Q = q[t0:t0 + C, kh].astype(f32)
            V = v[t0:t0 + C, h].astype(f32)
            l = lg[t0:t0 + C, h].astype(f32)
            b = beta[t0:t0 + C, h].astype(f32)
            cum = np.zeros(C, f32)
            run = f32(0)
            for i in range(C):
                run = f32(run + l[i])
                cum[i] = run
            eg = np.exp2(cum).astype(f32)
            bg = (b * eg).astype(f32)
            eend = np.exp2((cum[C - 1] - cum).astype(f32)).astype(f32)
            gtot = f32(np.exp2(cum[C - 1]))
            KK = seq_dot(K[:, None, :], K[None, :, :])
            QK = seq_dot(Q[:, None, :], K[None, :, :])
            # FMNMX with 0 before EX2: i < j entries are masked, and stay finite.
            e = np.exp2(np.minimum((cum[:, None] - cum[None, :]).astype(f32), f32(0))).astype(f32)
            ii, jj = np.meshgrid(np.arange(C), np.arange(C), indexing="ij")
            negA = np.where(ii > jj, -((e * KK).astype(f32) * b[:, None]).astype(f32), f32(0)).astype(f32)
            M = np.where(ii >= jj, (e * QK).astype(f32), f32(0)).astype(f32)
            # Forward substitution, one column per thread: (I + A) [W U] = [bg*K  b*V].
            W = (bg[:, None] * K).astype(f32)
            U = (b[:, None] * V).astype(f32)
            for i in range(1, C):
                for j in range(i):
                    W[i] = (W[i] + negA[i, j] * W[j]).astype(f32)
                    U[i] = (U[i] + negA[i, j] * U[j]).astype(f32)
            Qd = (eg[:, None] * Q).astype(f32)
            Ke = (eend[:, None] * K).astype(f32)
            r = rec[h, c]

            def put(off, mat):      # mat: rows x (32*n) -> f16, permuted per 32-segment
                rows, cols = mat.shape
                perm = mat.reshape(rows, cols // 32, 32)[:, :, PERM].reshape(rows, cols)
                r[off:off + rows * cols * 2] = np.frombuffer(perm.astype(f16).tobytes(), np.uint8)
            put(OFF_W, W)
            put(OFF_Q, Qd)
            put(OFF_KE, Ke.T)
            put(OFF_U, U.T)
            put(OFF_M, M)
            r[OFF_G:OFF_G + 4] = np.frombuffer(np.array([gtot], f32).tobytes(), np.uint8)
    return rec


def mma(a, b, c):
    """m16n8k16: A[16][16] f16, B[16][8] f16, C[16][8] f32 -> f32."""
    return (a.astype(f32) @ b.astype(f32) + c).astype(f32)


def chunk_state(rec, state, Hv, T):
    """k_delta_chunk_state with grid (Hv, 8): one CTA per head and 16 value columns.
    Every array below is indexed [warp][lane] the way the kernel holds registers."""
    nC = T // C
    out = np.zeros((T, Hv, D), f32)
    state = state.astype(f32).copy()
    lane = np.arange(32)
    g, tq = lane >> 2, lane & 3
    w = np.arange(4)[:, None]
    for h in range(Hv):
        for vb in range(8):
            # S^T C fragments: Sreg[w][lane][n][e], n-tile n covers k = 32w + 8n.
            Sreg = np.zeros((4, 32, 4, 4), f32)
            for n in range(4):
                kk = 32 * w + 8 * n + 2 * tq
                for e, (dv, dk) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
                    Sreg[:, :, n, e] = state[h, vb * 16 + g + dv, kk + dk]
            for c in range(nC):
                r = rec[h, c]

                def h16(off, count):
                    return np.frombuffer(r[off:off + 2 * count].tobytes(), f16)
                Wm = h16(OFF_W, 32 * 128).reshape(32, 128)     # permuted columns
                Qm = h16(OFF_Q, 32 * 128).reshape(32, 128)
                Ke = h16(OFF_KE, 128 * 32).reshape(128, 32)
                Ut = h16(OFF_U, 128 * 32).reshape(128, 32)
                Mm = h16(OFF_M, 32 * 32).reshape(32, 32)
                gtot = np.frombuffer(r[OFF_G:OFF_G + 4].tobytes(), f32)[0]
                # 128-bit B-fragment loads: lane (g, tq) reads positions 8tq..8tq+7.
                P1 = np.zeros((4, 32, 4, 4), f32)
                P2 = np.zeros((4, 32, 4, 4), f32)
                for wi in range(4):
                    Sh = Sreg[wi].astype(f16)
                    for ni in range(4):
                        # LDG.128 at W[8ni + g][32w + 8tq]: (s0: b0 b1, s1: b0 b1)
                        rows = 8 * ni + g
                        wv = Wm[rows[:, None], 32 * wi + 8 * tq[:, None] + np.arange(8)]
                        qv = Qm[rows[:, None], 32 * wi + 8 * tq[:, None] + np.arange(8)]
                        for s in range(2):
                            A = np.zeros((16, 16), f16)
                            Bw = np.zeros((16, 8), f16)
                            Bq = np.zeros((16, 8), f16)
                            for L in range(32):
                                G, T4 = L >> 2, L & 3
                                a = (Sh[L, 2 * s, 0], Sh[L, 2 * s, 1], Sh[L, 2 * s, 2], Sh[L, 2 * s, 3],
                                     Sh[L, 2 * s + 1, 0], Sh[L, 2 * s + 1, 1], Sh[L, 2 * s + 1, 2], Sh[L, 2 * s + 1, 3])
                                A[G, 2 * T4], A[G, 2 * T4 + 1] = a[0], a[1]
                                A[G + 8, 2 * T4], A[G + 8, 2 * T4 + 1] = a[2], a[3]
                                A[G, 2 * T4 + 8], A[G, 2 * T4 + 9] = a[4], a[5]
                                A[G + 8, 2 * T4 + 8], A[G + 8, 2 * T4 + 9] = a[6], a[7]
                                b = wv[L, 4 * s:4 * s + 4]
                                Bw[2 * T4, G], Bw[2 * T4 + 1, G], Bw[2 * T4 + 8, G], Bw[2 * T4 + 9, G] = b
                                b = qv[L, 4 * s:4 * s + 4]
                                Bq[2 * T4, G], Bq[2 * T4 + 1, G], Bq[2 * T4 + 8, G], Bq[2 * T4 + 9, G] = b
                            Cw = frag_to_c(P1[wi, :, ni])
                            Cq = frag_to_c(P2[wi, :, ni])
                            P1[wi, :, ni] = c_to_frag(mma(A, Bw, Cw))
                            P2[wi, :, ni] = c_to_frag(mma(A, Bq, Cq))
                # Reduce partials in warp order (every warp computes the same sums).
                red1 = ((P1[0] + P1[1]).astype(f32) + P1[2]).astype(f32)
                red1 = (red1 + P1[3]).astype(f32)
                red2 = ((P2[0] + P2[1]).astype(f32) + P2[2]).astype(f32)
                red2 = (red2 + P2[3]).astype(f32)
                # U^T: two LDG.128 per lane (rows vb*16 + g and + 8), positions 8tq..+7.
                ua = Ut[(vb * 16 + g)[:, None], 8 * tq[:, None] + np.arange(8)].astype(f32)
                ub = Ut[(vb * 16 + g + 8)[:, None], 8 * tq[:, None] + np.arange(8)].astype(f32)
                Vn = np.zeros((32, 4, 4), f32)
                for n in range(4):
                    Vn[:, n, 0] = ua[:, 2 * n] - red1[:, n, 0]
                    Vn[:, n, 1] = ua[:, 2 * n + 1] - red1[:, n, 1]
                    Vn[:, n, 2] = ub[:, 2 * n] - red1[:, n, 2]
                    Vn[:, n, 3] = ub[:, 2 * n + 1] - red1[:, n, 3]
                Vh = Vn.astype(f16)
                # O^T n-tile wi: C = red2 n-tile wi, B = M rows 8wi + g (LDG.128 at 8tq).
                for wi in range(4):
                    mv = Mm[(8 * wi + g)[:, None], 8 * tq[:, None] + np.arange(8)]
                    acc = frag_to_c(red2[:, wi])
                    for s in range(2):
                        A = vfrag_to_a(Vh, s)
                        B = np.zeros((16, 8), f16)
                        for L in range(32):
                            G, T4 = L >> 2, L & 3
                            B[2 * T4, G], B[2 * T4 + 1, G], B[2 * T4 + 8, G], B[2 * T4 + 9, G] = mv[L, 4 * s:4 * s + 4]
                        acc = mma(A, B, acc)
                    o = c_to_frag(acc) * INV_SQRT_D
                    for L in range(32):
                        G, T4 = L >> 2, L & 3
                        t = c * C + 8 * wi + 2 * T4
                        col = vb * 16 + G
                        out[t, h, col] = o[L, 0]
                        out[t + 1, h, col] = o[L, 1]
                        out[t, h, col + 8] = o[L, 2]
                        out[t + 1, h, col + 8] = o[L, 3]
                # S^T(w) = gtot * S^T(w) + Vnew^T @ Ke[:, 32w..]; B = KeT rows 32w + 8n + g.
                for wi in range(4):
                    for n in range(4):
                        kv = Ke[(32 * wi + 8 * n + g)[:, None], 8 * tq[:, None] + np.arange(8)]
                        acc = frag_to_c((Sreg[wi, :, n] * gtot).astype(f32))
                        for s in range(2):
                            A = vfrag_to_a(Vh, s)
                            B = np.zeros((16, 8), f16)
                            for L in range(32):
                                G, T4 = L >> 2, L & 3
                                B[2 * T4, G], B[2 * T4 + 1, G], B[2 * T4 + 8, G], B[2 * T4 + 9, G] = kv[L, 4 * s:4 * s + 4]
                            acc = mma(A, B, acc)
                        Sreg[wi, :, n] = c_to_frag(acc)
            for n in range(4):
                kk = 32 * w + 8 * n + 2 * tq
                for e, (dv, dk) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
                    state[h, vb * 16 + g + dv, kk + dk] = Sreg[:, :, n, e]
    return out, state


def frag_to_c(fr):
    """[32 lanes][4] C fragment -> [16][8]."""
    Cm = np.zeros((16, 8), f32)
    for L in range(32):
        G, T4 = L >> 2, L & 3
        Cm[G, 2 * T4], Cm[G, 2 * T4 + 1], Cm[G + 8, 2 * T4], Cm[G + 8, 2 * T4 + 1] = fr[L]
    return Cm


def c_to_frag(Cm):
    fr = np.zeros((32, 4), f32)
    for L in range(32):
        G, T4 = L >> 2, L & 3
        fr[L] = Cm[G, 2 * T4], Cm[G, 2 * T4 + 1], Cm[G + 8, 2 * T4], Cm[G + 8, 2 * T4 + 1]
    return fr


def vfrag_to_a(Vh, s):
    """V_new^T A fragment for k16 step s: n-tiles 2s (a0, a1) and 2s + 1 (a2, a3)."""
    A = np.zeros((16, 16), f16)
    for L in range(32):
        G, T4 = L >> 2, L & 3
        A[G, 2 * T4], A[G, 2 * T4 + 1] = Vh[L, 2 * s, 0], Vh[L, 2 * s, 1]
        A[G + 8, 2 * T4], A[G + 8, 2 * T4 + 1] = Vh[L, 2 * s, 2], Vh[L, 2 * s, 3]
        A[G, 2 * T4 + 8], A[G, 2 * T4 + 9] = Vh[L, 2 * s + 1, 0], Vh[L, 2 * s + 1, 1]
        A[G + 8, 2 * T4 + 8], A[G + 8, 2 * T4 + 9] = Vh[L, 2 * s + 1, 2], Vh[L, 2 * s + 1, 3]
    return A


def check_masked(build, q, k, v, lg, beta, S0):
    from check_p20_prefill import emu, load, pk

    kernels = load(build)
    ok = True
    cases = ((64, 0), (65, 1), (70, 6), (71, 0), (95, 0), (127, 0),
             (137, 9), (138, 0), (257, 0))
    for t, tail in cases:
        mem = emu.Memory()

        def buf(x):
            # End each input at an unmapped page so even one extra LDG fails.
            size = (x.nbytes + mem.PAGE - 1) // mem.PAGE * mem.PAGE
            va = mem.alloc(size, mem.PAGE) + size - x.nbytes
            mem.put(va, x)
            return va

        nc = (t - tail + C - 1) // C
        inputs = [x[:t, :1] for x in (q, k, v, lg, beta)]
        rec = mem.alloc(nc * REC)
        prep = pk(*[("q", buf(x)) for x in inputs], ("q", rec),
                  ("i", 1), ("i", 1), ("i", D), ("i", nc), ("i", t))
        kernels.launch("k_delta_chunk_prep", (1, nc), 128, prep, mem, shmem=0xab00, regs=96)
        state = buf(S0[:1])
        capacity = max(nc * C, t + 1)
        out = buf(np.full((capacity, D), -12345, f32))
        args = pk(("q", rec), ("q", state), ("q", out), ("i", D), ("i", nc), ("i", t))
        kernels.launch("k_delta_chunk_state", (1, 8), 128, args, mem, shmem=0x8000, regs=120)
        if tail:
            # C2 consumes the precomputed sigmoid and g, and resumes the
            # FP32 state without revisiting the prefix.
            first = t - tail
            suffix = [buf(x[first:]) for x in inputs[:3]]
            suffix.extend((buf(np.exp2(inputs[3][first:])), buf(inputs[4][first:])))
            args = pk(*[("q", va) for va in suffix], ("q", state), ("q", out + first * D * 4),
                      ("i", 1), ("i", 1), ("i", D), ("i", tail))
            kernels.launch("k_delta128_prefill_c2", (D // 8,), 128, args, mem, regs=116)
        got = mem.get(out, f32, capacity * D).reshape(-1, 1, D)
        final = mem.get(state, f32, D * D).reshape(1, D, D)
        Q, K, V, L, B = inputs
        ref, expected = ref_recurrence(Q, K, V, np.exp2(L), B, S0[:1], np.float64)
        eo, es = err(got[:t], ref), err(final, expected)
        untouched = (got[t:] == -12345).all()
        print(f"WY SASS T={t} C2={tail} vs FP64: out {eo:.3e} state {es:.3e} guard={untouched}")
        ok &= eo < 1e-3 and es < 1e-3 and untouched
    return ok


def err(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def main():
    rng = np.random.default_rng(1234)
    T, Hk, Hv = 512, 2, 4
    q = rng.standard_normal((T, Hk, D)).astype(f32)
    k = rng.standard_normal((T, Hk, D)).astype(f32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)      # k_conv4_l2_fused L2-normalizes q and k
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = (rng.standard_normal((T, Hv, D)) * 2.0).astype(f32)
    # Per-head decay regimes: slow, medium, fast (g ~ 0.3) and mixed with bursts.
    A = np.array([-1.0, -4.0, -16.0, -8.0], f32)
    x = (rng.standard_normal((T, Hv)) * 2.0 - 3.0).astype(f32)
    sp = np.log1p(np.exp(x)).astype(f32)
    lg = (A[None, :] * sp * np.float32(np.log2(np.e))).astype(f32)   # log2 g
    lg[100:110, 3] = -30.0                                           # g ~ 1e-9: underflow path
    g = np.exp2(lg).astype(f32)
    beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((T, Hv))))).astype(f32)
    # Starting state: the recurrence run over 256 earlier tokens.
    k0 = rng.standard_normal((256, Hk, D)).astype(f32)
    k0 /= np.linalg.norm(k0, axis=-1, keepdims=True)
    _, S0 = ref_recurrence(k0, k0, (rng.standard_normal((256, Hv, D)) * 2).astype(f32),
                           np.full((256, Hv), 0.97, f32), np.full((256, Hv), 0.5, f32),
                           np.zeros((Hv, D, D), f32), np.float64)
    S0 = S0.astype(f32)

    out64, S64 = ref_recurrence(q, k, v, g, beta, S0, np.float64)
    out32, S32 = ref_recurrence(q, k, v, g, beta, S0, np.float32)
    rec = chunk_prep(q, k, v, lg, beta, Hk)
    outw, Sw = chunk_state(rec, S0, Hv, T)

    e_out, e_st = err(outw, out64), err(Sw, S64)
    e32_out, e32_st = err(out32, out64), err(S32, S64)
    print(f"T={T} Hv={Hv} Hk={Hk} chunks={T // C}")
    print(f"scalar FP32 recurrence vs FP64: out {e32_out:.3e}  state {e32_st:.3e}")
    print(f"chunkwise WY (FP16 operands) vs FP64: out {e_out:.3e}  state {e_st:.3e}  (max|err| / max|ref|)")
    print(f"chunkwise WY vs FP32 recurrence: out {err(outw, out32):.3e}  state {err(Sw, S32):.3e}")
    ok = e_out < 1e-3 and e_st < 1e-3
    if len(sys.argv) > 1:
        ok &= check_masked(sys.argv[1], q, k, v, lg, beta, S0)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
