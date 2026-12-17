"""Thread-level simulation of the SM120 32-token grouped MoE HMMA kernels.

Mirrors kernels_sm120.asm (MOE_GROUPED_HMMA_SM120): descriptor table, per-thread
pointers and SMEM swizzle, the Q4_K/Q5_K dequantizer bit by bit (FP16 HADD2/HFMA2),
LDSM.16.M88.4 per-lane addressing, HMMA.16816 fragments, the epilogue transpose and
read-back, SwiGLU (Gate/Up) and prob * scatter (Down). The reference dequantizes with
llama.cpp's get_scale_min_k4 formulas and multiplies whole rows.

Weights use d, dmin in [2^-10, 2^-6] and X small integers, so every FP16 weight times
X is exact and every sum is exact in float64: any indexing error shows as a nonzero
difference, and a correct kernel gives exactly 0.

    python3 tests/sim_moe_hmma_sm120.py
"""
import numpy as np

QK = 256
Q4K_BYTES, Q5K_BYTES = 144, 176
STAGE1 = 0x1800
SMEM_BYTES = 0x3000


def f16_bits(x):
    return int(np.array(x, np.float16).view(np.uint16))


def bits_f16(b):
    return float(np.array(b & 0xFFFF, np.uint16).view(np.float16))


def f32_bits(x):
    return int(np.array(x, np.float32).view(np.uint32))


def bits_f32(b):
    return float(np.array(b & 0xFFFFFFFF, np.uint32).view(np.float32))


def u32(b, off):
    return int.from_bytes(bytes(b[off:off + 4]), "little")


# ---------------------------------------------------------------- weights
def make_blocks(rng, rows, K, q5):
    nb = K // QK
    size = Q5K_BYTES if q5 else Q4K_BYTES
    out = np.zeros((rows, nb * size), np.uint8)
    for r in range(rows):
        for b in range(nb):
            blk = bytearray(size)
            d = rng.uniform(2.0 ** -10, 2.0 ** -6)
            dmin = rng.uniform(2.0 ** -10, 2.0 ** -6)
            blk[0:2] = f16_bits(d).to_bytes(2, "little")
            blk[2:4] = f16_bits(dmin).to_bytes(2, "little")
            blk[4:16] = rng.integers(0, 256, 12, dtype=np.uint8).tobytes()
            if q5:
                blk[16:48] = rng.integers(0, 256, 32, dtype=np.uint8).tobytes()
                blk[48:176] = rng.integers(0, 256, 128, dtype=np.uint8).tobytes()
            else:
                blk[16:144] = rng.integers(0, 256, 128, dtype=np.uint8).tobytes()
            out[r, b * size:(b + 1) * size] = np.frombuffer(bytes(blk), np.uint8)
    return out


def scale_min_k4(j, s):
    if j < 4:
        return s[j] & 63, s[j + 4] & 63
    return (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)


def fma16(a, b, c):
    """FP16 fused a * b - c (HFMA2 with negated C): one rounding."""
    return np.float16(np.float64(a) * np.float64(b) - np.float64(c))


def ref_dequant_row(row, K, q5):
    """llama.cpp dequantize_row_q{4,5}_K, with the kernel's FP16 rounding of d*sc, dmin*m
    and of the fused result."""
    size = Q5K_BYTES if q5 else Q4K_BYTES
    y = np.zeros(K, np.float64)
    for b in range(K // QK):
        blk = row[b * size:(b + 1) * size]
        d = bits_f16(int(blk[0]) | int(blk[1]) << 8)
        dmin = bits_f16(int(blk[2]) | int(blk[3]) << 8)
        s = [int(v) for v in blk[4:16]]
        qh = blk[16:48] if q5 else None
        qs = blk[48:176] if q5 else blk[16:144]
        for j in range(4):
            for h in range(2):
                sc, m = scale_min_k4(2 * j + h, s)
                ds = np.float16(np.float32(d) * np.float32(sc))
                dm = np.float16(np.float32(dmin) * np.float32(m))
                for l in range(32):
                    q = (int(qs[32 * j + l]) >> (4 * h)) & 15
                    if q5 and (int(qh[l]) >> (2 * j + h)) & 1:
                        q += 16
                    y[b * QK + 64 * j + 32 * h + l] = float(fma16(ds, np.float16(q), dm))
    return y


# ---------------------------------------------------------------- kernel pieces
def unpack_hdr(w):
    """MZ_UNPACK_HDR: w = 4 header words -> d, dmin (f32), sc03, sc47, m03, m47."""
    d = float(np.float32(bits_f16(w[0])))
    dmin = float(np.float32(bits_f16(w[0] >> 16)))
    sc03 = w[1] & 0x3F3F3F3F
    m03 = w[2] & 0x3F3F3F3F
    r0 = (w[1] >> 2) & 0x30303030
    r1 = (w[2] >> 2) & 0x30303030
    r2 = w[3] >> 4
    sc47 = (w[3] & 0x0F0F0F0F) | r0
    m47 = (r2 & 0x0F0F0F0F) | r1
    return [d, dmin, sc03, sc47, m03, m47]


def prmt(a, sel):
    """PRMT a, sel, RZ (only selectors 0..3 = a bytes, 4..7 = RZ bytes)."""
    out = 0
    for i in range(4):
        s = (sel >> (4 * i)) & 7
        byte = (a >> (8 * s)) & 0xFF if s < 4 else 0
        out |= byte << (8 * i)
    return out


def h2(lo, hi):
    return (f16_bits(lo) & 0xFFFF) | (f16_bits(hi) & 0xFFFF) << 16


def h2_unpack(w):
    return np.float16(bits_f16(w)), np.float16(bits_f16(w >> 16))


def hadd2(a, b):
    a0, a1 = h2_unpack(a)
    b0, b1 = h2_unpack(b)
    return h2(np.float16(a0 + b0), np.float16(a1 + b1))


def hfma2_negc(a, b, c):
    a0, a1 = h2_unpack(a)
    b0, b1 = h2_unpack(b)
    c0, c1 = h2_unpack(c)
    return h2(fma16(a0, b0, c0), fma16(a1, b1, c1))


def mz_scale(hdr, kc, hi, odd):
    d, dmin, sc03, sc47, m03, m47 = hdr
    p2 = (kc & 2) != 0
    r14 = sc47 if p2 else sc03
    r15 = m47 if p2 else m03
    if odd:
        r14 >>= 16
        r15 >>= 16
    if not hi:
        r14 = bits_f32((r14 & 0xFF) | 0x4B000000) - 8388608.0
        r15 = bits_f32((r15 & 0xFF) | 0x4B000000) - 8388608.0
    else:
        r14 = bits_f32((r14 & 0xFF00) | 0x47000000) - 32768.0
        r15 = bits_f32((r15 & 0xFF00) | 0x47000000) - 32768.0
    r14 = np.float16(np.float32(d) * np.float32(r14))
    r15 = np.float16(np.float32(dmin) * np.float32(r15))
    return h2(r14, r14), h2(r15, r15)


def mz_deq(hdr, qs, qh, kc, hi, odd, q5):
    """MZ_Q4K_DEQ / MZ_Q5K_DEQ: 16 FP16 weights as 8 FP16x2 words. qh is mutated (>>= 1)."""
    r14, r15 = mz_scale(hdr, kc, hi, odd)
    hib = [0] * 8
    if q5:
        r8 = [qh[i] & 0x01010101 for i in range(4)]
        for i in range(4):
            qh[i] >>= 1
        if not hi:
            r8 = [(v << 4) & 0xFFFFFFFF for v in r8]
            for i in range(4):
                hib[2 * i] = prmt(r8[i], 0x4140)
                hib[2 * i + 1] = prmt(r8[i], 0x4342)
        else:
            for i in range(4):
                hib[2 * i] = prmt(r8[i], 0x1404)
                hib[2 * i + 1] = prmt(r8[i], 0x3424)
    r = []
    for i in range(4):
        r.append(prmt(qs[i], 0x4140))
        r.append(prmt(qs[i], 0x4342))
    c_add = 0x64006400 if not hi else 0x54005400
    c_sub = 0xE400E400 if not hi else 0xD400D400
    mask = 0x000F000F if not hi else 0x00F000F0
    r = [(v & mask) | c_add for v in r]
    if q5:
        r = [v | hib[i] for i, v in enumerate(r)]
    r = [hadd2(v, c_sub) for v in r]
    r = [hfma2_negc(r14, v, r15) for v in r]
    return r


class Smem:
    def __init__(self, fill=None):
        # Stale contents: random bytes (NaN/Inf FP16 included) must never reach a valid output.
        self.b = bytearray(fill.integers(0, 256, SMEM_BYTES, dtype=np.uint8).tobytes()) if fill is not None \
            else bytearray(SMEM_BYTES)
        self.written = {}

    def sts(self, addr, words, tid, phase):
        assert addr % (4 * len(words)) == 0 and 0 <= addr and addr + 4 * len(words) <= SMEM_BYTES, hex(addr)
        for i, w in enumerate(words):
            a = addr + 4 * i
            key = (phase, a)
            assert key not in self.written or self.written[key] == tid, ("SMEM write race", hex(a), phase)
            self.written[key] = tid
            self.b[a:a + 4] = (w & 0xFFFFFFFF).to_bytes(4, "little")

    def lds32(self, addr):
        assert addr % 4 == 0 and 0 <= addr < SMEM_BYTES
        return u32(self.b, addr)


def swz(row, chunk):
    return row * 64 + ((chunk ^ ((row >> 1) & 3)) * 16)


def thread_offsets(tid):
    lane, warp = tid & 31, tid >> 5
    row, half = tid >> 1, tid & 1
    as0 = row * 64 + ((((row >> 1) & 3) ^ (half * 2)) * 16)
    as1 = as0 ^ 16
    xt, xq = tid >> 2, tid & 3
    xs = 0x1000 + xt * 64 + ((xq ^ ((xt >> 1) & 3)) * 16)
    r_a, h_a = lane & 15, lane >> 4
    la0 = warp * 0x400 + r_a * 64 + ((h_a ^ ((r_a >> 1) & 3)) * 16)
    la1 = la0 ^ 0x20
    r_b = (lane >> 4) * 8 + (lane & 7)
    h_b = (lane >> 3) & 1
    lb0 = 0x1000 + r_b * 64 + ((h_b ^ ((r_b >> 1) & 3)) * 16)
    lb1 = lb0 ^ 0x20
    return dict(row=row, half=half, as0=as0, as1=as1, xt=xt, xq=xq, xs=xs,
                la0=la0, la1=la1, lb0=lb0, lb1=lb1)


def ldsm_x4(smem, addrs):
    """LDSM.16.M88.4: lane l supplies the row address of matrix l >> 3, row l & 7.
    Returns regs[lane][i] = 32-bit word at row (lane >> 2) of matrix i, cols 2*(lane & 3)."""
    regs = []
    for lane in range(32):
        regs.append([smem.lds32(addrs[8 * i + (lane >> 2)] + 4 * (lane & 3)) for i in range(4)])
    return regs


def frag_a(regs):
    """m16n8k16 A fragment (4 regs/lane) -> 16 x 16 matrix (row = M, col = K)."""
    A = np.zeros((16, 16))
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for i, (r, c) in enumerate([(g, 2 * t), (g + 8, 2 * t), (g, 2 * t + 8), (g + 8, 2 * t + 8)]):
            lo, hi = h2_unpack(regs[lane][i])
            A[r, c], A[r, c + 1] = lo, hi
    return A


def frag_b(regs, base):
    """m16n8k16 B fragment (regs base, base+1 per lane) -> 16 x 8 matrix (row = K, col = N)."""
    B = np.zeros((16, 8))
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for i, k in enumerate([2 * t, 2 * t + 8]):
            lo, hi = h2_unpack(regs[lane][base + i])
            B[k, g], B[k + 1, g] = lo, hi
    return B


def hmma_stage(smem, offs, stage, acc, narrow):
    """MZ_HMMA for all 4 warps. acc[warp][tile] = 16 x 8 float64 block (rows of the warp,
    tokens 8*tile..). Built from the per-lane LDSM addresses only."""
    for w in range(4):
        lanes = [offs[32 * w + l] for l in range(32)]
        for kk, (ka, kb) in enumerate([("la0", "lb0"), ("la1", "lb1")]):
            A = frag_a(ldsm_x4(smem, [o[ka] + stage for o in lanes]))
            B01 = ldsm_x4(smem, [o[kb] + stage for o in lanes])
            tiles = [frag_b(B01, 0), frag_b(B01, 2)]
            if not narrow:
                B23 = ldsm_x4(smem, [o[kb] + stage + 0x400 for o in lanes])
                tiles += [frag_b(B23, 0), frag_b(B23, 2)]
            for j, B in enumerate(tiles):
                acc[w][j] = acc[w][j] + A @ B


def acc_frag(acc_tile, lane):
    g, t = lane >> 2, lane & 3
    return [acc_tile[g, 2 * t], acc_tile[g, 2 * t + 1], acc_tile[g + 8, 2 * t], acc_tile[g + 8, 2 * t + 1]]


# ---------------------------------------------------------------- one CTA
def run_cta(bm, desc, P, out, writes):
    e, t_base, cnt, off = desc
    q5, gu, K, M = P["q5"], P["gu"], P["K"], P["M"]
    blk_bytes = Q5K_BYTES if q5 else Q4K_BYTES
    qs_base = 48 if q5 else 16
    rem = cnt - t_base
    idx0 = off + t_base
    if rem <= 0:
        return
    rem = min(rem, 64)
    offs = [thread_offsets(t) for t in range(128)]
    # Row base per loader thread
    bb = []
    for t in range(128):
        row = offs[t]["row"]
        if gu:
            W = P["Wu"] if row >= 32 else P["Wg"]
            m_row = bm * 32 + (row & 31)
        else:
            W = P["Wd"]
            m_row = bm * 64 + row
        bb.append((W, e * M + m_row))
    qoff = [qs_base + offs[t]["half"] * 16 for t in range(128)]
    n_chunks = K // 64
    while True:
        smem = Smem(P["rng"])
        narrow = rem <= 16
        acc = [[np.zeros((16, 8)) for _ in range(4)] for _ in range(4)]
        st = []
        for t in range(128):
            o = offs[t]
            xt, xq = o["xt"], o["xq"]
            p0 = xt < rem
            idx = idx0 + xt
            if gu:
                tok = P["sorted_tok"][idx] if p0 else 0
            else:
                tok = idx
            st.append(dict(p0=p0, row=tok, gx=xq * 8, gb=0, gq=qoff[t], kc=-n_chunks))
        X = P["X"]

        def ldg16(t, ptr):
            W, r = bb[t]
            return [u32(W[r], ptr + 4 * i) for i in range(4)]

        def xload(t):
            s = st[t]
            return [float(np.float16(X[s["row"], s["gx"] + i])) if s["p0"] else None for i in range(8)]

        def xstore(t, xs_vals, stage, phase):
            s = st[t]
            if s["p0"]:
                words = [h2(np.float16(xs_vals[2 * i]), np.float16(xs_vals[2 * i + 1])) for i in range(4)]
                smem.sts(offs[t]["xs"] + stage, words, t, phase)
            s["gx"] += 32

        def deq_store(t, hi, which, odd, stage, phase):
            s = st[t]
            ws = mz_deq(s["hdr"], s[which], s.get("qh"), s["kc"], hi, odd, q5)
            smem.sts(offs[t]["as0"] + stage, ws[0:4], t, phase)
            smem.sts(offs[t]["as1"] + stage, ws[4:8], t, phase)

        def load_sb(t, with_hdr):
            s = st[t]
            if with_hdr:
                s["hdr"] = unpack_hdr(ldg16(t, s["gb"]))
                if q5:
                    s["qh"] = ldg16(t, s["gb"] + (32 if offs[t]["half"] else 16))
            s["qa"] = ldg16(t, s["gq"])
            s["qb"] = ldg16(t, s["gq"] + 32)

        phase = 0
        # prologue
        for t in range(128):
            load_sb(t, True)
            xv = xload(t)
            deq_store(t, 0, "qa", 0, 0, phase)
            xstore(t, xv, 0, phase)
        while True:
            phase += 1  # A
            for t in range(128):
                xv = xload(t)
                deq_store(t, 1, "qa", 0, STAGE1, phase)
                xstore(t, xv, STAGE1, phase)
            hmma_stage(smem, offs, 0, acc, narrow)
            phase += 1  # B
            for t in range(128):
                xv = xload(t)
                deq_store(t, 0, "qb", 1, 0, phase)
                xstore(t, xv, 0, phase)
            hmma_stage(smem, offs, STAGE1, acc, narrow)
            phase += 1  # C
            for t in range(128):
                xv = xload(t)
                deq_store(t, 1, "qb", 1, STAGE1, phase)
                xstore(t, xv, STAGE1, phase)
            hmma_stage(smem, offs, 0, acc, narrow)
            phase += 1  # D
            more = None
            for t in range(128):
                s = st[t]
                s["kc"] += 2
                more = s["kc"] != 0
                if more:
                    p5 = (s["kc"] & 3) == 0
                    if p5:
                        s["gb"] += blk_bytes
                        s["gq"] += 64 + qs_base
                    else:
                        s["gq"] += 64
                    s["p5"] = p5
            hmma_stage(smem, offs, STAGE1, acc, narrow)
            if not more:
                break
            for t in range(128):
                s = st[t]
                load_sb(t, s["p5"])
                xv = xload(t)
                deq_store(t, 0, "qa", 0, 0, phase)
                xstore(t, xv, 0, phase)
        # epilogue transpose
        ep = Smem()
        for t in range(128):
            lane, warp = t & 31, t >> 5
            g, tt = lane >> 2, lane & 3
            m0 = warp * 16 + g
            b0 = tt * 2
            ep0 = b0 * 256 + ((m0 ^ (tt * 8)) << 2)
            ep1 = ep0 ^ 32
            for j in range(4):
                c = acc_frag(acc[warp][j], lane)
                for addr, v in [(ep0 + 2048 * j, c[0]), (ep0 + 2048 * j + 256, c[1]),
                                (ep1 + 2048 * j, c[2]), (ep1 + 2048 * j + 256, c[3])]:
                    assert addr < 0x2000
                    ep.sts(addr, [0], t, 0)
                    ep.vals = getattr(ep, "vals", {})
                    ep.vals[addr] = v

        def ep_swz(b, mloc):
            return b * 256 + ((mloc ^ (((b >> 1) & 3) * 8)) << 2)

        if gu:
            for t in range(128):
                mloc = (t & 7) * 4
                b = t >> 3
                for _ in range(2):
                    if not b < rem:
                        break
                    idx = idx0 + b
                    a = ep_swz(b, mloc)
                    up = [ep.vals[a + 128 + 4 * i] for i in range(4)]
                    gate = [ep.vals[a + 4 * i] for i in range(4)]
                    for i in range(4):
                        key = (idx, bm * 32 + mloc + i)
                        assert key not in writes, ("double write", key)
                        writes.add(key)
                        g = gate[i]
                        out[key] = g / (1.0 + np.exp(-g)) * up[i]
                    b += 16
        else:
            for t in range(128):
                mloc = (t & 15) * 4
                b = t >> 4
                for _ in range(4):
                    if not b < rem:
                        break
                    idx = idx0 + b
                    slot = P["sorted_slot"][idx]
                    prob = P["sorted_prob"][idx]
                    a = ep_swz(b, mloc)
                    for i in range(4):
                        key = (slot, bm * 64 + mloc + i)
                        assert key not in writes, ("double write", key)
                        writes.add(key)
                        out[key] = prob * ep.vals[a + 4 * i]
                    b += 8
        rem -= 32
        idx0 += 32
        if rem <= 0:
            break


# ---------------------------------------------------------------- routing
def bucket(expert_of_slot, experts):
    """Ascending slot order per expert + the 16-byte tile descriptors of k_moe_bucket_fast_p2."""
    cnt = np.bincount(expert_of_slot, minlength=experts)
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    sorted_slot = np.concatenate([np.nonzero(expert_of_slot == e)[0] for e in range(experts)]).astype(int)
    descs = {}
    for e in range(experts):
        first = off[e] >> 6
        n = ((off[e] + cnt[e]) >> 6) - first
        for j in range(n + 1):
            descs[first + e + j] = (e, 64 * j, int(cnt[e]), int(off[e]))
    total = len(expert_of_slot)
    grid_y = total // 64 + experts
    table = [descs.get(i, (0, 0, 0, 0)) for i in range(grid_y)]
    return cnt, off, sorted_slot, table


def run_case(name, counts, rng, q5_down=True):
    experts = len(counts)
    topk = 2
    expert_of_slot = np.concatenate([np.full(c, e) for e, c in enumerate(counts)]).astype(int)
    rng.shuffle(expert_of_slot)
    total = len(expert_of_slot)
    assert total % topk == 0
    B = total // topk
    dim, ff = 512, 64
    cnt, off, sorted_slot, table = bucket(expert_of_slot, experts)
    sorted_tok = sorted_slot // topk
    sorted_prob = rng.uniform(0.0, 1.0, total)

    # Gate/Up: M = ff, K = dim
    Wg = make_blocks(rng, experts * ff, dim, False)
    Wu = make_blocks(rng, experts * ff, dim, False)
    X = rng.integers(-8, 9, (B, dim)).astype(np.float64)
    P = dict(q5=False, gu=True, K=dim, M=ff, Wg=Wg, Wu=Wu, X=X, sorted_tok=sorted_tok, rng=rng)
    out, writes = {}, set()
    for d in table:
        for bm in range(ff // 32):
            run_cta(bm, d, P, out, writes)
    Dg = np.array([ref_dequant_row(Wg[r], dim, False) for r in range(experts * ff)]).reshape(experts, ff, dim)
    Du = np.array([ref_dequant_row(Wu[r], dim, False) for r in range(experts * ff)]).reshape(experts, ff, dim)
    gu_err, gu_n = 0.0, 0
    sup = np.zeros((total, ff))
    for idx in range(total):
        e = expert_of_slot[sorted_slot[idx]]
        x16 = X[sorted_tok[idx]].astype(np.float16).astype(np.float64)
        g = Dg[e] @ x16
        u = Du[e] @ x16
        ref = g / (1.0 + np.exp(-g)) * u
        for m in range(ff):
            gu_err = max(gu_err, abs(out[(idx, m)] - ref[m]))
            gu_n += 1
        # Down input: small integers keep the down sums exact too
        sup[idx] = rng.integers(-8, 9, ff)
    assert len(writes) == gu_n == total * ff

    # Down: M = dim, K = ff (must be a multiple of 256: use 256)
    Kd = 512
    sup = np.concatenate([sup, rng.integers(-8, 9, (total, Kd - ff))], axis=1)
    Wd = make_blocks(rng, experts * dim, Kd, q5_down)
    P = dict(q5=q5_down, gu=False, K=Kd, M=dim, Wd=Wd, X=sup,
             sorted_slot=sorted_slot, sorted_prob=sorted_prob, rng=rng)
    out, writes = {}, set()
    for d in table:
        for bm in range(dim // 64):
            run_cta(bm, d, P, out, writes)
    Dd = np.array([ref_dequant_row(Wd[r], Kd, q5_down) for r in range(experts * dim)]).reshape(experts, dim, Kd)
    dn_err = 0.0
    for idx in range(total):
        slot = sorted_slot[idx]
        e = expert_of_slot[slot]
        ref = sorted_prob[idx] * (Dd[e] @ sup[idx].astype(np.float16).astype(np.float64))
        for m in range(dim):
            dn_err = max(dn_err, abs(out[(slot, m)] - ref[m]))
    assert len(writes) == total * dim
    kind = "Q5_K" if q5_down else "Q4_K"
    print(f"{name:34s} cnt={list(map(int, counts))}  Q4_K GU+SwiGLU max|err|={gu_err:.3g}  "
          f"{kind} Down*prob max|err|={dn_err:.3g}")
    return gu_err == 0.0 and dn_err == 0.0


def main():
    rng = np.random.default_rng(1234)
    ok = True
    ok &= run_case("cnt <= 16 (narrow)", [1, 7, 16, 0], rng)
    ok &= run_case("17 <= cnt <= 32", [17, 24, 32, 3], rng)
    ok &= run_case("cnt > 32 (two passes, 2 descs)", [33, 64, 100, 5], rng)
    ok &= run_case("cnt > 32, Q4_K down", [40, 65, 9, 30], rng, q5_down=False)
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
