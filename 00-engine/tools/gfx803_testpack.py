#!/usr/bin/env python3
"""Build the gfx803 kernel test pack checked on the card by polaris_m3.inc.

    python3 tools/gfx803_testpack.py build/gfx803_kernels.inc build/gfx803_tests.bin

Each case is one launch of one kernel with deterministic inputs and the
outputs of a float64 Python reference of the SASS kernel it replaces
(kernels/sm86/qwen35-moe/kernels_decode.asm). Pure Python, no numpy.

Layout (little endian, offsets from the start of the pack):
  header  : "G8TP", u32 ncases, u32 size, u32 0
  case    : char name[32], u32 kernel_off, res, lds, block, grid_x, grid_y,
            f32 tol, u32 nbuf, u8 kernarg[256]          (320 bytes)
            nbuf x { u32 size, init_off, expect_off, karg_off, karg_off2, flags }
  data    : 256-byte aligned blobs
init_off / expect_off / karg_off(2) are 0xffffffff when unused. flags bit0:
place in VRAM (input only); bits 4-5: compare as 0 f32, 1 f16, 2 u32.
A float matches when |gpu - ref| / (|ref| + 1) <= tol.
"""
import math
import random
import re
import struct
import sys

NONE = 0xFFFFFFFF
VRAM = 1
CMP_F32, CMP_F16, CMP_U32 = 0, 1 << 4, 2 << 4


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def pf(vals):
    return struct.pack(f"<{len(vals)}f", *vals)


def ph(vals):
    return struct.pack(f"<{len(vals)}e", *vals)


def pu(vals):
    return struct.pack(f"<{len(vals)}I", *vals)


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


class Pack:
    def __init__(self, kinc):
        self.k = {}
        for line in open(kinc, encoding="utf-8"):
            m = re.match(r"G803_(\w+?)(_RES|_LDS|_BLK)?\s+equ\s+(.*)", line)
            if m and m.group(1) != "BLOB_SIZE":
                self.k.setdefault(m.group(1), {})[m.group(2) or ""] = eval(m.group(3))
        self.cases = []
        self.rng = random.Random(0x6F803)

    def u(self, n, lo=-1.0, hi=1.0):
        return [f32(self.rng.uniform(lo, hi)) for _ in range(n)]

    def q8_rows(self, rows, k, subnormal=False):
        """Q8_0 matrix: (bytes, dequantised rows). subnormal: every block
        scale is a nonzero f16 subnormal (|d| < 2^-14)."""
        raw, deq = bytearray(), []
        for _ in range(rows):
            row = []
            for _ in range(k // 32):
                if subnormal:
                    d = f16(self.rng.choice((-1, 1)) * self.rng.uniform(1e-6, 6e-5))
                    assert 0 < abs(d) < 2.0 ** -14
                else:
                    d = f16(self.rng.uniform(-0.02, 0.02))
                q = [self.rng.randint(-127, 127) for _ in range(32)]
                raw += struct.pack("<e", d) + struct.pack("<32b", *q)
                row += [d * v for v in q]
            deq.append(row)
        return bytes(raw), deq

    def case(self, name, kernel, grid, args, bufs, tol=1e-4):
        """args: [(offset, fmt, value)]; bufs: [dict(init=, expect=, arg=, arg2=, flags=, size=)]"""
        ka = bytearray(256)
        for off, fmt, val in args:
            struct.pack_into("<" + fmt, ka, off, val)
        self.cases.append((name, self.k[kernel], grid, tol, bytes(ka), bufs))

    def write(self, path):
        hdr = 16
        body = sum(320 + 24 * len(c[5]) for c in self.cases)
        data = bytearray()
        base = hdr + body

        def put(blob):
            if blob is None:
                return NONE
            while (base + len(data)) & 255:
                data.append(0)
            off = base + len(data)
            data.extend(blob)
            return off

        recs = bytearray()
        for name, k, grid, tol, ka, bufs in self.cases:
            recs += name.encode().ljust(32, b"\0")[:32]
            recs += struct.pack("<6If", k[""], k["_RES"], k["_LDS"], k["_BLK"],
                                grid[0], grid[1], tol)
            recs += struct.pack("<I", len(bufs)) + ka
            for b in bufs:
                init, exp = b.get("init"), b.get("expect")
                size = b.get("size") or len(init if init is not None else exp)
                recs += struct.pack("<6I", size, put(init), put(exp),
                                    b.get("arg", NONE), b.get("arg2", NONE), b.get("flags", 0))
        out = struct.pack("<4sIII", b"G8TP", len(self.cases), base + len(data), 0) + recs + data
        open(path, "wb").write(out)
        return len(out)


def t_embed(p):
    dim, vocab, ids = 512, 80, [5, 77]
    raw, deq = p.q8_rows(vocab, dim)
    out = [deq[t][c] for t in ids for c in range(dim)]
    p.case("k_embed_q8_fast", "k_embed_q8_fast", (dim // 256, len(ids)),
           [(0x18, "I", dim), (0x1c, "I", dim // 32 * 34)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(expect=pf(out), arg=0x8),
            dict(init=pu(ids), arg=0x10)])


def gemv_ref(w, x):
    return [sum(a * b for a, b in zip(r, x)) for r in w]


def t_gemv_single(p):
    m, k, nb = 42, 512, 2
    raw, w = p.q8_rows(m, k)
    x, y0, sc = p.u(nb * k), p.u(nb * m), p.u(nb, -3, 3)
    exp = []
    for b in range(nb):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        exp += [y0[b * m + r] + dots[r] * sigmoid(sc[b]) for r in range(m)]
    p.case("k_gemv_q8_1w res+sig", "k_gemv_q8_1w", ((m + 3) // 4, nb),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", 3)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf(y0), expect=pf(exp), arg=0x10), dict(init=pf(sc), arg=0x28)])


def t_gemv_denorm(p):
    """Q8_0 scales that are f16 subnormals: v_cvt_f32_f16 keeps them only
    with FLOAT_MODE's f16/f64 denormals on (fill_launch sets 0xC0); with
    FLOAT_MODE 0 every row of this case comes out 0."""
    m, k = 8, 512
    raw, w = p.q8_rows(m, k, subnormal=True)
    x = p.u(k)
    p.case("k_gemv_q8_1w f16 denorm", "k_gemv_q8_1w", ((m + 3) // 4, 1),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", 0)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(gemv_ref(w, x)), arg=0x10)])


def t_gemv_multi(p):
    k = 1024
    ms = [25, 16, 6, 7]                 # bounds 25, 41, 47 split rows of one wave
    mats = [p.q8_rows(m, k) for m in ms]
    x = p.u(k)
    b = [0, 25, 41, 47]
    args = [(0x18, "I", 25), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", 4),
            (0x40, "I", 41), (0x44, "I", 54), (0x58, "I", 47)]
    woff, yoff = [0x0, 0x30, 0x48, 0x60], [0x10, 0x38, 0x50, 0x68]
    bufs = [dict(init=pf(x), arg=0x8)]
    for i, (raw, w) in enumerate(mats):
        bufs.append(dict(init=raw, arg=woff[i], flags=VRAM if i == 0 else 0))
        bufs.append(dict(expect=pf(gemv_ref(w, x)), arg=yoff[i]))
    p.case("k_gemv_q8_1w multi4", "k_gemv_q8_1w", ((54 + 3) // 4, 1), args, bufs)


def t_swiglu(p):
    m, k, nb = 30, 512, 2
    rg, wg = p.q8_rows(m, k)
    ru, wu = p.q8_rows(m, k)
    x = p.u(nb * k)
    exp = []
    for b in range(nb):
        xb = x[b * k:(b + 1) * k]
        exp += [silu(g) * u for g, u in zip(gemv_ref(wg, xb), gemv_ref(wu, xb))]
    p.case("k_gemv_q8_swiglu_1w", "k_gemv_q8_swiglu_1w", ((m + 3) // 4, nb),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34)],
           [dict(init=rg, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(exp), arg=0x10), dict(init=ru, arg=0x28)])


def t_rms_swiglu(p):
    hv, t, eps = 3, 2, 1e-6
    vw = hv * 128
    x, w, z = p.u(t * vw, -2, 2), p.u(128, 0.5, 1.5), p.u(t * vw, -3, 3)
    out = []
    for b in range(t):
        for h in range(hv):
            seg = x[b * vw + h * 128:b * vw + h * 128 + 128]
            r = 1.0 / math.sqrt(sum(v * v for v in seg) / 128 + eps)
            out += [seg[i] * r * w[i] * silu(z[b * vw + h * 128 + i]) for i in range(128)]
    p.case("k_rmsnorm_swiglu_heads", "k_rmsnorm_swiglu_heads", (hv, t),
           [(0x20, "I", vw), (0x24, "f", eps)],
           [dict(init=pf(x), arg=0x0), dict(init=pf(w), arg=0x8),
            dict(init=pf(z), arg=0x10), dict(expect=pf(out), arg=0x18)])


def t_conv4(p, t):
    hkey, eps = 2, 1e-6
    kw, vw = hkey * 128, 512
    cw = 2 * kw + vw
    x, taps, hist = p.u(t * cw, -2, 2), p.u(cw * 4), p.u(cw * 3, -2, 2)
    y = []
    for b in range(t):
        row = []
        for ch in range(cw):
            seq = hist[ch * 3:ch * 3 + 3] + [x[i * cw + ch] for i in range(b + 1)]
            h = seq[-4:]
            row.append(silu(sum(taps[ch * 4 + j] * h[j] for j in range(4))))
        for head in range(2 * hkey):
            seg = row[head * 128:head * 128 + 128]
            r = 1.0 / math.sqrt(sum(v * v for v in seg) + eps)
            row[head * 128:head * 128 + 128] = [v * r for v in seg]
        y.append(row)
    sq = [v for r in y for v in r[:kw]]
    sk = [v for r in y for v in r[kw:2 * kw]]
    sv = [v for r in y for v in r[2 * kw:]]
    nh = []
    for ch in range(cw):
        seq = hist[ch * 3:ch * 3 + 3] + [x[i * cw + ch] for i in range(t)]
        nh += seq[-3:]
    p.case(f"k_conv4_l2_fused T={t}", "k_conv4_l2_fused", (cw // 128, (t + 15) // 16),
           [(0x30, "I", cw), (0x34, "I", kw), (0x38, "I", vw), (0x3c, "I", hkey),
            (0x40, "I", t), (0x44, "f", eps)],
           [dict(init=pf(x), arg=0x0), dict(init=pf(taps), arg=0x8),
            dict(init=pf(hist), expect=pf(nh), arg=0x10), dict(expect=pf(sq), arg=0x18),
            dict(expect=pf(sk), arg=0x20), dict(expect=pf(sv), arg=0x28)])


def t_delta(p):
    hk, hv, t = 2, 4, 3
    vw = hv * 128
    q, k = p.u(t * hk * 128, -0.2, 0.2), p.u(t * hk * 128, -0.2, 0.2)
    v, a, bb = p.u(t * vw), p.u(t * hv, -2, 2), p.u(t * hv, -2, 2)
    acoef = [f32(-math.exp(p.rng.uniform(-1, 1))) for _ in range(hv)]
    dt = p.u(hv)
    st = p.u(hv * 128 * 128, -0.5, 0.5)
    out, nst = [0.0] * (t * vw), list(st)
    for vi in range(vw):
        h = vi >> 7
        kh = h & (hk - 1)
        s = st[vi * 128:vi * 128 + 128]
        for b in range(t):
            kk = k[b * hk * 128 + kh * 128:][:128]
            qq = q[b * hk * 128 + kh * 128:][:128]
            xx = a[b * hv + h] + dt[h]
            sp = max(xx, 0.0) + math.log1p(math.exp(-abs(xx)))
            g = math.exp(acoef[h] * sp)
            beta = sigmoid(bb[b * hv + h])
            dot = sum(si * ki for si, ki in zip(s, kk))
            delta = beta * (v[b * vw + vi] - g * dot)
            s = [g * si + ki * delta for si, ki in zip(s, kk)]
            out[b * vw + vi] = sum(si * qi for si, qi in zip(s, qq)) / math.sqrt(128)
        nst[vi * 128:vi * 128 + 128] = s
    p.case("k_delta128_fast", "k_delta128_fast", (vw // 4, 1),
           [(0x48, "I", hk), (0x4c, "I", hv), (0x50, "I", vw), (0x54, "I", t)],
           [dict(init=pf(q), arg=0x0), dict(init=pf(k), arg=0x8), dict(init=pf(v), arg=0x10),
            dict(init=pf(a), arg=0x18), dict(init=pf(bb), arg=0x20),
            dict(init=pf(acoef), arg=0x28), dict(init=pf(dt), arg=0x30),
            dict(init=pf(st), expect=pf(nst), arg=0x38), dict(expect=pf(out), arg=0x40)],
           tol=2e-4)


def t_qk(p, half, nhead, nkv, hd, rope, t, start):
    eps = 1e-6
    qw, kvw = nhead * hd, nkv * hd
    seq = start + t + 1
    sqkv, skin, svin = p.u(t * 2 * qw, -2, 2), p.u(t * kvw, -2, 2), p.u(t * kvw, -2, 2)
    qn, kn = p.u(hd, 0.5, 1.5), p.u(hd, 0.5, 1.5)
    hr = rope // 2
    ropet = []
    for b in range(t):
        ang = [(start + b) * 10000 ** (-2 * i / rope) for i in range(hr)]
        ropet += [f32(math.cos(v)) for v in ang] + [f32(math.sin(v)) for v in ang]

    def norm_rope(x, w, b):
        r = 1.0 / math.sqrt(sum(v * v for v in x) / hd + eps)
        xn = [x[i] * r * w[i] for i in range(hd)]
        c, s = ropet[b * rope:b * rope + hr], ropet[b * rope + hr:b * rope + rope]
        o = list(xn)
        for i in range(hr):
            o[i] = xn[i] * c[i] - xn[i + hr] * s[i]
            o[i + hr] = xn[i] * s[i] + xn[i + hr] * c[i]
        return o

    sq = []
    kc, vc = [0.0] * (seq * kvw), [0.0] * (seq * kvw)
    for b in range(t):
        for h in range(nhead):
            base = b * 2 * qw + h * 2 * hd
            sq += norm_rope(sqkv[base:base + hd], qn, b)
        for h in range(nkv):
            pos = (start + b) * kvw + h * hd
            kc[pos:pos + hd] = norm_rope(skin[b * kvw + h * hd:][:hd], kn, b)
            vc[pos:pos + hd] = svin[b * kvw + h * hd:][:hd]
    pc, cmp, es = (ph, CMP_F16, 2) if half else (pf, CMP_F32, 4)
    name = "k_qk_norm_rope_kv_half" if half else "k_qk_norm_rope_kv"
    p.case(f"{name} hd={hd}", name, (nhead + 2 * nkv, t),
           [(0x50, "I", nhead), (0x54, "I", nkv), (0x58, "I", hd), (0x5c, "I", rope),
            (0x60, "f", eps), (0x64, "f", 1.0 / hd)],
           [dict(init=pf(sqkv), arg=0x0), dict(init=pf(skin), arg=0x8),
            dict(init=pf(svin), arg=0x10), dict(expect=pf(sq), arg=0x18),
            dict(expect=pc(kc), arg=0x20, flags=cmp, size=seq * kvw * es),
            dict(expect=pc(vc), arg=0x28, flags=cmp, size=seq * kvw * es),
            dict(init=pf(qn), arg=0x30), dict(init=pf(kn), arg=0x38),
            dict(init=pf(ropet), arg=0x40), dict(init=pu([0, start, 0, 0]), arg=0x48)],
           tol=2e-3 if half else 1e-4)


def t_attn(p, half, nhead, nkv, hd, t, start):
    gqa = (nhead // nkv).bit_length() - 1
    seq = start + t
    kvw = nkv * hd
    scale = 1.0 / math.sqrt(hd)
    conv = f16 if half else (lambda v: v)
    kc = [conv(v) for v in p.u(seq * kvw)]
    vc = [conv(v) for v in p.u(seq * kvw)]
    sq = p.u(t * nhead * hd, -0.5, 0.5)
    sqkv = p.u(t * nhead * 2 * hd, -3, 3)
    out = []
    for b in range(t):
        for h in range(nhead):
            kh = h >> gqa
            q = sq[(b * nhead + h) * hd:][:hd]
            sc = [sum(qi * ki for qi, ki in zip(q, kc[tt * kvw + kh * hd:][:hd])) * scale
                  for tt in range(start + b + 1)]
            mx = max(sc)
            pr = [math.exp(s - mx) for s in sc]
            tot = sum(pr)
            g = sqkv[(b * nhead + h) * 2 * hd + hd:][:hd]
            for e in range(hd):
                o = sum(pr[tt] * vc[tt * kvw + kh * hd + e] for tt in range(len(pr))) / tot
                out.append(o * sigmoid(g[e]))
    pc = ph if half else pf
    name = f"k_attn_gate_{hd}" + ("_half" if half else "")
    p.case(f"{name} pos={start}", name, (nhead, t),
           [(0x30, "I", nhead), (0x34, "I", nkv), (0x38, "I", gqa), (0x3c, "f", scale)],
           [dict(init=pf(sq), arg=0x0), dict(init=pc(kc), arg=0x8, flags=VRAM),
            dict(init=pc(vc), arg=0x10, flags=VRAM), dict(init=pf(sqkv), arg=0x18),
            dict(expect=pf(out), arg=0x20), dict(init=pu([0, start, 0, 0]), arg=0x28)])


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    p = Pack(sys.argv[1])
    t_embed(p)
    t_gemv_single(p)
    t_gemv_multi(p)
    t_swiglu(p)
    t_rms_swiglu(p)
    t_conv4(p, 1)
    t_conv4(p, 20)
    t_delta(p)
    t_qk(p, True, 4, 2, 256, 64, 2, 5)
    t_qk(p, False, 2, 1, 128, 32, 1, 3)
    t_attn(p, True, 4, 2, 256, 2, 300)
    t_attn(p, False, 2, 2, 128, 1, 2)
    t_gemv_denorm(p)                    # last: earlier cases keep their RNG draws
    size = p.write(sys.argv[2])
    print(f"{sys.argv[2]}: {size} bytes, {len(p.cases)} cases")


if __name__ == "__main__":
    main()
