#!/usr/bin/env python3
"""qwen3_ref.py - NumPy reference for greedy Qwen3 decoding from a GGUF file.

  tools/qwen3_ref.py MODEL.gguf "785,6722,315,9625,374" 8 [--cache]

Prints the greedy token ids after the given prompt ids, and for each step the
gap between the best and second-best logit (a small gap means a near-tie that
float rounding can flip). Weights are dequantized from the file itself:
F32, F16, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS. Math runs in float64.

Without --cache every matrix is dequantized again on each forward pass, so a
model larger than RAM still runs (slowly). The prompt runs as one batch.
"""
import struct
import sys

import numpy as np

GGML = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 23: "IQ4_XS"}
BLOCK = {"Q8_0": (32, 34), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ4_XS": (256, 136)}


class GGUF:
    def __init__(self, path):
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.p = 0
        assert self.read(4) == b"GGUF"
        _ver, nt, nkv = struct.unpack("<IQQ", self.read(20))
        self.kv = {}
        for _ in range(nkv):
            k = self.string()
            self.kv[k] = self.value(self.u32())
        self.t = {}
        for _ in range(nt):
            name = self.string()
            nd = self.u32()
            dims = struct.unpack(f"<{nd}Q", self.read(8 * nd))
            typ = self.u32()
            off = struct.unpack("<Q", self.read(8))[0]
            self.t[name] = (dims, typ, off)
        align = self.kv.get("general.alignment", 32)
        self.data = (self.p + align - 1) // align * align

    def read(self, n):
        b = bytes(self.mm[self.p:self.p + n])
        self.p += n
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def string(self):
        n = struct.unpack("<Q", self.read(8))[0]
        return self.read(n).decode("utf-8", "replace")

    def value(self, t):
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fmt:
            sz = struct.calcsize("<" + fmt[t])
            return struct.unpack("<" + fmt[t], self.read(sz))[0]
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u32()
            n = struct.unpack("<Q", self.read(8))[0]
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"gguf value type {t}")

    def shape(self, name):
        dims = self.t[name][0]
        return int(np.prod(dims)) // dims[0], dims[0]

    def tensor(self, name, r0=0, r1=None):
        """Rows [r0, r1) of a tensor as float64."""
        dims, typ, off = self.t[name]
        kind = GGML[typ]
        rows, cols = self.shape(name)
        r1 = rows if r1 is None else r1
        n = (r1 - r0) * cols
        if kind in ("F32", "F16"):
            dt = np.float32 if kind == "F32" else np.float16
            base = self.data + off + r0 * cols * np.dtype(dt).itemsize
            return np.frombuffer(self.mm, dt, n, base).reshape(r1 - r0, cols).astype(np.float64)
        be, bb = BLOCK[kind]
        base = self.data + off + r0 * (cols // be) * bb
        nb = n // be
        raw = np.frombuffer(self.mm, np.uint8, nb * bb, base).reshape(nb, bb)
        out = {"Q8_0": deq_q8_0, "Q4_K": deq_q4_k, "Q5_K": deq_q5_k, "Q6_K": deq_q6_k, "IQ4_XS": deq_iq4_xs}[kind](raw)
        return out.reshape(r1 - r0, cols)


def f16(raw, a):
    return raw[:, a:a + 2].copy().view(np.float16).astype(np.float64)[:, 0]


def deq_q8_0(raw):
    d = f16(raw, 0)
    q = raw[:, 2:34].view(np.int8).astype(np.float64)
    return q * d[:, None]


def kscales(raw):
    sc = raw[:, 4:16].astype(np.int32)
    s = np.zeros((raw.shape[0], 8), np.int32)
    m = np.zeros((raw.shape[0], 8), np.int32)
    s[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 15) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return s, m


def deq_q5_k(raw):
    d, dmin = f16(raw, 0), f16(raw, 2)
    s, m = kscales(raw)
    qh = raw[:, 16:48].astype(np.int32)
    qs = raw[:, 48:176].reshape(-1, 4, 32).astype(np.int32)
    q = np.empty((raw.shape[0], 8, 32), np.int32)
    for c in range(4):
        q[:, 2 * c] = (qs[:, c] & 15) | (((qh >> (2 * c)) & 1) << 4)
        q[:, 2 * c + 1] = (qs[:, c] >> 4) | (((qh >> (2 * c + 1)) & 1) << 4)
    v = d[:, None, None] * s[:, :, None] * q - dmin[:, None, None] * m[:, :, None]
    return v.reshape(-1, 256)


KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113])


def deq_iq4_xs(raw):
    d = f16(raw, 0)
    sh = raw[:, 2:4].copy().view(np.uint16).astype(np.int32)[:, 0]
    sl = raw[:, 4:8].astype(np.int32)
    ib = np.arange(8)
    ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 15) | (((sh[:, None] >> (2 * ib)) & 3) << 4)
    qs = raw[:, 8:136].reshape(-1, 8, 16).astype(np.int32)
    q = np.concatenate([qs & 15, qs >> 4], axis=2)          # [blocks, 8, 32]
    v = (d[:, None] * (ls - 32))[:, :, None] * KVALUES_IQ4NL[q]
    return v.reshape(-1, 256)


def deq_q4_k(raw):
    d, dmin = f16(raw, 0), f16(raw, 2)
    sc = raw[:, 4:16].astype(np.int32)
    s = np.zeros((raw.shape[0], 8), np.int32)
    m = np.zeros((raw.shape[0], 8), np.int32)
    s[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 15) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    qs = raw[:, 16:144].reshape(-1, 4, 32).astype(np.int32)
    q = np.empty((raw.shape[0], 8, 32), np.int32)
    q[:, 0::2] = qs & 15
    q[:, 1::2] = qs >> 4
    v = d[:, None, None] * s[:, :, None] * q - dmin[:, None, None] * m[:, :, None]
    return v.reshape(-1, 256)


def deq_q6_k(raw):
    ql = raw[:, 0:128].astype(np.int32)
    qh = raw[:, 128:192].astype(np.int32)
    sc = raw[:, 192:208].view(np.int8).astype(np.float64)
    d = f16(raw, 208)
    q = np.empty((raw.shape[0], 256), np.int32)
    for n in range(2):
        L = ql[:, 64 * n:64 * n + 64]
        H = qh[:, 32 * n:32 * n + 32]
        y = 128 * n
        q[:, y + 0:y + 32] = (L[:, 0:32] & 15) | ((H & 3) << 4)
        q[:, y + 32:y + 64] = (L[:, 32:64] & 15) | (((H >> 2) & 3) << 4)
        q[:, y + 64:y + 96] = (L[:, 0:32] >> 4) | (((H >> 4) & 3) << 4)
        q[:, y + 96:y + 128] = (L[:, 32:64] >> 4) | (((H >> 6) & 3) << 4)
    scale = np.repeat(sc, 16, axis=1)
    return d[:, None] * scale * (q - 32)


def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


class Model:
    def __init__(self, path, cache):
        g = self.g = GGUF(path)
        a = g.kv["general.architecture"]
        self.L = g.kv[f"{a}.block_count"]
        self.nh = g.kv[f"{a}.attention.head_count"]
        self.nkv = g.kv[f"{a}.attention.head_count_kv"]
        self.hd = g.kv.get(f"{a}.attention.key_length", 128)
        self.eps = g.kv[f"{a}.attention.layer_norm_rms_epsilon"]
        self.theta = g.kv.get(f"{a}.rope.freq_base", 1e6)
        self.cache = {} if cache else None
        self.tied = "output.weight" not in g.t

    def W(self, name):
        if self.cache is not None:
            if name not in self.cache:
                self.cache[name] = self.g.tensor(name)
            return self.cache[name]
        return self.g.tensor(name)

    def mm(self, h, name, chunk=8192):
        """h @ W.T, dequantizing W in row chunks unless cached."""
        if self.cache is not None:
            return h @ self.W(name).T
        rows, _ = self.g.shape(name)
        return np.concatenate([h @ self.g.tensor(name, r, min(r + chunk, rows)).T
                               for r in range(0, rows, chunk)], axis=-1)

    def vec(self, name):
        return self.g.tensor(name)[0]

    def forward(self, toks, kv, pos0):
        """toks: list of ids at positions pos0.. -> logits of the last one."""
        T = len(toks)
        x = np.stack([self.g.tensor("token_embd.weight", t, t + 1)[0] for t in toks])
        hd, half = self.hd, self.hd // 2
        inv = self.theta ** (-np.arange(half) * 2.0 / hd)
        ang = (pos0 + np.arange(T))[:, None] * inv[None, :]
        cos, sin = np.cos(ang), np.sin(ang)

        def rope(t):                                  # t: [T, heads, hd], NeoX halves
            a, b = t[..., :half], t[..., half:]
            c, s = cos[:, None, :], sin[:, None, :]
            return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)

        group = self.nh // self.nkv
        for l in range(self.L):
            p = f"blk.{l}."
            h = rmsnorm(x, self.vec(p + "attn_norm.weight"), self.eps)
            q = self.mm(h, p + "attn_q.weight").reshape(T, self.nh, hd)
            k = self.mm(h, p + "attn_k.weight").reshape(T, self.nkv, hd)
            v = self.mm(h, p + "attn_v.weight").reshape(T, self.nkv, hd)
            q = rope(rmsnorm(q, self.vec(p + "attn_q_norm.weight"), self.eps))
            k = rope(rmsnorm(k, self.vec(p + "attn_k_norm.weight"), self.eps))
            K, V = kv.setdefault(l, ([], []))
            K.append(k)
            V.append(v)
            Ka, Va = np.concatenate(K), np.concatenate(V)   # [S, nkv, hd]
            S = Ka.shape[0]
            att = np.empty((T, self.nh, hd))
            for hh in range(self.nh):
                kh = hh // group
                sc = q[:, hh, :] @ Ka[:, kh, :].T / np.sqrt(hd)       # [T, S]
                mask = (pos0 + np.arange(T))[:, None] < np.arange(S)[None, :]
                sc[mask] = -np.inf
                sc = np.exp(sc - sc.max(axis=1, keepdims=True))
                sc /= sc.sum(axis=1, keepdims=True)
                att[:, hh, :] = sc @ Va[:, kh, :]
            x = x + self.mm(att.reshape(T, -1), p + "attn_output.weight")
            h = rmsnorm(x, self.vec(p + "ffn_norm.weight"), self.eps)
            gte = self.mm(h, p + "ffn_gate.weight")
            up = self.mm(h, p + "ffn_up.weight")
            x = x + self.mm(gte / (1 + np.exp(-gte)) * up, p + "ffn_down.weight")
        h = rmsnorm(x[-1:], self.vec("output_norm.weight"), self.eps)
        head = "token_embd.weight" if self.tied else "output.weight"
        return self.mm(h, head)[0]


def main():
    m = Model(sys.argv[1], "--cache" in sys.argv)
    toks = [int(t) for t in sys.argv[2].split(",")]
    n = int(sys.argv[3])
    kv, pos, out, gaps = {}, 0, [], []
    logits = m.forward(toks, kv, 0)
    pos = len(toks)
    for i in range(n):
        top = np.argsort(logits)[-2:]
        out.append(int(top[1]))
        gaps.append(float(logits[top[1]] - logits[top[0]]))
        if i + 1 < n:
            logits = m.forward([out[-1]], kv, pos)
            pos += 1
    print("ref ids:", " ".join(map(str, out)))
    print("top1-top2 gaps:", " ".join(f"{g:.3f}" for g in gaps))


if __name__ == "__main__":
    main()
