#!/usr/bin/env python3
"""qwen4_ref.py - NumPy reference forward pass for Qwen4-35B-A3B (qwen4exp) GGUF.

  tools/qwen4_ref.py MAIN.gguf PLE.gguf "id,id,..." N [--dump DIR]

Greedy-decodes N tokens after the prompt ids, one token at a time (the way
the RDNA2 engine runs it) and prints the ids and the top-1/top-2 logit gaps.
--dump DIR writes per-layer vectors of the first step (f32 .npy) for
comparing intermediate results with the engine.

The math follows llama.cpp src/models/qwen4exp.cpp (master): 4-stream
hyper-connections around every token mixer and MoE, Gated DeltaNet with a
sigmoid output gate, QSA layers with a gated q, PLE n-gram embeddings at the
first PLE layer, softmax top-8 MoE plus a sigmoid-gated shared expert.
QSA attends to the indexer's top blocks of 4 cells plus the incomplete tail
block (all cells while the context is at most indexer.top_k tokens). The env
var QSA_TOPK overrides top_k, to test the selection on short sequences (the
engine's QSA_TOPK build define). MTP (blk.40) is not used.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen3_ref as q3                                            # noqa: E402
from qwen3_ref import GGUF, f16                                   # noqa: E402

q3.GGML.update({20: "IQ4_NL", 30: "BF16"})
q3.BLOCK["IQ4_NL"] = (32, 18)


def deq_iq4_nl(raw):
    d = f16(raw, 0)
    qs = raw[:, 2:18].astype(np.int32)
    q = np.concatenate([qs & 15, qs >> 4], axis=1)
    return d[:, None] * q3.KVALUES_IQ4NL[q]


_tensor = GGUF.tensor


def tensor(self, name, r0=0, r1=None):
    dims, typ, off = self.t[name]
    kind = q3.GGML[typ]
    rows, cols = self.shape(name)
    r1 = rows if r1 is None else r1
    if kind == "BF16":
        n = (r1 - r0) * cols
        u = np.frombuffer(self.mm, np.uint16, n, self.data + off + r0 * cols * 2)
        return (u.astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, cols).astype(np.float64)
    if kind == "IQ4_NL":
        n = (r1 - r0) * cols
        nb = n // 32
        raw = np.frombuffer(self.mm, np.uint8, nb * 18, self.data + off + r0 * (cols // 32) * 18).reshape(nb, 18)
        return deq_iq4_nl(raw).reshape(r1 - r0, cols)
    return _tensor(self, name, r0, r1)


GGUF.tensor = tensor


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Qwen4:
    def __init__(self, main, ple):
        g = self.g = GGUF(main)
        self.p = GGUF(ple)
        a = "qwen4exp"
        kv = g.kv
        self.L = kv[f"{a}.block_count"] - kv.get(f"{a}.nextn_predict_layers", 0)
        self.D = kv[f"{a}.embedding_length"]
        self.nh = kv[f"{a}.attention.head_count"]
        self.nkv = kv[f"{a}.attention.head_count_kv"]
        self.hd = kv[f"{a}.attention.key_length"]
        self.rdim = kv[f"{a}.rope.dimension_count"]
        self.theta = kv[f"{a}.rope.freq_base"]
        self.eps = kv[f"{a}.attention.layer_norm_rms_epsilon"]
        self.recr = kv[f"{a}.attention.recurrent_layers"]
        self.E = kv[f"{a}.expert_count"]
        self.topk = kv[f"{a}.expert_used_count"]
        self.ff = kv[f"{a}.expert_feed_forward_length"]
        self.hc = kv[f"{a}.hyper_connection.count"]
        self.dk = kv[f"{a}.ssm.state_size"]                 # 128
        self.nkh = kv[f"{a}.ssm.group_count"]               # 16 q/k heads
        self.nvh = kv[f"{a}.ssm.time_step_rank"]            # 32 v heads
        self.kconv = kv[f"{a}.ssm.conv_kernel"]
        self.ple_layers = kv[f"{a}.ple.layers"]
        self.ple_n = kv[f"{a}.ple.ngram_size"]
        self.ple_per = kv[f"{a}.ple.heads_per_ngram"]
        self.ple_kern = kv[f"{a}.ple.conv_kernel"]
        self.ple_eos = kv[f"{a}.ple.eos_token_id"]
        self.ple_mult = kv[f"{a}.ple.layer_multipliers"]
        self.ple_off = kv[f"{a}.ple.head_offsets"]
        self.ple_voc = kv[f"{a}.ple.head_vocab_sizes"]
        self.ple_hd = kv[f"{a}.embedding_length_per_layer_input"]
        self.topk_cells = int(os.environ.get("QSA_TOPK", kv[f"{a}.attention.indexer.top_k"]))
        self.ikr, self.ikp = {}, {}
        self.cache = {}
        # state
        self.toks = []
        self.kv = {}
        self.conv = {}
        self.ssm = {}
        self.ple_hist = {}

    def W(self, name):
        if name not in self.cache:
            self.cache[name] = self.g.tensor(name).astype(np.float32)
        return self.cache[name]

    def mm(self, x, name):
        return (self.W(name) @ x.astype(np.float32)).astype(np.float64)

    def vec(self, name):
        return self.g.tensor(name).reshape(-1)

    def expert(self, name, e, x):
        dims = self.g.t[name][0]
        n = dims[1]
        w = self.g.tensor(name, e * n, (e + 1) * n)
        return w @ x

    # ---- hyper-connections
    def hc_mix(self, res, pre):
        D, hc = self.D, self.hc
        xn = rms(res.reshape(hc, D), self.vec(pre + "norm.weight").reshape(hc, D), self.eps).reshape(-1)
        if pre + "down_inject.weight" in self.g.t:
            li = self.mm(xn, pre + "down_inject.weight") / hc
            lo, inj = li[:-hc], li[-hc:]
        else:
            lo, inj = self.mm(xn, pre + "down.weight") / hc, None
        gate = self.mm(silu(lo), pre + "up.weight")
        mixed = (xn * sigmoid(gate)).reshape(hc, D).mean(axis=0)
        return mixed, inj

    def hc_combine(self, res, out, inj):
        w = 2.0 * sigmoid(inj)
        return (res.reshape(self.hc, self.D) + w[:, None] * out[None, :]).reshape(-1)

    # ---- PLE
    def ple_rows(self):
        t = self.toks
        ctx = [t[-1]]
        cut = False
        for s in range(1, self.ple_n):
            tok = None if cut or len(t) - 1 - s < 0 else t[-1 - s]
            cut = cut or tok is None or tok == self.ple_eos
            ctx.append(self.ple_eos if cut else tok)
        rows = []
        M = (1 << 64) - 1
        for n in range(2, self.ple_n + 1):
            mixed = (ctx[0] * self.ple_mult[0]) & M
            for j in range(1, n):
                mixed ^= (ctx[j] * self.ple_mult[j]) & M
            for gi in range(self.ple_per):
                h = (n - 2) * self.ple_per + gi
                rows.append(mixed % self.ple_voc[h] + self.ple_off[h])
        return rows

    def ple(self, res, l):
        D, hc = self.D, self.hc
        pre = f"blk.{l}."
        emb = np.concatenate([self.p.tensor("per_layer_token_embd.weight", r, r + 1)[0] for r in self.ple_rows()])
        key = self.mm(emb, pre + "ple_key.weight")
        val = self.mm(emb, pre + "ple_value.weight")
        key = rms(key.reshape(hc, D), self.vec(pre + "ple_norm_key.weight").reshape(hc, D), self.eps)
        qry = rms(res.reshape(hc, D), self.vec(pre + "ple_norm_query.weight").reshape(hc, D), self.eps)
        s = (key * qry).sum(axis=1) / np.sqrt(D)
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = val[None, :] * gate[:, None]                       # [hc, D]
        nrm = rms(gated, self.vec(pre + "ple_norm_conv.weight").reshape(hc, D), self.eps).reshape(-1)
        hist = self.ple_hist.setdefault(l, np.zeros(((self.ple_kern - 1) * self.ple_n, hc * D)))
        seq = np.concatenate([hist, nrm[None, :]])                 # oldest first, current last
        w = self.g.tensor(pre + "ple_conv1d.weight").reshape(hc * D, self.ple_kern)   # [c, k]
        out = np.zeros(hc * D)
        K = self.ple_kern
        for k in range(K):
            out += w[:, k] * seq[len(seq) - 1 - (K - 1 - k) * self.ple_n]
        self.ple_hist[l] = seq[1:]
        return res + gated.reshape(-1) + silu(out)

    # ---- token mixers
    def gdn(self, x, l):
        pre = f"blk.{l}."
        dk, nkh, nvh = self.dk, self.nkh, self.nvh
        qkvz = self.mm(x, pre + "attn_qkv_gate.weight")
        nz = dk * nvh
        qkv, z = qkvz[:-nz], qkvz[-nz:]
        ba = self.mm(x, pre + "ssm_beta_alpha.weight")
        beta = sigmoid(ba[:nvh])
        g = softplus(ba[nvh:] + self.vec(pre + "ssm_dt.bias")) * self.vec(pre + "ssm_a")
        C = qkv.shape[0]
        st = self.conv.setdefault(l, np.zeros((self.kconv - 1, C)))
        seq = np.concatenate([st, qkv[None, :]])                   # [K, C], oldest first
        w = self.g.tensor(pre + "ssm_conv1d.weight").reshape(C, self.kconv)
        co = silu((seq.T * w).sum(axis=1))
        self.conv[l] = seq[1:]
        q = co[:dk * nkh].reshape(nkh, dk)
        k = co[dk * nkh:2 * dk * nkh].reshape(nkh, dk)
        v = co[2 * dk * nkh:].reshape(nvh, dk)
        q = q / np.maximum(np.sqrt((q * q).sum(axis=1, keepdims=True)), self.eps)
        k = k / np.maximum(np.sqrt((k * k).sum(axis=1, keepdims=True)), self.eps)
        S = self.ssm.setdefault(l, np.zeros((nvh, dk, dk)))        # S[h][i][j], i over k, j over v
        o = np.empty((nvh, dk))
        for h in range(nvh):
            kh = h % nkh
            Sh = S[h] * np.exp(g[h])
            mem = k[kh] @ Sh                                        # [j]
            delta = (v[h] - mem) * beta[h]
            Sh = Sh + np.outer(k[kh], delta)
            o[h] = (q[kh] @ Sh) / np.sqrt(dk)
            S[h] = Sh
        o = rms(o, self.vec(pre + "ssm_norm.weight"), self.eps) * sigmoid(z.reshape(nvh, dk))
        return self.mm(o.reshape(-1), pre + "ssm_out.weight")

    def rope(self, t, pos):
        half = self.rdim // 2
        inv = self.theta ** (-np.arange(half) * 2.0 / self.rdim)
        c, s = np.cos(pos * inv), np.sin(pos * inv)
        a, b = t[..., :half].copy(), t[..., half:self.rdim].copy()
        out = t.copy()
        out[..., :half] = a * c - b * s
        out[..., half:self.rdim] = a * s + b * c
        return out

    def attn(self, x, l, pos):
        pre = f"blk.{l}."
        hd, nh, nkv = self.hd, self.nh, self.nkv
        qg = self.mm(x, pre + "attn_q.weight").reshape(nh, 2 * hd)
        q, gate = qg[:, :hd], qg[:, hd:]
        k = self.mm(x, pre + "attn_k.weight").reshape(nkv, hd)
        v = self.mm(x, pre + "attn_v.weight").reshape(nkv, hd)
        q = self.rope(rms(q, self.vec(pre + "attn_q_norm.weight"), self.eps), pos)
        k = self.rope(rms(k, self.vec(pre + "attn_k_norm.weight"), self.eps), pos)
        K, V = self.kv.setdefault(l, ([], []))
        K.append(k)
        V.append(v)
        cells = self.qsa_cells(x, l, pos)
        Ka, Va = np.stack(K)[cells], np.stack(V)[cells]             # [S, nkv, hd]
        o = np.empty((nh, hd))
        grp = nh // nkv
        for h in range(nh):
            sc = Ka[:, h // grp, :] @ q[h] / np.sqrt(hd)
            p = np.exp(sc - sc.max())
            p /= p.sum()
            o[h] = p @ Va[:, h // grp, :]
        o = o * sigmoid(gate)
        return self.mm(o.reshape(-1), pre + "attn_output.weight")

    def qsa_cells(self, x, l, pos):
        # llama.cpp build_qsa_sel: score the complete blocks with pooled keys, keep the top
        pre = f"blk.{l}.indexer."
        iq = self.mm(x, pre + "q_proj.weight").reshape(-1, 128)
        iq = self.rope(rms(iq, self.vec(pre + "q_norm.weight"), self.eps), pos)
        R = self.ikr.setdefault(l, [])
        P = self.ikp.setdefault(l, [])
        R.append(self.mm(x, pre + "k_proj.weight"))
        if pos % 4 == 3:
            pk = (R[-4] + R[-3] + R[-2] + R[-1]) / 4
            P.append(self.rope(rms(pk, self.vec(pre + "k_norm.weight"), self.eps), pos - 3))
        nv, ntop = (pos + 1) // 4, self.topk_cells // 4
        if nv <= ntop:
            return np.arange(pos + 1)
        sc = np.maximum(np.stack(P) @ iq.T, 0).sum(axis=1)          # [nv]
        top = np.sort(np.argsort(-sc, kind="stable")[:ntop])
        return np.concatenate([(4 * top[:, None] + np.arange(4)).ravel(), np.arange(4 * nv, pos + 1)])

    def moe(self, x, l):
        pre = f"blk.{l}."
        logits = self.mm(x, pre + "ffn_gate_inp.weight")
        p = np.exp(logits - logits.max())
        p /= p.sum()
        sel = np.argsort(-p, kind="stable")[:self.topk]
        w = p[sel] / p[sel].sum()
        out = np.zeros(self.D)
        for e, we in zip(sel, w):
            gt = self.expert(pre + "ffn_gate_exps.weight", e, x)
            up = self.expert(pre + "ffn_up_exps.weight", e, x)
            out += we * self.expert(pre + "ffn_down_exps.weight", e, silu(gt) * up)
        gt = self.mm(x, pre + "ffn_gate_shexp.weight")
        up = self.mm(x, pre + "ffn_up_shexp.weight")
        sh = self.mm(silu(gt) * up, pre + "ffn_down_shexp.weight")
        sg = sigmoid(self.vec(pre + "ffn_gate_inp_shexp.weight") @ x)
        return out + sg * sh, sel, w

    def step(self, tok, dump=None):
        pos = len(self.toks)
        self.toks.append(tok)
        e = self.g.tensor("token_embd.weight", tok, tok + 1)[0]
        res = np.tile(e, self.hc)
        for l in range(self.L):
            if l in self.ple_layers:
                res = self.ple(res, l)
            x, inj = self.hc_mix(res, f"blk.{l}.hc_attn_")
            o = self.gdn(x, l) if self.recr[l] else self.attn(x, l, pos)
            if dump:
                np.save(os.path.join(dump, f"xa{l:02d}.npy"), x.astype(np.float32))
                np.save(os.path.join(dump, f"ia{l:02d}.npy"), np.asarray(inj, np.float32))
                np.save(os.path.join(dump, f"oa{l:02d}.npy"), o.astype(np.float32))
            res = self.hc_combine(res, o, inj)
            x, inj = self.hc_mix(res, f"blk.{l}.hc_ffn_")
            o, sel, w = self.moe(x, l)
            if dump:
                np.save(os.path.join(dump, f"xf{l:02d}.npy"), x.astype(np.float32))
                np.save(os.path.join(dump, f"of{l:02d}.npy"), o.astype(np.float32))
                np.save(os.path.join(dump, f"w{l:02d}.npy"), np.asarray(w, np.float32))
            res = self.hc_combine(res, o, inj)
            if dump:
                np.save(os.path.join(dump, f"res{l:02d}.npy"), res.astype(np.float32))
                np.save(os.path.join(dump, f"sel{l:02d}.npy"), np.array(sel))
        x, _ = self.hc_mix(res, "output_hc_")
        return self.mm(x, "output.weight")


def main():
    m = Qwen4(sys.argv[1], sys.argv[2])
    toks = [int(t) for t in sys.argv[3].split(",")]
    n = int(sys.argv[4])
    dump = sys.argv[sys.argv.index("--dump") + 1] if "--dump" in sys.argv else None
    if dump:
        os.makedirs(dump, exist_ok=True)
    for i, t in enumerate(toks):
        logits = m.step(t, dump if i == 0 else None)
    out, gaps = [], []
    for i in range(n):
        top = np.argsort(logits)[-2:]
        out.append(int(top[1]))
        gaps.append(float(logits[top[1]] - logits[top[0]]))
        print(f"tok {out[-1]} gap {gaps[-1]:.3f}", flush=True)
        if i + 1 < n:
            logits = m.step(out[-1])
    print("ref ids:", " ".join(map(str, out)))
    print("top1-top2 gaps:", " ".join(f"{g:.3f}" for g in gaps))


if __name__ == "__main__":
    main()
