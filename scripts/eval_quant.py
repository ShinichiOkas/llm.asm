#!/usr/bin/env python3
"""
Quantization quality check for .asmbin models (Q8_0 vs Q4_0 ...).

For each text file the Linux engine (build/asm-llm, the same shared/ kernels
the bare-metal OS runs) is run once per model with --raw --tokens and
--dump-all-logits, so every model sees identical token IDs. A NumPy FP32
forward pass straight from the BF16 safetensors (no quantization at all) is
the reference. Reported per model, over all next-token predictions:
  ppl          perplexity of the text
  KL(ref||m)   mean KL divergence from the BF16 reference distribution (nats)
  top1(ref)    how often the model's argmax equals the reference argmax
  and, for every model after the first, KL / top-1 against the first model.

usage: scripts/eval_quant.py --bf16-dir models/qwen3-0.6b-bf16 \
         --models models/qwen3-0.6b-q8_0.asmbin models/qwen3-0.6b-q4_0.asmbin \
         --texts scripts/eval_texts/*.txt
"""
import argparse
from collections import Counter
from functools import partial
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew  # noqa: E402


# ---------------------------------------------------------------- reference
def _fq_q8(w, name=None, scale_dtype="fp16"):
    M, K = w.shape
    dtype = "<f4" if scale_dtype == "fp32" else "<f2"
    raw = ew.quantize_matrix_q8_0_row_split(w, scale_dtype=scale_dtype)
    b = np.frombuffer(raw, np.uint8).reshape(M, -1)
    d = b[:, K:].view(dtype).astype(np.float32, copy=False)
    return (b[:, :K].view(np.int8).astype(np.float32).reshape(M, K // 32, 32) * d[:, :, None]).reshape(M, K)


def _fq_q4(w, name=None):
    M, K = w.shape
    return ew.dequantize_q4_0_rows(ew.quantize_matrix_q4_0_row_split(w), M, K)


_GRP = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
        "gate_proj": "gate_up", "up_proj": "gate_up", "down_proj": "down"}


def make_fq(kind, imatrix=None, q8_keep=(), scale_dtype="fp16"):
    """Quantize-dequantize function for --ref-fake-quant, optionally imatrix-weighted
    exactly like export_weights.py --imatrix."""
    if kind is None:
        return None
    if kind == "q8_0":
        return partial(_fq_q8, scale_dtype=scale_dtype)
    im = np.load(imatrix) if imatrix else None

    def f(w, name):
        M, K = w.shape
        _, layer, _, projection = name.rsplit(".", 3)
        group = _GRP[projection]
        if group in q8_keep:
            return _fq_q8(w)
        imp = im[f"{layer}.{group}"] if im is not None else None
        if kind == "q4_0":
            return ew.dequantize_q4_0_rows(ew.quantize_matrix_q4_0_row_split(w, imp=imp), M, K)
        return ew.dequantize_q4k_rows(ew.quantize_matrix_q4k_row_split(w, imp=imp), M, K)
    return f


ATTENTION_ROWS = 128
# All keys before the current tile are visible. Only its diagonal needs a mask.
_CAUSAL_MASK = np.triu(np.full((ATTENTION_ROWS, ATTENTION_ROWS), -np.inf, np.float32), 1)


def causal_attention(q, k, v):
    """Causal attention for a single query head and its associated KV head."""
    n, hd = q.shape
    result = np.empty_like(q)
    scale = np.float32(np.sqrt(hd))
    for start in range(0, n, ATTENTION_ROWS):
        stop = min(start + ATTENTION_ROWS, n)
        scores = q[start:stop] @ k[:stop].T
        scores /= scale
        size = stop - start
        scores[:, start:] += _CAUSAL_MASK[:size, :size]
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=1, keepdims=True)
        result[start:stop] = scores @ v[:stop]
    return result


class Bf16Ref:
    """FP32 forward pass from BF16/F16/F32 checkpoint weights. fake_quant='q4_0' / 'q8_0' replaces the 7
    projections by their quantize-dequantize image (embedding defaults to Q8_0), so the
    asm engine can be checked against exactly the weights it runs."""

    def __init__(self, model_dir, fake_quant=None, imatrix=None, *, q8_keep=(),
                 embed_quant="q8_0", scale_dtype="fp16"):
        self.stats = None  # dict -> accumulate sum(x^2) per input channel of every projection group
        with open(os.path.join(model_dir, "config.json")) as f:
            self.cfg = json.load(f)
        if embed_quant == "q4_0" and not self.cfg.get("tie_word_embeddings", True):
            raise ValueError("Q4 embedding requires tied embeddings")
        if scale_dtype == "fp32" and (fake_quant != "q8_0" or embed_quant != "q8_0"):
            raise ValueError("FP32 scales require Q8_0 projections and embeddings")
        self.fq = make_fq(fake_quant, imatrix, q8_keep, scale_dtype)
        self.embed = _fq_q4 if embed_quant == "q4_0" else partial(_fq_q8, scale_dtype=scale_dtype)
        self.checkpoint = ew.Checkpoint(model_dir)

    def close(self):
        self.checkpoint.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _acc(self, key, x):
        if self.stats is not None:
            x = x.astype(np.float64)
            self.stats[key] = self.stats.get(key, 0.0) + np.sum(x * x, axis=0)

    def t(self, name):
        return self.checkpoint.read_f32(name)

    def logits(self, tokens, compute_logits=True):
        """Calibration can stop after collecting projection statistics."""
        c = self.cfg
        D, H, KV = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
        hd = c.get("head_dim")
        if hd is None:
            hd = D // H
        eps, theta = c["rms_norm_eps"], c["rope_theta"]
        N = len(tokens)
        embed_name = "model.embed_tokens.weight"
        token_ids, inverse = np.unique(tokens, return_inverse=True)
        # Unique IDs are sorted. Read adjacent rows together without spanning gaps.
        emb = np.empty((len(token_ids), D), dtype=np.float32)
        start = 0
        for stop in range(1, len(token_ids) + 1):
            if stop == len(token_ids) or token_ids[stop] != token_ids[stop - 1] + 1:
                emb[start:stop] = self.checkpoint.read_rows_f32(
                    embed_name, int(token_ids[start]), int(token_ids[stop - 1]) + 1)
                start = stop
        if self.fq:
            emb = self.embed(emb)  # Quantize repeated token IDs only once.
        h = emb[inverse]

        def rms(x, w):
            return (x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps)).astype(np.float32) * w

        inv = (1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        ang = np.arange(N, dtype=np.float64)[:, None] * inv[None, :]
        cos, sin = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]

        def rope(x):  # [N, nh, hd]
            x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
            return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

        for l in range(c["num_hidden_layers"]):
            p = f"model.layers.{l}"
            def W(n, p=p):
                w = self.t(f"{p}.{n}.weight")
                return self.fq(w, f"{p}.{n}") if (self.fq and w.ndim == 2) else w
            xn = rms(h, W("input_layernorm"))
            self._acc(f"{l}.qkv", xn)
            q = (xn @ W("self_attn.q_proj").T).reshape(N, H, hd)
            k = (xn @ W("self_attn.k_proj").T).reshape(N, KV, hd)
            v = (xn @ W("self_attn.v_proj").T).reshape(N, KV, hd)
            q = rope(rms(q, W("self_attn.q_norm")))
            k = rope(rms(k, W("self_attn.k_norm")))
            att = np.empty((N, H, hd), dtype=np.float32)
            g = H // KV
            for hh in range(H):
                att[:, hh, :] = causal_attention(q[:, hh], k[:, hh // g], v[:, hh // g])
            self._acc(f"{l}.o", att.reshape(N, H * hd))
            h = h + att.reshape(N, H * hd) @ W("self_attn.o_proj").T
            xn = rms(h, W("post_attention_layernorm"))
            self._acc(f"{l}.gate_up", xn)
            gt = xn @ W("mlp.gate_proj").T
            up = xn @ W("mlp.up_proj").T
            act = (gt / (1.0 + np.exp(-gt))) * up
            self._acc(f"{l}.down", act)
            h = h + act @ W("mlp.down_proj").T
        if not compute_logits:
            return None
        h = rms(h, self.t("model.norm.weight"))
        V = self.checkpoint.shape(embed_name)[0]
        head = "model.embed_tokens.weight" if c.get("tie_word_embeddings", True) else "lm_head.weight"
        out = np.empty((N, V), dtype=np.float32)
        for r in range(0, V, 16384):
            e = self.checkpoint.read_rows_f32(head, r, min(r + 16384, V))
            out[:, r : r + 16384] = h @ (self.embed(e) if self.fq else e).T
        return out


# ---------------------------------------------------------------- asm engine
def tokenize(binp, model, text):
    # The engine rejects an empty raw prompt before printing token IDs.
    if text == "":
        return []
    r = subprocess.run([binp, "-m", model, "--raw", "-p", text, "-n", "1", "-t", "1", "--print-tokens"],
                       capture_output=True, check=True)
    m = re.search(rb"PROMPT_TOKENS:([0-9,]+)", r.stdout + r.stderr)
    return [int(x) for x in m.group(1).split(b",")]


def asm_logits(binp, model, tokens, threads, vocab):
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as f:
        path = f.name
    try:
        thread_args = [] if threads is None else ["-t", str(threads)]
        subprocess.run([binp, "-m", model, "--raw", "--tokens", ",".join(map(str, tokens)), "-n", "1",
                        *thread_args, "-c", str(max(256, len(tokens) + 8)), "--dump-all-logits", path],
                       capture_output=True, check=True)
        a = np.fromfile(path, dtype=np.float32)
    finally:
        os.unlink(path)
    return a.reshape(len(tokens), vocab)


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    # Keep the temporary exponentials to one tile, even for full-vocabulary logits.
    rows = np.atleast_2d(x)
    for start in range(0, len(rows), 16):
        tile = rows[start:start + 16]
        tile -= np.log(np.exp(tile).sum(axis=-1, keepdims=True))
    return x


def prediction_stats(logits, targets):
    """The last position has no next-token target. Normalize only scored rows."""
    lp = log_softmax(logits[:-1])
    return lp, lp.argmax(1), -lp[np.arange(len(targets)), targets].sum()


def kl_sum(base, candidate):
    """Sum KL over token positions with one tile of temporary probabilities."""
    if base is candidate:
        return 0.0
    total = 0.0
    for start in range(0, len(base), 16):
        rows = slice(start, start + 16)
        delta = base[rows] - candidate[rows]
        delta *= np.exp(base[rows])
        total += delta.sum()
    return total


def model_labels(paths):
    """Keep short names when unique, otherwise retain the model's full path."""
    normalized = [os.path.abspath(path) for path in paths]
    if len(set(normalized)) != len(paths):
        raise ValueError("--models must refer to distinct paths")
    basenames = [os.path.basename(path) for path in normalized]
    counts = Counter(basenames)
    reserved = {"bf16-ref", "text", "tokens"}
    return [name if counts[name] == 1 and name not in reserved else path
            for name, path in zip(basenames, normalized)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--bin", default="build/asm-llm")
    ap.add_argument("--threads", type=int, help="override the engine's automatic CPU/thread policy")
    ap.add_argument("--json", help="write results here")
    ap.add_argument("--ref-fake-quant", choices=["q4_0", "q4_k", "q8_0"],
                    help="reference uses quantize-dequantized projections (kernel exactness check)")
    ap.add_argument("--ref-imatrix", help="imatrix .npz used for --ref-fake-quant (as export --imatrix)")
    ap.add_argument("--ref-q8-keep", default="", help="comma-separated Q8 groups as in export --q8-keep")
    ap.add_argument("--ref-embed-quant", choices=["q8_0", "q4_0"], default="q8_0",
                    help="match export --embed-quant for tied embeddings and output")
    ap.add_argument("--ref-scale-dtype", choices=["fp16", "fp32"], default="fp16",
                    help="match export --scale-dtype for Q8_0")
    a = ap.parse_args()
    keep = {g for g in a.ref_q8_keep.split(",") if g}
    if keep.difference(_GRP.values()):
        ap.error("unknown --ref-q8-keep group (use qkv,o,gate_up,down)")
    if (keep or a.ref_imatrix) and a.ref_fake_quant not in ("q4_0", "q4_k"):
        ap.error("--ref-q8-keep and --ref-imatrix require a Q4 projection reference")
    options = {}
    if keep:
        options["q8_keep"] = keep
    if a.ref_embed_quant != "q8_0":
        if not a.ref_fake_quant:
            ap.error("--ref-embed-quant q4_0 requires --ref-fake-quant")
        options["embed_quant"] = a.ref_embed_quant
    if a.ref_scale_dtype == "fp32":
        if a.ref_fake_quant != "q8_0" or a.ref_embed_quant != "q8_0":
            ap.error("--ref-scale-dtype fp32 requires Q8_0 projections and embeddings")
        options["scale_dtype"] = a.ref_scale_dtype
    try:
        labels = model_labels(a.models)
    except ValueError as e:
        ap.error(str(e))

    def perplexity(nll, count, model, source):
        value = float(np.exp(nll / count))
        if not np.isfinite(value):
            ap.error(f"{source}: non-finite perplexity for {model}")
        return value

    np.seterr(over="ignore")
    with Bf16Ref(a.bf16_dir, a.ref_fake_quant, a.ref_imatrix, **options) as ref:
        vocab = ref.cfg["vocab_size"]
        names = ["bf16-ref"] + labels
        tot = {n: {"nll": 0.0, "kl_ref": 0.0, "top1_ref": 0, "kl_first": 0.0, "top1_first": 0} for n in names}
        npred = 0
        per_text = []
        for tf in a.texts:
            with open(tf, encoding="utf-8") as source:
                text = source.read()
            toks = tokenize(a.bin, a.models[0], text)
            if len(toks) < 2:
                print(f"{tf}: skipped ({len(toks)} tokens; need at least two)", file=sys.stderr)
                continue
            tgt = np.asarray(toks[1:])
            n = len(tgt)
            npred += n
            lr, ref_top, ref_nll = prediction_stats(ref.logits(toks), tgt)
            first, first_top, first_nll = prediction_stats(
                asm_logits(a.bin, a.models[0], toks, a.threads, vocab), tgt)
            row = {"text": os.path.basename(tf), "tokens": len(toks)}
            for index, nm in enumerate(names):
                if index == 0:
                    lp, top, nll = lr, ref_top, ref_nll
                elif index == 1:
                    lp, top, nll = first, first_top, first_nll
                else:
                    lp, top, nll = prediction_stats(
                        asm_logits(a.bin, a.models[index - 1], toks, a.threads, vocab), tgt)
                kl = kl_sum(lr, lp)
                t1 = int((top == ref_top).sum())
                klf = kl_sum(first, lp)
                if not np.isfinite(kl) or not np.isfinite(klf):
                    ap.error(f"{tf}: non-finite KL divergence comparing {nm} with bf16-ref or {names[1]}")
                t1f = int((top == first_top).sum())
                del lp
                for k, v in (("nll", nll), ("kl_ref", kl), ("top1_ref", t1), ("kl_first", klf), ("top1_first", t1f)):
                    tot[nm][k] += v
                row[nm] = {"ppl": perplexity(nll, n, nm, tf), "kl_ref": float(kl / n), "top1_ref": t1 / n}
            del lr, first
            per_text.append(row)
            print(f"{row['text']}: {len(toks)} tokens  " + "  ".join(f"{nm}: ppl {row[nm]['ppl']:.3f}" for nm in names), flush=True)

        if not npred:
            ap.error("no next-token predictions: each evaluated text needs at least two tokens")
        print(f"\nAll texts: {npred} next-token predictions")
        print(f"{'model':36s} {'ppl':>8s} {'KL(ref||m)':>11s} {'top1=ref':>9s} {'KL(' + names[1][:10] + '||m)':>22s} {'top1=' + names[1][:10]:>16s}")
        summary = {}
        for nm in names:
            t = tot[nm]
            s = {"ppl": perplexity(t["nll"], npred, nm, "summary"), "kl_ref": t["kl_ref"] / npred, "top1_ref": t["top1_ref"] / npred,
                 "kl_first": t["kl_first"] / npred, "top1_first": t["top1_first"] / npred}
            summary[nm] = s
            print(f"{nm:36s} {s['ppl']:8.3f} {s['kl_ref']:11.5f} {100 * s['top1_ref']:8.2f}% {s['kl_first']:22.5f} {100 * s['top1_first']:15.2f}%")
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"summary": summary, "per_text": per_text, "predictions": npred}, f, indent=1)


if __name__ == "__main__":
    main()
