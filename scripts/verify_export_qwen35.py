#!/usr/bin/env python3
"""Verify a Qwen3.5 / Qwen3.8 .asmbin v3 against the Hugging Face weights (python only, no kernel needed).

Re-reads the file only through the header + descriptor table (layout: scripts/ASMBIN_V3.md), dequantizes every
Q8_0 / Q4_0 tensor, applies the same de-interleave / (1+w) / transpose to the HF tensor and compares.
  Q8 tensors : max abs err, max err in units of the block step (amax/127; must be <= ~0.56 = 0.5 rounding + fp16 scale
               rounding), relative Frobenius error.
  Q4_0 slots (flags2 EXT_QUANT): max abs err and relative Frobenius error (must be < 15%).
  fp32 tensors: must be bit-exact.
Usage: verify_export_qwen35.py --model-dir HF_DIR --asmbin FILE [--tokenizer tokenizer.json]
"""
import argparse
import json, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_weights import Checkpoint, FIB_MULT, HT_BITS, MAX_MERGE_PROBES, bytes_to_unicode, dequantize_q4_0_rows, tokenizer_ids  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True, help="HF model directory (config.json, safetensors, tokenizer.json)")
ap.add_argument("--asmbin", required=True, help="the .asmbin v3 file to check")
ap.add_argument("--tokenizer", help="tokenizer.json (default: <model-dir>/tokenizer.json)")
args = ap.parse_args()
asm_path, hf_dir = args.asmbin, args.model_dir
tok_json = args.tokenizer or os.path.join(hf_dir, "tokenizer.json")
fsize = os.path.getsize(asm_path)
mm = np.memmap(asm_path, dtype=np.uint8, mode="r")
hdr = bytes(mm[:256])
if len(hdr) < 256:
    print("FAIL: truncated v3 header")
    sys.exit(1)
u32 = lambda o: struct.unpack_from("<I", hdr, o)[0]
u64 = lambda o: struct.unpack_from("<Q", hdr, o)[0]
H = dict(version=u32(4), dim=u32(8), hidden=u32(12), n_layers=u32(16), n_heads=u32(20), n_kv=u32(24), head_dim=u32(28),
         vocab=u32(32), max_seq=u32(36), eos1=u32(48), eos2=u32(52), ht_mask=u32(56), flags=u32(60),
         off_tok=u64(64), off_embed=u64(72), off_layers=u64(80), layer_stride=u64(88), off_final=u64(96),
         file_size=u64(104), off_lm_head=u64(112), off_table=u64(128), type_mask=u64(136), n_lk=u32(144), n_lv=u32(148), lk=u32(152),
         lv=u32(156), conv_k=u32(160), rot=u32(164), flags2=u32(168))
H["eps"], H["theta"] = struct.unpack_from("<ff", hdr, 40)
TOK = dict(zip(("endoftext", "im_start", "im_end", "think_start", "think_end", "user", "assistant", "nl", "nl2",
                "argmax_limit"), struct.unpack_from("<10I", hdr, 176)))
print("header:", {k: (hex(v) if k in ("flags", "flags2", "type_mask") else v) for k, v in H.items()})
print("tok ids:", TOK)
fails = []
def check(cond, msg):
    if not cond:
        fails.append(msg); print("FAIL:", msg)

check(hdr[:4] == b"ASML" and H["version"] == 3, "magic/version")
check(H["file_size"] == fsize, f"header file_size {H['file_size']} != actual {fsize}")
check(not any(hdr[120:128] + hdr[172:176] + hdr[216:256]), "reserved v3 header bytes nonzero")
check(H["flags"] & 2 and not H["flags"] & ~7, "invalid Qwen3.5 base flags")

# ---- HF side
cfg = json.load(open(os.path.join(hf_dir, "config.json")))
cfgj = cfg.get("text_config", cfg)
tied = bool(cfg.get("tie_word_embeddings", cfgj.get("tie_word_embeddings", True)))  # as export_weights.py
gate = bool(cfgj.get("attn_output_gate", True))
Hk, Hv = cfgj["linear_num_key_heads"], cfgj["linear_num_value_heads"]
Dk, Dv = cfgj["linear_key_head_dim"], cfgj["linear_value_head_dim"]
ck = Checkpoint(hf_dir)
def hf(name, r0=0, r1=None):
    name = "model.language_model." + name
    return ck.read_rows_f32(name, r0, ck.shape(name)[0] if r1 is None else r1)

dim, ff, L = H["dim"], H["hidden"], H["n_layers"]
nh, nkv, hd = H["n_heads"], H["n_kv"], H["head_dim"]
check((dim, ff, L, nh, nkv, hd) == (cfgj["hidden_size"], cfgj["intermediate_size"], cfgj["num_hidden_layers"],
      cfgj["num_attention_heads"], cfgj["num_key_value_heads"], cfgj["head_dim"]), "header dims vs config")
check(H["vocab"] == cfgj["vocab_size"], "vocabulary size vs config")
if fails:
    sys.exit(1)
types = cfgj["layer_types"]
check(H["type_mask"] == sum(1 << l for l, t in enumerate(types) if t == "linear_attention"), "layer_type_mask")
rope = cfgj.get("rope_parameters", {})
theta = rope["rope_theta"] if "rope_theta" in rope else cfgj["rope_theta"]
check(hdr[40:48] == struct.pack("<ff", float(cfgj["rms_norm_eps"]), float(theta)),
      "normalization epsilon or RoPE theta vs config")
rot = int(cfgj["head_dim"] * cfgj.get("rope_parameters", {}).get("partial_rotary_factor", 1.0))
check(H["rot"] == rot and H["flags2"] & ~4 == (2 | int(gate)) and H["conv_k"] == cfgj["linear_conv_kernel_dim"]
      and (H["n_lk"], H["n_lv"], H["lk"], H["lv"]) == (Hk, Hv, Dk, Dv), "linear/rotary header fields vs config")
check(bool(H["flags"] & 1) == tied and (H["off_lm_head"] == 0) == tied,
      f"tied flag and lm_head offset vs tie_word_embeddings={tied}")
SB = 2 if H["flags"] & 4 else 4
rowb = lambda K: K + (K // 32) * SB
rowb4 = lambda K: K // 2 + K // 16  # Q4_0: packed nibbles + fp16 scales

# ---- descriptor table
table = H["off_table"]
if table < 256 or table % 64 or table + 136 * L > fsize:
    check(False, "invalid descriptor table extent")
    sys.exit(1)
tab = bytes(mm[table:table + 136 * L])
descs = [struct.unpack_from("<II16Q", tab, 136 * l) for l in range(L)]
for l, desc in enumerate(descs):
    check(desc[0] == int(types[l] == "linear_attention"), f"layer {l} type vs config")
if fails:
    sys.exit(1)
SLOT_NAMES = {0: {0: "in_norm", 1: "post_norm", 2: "W_proj(q|k|v|gate)", 3: "W_out(o_proj)", 4: "W_gateup", 5: "W_down", 6: "q_norm", 7: "k_norm"},
              1: {0: "in_norm", 1: "post_norm", 2: "W_proj(qkv|z)", 3: "W_out(out_proj)", 4: "W_gateup", 5: "W_down", 6: "conv_w[4][C]",
                  7: "negExpA", 8: "dt_bias", 9: "gnorm_w", 10: "W_b f32", 11: "W_a f32"}}
for l in sorted({0, types.index("full_attention") if "full_attention" in types else 0, L - 1}):
    d = descs[l]
    print(f"\n-- layer {l} descriptor: type={d[0]} reserved={d[1]}")
    for i in range(16):
        nm = SLOT_NAMES[d[0]].get(i, "(unused)")
        print(f"   slot {i:2d} {nm:20s} off={d[2 + i]:>12,}  mod64={d[2 + i] % 64}")

# ---- region bookkeeping (alignment / in-file / no overlap)
regions = [(0, 256, "header"), (table, table + len(tab), "descriptors")]
def reg(name, off, n):
    check(off % 64 == 0, f"{name}: off {off} not 64-aligned")
    check(0 < off and off + n <= fsize, f"{name}: [{off},{off + n}) outside file")
    regions.append((off, off + n, name))

# ---- stats
stats = {}
def rec(cls, **kw):
    s = stats.setdefault(cls, dict(n=0, max_abs=0.0, max_steps=0.0, rel=0.0, exact=True))
    s["n"] += 1
    for k in ("max_abs", "max_steps", "rel"):
        if k in kw:
            s[k] = max(s[k], kw[k])
    if "exact" in kw:
        s["exact"] &= kw["exact"]

def absolute_error(deq, expected):
    # Both dequantizers return private float32 storage, dead after this comparison.
    np.subtract(deq, expected, out=deq)
    return np.abs(deq, out=deq)

def q8_compare(cls, off, mats_fn, M, K, name, q4=False):
    """mats_fn(r0, r1) -> expected f32 [r1-r0, K] for rows of the stored matrix (after layout transform)."""
    if q4:
        return q4_compare("q4:" + cls, off, mats_fn, M, K, name)
    reg(name, off, M * rowb(K))
    nb = K // 32
    mx_abs = mx_steps = 0.0; num = den = 0.0; tiny = [0]
    for r0 in range(0, M, 4096):
        r1 = min(M, r0 + 4096)
        raw = np.asarray(mm[off + r0 * rowb(K): off + r1 * rowb(K)]).reshape(r1 - r0, rowb(K))
        q = raw[:, :K].view(np.int8).reshape(r1 - r0, nb, 32)
        sc = raw[:, K:].copy().view("<f2" if SB == 2 else "<f4").astype(np.float32).reshape(r1 - r0, nb)
        deq = q * sc[:, :, None]
        w = mats_fn(r0, r1).reshape(r1 - r0, nb, 32)
        err = absolute_error(deq, w)
        amax = np.abs(w).max(-1)
        step = amax / 127.0
        ok = amax >= 1e-5 if SB == 2 else amax > 0
        # FP16 scale underflow can erase a whole tiny block. Keep the
        # absolute bound, but do not treat its 100% relative loss as a
        # failure of the one-percent test for representable blocks.
        block_error = err.max(-1)
        check(np.all(block_error[~ok] <= amax[~ok]), f"{name}: tiny-block absolute error exceeds amax")
        tiny[0] += int(((amax > 0) & ~ok).sum())
        mx_abs = max(mx_abs, float(block_error.max()))
        if ok.all():
            mx_steps = max(mx_steps, float((block_error / step).max()))
        elif ok.any():
            mx_steps = max(mx_steps, float((block_error[ok] / step[ok]).max()))
            err, w = err[ok], w[ok]
        else:
            continue
        num += float((err.astype(np.float64) ** 2).sum()); den += float((w.astype(np.float64) ** 2).sum())
    rec(cls, max_abs=mx_abs, max_steps=mx_steps, rel=(num / max(den, 1e-30)) ** 0.5)
    stats[cls]["tiny"] = stats[cls].get("tiny", 0) + tiny[0]

def q4_compare(cls, off, mats_fn, M, K, name):
    reg(name, off, M * rowb4(K))
    mx_abs = 0.0; num = den = 0.0
    for r0 in range(0, M, 4096):
        r1 = min(M, r0 + 4096)
        deq = dequantize_q4_0_rows(bytes(mm[off + r0 * rowb4(K): off + r1 * rowb4(K)]), r1 - r0, K)
        w = mats_fn(r0, r1).reshape(r1 - r0, K)
        err = absolute_error(deq, w)
        mx_abs = max(mx_abs, float(err.max()))
        num += float((err.astype(np.float64) ** 2).sum()); den += float((w.astype(np.float64) ** 2).sum())
    rec(cls, max_abs=mx_abs, rel=(num / max(den, 1e-30)) ** 0.5)

def f32_compare(cls, off, expected, name):
    expected = np.ascontiguousarray(expected, dtype="<f4")
    reg(name, off, expected.nbytes)
    got = np.asarray(mm[off:off + expected.nbytes]).view("<f4").reshape(expected.shape)
    ex = np.array_equal(got, expected)
    check(ex, f"{name}: fp32 tensor not bit-exact (max diff {np.abs(got - expected).max()})")
    rec(cls, exact=ex, max_abs=float(np.abs(got - expected).max()))

# embed
vocab = H["vocab"]
q8_compare("embed", H["off_embed"], lambda a, b: hf("embed_tokens.weight", a, b), vocab, dim, "embed")
if not tied and H["off_lm_head"]:
    q8_compare("lm_head", H["off_lm_head"], lambda a, b: ck.read_rows_f32("lm_head.weight", a, b), vocab, dim, "lm_head")
f32_compare("final_norm(1+w)", H["off_final"], hf("norm.weight") + 1.0, "final_norm")

for l in range(L):
    d = descs[l]; s = d[2:]
    q4 = lambda slot: (d[1] >> 2 * slot & 3) == 1
    lin = types[l] == "linear_attention"
    check(d[1] & ~0x550 == 0 and (d[1] == 0 or H["flags2"] & 4), f"layer {l} weight types 0x{d[1]:x}")
    p = f"layers.{l}."
    f32_compare("in/post_norm(1+w)", s[0], hf(p + "input_layernorm.weight") + 1.0, f"L{l}.in_norm")
    f32_compare("in/post_norm(1+w)", s[1], hf(p + "post_attention_layernorm.weight") + 1.0, f"L{l}.post_norm")
    rb = lambda slot, K: rowb4(K) if q4(slot) else rowb(K)
    q8_compare("mlp_gate", s[4], lambda a, b: hf(p + "mlp.gate_proj.weight", a, b), ff, dim, f"L{l}.gate", q4(4))
    q8_compare("mlp_up", s[4] + ff * rb(4, dim), lambda a, b: hf(p + "mlp.up_proj.weight", a, b), ff, dim, f"L{l}.up",
               q4(4))
    check(s[4] % 64 == 0 and (s[4] + ff * rb(4, dim)) % 64 == 0, f"L{l} gate|up contiguity alignment")
    q8_compare("mlp_down", s[5], lambda a, b: hf(p + "mlp.down_proj.weight", a, b), dim, ff, f"L{l}.down", q4(5))
    if not lin:
        a = p + "self_attn."
        qrows = hf(a + "q_proj.weight")
        if gate:
            qg = qrows.reshape(nh, 2, hd, dim)  # HF per-head [q_h | gate_h]
            qrows, grows = qg[:, 0].reshape(nh * hd, dim), qg[:, 1].reshape(nh * hd, dim)
        QD, KD = nh * hd, nkv * hd
        r2 = rb(2, dim)
        q8_compare("attn_q", s[2], lambda x, y: qrows[x:y], QD, dim, f"L{l}.q", q4(2))
        q8_compare("attn_k", s[2] + QD * r2, lambda x, y: hf(a + "k_proj.weight", x, y), KD, dim, f"L{l}.k", q4(2))
        q8_compare("attn_v", s[2] + (QD + KD) * r2, lambda x, y: hf(a + "v_proj.weight", x, y), KD, dim, f"L{l}.v", q4(2))
        if gate:
            q8_compare("attn_gate", s[2] + (QD + 2 * KD) * r2, lambda x, y: grows[x:y], QD, dim, f"L{l}.gate_out", q4(2))
        q8_compare("attn_o", s[3], lambda x, y: hf(a + "o_proj.weight", x, y), dim, nh * hd, f"L{l}.o", q4(3))
        f32_compare("q/k_norm(1+w)", s[6], hf(a + "q_norm.weight") + 1.0, f"L{l}.q_norm")
        f32_compare("q/k_norm(1+w)", s[7], hf(a + "k_norm.weight") + 1.0, f"L{l}.k_norm")
        check(not any(s[8:]), f"L{l} unused slots nonzero")
    else:
        a = p + "linear_attn."
        C, VD = 2 * Hk * Dk + Hv * Dv, Hv * Dv  # conv channels (q|k|v), value width
        q8_compare("dn_qkv", s[2], lambda x, y: hf(a + "in_proj_qkv.weight", x, y), C, dim, f"L{l}.qkv", q4(2))
        q8_compare("dn_z", s[2] + C * rb(2, dim), lambda x, y: hf(a + "in_proj_z.weight", x, y), VD, dim, f"L{l}.z",
                   q4(2))
        q8_compare("dn_out", s[3], lambda x, y: hf(a + "out_proj.weight", x, y), dim, VD, f"L{l}.out", q4(3))
        cw = hf(a + "conv1d.weight")[:, 0, :]  # [C,4]
        f32_compare("conv_w tap-major", s[6], cw.T, f"L{l}.conv")
        f32_compare("negExpA", s[7], (-np.exp(hf(a + "A_log").astype(np.float64))).astype(np.float32), f"L{l}.negExpA")
        f32_compare("dt_bias", s[8], hf(a + "dt_bias"), f"L{l}.dt_bias")
        f32_compare("gnorm_w(plain)", s[9], hf(a + "norm.weight"), f"L{l}.gnorm")
        f32_compare("W_b f32", s[10], hf(a + "in_proj_b.weight"), f"L{l}.W_b")
        f32_compare("W_a f32", s[11], hf(a + "in_proj_a.weight"), f"L{l}.W_a")
        check(not any(s[12:]), f"L{l} unused slots nonzero")

# ---- tokenizer section sanity (layout per export_weights.build_tokenizer_blob)
tb = H["off_tok"]
if tb + 32 > fsize:
    sys.exit("tokenizer header outside file")
b2t, offs, tbytes, ht = struct.unpack_from("<QQQQ", mm, tb)
end = ht + (1 << HT_BITS) * 16
reg("tokenizer", tb, end)
if not (32 <= b2t and b2t + 256 * 4 <= offs and offs + 4 * (vocab + 1) <= tbytes <= ht
        and tb + end <= fsize and all(x % 64 == 0 for x in (b2t, offs, tbytes, ht))):
    check(False, "invalid tokenizer section bounds")
    sys.exit(1)
offs_arr = np.asarray(mm[tb + offs: tb + offs + 4 * (vocab + 1)]).view("<u4")
if offs_arr[0] != 0 or np.any(offs_arr[1:] < offs_arr[:-1]) or int(offs_arr[-1]) > ht - tbytes:
    check(False, "invalid token byte offsets")
    sys.exit(1)
expected_ids = tokenizer_ids(tok_json, os.path.join(hf_dir, "tokenizer_config.json"))
for name, value in TOK.items():
    check(value == expected_ids[name], f"tokenizer id {name}: {value} != {expected_ids[name]}")
check(H["eos1"] == TOK["im_end"] and H["eos2"] == TOK["endoftext"], "EOS ids")
htarr = np.asarray(mm[tb + ht: tb + ht + (1 << HT_BITS) * 16]).view(np.dtype([("k", "<u8"), ("m", "<u4"), ("r", "<u4")]))
tj = json.load(open(tok_json))
vcb = tj["model"]["vocab"]; merges = tj["model"]["merges"]
alphabet = bytes_to_unicode()
# Reconstruct decoded bytes independently of the serialized offset table.
reverse = {ch: b for b, ch in alphabet.items()}
pieces = {i: bytes(reverse[ch] for ch in symbol) for symbol, i in vcb.items()}
pieces.update({a["id"]: a["content"].encode() for a in tj.get("added_tokens", [])})
cfg_path = os.path.join(hf_dir, "tokenizer_config.json")
if os.path.exists(cfg_path):
    with open(cfg_path, encoding="utf-8") as f:
        for key, entry in json.load(f).get("added_tokens_decoder", {}).items():
            if not pieces.get(int(key)):
                pieces[int(key)] = entry["content"].encode()
raw = memoryview(mm)[tb + tbytes:tb + ht]
for tid in range(vocab):
    if raw[offs_arr[tid]:offs_arr[tid + 1]] != pieces.get(tid, b""):
        check(False, f"decoded token bytes differ at id {tid}")
        break
byte_ids = np.frombuffer(mm, dtype="<u4", count=256, offset=tb + b2t)
check(np.array_equal(byte_ids, [vcb[alphabet[b]] for b in range(256)]), "byte-to-token mapping")
check(H["ht_mask"] == (1 << HT_BITS) - 1, "merge table mask")
check(np.count_nonzero(htarr["r"] != 0xFFFFFFFF) == len(merges), "merge table occupancy")
bad = 0
ranks = range(len(merges))
for rank in ranks:
    a_, b_ = merges[rank].split(" ") if isinstance(merges[rank], str) else merges[rank]
    key = (vcb[a_] << 32) | vcb[b_]
    slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
    for _ in range(MAX_MERGE_PROBES):
        if htarr[slot]["r"] == 0xFFFFFFFF:
            bad += 1; break
        if htarr[slot]["k"] == key:
            bad += htarr[slot]["r"] != rank or htarr[slot]["m"] != vcb[a_ + b_]; break
        slot = (slot + 1) & ((1 << HT_BITS) - 1)
    else:
        bad += 1
check(bad == 0, f"{bad} merge-table lookups wrong")
print(f"\ntokenizer: id bytes OK, {len(ranks)} merge lookups via Fibonacci probe OK" if bad == 0 else "")

# ---- overlap check
regions.sort()
for (a0, a1, an), (b0, b1, bn) in zip(regions, regions[1:]):
    check(a1 <= b0, f"overlap {an} [{a0},{a1}) vs {bn} [{b0},{b1})")

print(f"\nfile size {fsize:,} B ({fsize / 2**30:.3f} GiB); regions checked {len(regions)}")
print(f"\n{'class':22s} {'n':>4s} {'max_abs_err':>12s} {'max err/step':>13s} {'rel_fro':>10s}  fp32-exact  tiny-blocks(amax<1e-5)")
for cls, s in stats.items():
    q = cls in ("embed", "lm_head", "mlp_gate", "mlp_up", "mlp_down", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_o", "dn_qkv", "dn_z", "dn_out")
    if q:
        check(s["max_steps"] <= 0.56, f"{cls}: err/step {s['max_steps']:.3f} > 0.56")
        check(s["rel"] < 0.01, f"{cls}: rel err {s['rel']:.4f} >= 1%")
    if cls.startswith("q4:"):
        check(s["rel"] < 0.15, f"{cls}: rel err {s['rel']:.4f} >= 15%")
        q = True
    print(f"{cls:22s} {s['n']:4d} {s['max_abs']:12.3e} {s['max_steps']:13.3f} {s['rel']:10.2e}  {'-' if q else s['exact']!s:10s} {s.get('tiny', '') if q else ''}")
print("\nRESULT:", "PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
