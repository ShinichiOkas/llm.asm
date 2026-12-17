"""Generate a tiny deterministic 2-layer hybrid qwen35moe GGUF v3 fixture for m5sim.

Layer 0: Gated DeltaNet + Sparse MoE (Q4_K gate/up, Q5_K down, Q8_0 shared & projections)
Layer 1: Full Gated Attention + Sparse MoE (Q4_K gate/up, Q5_K down, Q8_0 shared & projections)
Matches the exact tensor shapes and quant types of Qwen3.5-35B-A3B-Q4_K_M at miniature scale
(~1.5 MiB) so QEMU m5sim exercises gg_open, graph_init, tokenizer_init, prepare_imma_weights,
DeltaNet, Full Attention, MoE prefill/decode, pp512/tg128 bench, and HTTP serving.

usage: mk_synth_qwen35.py OUT.gguf
"""
import struct
import sys
from pathlib import Path

PACKING = {0: (1, 4), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210)}


def gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def scalar(v):
    if isinstance(v, str):
        return struct.pack("<I", 8) + gstr(v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    return struct.pack("<II", 4, v)


def array(items, tag):
    payload = b"".join(gstr(s) for s in items) if tag == 8 else struct.pack(f"<{len(items)}i", *items)
    return struct.pack("<IIQ", 9, tag, len(items)) + payload


def byte_vocab():
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    invisible = [b for b in range(256) if b not in visible]
    alphabet = {b: chr(b) for b in visible}
    alphabet.update({b: chr(256 + i) for i, b in enumerate(invisible)})
    tokens = [alphabet[b] for b in range(256)]
    tokens += ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "ab", "abc"]
    return tokens


def tensor_bytes(shape, dtype):
    blk_el, blk_b = PACKING[dtype]
    k = shape[0]
    assert k % blk_el == 0, (shape, dtype)
    rows = 1
    for d in shape[1:]:
        rows *= d
    return (k // blk_el) * blk_b * rows


def build(out_path: Path):
    dim = 256
    nhead, nkv, hdim, rope_dim = 2, 1, 128, 64
    qwidth, kvwidth = nhead * hdim, nkv * hdim
    hkey, hvalue = 1, 2
    keywidth, valuewidth = hkey * 128, hvalue * 128
    convwidth = valuewidth + 2 * keywidth
    experts, topk, ffwidth, sharedwidth = 4, 2, 256, 256
    tokens = byte_vocab()
    vocab = len(tokens)

    params = {
        "block_count": 2,
        "full_attention_interval": 2,
        "embedding_length": dim,
        "attention.head_count": nhead,
        "attention.head_count_kv": nkv,
        "attention.key_length": hdim,
        "rope.dimension_count": rope_dim,
        "rope.freq_base": 1.0e7,
        "attention.layer_norm_rms_epsilon": 1.0e-6,
        "ssm.state_size": 128,
        "ssm.conv_kernel": 4,
        "ssm.group_count": hkey,
        "ssm.time_step_rank": hvalue,
        "expert_count": experts,
        "expert_used_count": topk,
        "expert_feed_forward_length": ffwidth,
        "expert_shared_feed_forward_length": sharedwidth,
    }
    meta = {"general.architecture": scalar("qwen35moe"), "general.name": scalar("Qwen3.5-35B-A3B-Sim")}
    for k, v in params.items():
        meta["qwen35moe." + k] = scalar(v)
    meta["tokenizer.ggml.tokens"] = array(tokens, 8)
    meta["tokenizer.ggml.merges"] = array(["a b", "ab c"], 8)
    meta["tokenizer.ggml.token_type"] = array([3 if 256 <= i < 260 else 1 for i in range(vocab)], 5)

    rows = []

    def add(name, shape, dtype):
        rows.append((name, shape, dtype, bytes(tensor_bytes(shape, dtype))))

    add("token_embd.weight", (dim, vocab), 8)
    add("output.weight", (dim, vocab), 14)
    add("output_norm.weight", (dim,), 0)

    def add_moe(blk):
        add(f"blk.{blk}.ffn_gate_inp.weight", (dim, experts), 0)
        add(f"blk.{blk}.ffn_gate_exps.weight", (dim, ffwidth, experts), 12)
        add(f"blk.{blk}.ffn_up_exps.weight", (dim, ffwidth, experts), 12)
        add(f"blk.{blk}.ffn_down_exps.weight", (ffwidth, dim, experts), 13)
        add(f"blk.{blk}.ffn_gate_shexp.weight", (dim, sharedwidth), 8)
        add(f"blk.{blk}.ffn_up_shexp.weight", (dim, sharedwidth), 8)
        add(f"blk.{blk}.ffn_down_shexp.weight", (sharedwidth, dim), 8)
        add(f"blk.{blk}.ffn_gate_inp_shexp.weight", (dim,), 0)

    # Layer 0: Gated DeltaNet + MoE
    add("blk.0.attn_norm.weight", (dim,), 0)
    add("blk.0.post_attention_norm.weight", (dim,), 0)
    add("blk.0.attn_qkv.weight", (dim, convwidth), 8)
    add("blk.0.attn_gate.weight", (dim, valuewidth), 8)
    add("blk.0.ssm_alpha.weight", (dim, hvalue), 8)
    add("blk.0.ssm_beta.weight", (dim, hvalue), 8)
    add("blk.0.ssm_conv1d.weight", (4, convwidth), 0)
    add("blk.0.ssm_a", (hvalue,), 0)
    add("blk.0.ssm_dt.bias", (hvalue,), 0)
    add("blk.0.ssm_norm.weight", (128,), 0)
    add("blk.0.ssm_out.weight", (valuewidth, dim), 8)
    add_moe(0)

    # Layer 1: Full Gated Attention + MoE
    add("blk.1.attn_norm.weight", (dim,), 0)
    add("blk.1.post_attention_norm.weight", (dim,), 0)
    add("blk.1.attn_q.weight", (dim, 2 * qwidth), 8)
    add("blk.1.attn_k.weight", (dim, kvwidth), 8)
    add("blk.1.attn_v.weight", (dim, kvwidth), 8)
    add("blk.1.attn_output.weight", (qwidth, dim), 8)
    add("blk.1.attn_q_norm.weight", (hdim,), 0)
    add("blk.1.attn_k_norm.weight", (hdim,), 0)
    add_moe(1)

    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(rows), len(meta)))
    for k, v in meta.items():
        hdr += gstr(k) + v
    data = bytearray()
    for name, shape, dtype, buf in rows:
        data += bytes(-len(data) % 32)
        hdr += gstr(name) + struct.pack("<I", len(shape)) + struct.pack("<" + "Q" * len(shape), *shape)
        hdr += struct.pack("<IQ", dtype, len(data))
        data += buf
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(hdr) + bytes(-len(hdr) % 32) + bytes(data)
    out_path.write_bytes(raw)
    print(f"synth qwen35moe GGUF: {out_path} ({len(raw)} B, {len(rows)} tensors, 2 layers: 1 DeltaNet + 1 Full-Attn)")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
