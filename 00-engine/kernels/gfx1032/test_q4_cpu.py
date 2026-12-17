#!/usr/bin/env python3
"""CPU-only CI tests for Qwen4 GGUF indexer (q4_index) and AVX2 CPU MoE
(cpu_moe.asm + cpu_q8_kernels.inc) against tools/qwen3_ref.py & qwen4_ref.py.

Usage:
    python3 test_q4_cpu.py <test_q4_cpu> [test_q4_cpu_t4 ...]
"""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tools"))
import qwen3_ref as q3  # noqa: E402
import qwen4_ref as q4  # noqa: E402

E_TEST = 8
D_IN = 2048
D_FF = 512
IQ4_ROW = (D_IN // 256) * 136  # 1088
Q4K_ROW = (D_FF // 256) * 144  # 288


# ------------------------------------------------------------ GGUF builder ---
GGUF_MAGIC = 0x46554747
GGML_F32 = 0
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_IQ4_NL = 20


def pack_str(s: bytes) -> bytes:
    return struct.pack("<Q", len(s)) + s


def pack_kv_u32(k: str, v: int) -> bytes:
    return pack_str(k.encode()) + struct.pack("<II", 4, v)


def pack_kv_f32(k: str, v: float) -> bytes:
    return pack_str(k.encode()) + struct.pack("<If", 6, v)


def build_gguf(kvs, tensors, data_bytes=b"", version=3, magic=GGUF_MAGIC, align=32, pad_override=None):
    buf = bytearray()
    buf += struct.pack("<IIQQ", magic, version, len(tensors), len(kvs))
    for kv in kvs:
        buf += kv
    for name, dims, ttype, off in tensors:
        buf += pack_str(name if isinstance(name, bytes) else name.encode())
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<q", d)
        buf += struct.pack("<IQ", ttype, off)
    if pad_override is not None:
        buf += b"\x00" * pad_override
    else:
        rem = len(buf) % align
        if rem:
            buf += b"\x00" * (align - rem)
    data_start = len(buf)
    buf += data_bytes
    return bytes(buf), data_start


def run_gguf(bin_path, td, blob, record_keys=1, cap=64):
    in_p = os.path.join(td, "in.gguf")
    out_p = os.path.join(td, "out.bin")
    with open(in_p, "wb") as f:
        f.write(blob)
    if os.path.exists(out_p):
        os.unlink(out_p)
    r = subprocess.run([bin_path, "gguf", in_p, str(record_keys), str(cap), out_p],
                       capture_output=True, timeout=10)
    if r.returncode == 2:
        return None
    assert r.returncode == 0, f"unexpected rc={r.returncode} stderr={r.stderr!r}"
    raw = open(out_p, "rb").read()
    cnt = struct.unpack_from("<Q", raw, 0)[0]
    recs = []
    for i in range(cnt):
        off = 8 + i * 72
        _name, nlen, ttype, nd, d0, d1, d2, d3, data_off, nbytes = struct.unpack_from("<QQII4qQQ", raw, off)
        recs.append((nlen, ttype, nd, (d0, d1, d2, d3), data_off, nbytes))
    return recs


def test_q4_index(bin_path):
    with tempfile.TemporaryDirectory(prefix="llm_q4_gguf_") as td:
        # 1. Valid default alignment (32), record_keys=1 and record_keys=0
        blob, dstart = build_gguf([], [("w", [32, 2], GGML_Q8_0, 0)], b"\x00" * 68, align=32)
        for rk in (1, 0):
            recs = run_gguf(bin_path, td, blob, record_keys=rk)
            assert recs is not None and len(recs) == 1
            nlen, ttype, nd, dims, doff, nbytes = recs[0]
            assert (nlen, ttype, nd, dims, doff, nbytes) == (1, GGML_Q8_0, 2, (32, 2, 1, 1), dstart, 68)

        # 2. Valid custom alignment (64 and 4096) with record_keys=0 (PLE shard!) & record_keys=1
        for al in (64, 4096):
            blob, dstart = build_gguf(
                [pack_kv_u32("general.alignment", al)],
                [("per_layer_token_embd.weight", [128, 4], GGML_IQ4_NL, 0)],
                b"\x00" * (4 * 4 * 18),
                align=al,
            )
            assert dstart % al == 0
            for rk in (1, 0):
                recs = run_gguf(bin_path, td, blob, record_keys=rk)
                assert recs is not None and len(recs) == 1, (al, rk)
                assert recs[0][4] == dstart and recs[0][5] == 288, (al, rk, recs[0], dstart)

        # 3. Malformed cases: every one must be rejected (rc == 2)
        malformed = [
            ("empty", b"", 1, 64),
            ("short_header", b"GGUF" + b"\x00" * 10, 1, 64),
            ("bad_magic", build_gguf([], [], magic=0x12345678)[0], 1, 64),
            ("bad_version_2", build_gguf([], [], version=2)[0], 1, 64),
            ("cap_exceeded", build_gguf([], [("a", [4], GGML_F32, 0), ("b", [4], GGML_F32, 16)], b"\x00" * 32)[0], 1, 1),
            ("nd_zero", build_gguf([], [("a", [], GGML_F32, 0)], b"\x00" * 16)[0], 1, 64),
            ("nd_five", build_gguf([], [("a", [1, 1, 1, 1, 1], GGML_F32, 0)], b"\x00" * 16)[0], 1, 64),
            ("dim_zero", build_gguf([], [("a", [0, 4], GGML_F32, 0)], b"\x00" * 16)[0], 1, 64),
            ("dim_neg", build_gguf([], [("a", [-4], GGML_F32, 0)], b"\x00" * 16)[0], 1, 64),
            ("dim_overflow", build_gguf([], [("a", [1 << 33, 1 << 33], GGML_F32, 0)], b"\x00" * 16)[0], 1, 64),
            ("name_too_long", build_gguf([], [("x" * 128, [4], GGML_F32, 0)], b"\x00" * 16)[0], 1, 64),
            ("unknown_type", build_gguf([], [("a", [32], 99, 0)], b"\x00" * 128)[0], 1, 64),
            ("unaligned_block_cols", build_gguf([], [("a", [33], GGML_Q8_0, 0)], b"\x00" * 128)[0], 1, 64),
            ("align_zero_rk1", build_gguf([pack_kv_u32("general.alignment", 0)], [], b"")[0], 1, 64),
            ("align_zero_rk0", build_gguf([pack_kv_u32("general.alignment", 0)], [], b"")[0], 0, 64),
            ("align_nonpow2_rk0", build_gguf([pack_kv_u32("general.alignment", 48)], [], b"")[0], 0, 64),
            ("align_too_big_rk0", build_gguf([pack_kv_u32("general.alignment", 1 << 17)], [], b"")[0], 0, 64),
            ("align_wrong_type_rk0", build_gguf([pack_kv_f32("general.alignment", 64.0)], [], b"")[0], 0, 64),
            ("data_past_eof", build_gguf([], [("a", [256], GGML_Q4_K, 0)], b"\x00" * 143)[0], 1, 64),
            ("offset_past_eof", build_gguf([], [("a", [4], GGML_F32, 64)], b"\x00" * 32)[0], 1, 64),
        ]
        for label, blob, rk, cap in malformed:
            recs = run_gguf(bin_path, td, blob, record_keys=rk, cap=cap)
            assert recs is None, f"malformed GGUF {label!r} was NOT rejected: {recs}"
    print(f"[PASS] q4_index: valid alignments (32/64/4096, rk=0/1) + {len(malformed)} malformed cases rejected")


# ------------------------------------------------------------ CPU MoE tests ---
def make_synthetic_experts(rng):
    # IQ4_XS block (136 B): f16 d (+0..1), u16 scales_h (+2..3), u8 scales_l[4] (+4..7), u8 qs[128] (+8..135)
    def gen_iq4(n_blocks):
        raw = np.zeros((n_blocks, 136), dtype=np.uint8)
        d = rng.uniform(-0.002, 0.002, size=n_blocks).astype(np.float16)
        raw[:, 0:2] = d.view(np.uint8).reshape(n_blocks, 2)
        raw[:, 2:136] = rng.integers(0, 256, size=(n_blocks, 134), dtype=np.uint8)
        return raw

    # Q4_K block (144 B): f16 d (+0..1), f16 dmin (+2..3), u8 scales[12] (+4..15), u8 qs[128] (+16..143)
    def gen_q4k(n_blocks):
        raw = np.zeros((n_blocks, 144), dtype=np.uint8)
        d = rng.uniform(0.0, 0.015, size=n_blocks).astype(np.float16)
        dmin = rng.uniform(0.0, 0.01, size=n_blocks).astype(np.float16)
        raw[:, 0:2] = d.view(np.uint8).reshape(n_blocks, 2)
        raw[:, 2:4] = dmin.view(np.uint8).reshape(n_blocks, 2)
        raw[:, 4:144] = rng.integers(0, 256, size=(n_blocks, 140), dtype=np.uint8)
        return raw

    gate_raw = gen_iq4(E_TEST * D_FF * (D_IN // 256))
    up_raw = gen_iq4(E_TEST * D_FF * (D_IN // 256))
    down_raw = gen_q4k(E_TEST * D_IN * (D_FF // 256))

    # Reference dequant via tools/qwen3_ref.py
    gate_f = q3.deq_iq4_xs(gate_raw).reshape(E_TEST, D_FF, D_IN).astype(np.float64)
    up_f = q3.deq_iq4_xs(up_raw).reshape(E_TEST, D_FF, D_IN).astype(np.float64)
    down_f = q3.deq_q4_k(down_raw).reshape(E_TEST, D_IN, D_FF).astype(np.float64)
    return gate_raw.tobytes(), up_raw.tobytes(), down_raw.tobytes(), gate_f, up_f, down_f


def ref_moe_token(x, ids, wts, mask, gate_f, up_f, down_f):
    y = np.zeros(D_IN, dtype=np.float64)
    x64 = x.astype(np.float64)
    for k in range(8):
        if (mask >> k) & 1:
            continue
        e = int(ids[k])
        g = gate_f[e] @ x64
        u = up_f[e] @ x64
        h = q4.silu(g) * u
        y += float(wts[k]) * (down_f[e] @ h)
    return y


def pack_slot(x, ids, wts):
    slot = bytearray(16384)
    slot[0:8192] = x.astype(np.float32).tobytes()
    slot[8192:8224] = np.asarray(ids, dtype=np.uint32).tobytes()
    slot[8448:8480] = np.asarray(wts, dtype=np.float32).tobytes()
    return bytes(slot)


def test_cpu_moe(bin_path, weights):
    gate_b, up_b, down_b, gate_f, up_f, down_f = weights
    rng = np.random.default_rng(12345)

    with tempfile.TemporaryDirectory(prefix="llm_q4_moe_") as td:
        in_p = os.path.join(td, "moe_in.bin")
        out_p = os.path.join(td, "moe_out.bin")

        # 1. cm_layer (decode): test 8 misses (mask=0x00), 4 misses (mask=0xAA), 1 miss (mask=0xFE), 0 misses (mask=0xFF)
        x = rng.normal(0.0, 0.5, size=D_IN).astype(np.float32)
        ids = np.arange(8, dtype=np.uint32)
        wts = rng.uniform(0.05, 0.25, size=8).astype(np.float32)
        wts /= wts.sum()

        with open(in_p, "wb") as f:
            f.write(gate_b)
            f.write(up_b)
            f.write(down_b)
            f.write(pack_slot(x, ids, wts))

        for mask in (0x00, 0xAA, 0xFE, 0xFF):
            r = subprocess.run([bin_path, "moe-layer", in_p, str(mask), out_p],
                               capture_output=True, timeout=30)
            assert r.returncode == 0, (bin_path, mask, r.returncode, r.stderr)
            raw = open(out_p, "rb").read()
            assert len(raw) == 8196
            got = np.frombuffer(raw[:8192], dtype=np.float32).astype(np.float64)
            flag = struct.unpack_from("<I", raw, 8192)[0]
            if mask == 0xFF:
                assert flag == 0, f"expected skip flag 0 for mask=0xFF, got {flag:#x}"
            else:
                assert flag == 1, f"expected active flag 1 for mask={mask:#x}, got {flag:#x}"
                ref = ref_moe_token(x, ids, wts, mask, gate_f, up_f, down_f)
                rel = np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12)
                assert rel < 1e-3, f"cm_layer mismatch ({os.path.basename(bin_path)}, mask={mask:#x}): rel={rel:.3e}"

        # 2. cm_batch (prefill + cpu_q8_kernels.inc): exercise M=1, 3, 4, 5, 9 tokens
        for n_tok in (1, 3, 4, 5, 9):
            xs = rng.normal(0.0, 0.5, size=(n_tok, D_IN)).astype(np.float32)
            all_ids = [rng.permutation(E_TEST).astype(np.uint32) for _ in range(n_tok)]
            all_wts = []
            for _ in range(n_tok):
                w = rng.uniform(0.05, 0.25, size=8).astype(np.float32)
                w /= w.sum()
                all_wts.append(w)

            with open(in_p, "wb") as f:
                f.write(gate_b)
                f.write(up_b)
                f.write(down_b)
                for t in range(n_tok):
                    f.write(pack_slot(xs[t], all_ids[t], all_wts[t]))

            r = subprocess.run([bin_path, "moe-batch", in_p, str(n_tok), out_p],
                               capture_output=True, timeout=30)
            assert r.returncode == 0, (bin_path, n_tok, r.returncode, r.stderr)
            raw = open(out_p, "rb").read()
            assert len(raw) == n_tok * 8192
            for t in range(n_tok):
                got = np.frombuffer(raw[t * 8192:(t + 1) * 8192], dtype=np.float32).astype(np.float64)
                ref = ref_moe_token(xs[t], all_ids[t], all_wts[t], 0, gate_f, up_f, down_f)
                cos = np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12)
                rel = np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12)
                assert cos > 0.999 and rel < 0.03, (
                    f"cm_batch mismatch ({os.path.basename(bin_path)}, n={n_tok}, t={t}): cos={cos:.6f} rel={rel:.3e}"
                )

    print(f"[PASS] cpu_moe ({os.path.basename(bin_path)}): cm_layer (masks 0x00/0xAA/0xFE/0xFF) + cm_batch (n=1,3,4,5,9) match qwen4_ref")


def test_hcache(bin_path):
    with tempfile.TemporaryDirectory(prefix="llm_q4_hc_") as td:
        out_p = os.path.join(td, "hc_out.bin")
        r = subprocess.run([bin_path, "hcache", out_p], capture_output=True, timeout=15)
        assert r.returncode == 0, (bin_path, r.returncode, r.stderr)
        raw = open(out_p, "rb").read()
        assert len(raw) == 332
        mask, qn, slot0 = struct.unpack_from("<III", raw, 0)
        cl = struct.unpack_from("<40Q", raw, 12)
        assert mask == 0xAA, f"expected hit mask 0xAA, got {mask:#x}"
        assert qn == 1, f"expected 1 queued upload, got {qn}"
        assert slot0 == 254, f"expected HC_PEND (254) for expert 0, got {slot0}"
        assert sum(cl) == 400, f"expected sum(hc_Cl) == 400, got {sum(cl)}"
        assert cl[0] > cl[20], f"expected hot layer cl[0]={cl[0]} > cold cl[20]={cl[20]}"
    print(f"[PASS] hcache ({os.path.basename(bin_path)}): hc_pick (0xAA), hc_learn (1 queued), hc_repart (sum=400, {cl[0]} > {cl[20]})")


def main():
    if len(sys.argv) < 2:
        sys.exit(f"usage: {sys.argv[0]} <test_q4_cpu> [test_q4_cpu_t4 ...]")
    test_q4_index(sys.argv[1])
    test_hcache(sys.argv[1])
    weights = make_synthetic_experts(np.random.default_rng(2026))
    for bin_path in sys.argv[1:]:
        test_cpu_moe(bin_path, weights)


if __name__ == "__main__":
    main()
