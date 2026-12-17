#!/usr/bin/env python3
"""Exercise the GGUF importer with independently encoded tensors and BPE."""

import argparse
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import export_weights
from export_gguf_qwen3 import GGUFReader, qwen3_tokenizer

IMPORTER = Path(__file__).resolve().with_name("export_gguf_qwen3.py")
VOCAB = 151672
GGUF_ALIGNMENT = 128
MERGES = ["a b", "b c", "ab c", "Ã ©", "Ã© ab", "Ġ ab", "Ċ Ċ"]
PROMPT = "éab abc ab"
PROMPT_IDS = "259,32,261,258"


def string(s):
    buf = s.encode("utf-8")
    return struct.pack("<Q", len(buf)) + buf


def metadata_value(t, value):
    if t == 8:
        return string(value)
    if t == 9:
        elem, items = value
        return struct.pack("<IQ", elem, len(items)) + b"".join(metadata_value(elem, x) for x in items)
    return struct.pack({4: "<I", 5: "<i", 6: "<f", 7: "<?", 12: "<d"}[t], value)


def fixture_metadata():
    pieces = [f"[PAD{i}]" for i in range(VOCAB)]
    kinds = [5] * VOCAB
    escaped = 256
    for b in range(256):
        tid = {10: 198, 198: 10}.get(b, b)
        if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
            pieces[tid] = chr(b)
        else:
            pieces[tid] = chr(escaped)
            escaped += 1
        kinds[tid] = 1
    for tid, piece in {256: "Ã©", 257: "ab", 258: "Ġab", 259: "Ã©ab", 260: "bc", 261: "abc",
                       271: "ĊĊ", 872: "user", 77091: "assistant"}.items():
        pieces[tid], kinds[tid] = piece, 1
    for tid, piece in {151643: "<|endoftext|>", 151644: "<|im_start|>", 151645: "<|im_end|>",
                       151667: "<think>", 151668: "</think>", 151669: "Ġliterál"}.items():
        pieces[tid], kinds[tid] = piece, 3 if tid <= 151645 else 4

    return {
        "general.architecture": (8, "qwen3"), "general.alignment": (4, GGUF_ALIGNMENT),
        "qwen3.embedding_length": (4, 64), "qwen3.feed_forward_length": (4, 96), "qwen3.block_count": (4, 2),
        "qwen3.attention.head_count": (4, 4), "qwen3.attention.head_count_kv": (4, 1),
        "qwen3.attention.key_length": (4, 32), "qwen3.attention.value_length": (4, 32),
        "qwen3.context_length": (4, 256), "qwen3.rope.freq_base": (6, 1_000_000.0),
        "qwen3.attention.layer_norm_rms_epsilon": (6, 1e-6),
        "tokenizer.ggml.model": (8, "gpt2"), "tokenizer.ggml.pre": (8, "qwen2"),
        "tokenizer.ggml.eos_token_id": (4, 151645), "tokenizer.ggml.add_bos_token": (7, False),
        "tokenizer.ggml.tokens": (9, (8, pieces)), "tokenizer.ggml.token_type": (9, (5, kinds)),
        "tokenizer.ggml.merges": (9, (8, MERGES)),
    }


def matrix(k, m, salt):
    wire, split = [], []
    period = 7
    for row in range(period):
        # Nonuniform blocks and rows. Include negative scales, signed zero and a
        # subnormal so the comparison covers FP16 bits, not just float equality.
        scales, codes = [], []
        for block in range(k // 32):
            bits = (0x8000, 0x0001, 0xA234, 0x2270, 0x2400)[(row + block + salt) % 5]
            scales.append(struct.pack("<H", bits))
            start = salt * 19 + row * 53 + block * 11
            codes.append(struct.pack("<32b", *((start + j * 3) % 255 - 127 for j in range(32))))
        wire.append(b"".join(s + q for s, q in zip(scales, codes)))
        split.append(b"".join(codes + scales))
    return (k, m), 8, *(b"".join(seq) * (m // period) + b"".join(seq[:m % period]) for seq in (wire, split))


def q4_matrix(k, m, salt, *, expand=False):
    wire, split = [], []
    period = 7
    for row in range(period):
        scales, codes, blocks = [], [], []
        for block in range(k // 32):
            bits = (0x8000, 0x0001, 0xA234, 0x2270, 0x2400)[(row + block + salt) % 5]
            scales.append(struct.pack("<H", bits))
            start = salt * 19 + row * 53 + block * 11
            q = [(start + j * 3 + j // 16 * 7) % 16 for j in range(32)]
            codes.extend(q)
            packed = bytes(q[j] | q[j + 16] << 4 for j in range(16))
            if expand:
                packed = struct.pack("<32b", *(x - 8 for x in q))
            blocks.append(scales[-1] + packed)
        wire.append(b"".join(blocks))
        if expand:
            data = struct.pack(f"<{k}b", *(x - 8 for x in codes))
        else:
            data = bytes(codes[i] | codes[i + 32] << 4
                         for base in range(0, k, 64) for i in range(base, base + 32))
        split.append(data + b"".join(scales))
    return (k, m), 8 if expand else 2, *(b"".join(seq) * (m // period) + b"".join(seq[:m % period])
                                         for seq in (wire, split))


def q1_matrix(k, m, salt):
    period = 7
    rows = []
    for row in range(period):
        rows.append(b"".join(
            struct.pack("<e", 0.015625 * (1 + (salt + row + block) % 7))
            + bytes((salt * 19 + row * 53 + block * 11 + j * 3) % 256 for j in range(16))
            for block in range(k // 128)))
    wire = b"".join(rows) * (m // period) + b"".join(rows[:m % period])
    return (k, m), 41, wire, wire


def fixture_tensors(dim=64, hidden=96, make_matrix=matrix):
    tensors = {}

    def norm(name, n):
        payload = struct.pack(f"<{n}f", *(0.75 + (len(tensors) + j) / 128 for j in range(n)))
        tensors[name + ".weight"] = (n,), 0, payload, payload

    norm("output_norm", dim)
    tensors["token_embd.weight"] = make_matrix(dim, VOCAB, 1)
    for i in range(2):
        for name, n in (("attn_norm", dim), ("ffn_norm", dim), ("attn_k_norm", 32), ("attn_q_norm", 32)):
            norm(f"blk.{i}.{name}", n)
        for name, k, m in (("ffn_up", dim, hidden), ("ffn_down", hidden, dim), ("attn_output", 128, dim),
                           ("attn_k", dim, 32), ("attn_v", dim, 32), ("attn_q", dim, 128), ("ffn_gate", dim, hidden)):
            tensors[f"blk.{i}.{name}.weight"] = make_matrix(k, m, len(tensors))
    return tensors


def align(pos, n=64):
    return (pos + n - 1) // n * n


def encode_gguf(path, fields, tensors, overlap=False):
    entries = {}
    pos = 0
    for name, (dims, t, payload, _) in tensors.items():
        off = 0 if overlap and name == "token_embd.weight" else pos
        entries[name] = string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, t, off)
        pos = align(pos + len(payload), GGUF_ALIGNMENT)
    with path.open("wb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(fields)))
        for key, (t, value) in fields.items():
            out.write(string(key) + struct.pack("<I", t) + metadata_value(t, value))
        for name in sorted(entries, reverse=True):  # different from physical order and .asmbin order
            out.write(entries[name])
        out.write(bytes(align(out.tell(), GGUF_ALIGNMENT) - out.tell()))
        for dims, t, payload, _ in tensors.values():
            out.write(payload)
            out.write(bytes(align(len(payload), GGUF_ALIGNMENT) - len(payload)))


def verify_tokenizer(buf, start, end):
    b2t, offsets, pieces, table = (start + i for i in struct.unpack_from("<4Q", buf, start))
    assert all(i % 64 == 0 for i in (b2t, offsets, pieces, table))
    assert struct.unpack_from("<256I", buf, b2t) == tuple({10: 198, 198: 10}.get(b, b) for b in range(256))
    for tid, raw in {10: b"\xc6", 198: b"\n", 256: b"\xc3\xa9", 258: b" ab", 259: b"\xc3\xa9ab",
                     271: b"\n\n", 151645: b"<|im_end|>", 151668: b"</think>",
                     151669: "Ġliterál".encode(), 151670: b"", 151671: b""}.items():
        a, b = struct.unpack_from("<II", buf, offsets + tid * 4)
        assert buf[pieces + a:pieces + b] == raw, tid
    assert end - table == (1 << 19) * 16
    pairs = [(97, 98, 257), (98, 99, 260), (257, 99, 261), (195, 169, 256), (256, 257, 259),
             (32, 257, 258), (198, 198, 271)]
    for rank, (a, b, expected) in enumerate(pairs):
        key = (a << 32) | b
        slot = ((key * 0x9E3779B97F4A7C15) >> 45) & 0x7FFFF
        for _ in range(len(pairs) + 1):
            got_key, result, got_rank = struct.unpack_from("<QII", buf, table + slot * 16)
            if got_rank == 0xFFFFFFFF or got_key == key:
                break
            slot = (slot + 1) & 0x7FFFF
        assert (got_key, result, got_rank) == (key, expected, rank), (a, b)


def verify_asmbin(path, tensors, tied, *, version, dim, hidden, seq, q4_mask=0):
    buf = path.read_bytes()
    assert struct.unpack_from("<4s9I", buf) == (b"ASML", version, dim, hidden, 2, 4, 1, 32, VOCAB, seq)
    assert struct.unpack_from("<2f", buf, 40) == struct.unpack("<2f", struct.pack("<2f", 1e-6, 1_000_000.0))
    flags = 6 | int(tied) | {8: 0, 2: 16, 41: 64}[tensors["token_embd.weight"][1]]
    if q4_mask:
        flags |= 8
    assert struct.unpack_from("<4I", buf, 48) == (151645, 151643, 0x7FFFF, flags)
    tok, emb, layers, stride, final, size, head, mask, reserved = struct.unpack_from("<7Q2I", buf, 64)
    assert tok == 128 and size == len(buf) and mask == q4_mask and reserved == 0
    verify_tokenizer(buf, tok, emb)

    pos = emb

    def take(name):
        nonlocal pos
        dims, dtype, wire, data = tensors[name + ".weight"]
        assert buf[pos:pos + len(data)] == data, f"bad tensor {name} at offset {pos}"
        if dtype == 2:
            k, m = dims
            # The fixture repeats every seven rows. Decode GGML's two halves
            # independently of the engine's 64-weight block pairs.
            n = min(m, 7)
            expected = []
            for scale, packed in struct.iter_unpack("<e16s", wire[:n * (k // 32) * 18]):
                expected.extend(scale * (((x >> shift) & 15) - 8) for shift in (0, 4) for x in packed)
            decoded = export_weights.dequantize_q4_0_rows(buf[pos:pos + n * k * 9 // 16], n, k)
            np.testing.assert_array_equal(decoded.ravel(), expected, err_msg=name)
        pos += len(data)

    take("token_embd")
    assert align(pos) == layers
    for i in range(2):
        pos = align(pos)
        assert pos == layers + i * stride
        for group in (("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"),
                      ("attn_q", "attn_k", "attn_v"), ("attn_output",),
                      ("ffn_gate", "ffn_up"), ("ffn_down",)):
            pos = align(pos)
            for name in group:
                take(f"blk.{i}.{name}")
    pos = align(pos)
    assert pos == final == layers + 2 * stride
    take("output_norm")
    if tied:
        assert head == 0
    else:
        pos = align(pos)
        assert head == pos
        take("output")
    assert align(pos) == size


def convert(source, dest, *args):
    return subprocess.run([sys.executable, str(IMPORTER), "--gguf", str(source), "--out", str(dest), *args],
                          capture_output=True, text=True, timeout=60)


def verify_metadata_variants(root, metadata, tensors, tied_export):
    fields = {
        **metadata,
        "qwen3.attention.head_count": (9, (4, [4, 4])),
        "qwen3.attention.head_count_kv": (9, (4, [1, 1])),
        "tokenizer.ggml.eot_token_id": (4, 151645),
        "tokenizer.ggml.eom_token_id": (4, 151643),
    }
    del fields["qwen3.rope.freq_base"]
    src, dst = root / "metadata.gguf", root / "metadata.asmbin"
    encode_gguf(src, fields, tensors)
    result = convert(src, dst)
    assert result.returncode == 0, result.stderr
    expected = bytearray(tied_export.read_bytes())
    struct.pack_into("<f", expected, 44, 10_000.0)
    assert dst.read_bytes() == expected, "expected only the RoPE base to change"
    print("PASS uniform head counts, representable stop IDs and default RoPE base")


def verify_refusals(root, metadata, tensors):
    src, dst = root / "bad.gguf", root / "keep.asmbin"
    dst.write_bytes(b"previous export")

    def refused(message, fields=metadata, entries=tensors, overlap=False, truncate=False, args=()):
        encode_gguf(src, fields, entries, overlap=overlap)
        if truncate:
            with src.open("r+b") as f:
                f.truncate(src.stat().st_size - 256)
        result = convert(src, dst, *args)
        assert result.returncode == 2 and message in result.stderr, result
        assert dst.read_bytes() == b"previous export" and not list(root.glob("keep.asmbin.tmp*"))
        print(f"PASS refused {message}")

    refused("only dense Qwen3", fields={**metadata, "general.architecture": (8, "qwen3moe")})
    refused("only unscaled RoPE", fields={**metadata, "qwen3.rope.scaling.type": (8, "yarn")})
    refused("only unscaled RoPE", fields={**metadata, "qwen3.rope.scaling.factor": (6, 2.0)})
    refused("--max-seq-len must be positive", args=("--max-seq-len", "257"))
    refused("finite and positive", fields={
        **metadata, "qwen3.attention.layer_norm_rms_epsilon": (12, 1e-50),
    })
    refused("finite and positive", fields={**metadata, "qwen3.rope.freq_base": (12, 1e40)})
    for key, counts in (("head_count", [4, 8]), ("head_count_kv", [1])):
        refused(f"qwen3.attention.{key}: expected 2 identical integer head counts",
                fields={**metadata, f"qwen3.attention.{key}": (9, (4, counts))})
    refused("expected stock Qwen3", fields={**metadata, "tokenizer.ggml.pre": (8, "llama-bpe")})
    for key in ("tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"):
        refused(f"{key}: unsupported stop token ID 151669", fields={**metadata, key: (4, 151669)})
    refused("tokenizer merge 0: unknown piece", fields={**metadata, "tokenizer.ggml.merges": (9, (8, ["x y"]))})
    refused("duplicate pair", fields={**metadata, "tokenizer.ggml.merges": (9, (8, MERGES + MERGES[:1]))})
    refused("table must have an empty slot", fields={
        **metadata, "tokenizer.ggml.merges": (9, (8, [MERGES[0]] * export_weights.HT_SIZE)),
    })
    emb = tensors["token_embd.weight"]
    refused("expected GGML Q8_0", entries={**tensors, "output.weight": (emb[0], 41, *emb[2:])})
    norm = tensors["output_norm.weight"]
    refused("expected GGML F32", entries={**tensors, "output_norm.weight": (norm[0], 1, *norm[2:])})
    proj = tensors["blk.0.ffn_down.weight"]
    refused("expected (96, 64)", entries={**tensors, "blk.0.ffn_down.weight": (proj[0][::-1], *proj[1:])})
    refused("missing GGUF tensor", entries={k: v for k, v in tensors.items() if k != "blk.0.attn_k_norm.weight"})
    refused("unexpected GGUF tensor", entries={**tensors, "blk.0.attn_q.bias": norm})
    for name, value in (("output_norm.weight", math.nan), ("blk.1.attn_k_norm.weight", -math.inf)):
        dims, kind, wire, split = tensors[name]
        refused(f"{name}: non-finite F32 weight", entries={
            **tensors, name: (dims, kind, wire[:-4] + struct.pack("<f", value), split),
        })
    refused("overlapping GGUF tensor payloads", overlap=True)
    refused("payload extends past end of GGUF", truncate=True)
    dims, kind, wire, split = emb
    # The last weight is in the second chunk, after the temporary output has data.
    refused("Q8_0 weight code -128", entries={**tensors, "token_embd.weight": (dims, kind, wire[:-1] + b"\x80", split)})
    refused("token_embd.weight: non-finite Q8_0 scale", entries={
        **tensors, "token_embd.weight": (dims, kind, wire[:-34] + b"\x00\xfc" + wire[-32:], split),
    })
    q4 = q4_matrix(64, VOCAB, 1)
    refused("Q4_0 embedding requires a tied", entries={**tensors, "token_embd.weight": q4, "output.weight": emb})
    refused("output.weight: expected GGML Q8_0", entries={**tensors, "output.weight": q4})
    refused("token_embd.weight: expected GGML", entries={**tensors, "token_embd.weight": (q4[0], 12, *q4[2:])})
    refused("only supported for Q1_0", entries={**tensors, "token_embd.weight": q4}, args=("--unscaled-rope",))
    for name, k, m in (("blk.0.attn_v.weight", 64, 32), ("blk.0.ffn_up.weight", 64, 96),
                       ("blk.1.attn_output.weight", 128, 64)):
        refused(f"{name}: expected GGML Q8_0", entries={**tensors, name: q4_matrix(k, m, 2)})
    refused("Q4_0 requires rows divisible by 64", entries={
        **tensors, "blk.0.ffn_down.weight": ((96, 64), 2, bytes(64 * 3 * 18), b""),
    })
    dims, kind, wire, split = q4
    refused("token_embd.weight: non-finite Q4_0 scale", entries={
        **tensors, "token_embd.weight": (dims, kind, wire[:-18] + b"\x00\x7c" + wire[-16:], split),
    })


def verify_exit_paths(root, source):
    output_dir = root / "existing-directory.asmbin"
    output_dir.mkdir()
    for src, dest in ((root / "missing.gguf", root / "unused.asmbin"), (source, output_dir)):
        result = convert(src, dest)
        assert result.returncode == 2 and result.stderr.startswith("error: "), result
        assert not list(root.glob(f"{dest.name}.tmp*"))
    assert not (root / "unused.asmbin").exists() and output_dir.is_dir()
    result = convert(source, source)
    assert result.returncode == 2 and "must be different files" in result.stderr, result
    print("PASS nonzero exits for input/output I/O and same input/output file")


def verify_probe_limit(source):
    # Force ordinary fixture merges to collide in a tiny table with room left.
    with source.open("rb") as file:
        gguf = GGUFReader(file)
    with patch.multiple(export_weights, create=True, HT_BITS=3, HT_SIZE=8, HT_MASK=7, MAX_MERGE_PROBES=1):
        try:
            qwen3_tokenizer(gguf)
        except export_weights.ExportError as e:
            assert "merge table probe limit" in str(e), e
        else:
            raise AssertionError("expected an error at the merge table probe limit")
    print("PASS bounded merge probing in a table that is not full")


def verify_engine(engine, models, root, label, reference=None):
    def infer(model, logits, *prompt):
        logits.unlink(missing_ok=True)
        run = subprocess.run([engine, "-m", str(model), "-t", "1", "-c", "32", "-n", "1", "--print-tokens",
                              "--dump-logits", str(logits), *prompt], capture_output=True, timeout=120)
        assert run.returncode == 0, run.stderr.decode(errors="replace")
        lines = run.stderr.splitlines()
        assert f"PROMPT_TOKENS:{PROMPT_IDS}".encode() in lines, run.stderr
        assert any(line.startswith(b"GEN_TOKENS:") and line.split(b":", 1)[1].isdigit() for line in lines), run.stderr
        data = logits.read_bytes()
        assert len(data) == VOCAB * 4 and all(math.isfinite(x) for x, in struct.iter_unpack("<f", data))
        return data

    logits = root / "logits.f32"
    tied = infer(models[0], logits, "--raw", "--pretok", "-p", PROMPT)
    untied = infer(models[1], logits, "--raw", "--pretok", "-p", PROMPT)
    assert tied != untied, "untied output did not change logits"
    assert untied == infer(models[1], logits, "--tokens", PROMPT_IDS), "BPE and explicit IDs differ in logits"
    if reference:
        expanded = infer(reference, logits, "--tokens", PROMPT_IDS)
        # Q8_0 and Q4_0 reduce their dot products in different orders.
        expected = np.frombuffer(expanded, dtype="<f4")
        assert np.ptp(expected) > 0
        np.testing.assert_allclose(np.frombuffer(tied, dtype="<f4"), expected, atol=1e-5, rtol=1e-5)
        print("PASS Phase 1 Q4_0 logits match equivalent Q8_0 weights")
    print(f"PASS Phase 1 {label} tied/untied load, prompt IDs {PROMPT_IDS}, logits match explicit IDs")


def verify_q4(root, metadata, engine, *, expect_rejection):
    src = root / "q4.gguf"
    tied, mixed = root / "q4-tied.asmbin", root / "q4-mixed.asmbin"
    fields = {**metadata, "qwen3.embedding_length": (4, 128), "qwen3.feed_forward_length": (4, 192)}
    tensors = fixture_tensors(128, 192, q4_matrix)
    encode_gguf(src, fields, tensors)
    result = convert(src, tied)
    assert result.returncode == 0, result.stderr
    verify_asmbin(tied, tensors, True, version=4, dim=128, hidden=192, seq=256, q4_mask=0x7F)

    tensors = fixture_tensors()
    for i in range(2):
        for j, name in enumerate(("attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up")):
            key = f"blk.{i}.{name}.weight"
            tensors[key] = q4_matrix(*tensors[key][0], 5 * i + j)
    tensors["output.weight"] = matrix(64, VOCAB, 42)
    encode_gguf(src, metadata, tensors)
    result = convert(src, mixed)
    assert result.returncode == 0, result.stderr
    verify_asmbin(mixed, tensors, False, version=4, dim=64, hidden=96, seq=256, q4_mask=0x37)
    print("PASS Q4_0 tied and mixed Q4_0/Q8_0 untied: masks, every tensor byte and decoded weights")
    if engine and expect_rejection:
        run = subprocess.run([engine, "-m", str(tied), "--tokens", PROMPT_IDS, "-n", "1", "-t", "1"],
                             capture_output=True, timeout=30)
        assert run.returncode == 2 and b"error: v4 Q4 models require FAST_Q8=1" in run.stderr.splitlines(), run
        print("PASS Phase 1 Q4_0 rejected by this build")
    elif engine:
        reference = root / "q4-expanded.asmbin"
        encode_gguf(src, fields, fixture_tensors(128, 192, lambda *args: q4_matrix(*args, expand=True)))
        result = convert(src, reference)
        assert result.returncode == 0, result.stderr
        verify_engine(engine, [tied, mixed], root, "Q4_0", reference)


def verify_q1(root, metadata, engine, *, expect_rejection):
    fields = {**metadata, "qwen3.embedding_length": (4, 128), "qwen3.feed_forward_length": (4, 256),
              "qwen3.rope.scaling.type": (8, "yarn"), "qwen3.rope.scaling.factor": (6, 2.0),
              "qwen3.rope.scaling.original_context_length": (4, 128)}
    tensors = fixture_tensors(128, 256, q1_matrix)
    src, models = root / "q1.gguf", []
    for tied in (True, False):
        entries = tensors if tied else {**tensors, "output.weight": q1_matrix(128, VOCAB, 42)}
        encode_gguf(src, fields, entries)
        out = root / ("q1-tied.asmbin" if tied else "q1-untied.asmbin")
        if tied:
            for error, args in (
                ("require --unscaled-rope", ()),
                ("supported context length (128)", ("--unscaled-rope", "--max-seq-len", "129")),
            ):
                result = convert(src, out, *args)
                assert result.returncode == 2 and error in result.stderr and not out.exists(), result
        override = () if tied else ("--max-seq-len", "64")
        result = convert(src, out, "--unscaled-rope", *override)
        assert result.returncode == 0 and "YaRN disabled by request" in result.stdout, result
        verify_asmbin(out, entries, tied, version=4, dim=128, hidden=256, seq=128 if tied else 64)
        models.append(out)
    print("PASS Q1_0 tied/untied, packed rows unchanged, YaRN rejects unless opted out, context capped at 128")
    dst = models[0]
    previous = dst.read_bytes()
    dims, kind, wire, packed = tensors["token_embd.weight"]
    corrupt = wire[:-18] + b"\x01\x7e" + wire[-16:]
    encode_gguf(src, fields, {
        **tensors, "token_embd.weight": (dims, kind, corrupt, packed),
    })
    result = convert(src, dst, "--unscaled-rope")
    assert result.returncode == 2 and "token_embd.weight: non-finite Q1_0 scale" in result.stderr, result
    assert dst.read_bytes() == previous and not list(root.glob(f"{dst.name}.tmp*"))
    print("PASS refused non-finite Q1_0 scale without replacing the previous export")
    if engine and expect_rejection:
        diagnostic = b"error: Q1_0 requires the Linux AVX2 FAST_Q8=1 build"
        for model in models:
            run = subprocess.run([engine, "-m", str(model), "-t", "1", "-c", "32", "-n", "1",
                                  "--tokens", PROMPT_IDS], capture_output=True, timeout=30)
            assert run.returncode == 2 and diagnostic in run.stderr.splitlines(), run
        print("PASS Phase 1 Q1_0 tied/untied rejected by this build")
    elif engine:
        verify_engine(engine, models, root, "Q1_0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", help="Phase 1 executable (or a QEMU launcher)")
    parser.add_argument("--expect-q1-rejection", action="store_true",
                        help="expect the engine to reject Q1_0 as unsupported")
    parser.add_argument("--expect-q4-rejection", action="store_true",
                        help="expect a FAST_Q8=0 engine to reject Q4_0")
    args = parser.parse_args()
    if args.expect_q1_rejection and not args.engine:
        parser.error("--expect-q1-rejection requires --engine")
    if args.expect_q4_rejection and not args.engine:
        parser.error("--expect-q4-rejection requires --engine")
    engine = str(Path(args.engine).resolve()) if args.engine else None
    with tempfile.TemporaryDirectory(prefix="qwen3-gguf-") as temp:
        root = Path(temp)
        metadata, tensors = fixture_metadata(), fixture_tensors()
        src = root / "fixture.gguf"
        models = []
        for label in ("tied", "untied"):
            tied = label == "tied"
            entries = tensors if tied else {**tensors, "output.weight": matrix(64, VOCAB, 42)}
            out = root / (label + ".asmbin")
            encode_gguf(src, metadata, entries)
            result = convert(src, out, *(() if tied else ("--max-seq-len", "64")))
            assert result.returncode == 0, result.stderr
            verify_asmbin(out, entries, tied, version=2, dim=64, hidden=96, seq=256 if tied else 64)
            print(f"PASS {label}: every tensor byte, header, byte alphabet, decoded pieces and BPE merges")
            models.append(out)
        verify_metadata_variants(root, metadata, tensors, models[0])
        verify_exit_paths(root, src)
        verify_probe_limit(src)
        verify_refusals(root, metadata, tensors)
        verify_q4(root, metadata, engine, expect_rejection=args.expect_q4_rejection)
        verify_q1(root, metadata, engine, expect_rejection=args.expect_q1_rejection)
        if engine:
            verify_engine(engine, models, root, "Q8_0")
        else:
            print("SKIP Phase 1 load (pass --engine)")


if __name__ == "__main__":
    main()
