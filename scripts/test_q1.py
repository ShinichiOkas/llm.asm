#!/usr/bin/env python3
"""Compare packed Q1_0 with losslessly equivalent Q8_0 on the Phase 1 CLI.

    make inference
    python3 scripts/test_q1.py --bin build/asm-llm

Pass --runner 'qemu-x86_64 -cpu max' on a Linux arm64 host.
"""
import argparse
from array import array
import math
from pathlib import Path
import random
import re
import shlex
import struct
import subprocess
import sys
import tempfile

from test_model_check import HDR, HT_SLOTS, MSG_NOHEAD, MSG_TIEDHEAD, VOCAB, align64


DIM, HIDDEN, HEAD_DIM, HEADS, KV_HEADS, LAYERS = 256, 512, 32, 12, 3, 2
Q_DIM, KV_DIM = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
PROJECTIONS = (
    (Q_DIM, DIM), (KV_DIM, DIM), (KV_DIM, DIM), (DIM, Q_DIM),
    (HIDDEN, DIM), (HIDDEN, DIM), (DIM, HIDDEN),
)
Q1, FP16, QK_NORM, TIED = 64, 4, 2, 1
FIELDS = dict(HDR, hidden_dim=(12, "<I"), n_heads=(20, "<I"))
PROMPT = (11, 201, 29, VOCAB - 1, 11)
N_GEN = 4
LOGIT_BYTES = VOCAB * 4
# Live rows throughout the vocabulary, including the last row and worker slices.
LIVE_ROWS = sorted(set(range(256)) | {VOCAB - 1} | {VOCAB * i // 64 for i in range(1, 64)})
SIGNS = [bytes(1 if b & (1 << j) else 255 for j in range(8)) for b in range(256)]
FORMAT_ERR = b"error: invalid Q1_0 version, flags or Q4 mask (requires v4 with FP16 scales)\n"
BUILD_ERR = b"error: Q1_0 requires the Linux AVX2 FAST_Q8=1 build\n"
K_ERR = b"error: Q1_0 requires dim, hidden_dim and n_heads*head_dim to be multiples of 128\n"
ALIGN_ERR = b"error: Q1_0 layer offset and stride must be 64-byte aligned\n"
RANGE_ERR = b"error: a tensor in the model header lies outside the file\n"


def write_fixture(path, packed, tied):
    rng = random.Random(849)
    block_bytes = 18 if packed else 4 * 34

    with path.open("wb") as out:
        def align():
            pos = align64(out.tell())
            out.seek(pos)
            return pos

        def matrix(m, k, step, sparse=False):
            start = align()
            nblocks = k // 128
            row_bytes = nblocks * block_bytes
            if sparse and packed:
                # Match the +0 decoded from unpopulated Q8 rows, including its sign.
                out.write((b"\0\0" + b"\xff" * 16) * (nblocks * m))
            for row in LIVE_ROWS if sparse else range(m):
                out.seek(start + row * row_bytes)
                data, scales = bytearray(), bytearray()
                for _ in range(nblocks):
                    d = struct.pack("<e", rng.choice((0, 1, 2, 3, 5, 7, 11, 13)) * step)
                    bits = rng.randbytes(16)
                    if packed:
                        data.extend(d + bits)
                    else:
                        # Four Q8_0 blocks with codes +/-1 and the same FP16 d.
                        data.extend(b"".join(SIGNS[b] for b in bits))
                        scales.extend(d * 4)
                out.write(data + scales)
            out.seek(start + m * row_bytes)
            return start

        def norms(n):
            out.write(struct.pack(f"<{n}f", *(rng.uniform(0.9, 1.1) for _ in range(n))))

        tok = out.seek(128)
        out.seek(tok + 64)
        offsets = []
        for table in (
            struct.pack("<256I", *range(256)),
            struct.pack("<257I", *range(257)) + struct.pack("<I", 256) * (VOCAB - 256),
            bytes(range(256)),
            struct.pack("<QII", 0, 0, 0xFFFFFFFF) * HT_SLOTS,
        ):
            offsets.append(align() - tok)
            out.write(table)
        end_tok = out.tell()
        out.seek(tok)
        out.write(struct.pack("<4Q", *offsets))
        out.seek(end_tok)

        emb = matrix(VOCAB, DIM, 2**-7, sparse=True)
        layers = align()
        for _ in range(LAYERS):
            norms(2 * DIM + 2 * HEAD_DIM)
            for i, (m, k) in enumerate(PROJECTIONS):
                before = out.tell()
                start = matrix(m, k, 2**-10)
                if i in (1, 2, 5):
                    assert start == before, "unexpected padding inside a fused group"
            align()
        final = align()
        stride = (final - layers) // LAYERS
        norms(DIM)
        head = 0 if tied else matrix(VOCAB, DIM, 2**-7, sparse=True)
        size = align()
        out.truncate(size)
        out.seek(0)
        flags = QK_NORM | FP16 | (TIED if tied else 0) | (Q1 if packed else 0)
        out.write(struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQQI4x", b"ASML", 4 if packed else 2,
            DIM, HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, VOCAB, 64,
            1e-6, 1e6, 151645, 151643, HT_SLOTS - 1, flags,
            tok, emb, layers, stride, final, size, head, 0,
        ))
    assert path.stat().st_size == size
    return size


def infer(cmd, model, threads, logits, dump_all):
    logits.unlink(missing_ok=True)
    flag = "--dump-all-logits" if dump_all else "--dump-logits"
    p = subprocess.run(
        [*cmd, "-m", model, "--tokens", ",".join(map(str, PROMPT)),
         "-t", str(threads), "-n", str(N_GEN), "--print-tokens", flag, logits],
        capture_output=True, timeout=120,
    )
    assert p.returncode == 0, (model, threads, p.returncode, p.stderr)
    assert f"threads={threads})".encode() in p.stderr, p.stderr
    tokens = re.search(rb"^GEN_TOKENS:([0-9,]+)$", p.stderr, flags=re.M)
    assert tokens, p.stderr
    ids = tuple(map(int, tokens[1].split(b",")))
    assert len(ids) == N_GEN, ids
    data = logits.read_bytes()
    assert len(data) == LOGIT_BYTES * (len(PROMPT) if dump_all else 1), len(data)
    return data, ids, p.stdout


def compare(label, got, expected):
    if got[0] != expected[0]:
        a, b = array("f", got[0]), array("f", expected[0])
        if sys.byteorder != "little":
            a.byteswap()
            b.byteswap()
        first = next(i for i, (x, y) in enumerate(zip(got[0], expected[0])) if x != y) // 4
        row, token = divmod(first, VOCAB)
        raise AssertionError(f"{label}: logits differ at position {row}, token {token}: "
                             f"{a[first]} != {b[first]}")
    assert got[1:] == expected[1:], (label, got[1:], expected[1:])
    print(f"PASS {label}: {len(got[0]) // LOGIT_BYTES} logit rows bit-identical, "
          f"greedy {got[1]}", flush=True)


def reject(cmd, model, why):
    p = subprocess.run(
        [*cmd, "-m", model, "--tokens", "11", "-t", "1", "-n", "1"],
        capture_output=True, timeout=30,
    )
    assert (p.returncode, p.stdout, p.stderr) == (2, b"", why), (cmd, p.returncode, p.stderr)


def check_guards(cmd, model):
    with model.open("r+b", buffering=0) as f:
        header = f.read(128)
        flags, = struct.unpack_from("<I", header, 60)
        stride, = struct.unpack_from("<Q", header, 88)
        layers, = struct.unpack_from("<Q", header, 80)
        end = model.stat().st_size
        cases = (
            ("version", 1, FORMAT_ERR), ("version", 2, FORMAT_ERR),
            ("version", 3, b"error: failed to load .asmbin model\n"),
            ("flags", flags & ~FP16, FORMAT_ERR),
            *(("flags", flags | bit, FORMAT_ERR) for bit in (8, 16, 32, 128)),
            ("q4_mask", 1, FORMAT_ERR), ("q4_mask", 1 << 31, FORMAT_ERR),
            ("dim", DIM + 32, K_ERR), ("hidden_dim", HIDDEN + 32, K_ERR),
            ("n_heads", HEADS - KV_HEADS, K_ERR),
            ("off_layers", layers + 1, ALIGN_ERR), ("layer_stride", stride + 1, ALIGN_ERR),
            ("layer_stride", stride - 64, b"error: layer_stride is smaller than one layer's tensors\n"),
            ("off_layers", end - 64, RANGE_ERR), ("off_embed", end - 64, RANGE_ERR),
            ("flags", flags | TIED, MSG_TIEDHEAD.encode()),
            ("off_lm_head", 0, MSG_NOHEAD.encode()),
            ("off_lm_head", end - 64, RANGE_ERR),
        )
        for field, value, why in cases:
            offset, fmt = FIELDS[field]
            bad = bytearray(header)
            struct.pack_into(fmt, bad, offset, value)
            f.seek(0)
            f.write(bad)
            reject(cmd, model, why)
        f.seek(0)
        f.write(header)
    print(f"PASS {len(cases)} invalid Q1_0 headers", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=Path("build/asm-llm"))
    ap.add_argument("--threads", default="1,3,7", help="comma-separated counts or 'all' (1..64)")
    ap.add_argument("--runner", default="", help="optional command prefix, e.g. qemu-x86_64 -cpu max")
    ap.add_argument("--reject-bin", type=Path, action="append", default=[], help="an unsupported build")
    ap.add_argument("--base-bin", type=Path, help="main's engine for the Q8_0 reference and Q1_0 rejection")
    args = ap.parse_args()
    threads = list(range(1, 65)) if args.threads == "all" else list(map(int, args.threads.split(",")))
    if not all(1 <= t <= 64 for t in threads):
        ap.error("--threads must be in 1..64")
    runner = shlex.split(args.runner)
    cmd = [*runner, args.bin.resolve()]
    base = [*runner, args.base_bin.resolve()] if args.base_bin else None
    with tempfile.TemporaryDirectory(prefix="asmbin-q1-") as tmp:
        root = Path(tmp)
        q1, q8, logits = (root / name for name in ("q1.asmbin", "q8.asmbin", "logits.bin"))
        for tied in (True, False):
            size1 = write_fixture(q1, packed=True, tied=tied)
            size8 = write_fixture(q8, packed=False, tied=tied)
            label = "tied" if tied else "untied"
            assert size1 < size8
            print(f"{label}: Q1_0 {size1:,} B; equivalent Q8_0 {size8:,} B", flush=True)
            ref = infer(base or cmd, q8, 1, logits, dump_all=True)
            floats = array("f", ref[0])
            if sys.byteorder != "little":
                floats.byteswap()
            assert all(map(math.isfinite, floats))
            assert any(floats) and ref[0][:LOGIT_BYTES] != ref[0][-LOGIT_BYTES:]
            if base:
                compare(f"{label}, unchanged Q8_0", infer(cmd, q8, 1, logits, dump_all=True), ref)
            for t in threads:
                compare(f"{label}, {t}T", infer(cmd, q1, t, logits, dump_all=True), ref)
            last = (ref[0][-LOGIT_BYTES:], *ref[1:])
            if tied:
                compare(f"{label}, Q8 batched prefill", infer(cmd, q8, threads[-1], logits, dump_all=False), last)
            compare(f"{label}, default prefill", infer(cmd, q1, threads[-1], logits, dump_all=False), last)
        check_guards(cmd, q1)
        for binary in args.reject_bin:
            reject([*runner, binary.resolve()], q1, BUILD_ERR)
            print(f"PASS unsupported build: {binary}", flush=True)
        if base:
            reject(base, q1,
                   b"error: Q4 version, mask or block size is invalid\n")
            print(f"PASS unmodified v4 engine rejects Q1_0: {args.base_bin}", flush=True)


if __name__ == "__main__":
    main()
