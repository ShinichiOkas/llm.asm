#!/usr/bin/env python3
"""Run small v4 models through the real asm-llm CLI, optionally under QEMU."""

import argparse
import math
from pathlib import Path
import shlex
import struct
import subprocess

from test_model_check import HDR, V4_DIM as DIM, VOCAB, get, make_asmbin_v4, v4_layer_rows


TOKEN_A, TOKEN_B = ord("A"), ord("B")
VALUE_COL, OUTPUT_COL = 17, 51


def make_forward_model(q4_mask, q4_embed=True):
    # A = e_0, B = e_51, V sends e_0 to e_17, O sends e_17 to e_51 with
    # weight 1/4. Q/K and the MLP are zero. After "AA", attention averages
    # identical V vectors, so logits for A and B follow from two RMSNorms.
    model = make_asmbin_v4(q4_mask=q4_mask, q4_embed=q4_embed)
    emb, layer, norm = (get(model, *HDR[f"off_{name}"]) for name in ("embed", "layers", "final_norm"))
    rows, _ = v4_layer_rows(DIM, q4_mask)

    def set_weight(row_at, col, weight, q4):
        if q4:
            model[row_at:row_at + DIM // 2] = b"\x88" * (DIM // 2)
            # A single signed code -8 with a negative fp16 scale.
            model[row_at + col % 32] = 0x80 if col < 32 else 0x08
        else:
            model[row_at + col] = 8
        scales = row_at + (DIM // 2 if q4 else DIM)
        struct.pack_into("<e", model, scales + 2 * (col // 32), weight / (-8 if q4 else 8))

    emb_stride = (DIM >> q4_embed) + DIM // 16
    set_weight(emb + TOKEN_A * emb_stride, 0, 1, q4_embed)
    set_weight(emb + TOKEN_B * emb_stride, OUTPUT_COL, 1, q4_embed)
    v_at, v_stride = rows[2]
    set_weight(layer + v_at + VALUE_COL * v_stride, 0, 1, True)
    o_at, o_stride = rows[3]
    set_weight(layer + o_at + OUTPUT_COL * o_stride, VALUE_COL, 0.25, bool(q4_mask & 0x08))
    model[layer:layer + 16 * DIM] = struct.pack("<f", 1) * (4 * DIM)
    model[norm:norm + 4 * DIM] = struct.pack("<f", 1) * DIM
    return model


def run(cmd, model, *opts):
    return subprocess.run(
        [*cmd, "-m", model, "--raw", "--tokens", f"{TOKEN_A},{TOKEN_A}",
         "-n", "2", "-c", "64", "--print-tokens", *opts],
        capture_output=True, timeout=60,
    )


def check_forward(cmd, model, work, thread_counts):
    dump = work / "logits.f32"
    results = []
    for threads, opts in [(1, ["--no-batch"]), *((t, []) for t in thread_counts)]:
        if dump.exists():
            dump.unlink()
        proc = run(cmd, model, "-t", str(threads), "--dump-logits", dump, *opts)
        assert proc.returncode == 0, (proc.returncode, proc.stderr)
        assert f"threads={threads})".encode() in proc.stderr, proc.stderr
        assert f"GEN_TOKENS:{TOKEN_B},{TOKEN_B}\n".encode() in proc.stderr, proc.stderr
        results.append(dump.read_bytes())

    assert all(results[0] == result for result in results[1:]), f"{model.name}: logits differ from --no-batch"
    logits = struct.unpack(f"<{VOCAB}f", results[0])
    v = 0.25 / math.sqrt(1 / DIM + 1e-6)
    gain = 1 / math.sqrt((1 + v*v) / DIM + 1e-6)
    want = {TOKEN_A: gain, TOKEN_B: v * gain}
    for i, actual in enumerate(logits):
        expected = want.get(i, 0.0)
        assert math.isclose(actual, expected, rel_tol=2e-5, abs_tol=1e-7), (i, actual, expected)
    counts = "/".join(f"{n}T" for n in thread_counts)
    print(f"[PASS] {model.name}: {counts}, logits A={logits[TOKEN_A]:.6f} B={logits[TOKEN_B]:.6f}")


def check_rejected(cmd, model, message):
    proc = run(cmd, model, "-t", "1")
    assert proc.returncode == 2 and not proc.stdout and message in proc.stderr, (
        model.name, proc.returncode, proc.stdout, proc.stderr)
    print(f"[PASS] {model.name}: {proc.stderr.decode().strip()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", help="asm-llm binary (omit to write the fixtures only)")
    ap.add_argument("--mode", choices=["avx2", "avx1", "legacy"], default="avx2")
    ap.add_argument("--runner", default="", help="command prefix, e.g. 'qemu-x86_64 -cpu SandyBridge'")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 3], help="worker counts to check")
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    if any(not 1 <= n <= 64 for n in a.threads):
        ap.error("--threads entries must be in 1..64")
    a.work.mkdir(parents=True, exist_ok=True)
    models = []
    for name, mask, q4_embed in (("q4_0-all", 0x7F, True), ("q4_0-mixed", 0x37, True),
                                 ("q4_0-q8-head", 0x7F, False)):
        model = a.work / f"{name}.asmbin"
        model.write_bytes(make_forward_model(mask, q4_embed))
        models.append(model)
    q4k = a.work / "q4_k.asmbin"
    q4k.write_bytes(make_asmbin_v4(q4k=True, q4_embed=True))
    if a.bin is None:
        print(f"v4 fixtures written to {a.work}")
        return

    cmd = [*shlex.split(a.runner), a.bin]
    if a.mode == "legacy":
        for model in (*models, q4k):
            check_rejected(cmd, model, b"v4 Q4 models require FAST_Q8=1")
        return
    for model in models:
        check_forward(cmd, model, a.work, a.threads)
    if a.mode == "avx1":
        check_rejected(cmd, q4k, b"Q4_K requires the AVX2 build")
    else:
        proc = run(cmd, q4k, "-t", "1")
        assert proc.returncode == 0, (proc.returncode, proc.stderr)
        print(f"[PASS] {q4k.name}: loaded and ran on AVX2")


if __name__ == "__main__":
    main()
