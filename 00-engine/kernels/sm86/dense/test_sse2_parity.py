"""SSE2 build parity: the x86-64 baseline loader stages the same bytes as the
AVX2 loader for F32 and F16 tensors, including zero blocks, subnormals, Inf,
NaN and scales that round to a binary16 tie. Needs a CPU that runs both.

usage: test_sse2_parity.py AVX2_FIXTURE_DRIVER SSE2_FIXTURE_DRIVER [ROUNDS]
"""
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from test_gguf_loader import fixture

rng = random.Random(0x55E2)


def f32_block(n):
    mode = rng.randrange(7)
    if mode == 0:                                   # any bits, Inf and NaN included
        return [rng.getrandbits(32) for _ in range(n)]
    if mode == 1:                                   # +0 or -0 block
        return [rng.choice((0, 0x80000000))] * n
    if mode == 2:                                   # binary32 subnormals
        return [rng.getrandbits(1) << 31 | rng.getrandbits(23) for _ in range(n)]
    # normals: any exponent, or near the binary16 subnormal / overflow edges
    e = rng.randrange(1, 255) if mode == 3 else rng.choice((rng.randrange(95, 115),
                                                            rng.randrange(135, 150)))
    out = [rng.getrandbits(1) << 31 | max(1, min(254, e - rng.randrange(6))) << 23
           | rng.getrandbits(23) for _ in range(n)]
    if mode == 6:                                   # |max| / 127 on a binary16 tie
        tie = 127.0 * (1 + rng.randrange(1024) / 1024 + 1 / 2048) * 2.0 ** rng.randrange(-20, 10)
        out[rng.randrange(n)] = struct.unpack("<I", struct.pack("<f", tie))[0]
    return out


def f16_block(n):
    mode = rng.randrange(5)
    if mode == 0:
        return [rng.getrandbits(16) for _ in range(n)]
    if mode == 1:
        return [0] * n
    if mode == 2:                                   # subnormals
        return [rng.getrandbits(1) << 15 | rng.getrandbits(10) for _ in range(n)]
    exps = range(1, 31) if mode == 3 else (1, 2, 29, 30)
    return [rng.getrandbits(1) << 15 | rng.choice(exps) << 10 | rng.getrandbits(10)
            for _ in range(n)]


def noise(typ, n):
    if typ == 0:
        return struct.pack(f"<{n}I", *f32_block(n))
    return struct.pack(f"<{n}H", *f16_block(n))


def main(avx2, sse2, rounds):
    runs = staged = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "noise.gguf"
        for r in range(rounds):
            for arch in ("qwen3", "llama", "qwen2"):
                path.write_bytes(fixture(3, arch, noise)[0])
                for direct in ("0", "1"):
                    a = subprocess.check_output([avx2, path, direct])
                    b = subprocess.check_output([sse2, path, direct])
                    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                    assert a == b, (r, arch, direct, len(a), len(b), first)
                    runs += 1
                    staged += len(a)
    print(f"SSE2 and AVX2 staging identical: {runs} runs, {staged} bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
