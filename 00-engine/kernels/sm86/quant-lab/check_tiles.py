"""Exercise the emitted SASS listing on host arrays and compare tile outputs."""
from struct import pack_into

import numpy as np

from check_cpu import SCALE_OFFSETS
from quant import FORMATS, dequantize
from tile_oracle import Warp, parse


def quant_tiles(fmt, mode, program, start, rng):
    rows = 8 if mode == "gemv" else 16
    _, size = FORMATS[fmt]
    raw = bytearray(rng.bytes(2*rows*size))
    for i in range(2*rows):
        for j, offset in enumerate(SCALE_OFFSETS[fmt]):
            pack_into("<e", raw, i*size + offset, (1,-1,2,-2)[(i+j)%4] / 32)
    w = np.frombuffer(dequantize(fmt, raw), "<f4").reshape(2, rows, 256)
    if mode == "gemv":
        x = rng.integers(-7, 8, (2, 256), dtype=np.int8)
        reference = (w @ x.astype("f")[:, :, None]).reshape(2, rows) * 0.25
    else:
        x = rng.integers(-4, 5, (2, 8, 256)).astype("<f2") * np.float16(0.5)
        reference = w.astype("<f2").astype("f") @ x.astype("f").transpose(0, 2, 1)
    dest = bytearray([0xa5]) * reference.nbytes
    for tile in range(2):
        Warp((dest, raw, x.tobytes()), {0x178: 0x3e800000}, (tile, 0, 0), 0).execute(program, start)
    actual = np.frombuffer(dest, "<f4").reshape(reference.shape)
    np.testing.assert_array_equal(actual, reference)


def gqa(mode, program, start, rng, query_count, kv_count, prefix):
    kv_heads, group = 2, 2
    q_heads = kv_heads * group
    q, k, v = [rng.normal(size=(n, h, 64)).astype("<f2") for n, h in
               ((query_count, q_heads), (kv_count, kv_heads), (kv_count, kv_heads))]
    dest = bytearray([0xa5]) * q.nbytes
    buffers = (dest, q.tobytes(), k.tobytes(), v.tobytes())
    constants = dict(zip(range(0x180, 0x194, 4), (kv_heads, group, query_count, kv_count, prefix)))
    warps = 1 if mode == "decode" else 4
    for x in range(kv_heads):
        for y in range((query_count + warps-1)//warps):
            for z in range(group):
                for warp in range(warps):
                    Warp(buffers, constants, (x,y,z), warp).execute(program, start)
    actual = np.frombuffer(dest, "<f2").reshape(q.shape).astype("f")
    for i in range(query_count):
        end = min(prefix + i + 1, kv_count)
        for h in range(q_heads):
            if not end:
                np.testing.assert_array_equal(actual[i, h], 0)
                continue
            scores = k[:end,h//group].astype("d") @ q[i,h].astype("d") / 8
            p = np.exp(scores - scores.max())
            ref = (p @ v[:end,h//group].astype("d")) / p.sum()
            np.testing.assert_allclose(actual[i, h], ref, rtol=5e-4, atol=2e-6)


def run_tiles(ops, entries):
    program = parse(ops)
    rng = np.random.default_rng(86)
    for pc, name in entries:
        mode, fmt = name.split("_", 1)
        if mode == "gqa":
            for dims in (((1,0,0), (1,7,6), (1,8,7)) if fmt == "decode"
                         else ((5,11,3), (3,5,8))):
                gqa(fmt, program, pc, rng, *dims)
        else:
            quant_tiles(fmt, mode, program, pc, rng)
        print(name, "CPU tile oracle passed")
