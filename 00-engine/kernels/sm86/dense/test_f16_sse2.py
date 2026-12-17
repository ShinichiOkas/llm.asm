"""binary16 conversions of the SSE2 build (shared/f16_sse2.inc).

Runs everywhere: all 65536 binary16 -> binary32 conversions, and binary32 ->
binary16 at every binary16 value, every rounding midpoint and its neighbours,
against Python's IEEE packing. With F16C: both directions against vcvtph2ps /
vcvtps2ph, binary32 -> binary16 on a 1-in-251 sweep of all 2^32 inputs plus
every input near the subnormal and overflow boundaries; F16_SSE2_FULL=1 checks
all 2^32 (about 10 s).
"""
import ctypes as C
import os
import random
import struct
import sys

lib = C.CDLL(sys.argv[1])
lib.f16_sse2_from_f32_abi.argtypes = [C.c_uint32]
lib.f16_sse2_from_f32_abi.restype = C.c_uint32
lib.f16_sse2_to_f32x4_abi.argtypes = [C.c_void_p, C.c_void_p]
lib.f16c_sweep_to_f32.restype = C.c_uint64
lib.f16c_sweep_from_f32.argtypes = [C.c_uint32, C.c_uint64, C.c_uint32]
lib.f16c_sweep_from_f32.restype = C.c_uint64
lib.f16c_usable.restype = C.c_int
PASS = (1 << 64) - 1


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def ref_to_f32(h):
    sign = (h & 0x8000) << 16
    if h & 0x7c00 == 0x7c00 and h & 0x3ff:
        return sign | 0x7fc00000 | (h & 0x3ff) << 13  # quieted, as F16C does
    return f32_bits(struct.unpack("<e", struct.pack("<H", h))[0])


def ref_from_f32(u):
    sign = (u >> 16) & 0x8000
    if u & 0x7fffffff > 0x7f800000:
        return sign | 0x7e00 | (u >> 13) & 0x3ff
    x = struct.unpack("<f", struct.pack("<I", u))[0]
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0]  # round to nearest even
    except OverflowError:
        return sign | 0x7c00


src = (C.c_uint16 * 4)()
dst = (C.c_uint32 * 4)()
bad = []
for base in range(0, 0x10000, 4):
    src[:] = list(range(base, base + 4))
    lib.f16_sse2_to_f32x4_abi(src, dst)
    for h, got in zip(src, dst):
        if got != ref_to_f32(h):
            bad.append(f"to_f32 {h:04x}: {got:08x}, expected {ref_to_f32(h):08x}")

inputs = {0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff, 0x7f7fffff, 0x00000001,
          0x33000000, 0x33000001, 0x32ffffff, 0x38800000, 0x387fffff, 0x477ff000,
          0x477fefff, 0x477ff001}
values = [struct.unpack("<e", struct.pack("<H", h))[0] for h in range(0x7c00)] + [65536.0]
for a, b in zip(values, values[1:]):
    for x in (a, (a + b) / 2):
        u = f32_bits(x)
        inputs.update((u - 1, u, u + 1))
rng = random.Random(16)
inputs.update(rng.getrandbits(32) for _ in range(50000))
inputs |= {u | 0x80000000 for u in inputs}
inputs = sorted(u & 0xffffffff for u in inputs)
for u in inputs:
    got = lib.f16_sse2_from_f32_abi(u)
    if got != ref_from_f32(u):
        bad.append(f"from_f32 {u:08x}: {got:04x}, expected {ref_from_f32(u):04x}")

swept = 0
has_f16c = lib.f16c_usable() == 1
if has_f16c:
    r = lib.f16c_sweep_to_f32()
    if r != PASS:
        bad.append(f"to_f32 differs from vcvtph2ps in the group at {r:04x}")
    if os.environ.get("F16_SSE2_FULL") == "1":
        sweeps = [(0, 1 << 32, 1)]
    else:
        sweeps = [(0, (1 << 32) // 251 + 1, 251)]
        for lo, hi in ((0x32f00000, 0x38900000), (0x477f0000, 0x47810000),
                       (0x7f7f0000, 0x7fc10000)):
            sweeps += [(lo, hi - lo, 1), (lo | 0x80000000, hi - lo, 1)]
    for start, count, step in sweeps:
        swept += count
        r = lib.f16c_sweep_from_f32(start, count, step)
        if r != PASS:
            bad.append(f"from_f32 differs from vcvtps2ph at {r:08x}")

for line in bad[:20]:
    print(line)
if bad:
    sys.exit(f"{len(bad)} binary16 conversion mismatches")
print(f"binary16 conversions passed: 65536 to binary32, {len(inputs)} from binary32"
      + (f"; F16C: 65536 and {swept} inputs identical" if has_f16c else "; no F16C here, sweep skipped"))
