"""Additional ARMv8-A cases using the same test_math binary protocol."""

import math
import struct
import subprocess
import sys


def main():
    command = sys.argv[1:]
    data = bytearray(5488)
    short = subprocess.run(command, input=data[:-1], capture_output=True, timeout=10)
    assert short.returncode == 1 and not short.stdout, "accepted truncated input"

    # x86 test_math reference bits. Splitting the fused Horner steps
    # into separate multiply and add instructions changes these by one ULP.
    struct.pack_into("<4f", data, 0, -0.05, -0.07, -0.16, -0.22)

    # Large RoPE positions expose a sign error in split pi/2 reduction.
    angles = [float(i * 100000) for i in range(-32, 32)]
    struct.pack_into("<64f", data, 256, *angles)

    # Four empty blocks, then a dot of 127*(-128) + 2*3 - 2*5.
    # With amax=127, ties 1.5 and -2.5 must round to even.
    struct.pack_into("<3f", data, 2048 + 128 * 4, 127, 1.5, -2.5)
    scales = [0.0, 2**-24, -2**-14, 1.0, 65504.0, math.inf, -math.inf, math.nan]
    for base, stride, fmt in [(2688, 180, "f"), (4128, 170, "e")]:
        for i, scale in enumerate(scales):
            row = base + i * stride
            struct.pack_into("<3b", data, row + 128, -128, 3, 5)
            struct.pack_into("<5" + fmt, data, row + 160, 1, 1, 1, 1, scale)

    raw = subprocess.check_output(command, input=data, timeout=10)
    assert len(raw) == 2112
    assert struct.unpack_from("<4I", raw) == (0x3f7383c5, 0x3f6eb15d, 0x3f5a2619, 0x3f4d71df)
    for offset, fn in [(256, math.sin), (512, math.cos)]:
        actual = struct.unpack_from("<64f", raw, offset)
        assert all(abs(y - fn(x)) < 1e-6 for x, y in zip(angles, actual)), fn
    for offset in (2048, 2080):
        for scale, y in zip(scales, struct.unpack_from("<8f", raw, offset)):
            expected = struct.unpack("<f", struct.pack("<f", -16260 * scale))[0]
            assert math.isnan(y) if math.isnan(expected) else y == expected, (scale, y)
    # Exercise every byte of four grouped dots and the separate tail.
    # amax=127 makes all activation scales 1. Integer sums stay below 2^24.
    data = bytearray(5488)
    x = [127 if i % 32 == 0 else (37 * i % 255) - 127 for i in range(160)]
    struct.pack_into("<160f", data, 2048, *x)
    scales = [1, -2, 3, -4, 5]
    expected = []
    for row in range(8):
        w = [(i * (row + 1) % 256) - 128 for i in range(160)]
        expected.append(sum(a * b * scales[i // 32] for i, (a, b) in enumerate(zip(x, w))))
        for base, stride, fmt in [(2688, 180, "f"), (4128, 170, "e")]:
            struct.pack_into("<160b5" + fmt, data, base + row * stride, *w, *scales)
    raw = subprocess.check_output(command, input=data, timeout=10)
    for offset in (2048, 2080):
        actual = struct.unpack_from("<8f", raw, offset)
        assert actual == tuple(expected), (offset, actual, expected)

    # The first four blocks cancel with x86 pairwise reduction. The
    # fifth is a separate tail. Serial accumulation gives twice the tail.
    data = bytearray(5488)
    for i in range(5):
        struct.pack_into("<2f", data, 2048 + 128 * i, 1, 127)
    for base, fmt in [(2688, "f"), (4128, "e")]:
        for i, weight in enumerate((1, 1, -1, 1, 1)):
            struct.pack_into("<b", data, base + 32 * i, weight)
        struct.pack_into("<5" + fmt, data, base + 160, 512, 2**-16, 512, 2**-16, 2**-16)
    raw = subprocess.check_output(command, input=data, timeout=10)
    for offset in (2048, 2080):
        assert struct.unpack_from("<f", raw, offset)[0] == 2**-16

    # 127 / 2^-123 overflows FP32, but the second quantized byte is 64.
    data = bytearray(5488)
    struct.pack_into("<2f", data, 2048, 2**-123, 2**-124)
    data[2689] = 1
    struct.pack_into("<f", data, 2688 + 160, 2**123)
    raw = subprocess.check_output(command, input=data, timeout=10)
    assert abs(struct.unpack_from("<f", raw, 2048)[0] - 64 / 127) < 1e-6
    print("PASS: short input, large angles, Q8 rounding and FP32/FP16 scale edges")


if __name__ == "__main__":
    main()
