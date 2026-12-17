"""Compare every output byte to an independent GGML C library or golden hashes."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import random
from struct import pack_into, unpack_from

from quant import FORMATS, dequantize

ROOT = Path(__file__).resolve().parent
SCALE_OFFSETS = {"Q2_K": (80, 82), "Q3_K": (108,), "Q5_K": (0, 2),
                 "IQ4_NL": (0,), "IQ4_XS": (0,)}
GGML_NAMES = {"Q2_K": "q2_K", "Q3_K": "q3_K", "Q5_K": "q5_K",
              "IQ4_NL": "iq4_nl", "IQ4_XS": "iq4_xs"}


def inputs(fmt):
    rng = random.Random(8603090)
    size = FORMATS[fmt][1]
    edges = (0, 0x8000, 1, 0x8001, 0x3ff, 0x400, 0x3c00, 0xbc00, 0x7bff, 0xfbff)
    blocks = []
    for i in range(512):
        if i < 256:
            block = bytearray([i] * size)
        else:
            block = bytearray(rng.getrandbits(8) for _ in range(size))
        for j, off in enumerate(SCALE_OFFSETS[fmt]):
            # Fixed edges and a random sample from the finite binary16 range.
            bits = edges[(i + 3*j) % len(edges)] if i < 256 else (
                rng.randrange(0x7c00) | (rng.getrandbits(1) << 15))
            pack_into("<H", block, off, bits)
        blocks.append(block)
    return b"".join(blocks)


def call(fn, src, count, arg):
    fn.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int64)
    fn.restype = None
    buf = ct.create_string_buffer(b"\xa5" * (16 + count * 4 + 16))
    fn(src, ct.byref(buf, 16), arg)
    if buf.raw[:16] != b"\xa5"*16 or buf.raw[16+count*4:-1] != b"\xa5"*16:
        raise AssertionError("write outside the output row")
    return buf.raw[16:16+count*4]


def same(fmt, name, actual, expected):
    if len(actual) != len(expected):
        raise AssertionError(f"{fmt} {name}: output lengths differ")
    if actual != expected:
        first = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b) // 4
        pair = [unpack_from("<I", x, first*4)[0] for x in (actual, expected)]
        raise AssertionError(f"{fmt} {name} at {first}: {pair[0]:08x} != {pair[1]:08x}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml", help="CPU-only libggml-base.so for a live comparison")
    args = parser.parse_args()
    native = ct.CDLL(str(ROOT / "build/dequant.so"))
    ggml = ct.CDLL(args.ggml) if args.ggml else None
    golden = json.loads((ROOT / "ggml-sha256.json").read_text())
    if ggml:
        class Init(ct.Structure):
            _fields_ = [("size", ct.c_size_t), ("buffer", ct.c_void_p), ("no_alloc", ct.c_bool)]
        ggml.ggml_init.argtypes = [Init]
        ggml.ggml_init.restype = ct.c_void_p
        ctx = ggml.ggml_init(Init(1 << 16, None, True))
        if not ctx:
            raise RuntimeError("ggml_init failed")
    for fmt, (block_len, size) in FORMATS.items():
        src = inputs(fmt)
        count = len(src) // size * block_len
        asm_fn = getattr(native, f"dq_{fmt}")
        call(asm_fn, None, 0, 0)
        same(fmt, "empty", dequantize(fmt, b""), b"")
        py = dequantize(fmt, src)
        asm = call(asm_fn, src, count, len(src) // size)
        if ggml:
            ref = call(getattr(ggml, "dequantize_row_" + GGML_NAMES[fmt]), src, count, count)
            same(fmt, "Python/GGML", py, ref)
        same(fmt, "NASM/Python", asm, py)
        digest = sha256(py).hexdigest()
        if digest != golden[fmt]:
            raise AssertionError(f"{fmt} did not match GGML golden hash: {digest}")
        print(f"{fmt:7} {count:6} floats, bit-identical")
    if ggml:
        ggml.ggml_free.argtypes = [ct.c_void_p]
        ggml.ggml_free(ctx)


if __name__ == "__main__":
    main()
