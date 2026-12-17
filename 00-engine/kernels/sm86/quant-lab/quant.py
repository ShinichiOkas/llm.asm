"""Little-endian GGML block -> binary32, standard library only."""
from struct import unpack_from, pack

# Format maps to (weights per block, bytes per block).
FORMATS = {"Q2_K": (256, 84), "Q3_K": (256, 110), "Q5_K": (256, 176),
           "IQ4_NL": (32, 18), "IQ4_XS": (256, 136)}
IQ_VALUES = (-127, -104, -83, -65, -49, -35, -22, -10,
             1, 13, 25, 38, 53, 69, 89, 113)


def _block(fmt, b):
    if fmt == "IQ4_NL":
        d, = unpack_from("<e", b)
        for shift in (0, 4):
            for x in b[2:]:
                yield d * IQ_VALUES[(x >> shift) & 15]
    elif fmt == "IQ4_XS":
        d, hi = unpack_from("<eH", b)
        for g in range(8):
            lo = (b[4 + g // 2] >> (4 * (g % 2))) & 15
            scale = d * ((lo | (((hi >> (2 * g)) & 3) << 4)) - 32)
            for shift in (0, 4):
                for x in b[8+16*g:24+16*g]:
                    yield scale * IQ_VALUES[(x >> shift) & 15]
    elif fmt == "Q5_K":
        d, m = unpack_from("<ee", b)
        for g in range(8):
            if g < 4:
                sc, mn = b[4+g] & 63, b[8+g] & 63
            else:
                sc = (b[8+g] & 15) | ((b[g] >> 6) << 4)
                mn = (b[8+g] >> 4) | ((b[4+g] >> 6) << 4)
            for j in range(32):
                low = (b[48+32*(g//2)+j] >> (4*(g%2))) & 15
                high = (b[16+j] >> g) & 1
                yield (d * sc) * (low + 16 * high) - m * mn
    else:
        q3 = fmt == "Q3_K"
        d, = unpack_from("<e", b, 108 if q3 else 80)
        m = None if q3 else unpack_from("<e", b, 82)[0]
        for g in range(16):
            if q3:
                low = (b[96+g%8] >> (4*(g//8))) & 15
                high = (b[104+g%4] >> (2*(g//4))) & 3
                scale = d * ((low | (high << 4)) - 32)
            else:
                scale, minimum = d * (b[g] & 15), m * (b[g] >> 4)
            for j in range(16):
                lane = 16*(g%2) + j
                byte = b[(32 if q3 else 16) + 32*(g//8) + lane]
                q = (byte >> (2*((g//2)%4))) & 3
                if q3:
                    yield scale * (q if b[lane] & (1 << (g//2)) else q - 4)
                else:
                    yield scale * q - minimum


def dequantize(fmt, data):
    """Return packed LE binary32 values. Input is an integral number of blocks."""
    count, size = FORMATS[fmt]
    data = memoryview(data).cast("B")
    if len(data) % size:
        raise ValueError(f"{fmt} requires complete {size}-byte blocks")
    return b"".join(pack(f"<{count}f", *_block(fmt, data[i:i+size]))
                    for i in range(0, len(data), size))
