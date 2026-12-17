"""CPU sampler regressions. The shared object is used only by this test."""
import ctypes as C
import math
import sys

lib = C.CDLL(sys.argv[1])
U64 = C.c_uint64
F32 = C.c_float
lib.sample_rng_next.restype = U64
lib.sample_init.argtypes = [U64]
lib.sample_next.restype = C.c_uint32
lib.sample_parse_arg.argtypes = [C.c_char_p, C.c_char_p]
MASK = (1 << 64) - 1


def rotate(x, n):
    return ((x << n) | (x >> (64 - n))) & MASK


def random_words(seed):
    state = []
    for _ in range(4):
        seed = (seed + 0x9E3779B97F4A7C15) & MASK
        z = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        state.append(z ^ (z >> 31))
    a, b, c, d = state
    while True:
        yield (rotate((b * 5) & MASK, 7) * 9) & MASK
        t = (b << 17) & MASK
        c ^= a
        d ^= b
        b ^= c
        a ^= d
        c ^= t
        d = rotate(d, 45)


def configure(seed, k, p, penalty, n):
    for name, value in (("sample_k", k), ("sample_seed", seed)):
        U64.in_dll(lib, name).value = value
    for name, value in (("sample_temp", 0.7), ("sample_p", p),
                        ("sample_penalty", penalty)):
        F32.in_dll(lib, name).value = value
    assert lib.sample_init(n) == 0
    lib.sample_clear()


for seed in (0, 42, MASK):
    configure(seed, 40, .9, 1, 128)
    ref = random_words(seed)
    assert [lib.sample_rng_next() for _ in range(128)] == [next(ref) for _ in range(128)]

for name, value, expected in (
    ("--seed", str(MASK), 1), ("--seed", str(MASK + 1), -1),
    ("--temp", ".75", 1), ("--temp", "1..3", -1), ("--temp", "", -1),
    ("--temp", "-1", -1), ("--temp", "nan", -1), ("--top-p", "1.01", -1),
    ("--top-k", "40x", -1), ("--repeat-penalty", "0", -1), ("-p", "", 0),
):
    assert lib.sample_parse_arg(name.encode(), value.encode()) == expected, (name, value)

n = 97
scores = (F32 * n)()
masks = (C.c_uint32 * ((n + 31) // 32))()
U64.in_dll(lib, "sample_scores").value = C.addressof(scores)
U64.in_dll(lib, "sample_masks").value = C.addressof(masks)
base = [F32(math.cos(i * .7) + (i % 5) * .125).value for i in range(n)]
base[7] = base[14] = 2.0
history = [7, 7, 14, 3, 4, 5] + [3] * 58
for k, p, penalty, sparse in (
    (1, 1, 1, False), (7, .9, 1, True), (40, .9, 1, False),
    (0, 1, 1, False), (500, .01, 1, False), (20, .81, 1.5, False),
    (20, .81, .6, False), (40, 0, 1, True),
):
    configure(42, k, p, penalty, n)
    for token in [33, 34] + history:
        lib.sample_remember(token)
    indices = [i for i in range(n) if not sparse or i % 4 != 0]
    for i in range(len(masks)):
        masks[i] = 0
    for i in indices:
        masks[i // 32] |= 1 << (i % 32)
    adjusted = base.copy()
    for i in set(history):
        v = adjusted[i]
        f = F32(penalty).value
        adjusted[i] = F32(v / f if v >= 0 else v * f).value
    ranked = sorted(indices, key=lambda i: (-adjusted[i], i))[:k or n]
    weights = [math.exp((adjusted[i] - adjusted[ranked[0]]) / F32(.7).value)
               for i in ranked]
    mass = sum(weights) * F32(p).value
    cdf = []
    for w in weights:
        cdf.append((cdf[-1] if cdf else 0) + w)
        if cdf[-1] >= mass:
            break
    ref = random_words(42)
    for _ in range(64):
        scores[:] = base
        draw = (next(ref) >> 11) * 2 ** -53 * cdf[-1]
        expected = ranked[next(i for i, v in enumerate(cdf) if draw < v)]
        actual = lib.sample_next()
        assert actual == expected, (k, p, penalty, expected, actual)

configure(42, 1, 1, 1, n)
scores[0], scores[1] = -0.0, 0.0
masks[:] = [3] + [0] * (len(masks) - 1)
assert lib.sample_next() == 0

print("Sampler passed 384 PRNG words, 11 argument cases and 512 categorical draws.")
