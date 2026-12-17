"""Compare assembled kernels in the SASS emulator.

    make SASS_DEFINES="-DSASS_SM120 -DKV_TILE_AHEAD"
    objcopy -O binary -j .rodata build/kernels_sm86.o k.bin
    nvdisasm -b SM120 -raw k.bin > k.dis
    nm -n build/kernels_sm86.o > k.nm
    python3 check_kv_ahead.py k.dis k.nm base.dis base.nm

Generate base.dis and base.nm the same way without -DKV_TILE_AHEAD.
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35-moe/tests"))
from sass_emu import Kernels, Memory

kernels = Kernels(*sys.argv[1:3])
rng = np.random.default_rng(120)
mem = Memory()


def put(arr):
    ptr = mem.alloc(arr.nbytes)
    mem.put(ptr, arr)
    return ptr


base = Kernels(*sys.argv[3:5])
for n, pos in ((16, 0), (17, 0), (33, 7)):
    state = put(np.array([0, 0, 0, 0, n, pos], np.uint32))
    q = put(rng.normal(size=(n, 512)).astype(np.float32))
    k = put(rng.normal(size=(pos+n, 128)).astype(np.float16))
    v = put(rng.normal(size=(pos+n, 128)).astype(np.float16))
    out, sc = mem.alloc(65536), mem.alloc(4096)
    args = struct.pack("<6QIIIIfI", out, sc, q, k, v, state, 512, 256,
                       (pos+n)*256, 32768, 128**-0.5, 2)
    for suffix in ("", "_outf16"):
        results = []
        for pack in (base, kernels):
            mem.write(out, bytes(65536))
            mem.write(sc, bytes(4096))
            pack.launch("k_causal_gqa_hmma_batch_f16"+suffix, (1, (n+15)//16), 64, args, mem)
            results.append(mem.read(out, 65536)+mem.read(sc, 4096))
        assert any(results[0]) and results[0] == results[1]
        print("PASS attention", n, pos, suffix)
