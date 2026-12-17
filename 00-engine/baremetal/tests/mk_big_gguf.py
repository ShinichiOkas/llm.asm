"""Write a synthetic qwen35moe GGUF larger than 4 GiB, for bmload's >4 GiB
size, offset and TCP sequence-wrap paths. Tensor data is random, so a byte
landing at the wrong offset changes the sha256.

usage: mk_big_gguf.py OUT.gguf
Tensors (Q8_0 rows of 4096 = 4352 B): a 3-D experts tensor of 2,176,000,000 B
at data offset 0, a 2-D tensor of the same size that crosses 4 GiB, and a
small F32 tensor past it. Total ~4.35 GB.
"""
import os
import struct
import sys


def s(x):
    x = x.encode()
    return struct.pack("<Q", len(x)) + x


ALIGN = 32
row = 4096 // 32 * 34
tensors = [("blk.0.ffn_gate_exps.weight", [4096, 1000, 500], 8),
           ("blk.0.ffn_down.weight", [4096, 500000], 8),
           ("output_norm.weight", [4096], 0)]
meta = (s("general.architecture") + struct.pack("<I", 8) + s("qwen35moe")
        + s("general.alignment") + struct.pack("<II", 4, ALIGN)
        + s("general.name") + struct.pack("<I", 8) + s("bmload-synthetic-4g"))
infos, offset, sizes = b"", 0, []
for name, dims, typ in tensors:
    n = 1
    for d in dims[1:]:
        n *= d
    size = (row if typ == 8 else 4 * dims[0]) * n
    infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
    infos += struct.pack("<IQ", typ, offset)
    sizes.append(size)
    offset = (offset + size + ALIGN - 1) // ALIGN * ALIGN
head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 3) + meta + infos
head += b"\0" * (-len(head) % ALIGN)
with open(sys.argv[1], "wb") as f:
    f.write(head)
    left = offset
    while left:
        n = min(left, 64 << 20)
        f.write(os.urandom(n))
        left -= n
print(f"{sys.argv[1]}: {len(head) + offset} B, data offset {len(head)}, tensor ends",
      [hex(len(head) + sum(sizes[:i + 1]) + 0) for i in range(len(sizes))])
