"""Byte-for-byte tests of native GGUF parsing and weight staging on x86-64 Linux."""
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def u32(x):
    return struct.pack("<I", x)


def u64(x):
    return struct.pack("<Q", x)


def string(x):
    if isinstance(x, str):
        x = x.encode()
    return u64(len(x)) + x


def byte_tokens():
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    return [chr(n if n in visible else next(extra)) for n in range(256)]


def metadata(arch, dim, hidden, layers, heads, kv_heads):
    vocab = byte_tokens()
    md = {}
    md["general.architecture"] = u32(8) + string(arch)
    md["general.alignment"] = u32(4) + u32(64)
    md["unused.strings"] = u32(9) + u32(8) + u64(2) + string("") + string("abc")
    md["unused.nested"] = (u32(9) + u32(9) + u64(3) + u32(4) + u64(1) + u32(42)
                           + u32(8) + u64(1) + string("nested")
                           + u32(9) + u64(1) + u32(5) + u64(0))
    for name, value in {"embedding_length": dim, "feed_forward_length": hidden,
                        "block_count": layers, "attention.head_count": heads,
                        "attention.head_count_kv": kv_heads, "context_length": 8192}.items():
        md[f"{arch}.{name}"] = u32(4) + u32(value)
    for name, value in {"attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 1e6}.items():
        md[f"{arch}.{name}"] = u32(6) + struct.pack("<f", value)
    md["tokenizer.ggml.tokens"] = u32(9) + u32(8) + u64(256) + b"".join(map(string, vocab))
    md["tokenizer.ggml.merges"] = u32(9) + u32(8) + u64(0)
    md["tokenizer.ggml.token_type"] = u32(9) + u32(5) + u64(256) + u32(1)*256
    md["tokenizer.ggml.eos_token_id"] = u32(4) + u32(0)
    return md


def fixture(version, arch, noise=None):
    """noise(typ, n) -> bytes, if given, replaces the F16 vectors and the F32/F16
    matrix blocks with other data; `expected` is then not meaningful."""
    md = metadata(arch, 128, 384, 1, 1, 1)
    tensors, expected = [], bytearray()

    def vec(name, k, typ=0):
        f = [((i%17)-8)/8 for i in range(k)]
        raw = struct.pack("<" + ("f" if typ == 0 else "e")*k, *f)
        if noise and typ == 1:
            raw = noise(typ, k)
        tensors.append((name, [k], typ, raw))
        expected.extend(struct.pack("<" + "f"*k, *f))

    def mat(name, k, n, typ=8, permute=False):
        raw = bytearray()
        rows = []
        for row in range(n):
            quants, scales = bytearray(), bytearray()
            for block in range(k//32):
                vals = [((row + block + col) % 128)-64 for col in range(31)] + [127]
                d = (block%4+1)/8
                q = struct.pack("<32b", *vals)
                scale = struct.pack("<e", d)
                raw.extend(scale + q if typ == 8 else
                           noise(typ, 32) if noise else
                           struct.pack("<" + ("e" if typ == 1 else "f")*32,
                                       *(x*d for x in vals)))
                quants.extend(q)
                scales.extend(scale)
            rows.append(quants+scales)
        for i in range(n):
            j = (i//128)*128+(i%64)*2+(i//64)%2 if permute else i
            expected.extend(rows[j])
        tensors.append((name, [k,n], typ, raw))

    mat("token_embd.weight",128,256)
    vec("blk.0.attn_norm.weight",128,1)
    if arch == "qwen3":
        vec("blk.0.attn_q_norm.weight",128)
        vec("blk.0.attn_k_norm.weight",128)
    else:
        expected.extend(bytes(128*8))
    vec("blk.0.ffn_norm.weight",128)
    for suffix, k, n, typ in [("attn_q",128,128,0), ("attn_k",128,128,8),
                              ("attn_v",128,128,1), ("attn_output",128,128,8),
                              ("ffn_gate",128,384,8), ("ffn_up",128,384,8),
                              ("ffn_down",384,128,8)]:
        mat(f"blk.0.{suffix}.weight",k,n,typ,arch=="llama" and suffix in ("attn_q","attn_k"))
    if arch == "qwen2":
        for name in ("attn_q","attn_k","attn_v"):
            vec(f"blk.0.{name}.bias",128)
    vec("output_norm.weight",128)
    if arch != "qwen3":
        mat("output.weight",128,256)
    header = b"GGUF" + u32(version) + u64(len(tensors)) + u64(len(md))
    header += b"".join(string(k)+v for k,v in reversed(md.items()))
    data = bytearray()
    for name, shape, typ, raw in reversed(tensors):
        data.extend(bytes(-len(data)%64))
        header += (string(name) + u32(len(shape)) + b"".join(map(u64, shape))
                   + u32(typ) + u64(len(data)))
        data.extend(raw)
    return header + bytes(-len(header)%64) + data, expected


def fixture_kquant(q4k_compact):
    """q4k_compact: the loader was built with -DQ4K_COMPACT, so each Q4_K row
    ends with a plane of the source's 16-byte super-block headers (176 bytes
    per super-block on the device instead of 160)."""
    md = metadata("qwen3", 256, 512, 2, 2, 1)
    md["qwen3.attention.key_length"] = u32(4) + u32(128)
    tensors, expected = [], bytearray()

    def vec(name, k):
        f = [((i % 17) - 8) / 8 for i in range(k)]
        raw = struct.pack("<" + "f" * k, *f)
        tensors.append((name, [k], 0, raw))
        expected.extend(raw)

    def kmat(name, k, n, typ):
        blk_bytes = 144 if typ == 12 else 210
        row_bytes = (k // 256) * blk_bytes
        raw = bytearray()
        for row in range(n):
            raw.extend(bytes(((row * 31 + b * 7 + typ) & 0xff) for b in range(row_bytes)))
        if typ == 12:
            for offset in range(0, len(raw), 144):
                struct.pack_into("<ee", raw, offset, (1+offset%7)/128, (1+offset%11)/256)
        tensors.append((name, [k, n], typ, raw))
        for row in range(n):
            blocks = [raw[offset:offset+blk_bytes]
                      for offset in range(row*row_bytes, (row+1)*row_bytes, blk_bytes)]
            if typ == 12:
                expected.extend(b"".join(block[16:] for block in blocks))
                for block in blocks:
                    h = block[4:16]
                    sc = [(h[j] & 63 if j < 4 else (h[j+4] & 15) | ((h[j-4] >> 6) << 4)) for j in range(8)]
                    mn = [(h[j+4] & 63 if j < 4 else (h[j+4] >> 4) | ((h[j] >> 6) << 4)) for j in range(8)]
                    for j in range(0, 8, 2):
                        expected.extend(block[:4] + bytes([sc[j], sc[j+1], mn[j], mn[j+1]]))
                if q4k_compact:
                    expected.extend(b"".join(block[:16] for block in blocks))
            else:
                expected.extend(b"".join(block[:192] for block in blocks))
                expected.extend(b"".join(block[192:208] for block in blocks))
                expected.extend(b"".join(block[208:] for block in blocks))
                expected.extend(bytes(-row_bytes % 32))

    kmat("token_embd.weight", 256, 256, 12)
    for layer in range(2):
        vec(f"blk.{layer}.attn_norm.weight", 256)
        vec(f"blk.{layer}.attn_q_norm.weight", 128)
        vec(f"blk.{layer}.attn_k_norm.weight", 128)
        vec(f"blk.{layer}.ffn_norm.weight", 256)
        v_typ = 14 if layer == 0 else 12
        d_typ = 14 if layer == 0 else 12
        for suffix, k, n, typ in [("attn_q", 256, 256, 12), ("attn_k", 256, 128, 12),
                                  ("attn_v", 256, 128, v_typ), ("attn_output", 256, 256, 12),
                                  ("ffn_gate", 256, 512, 12), ("ffn_up", 256, 512, 12),
                                  ("ffn_down", 512, 256, d_typ)]:
            kmat(f"blk.{layer}.{suffix}.weight", k, n, typ)
    vec("output_norm.weight", 256)
    kmat("output.weight", 256, 256, 14)
    header = b"GGUF" + u32(3) + u64(len(tensors)) + u64(len(md))
    header += b"".join(string(k) + v for k, v in reversed(md.items()))
    data = bytearray()
    for name, shape, typ, raw in reversed(tensors):
        data.extend(bytes(-len(data) % 64))
        header += (string(name) + u32(len(shape)) + b"".join(map(u64, shape))
                   + u32(typ) + u64(len(data)))
        data.extend(raw)
    return header + bytes(-len(header) % 64) + data, expected


def sparse_family(path, dim, hidden, layers, heads, kv_heads, untied, kquant=False,
                  q4k_compact=False):
    md = metadata("qwen3", dim, hidden, layers, heads, kv_heads)
    md["qwen3.attention.key_length"] = u32(4) + u32(128)
    qdim, kdim = heads*128, kv_heads*128
    tensors = [("token_embd.weight", (dim, 256)), ("output_norm.weight", (dim,))]
    if untied:
        tensors.append(("output.weight", (dim, 256)))
    formats = [("attn_norm", (dim,)), ("attn_q_norm", (128,)), ("attn_k_norm", (128,)),
               ("ffn_norm", (dim,)), ("attn_q", (dim, qdim)), ("attn_k", (dim, kdim)),
               ("attn_v", (dim, kdim)), ("attn_output", (qdim, dim)),
               ("ffn_gate", (dim, hidden)), ("ffn_up", (dim, hidden)),
               ("ffn_down", (hidden, dim))]
    for layer in range(layers):
        tensors.extend((f"blk.{layer}.{name}.weight", dims) for name, dims in formats)
    header = bytearray(b"GGUF" + u32(3) + u64(len(tensors)) + u64(len(md)))
    header.extend(b"".join(string(k)+v for k,v in md.items()))
    data_bytes = packed = 0
    for name, shape in reversed(tensors):
        data_bytes += -data_bytes % 64
        if len(shape) == 1:
            typ = 0
            size = shape[0] * 4
        elif not kquant:
            typ = 8
            size = shape[0] // 32 * 34 * shape[1]
        elif name == "output.weight" or ((".attn_v." in name or ".ffn_down." in name)
                                         and int(name.split(".")[1]) % 2 == 0):
            typ = 14
            size = shape[0] // 256 * 210 * shape[1]
        else:
            typ = 12
            size = shape[0] // 256 * 144 * shape[1]
        header += (string(name) + u32(len(shape)) + b"".join(map(u64, shape))
                   + u32(typ) + u64(data_bytes))
        data_bytes += size
        if typ == 12:
            packed += (shape[0] // 256) * (176 if q4k_compact else 160) * shape[1]
        elif typ == 14:
            row = (shape[0] // 256) * 210
            packed += (row + (-row % 32)) * shape[1]
        else:
            packed += size
    with path.open("wb") as f:
        f.write(header)
        f.truncate(len(header) + (-len(header) % 64) + data_bytes)
    return packed


def main(exe, q4k_compact=False):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"fixture.gguf"
        for version in (2,3):
            for arch in ("qwen3","llama","qwen2"):
                blob, expected = fixture(version, arch)
                path.write_bytes(blob)
                for direct in ("0","1"):
                    actual = subprocess.check_output([exe,path,direct])
                    assert actual == expected, (version, arch, direct, len(actual),
                                                next((i for i,(a,b) in enumerate(zip(actual,expected))
                                                      if a != b), None))
        kblob, kexpected = fixture_kquant(q4k_compact)
        path.write_bytes(kblob)
        for direct in ("0", "1"):
            actual = subprocess.check_output([exe, path, direct])
            assert actual == kexpected, ("kquant", direct, len(actual), len(kexpected))
        rope = subprocess.check_output([exe, path, "r"])
        worst = 0.0
        for index, pos in enumerate((4095, 8191, 16383, 32767)):
            actual = struct.unpack_from("<128f", rope, index*512)
            angles = [pos*1e6**(-i/64) for i in range(64)]
            expected = [trig(a) for trig in (math.cos, math.sin) for a in angles]
            worst = max(worst, *(abs(a-b) for a,b in zip(actual,expected)))
        assert len(rope) == 2048 and worst < 6e-8, worst
        for blob in (blob[:17],blob[:-1],blob[:24]+u64(2**64-1)+blob[32:]):
            path.write_bytes(blob)
            assert subprocess.run([exe,path,"1"],capture_output=True).returncode == 1
        configs = [(1024, 3072, 28, 16, 8, False, False), (2048, 6144, 28, 16, 8, False, False),
                   (2560, 9728, 36, 32, 8, False, False), (4096, 12288, 36, 32, 8, True, False),
                   (5120, 17408, 40, 40, 8, True, False), (5120, 25600, 64, 64, 8, True, False),
                   (5120, 17408, 40, 40, 8, True, True),  (5120, 25600, 64, 64, 8, True, True)]
        for config in configs:
            packed = sparse_family(path, *config, q4k_compact=q4k_compact)
            assert subprocess.check_output([exe, path, "s"]) == u64(packed), config
    print("Eight sparse family layouts matched (Q8_0 + mixed Q4_K/Q6_K, 40 and 64 layers)")
    print(f"RoPE through position 32767: maximum error {worst:.3g}")
    print("14 byte-exact native staging comparisons (Q8_0/Q4_K/Q6_K) and 3 malformed-input checks passed"
          + (" (Q4_K rows with the 16-byte header plane)" if q4k_compact else ""))


if __name__ == "__main__":
    # --q4k-compact: the loader under test was assembled with -DQ4K_COMPACT
    # (the SM86 dense Makefile's default); the SM70 build stages 160-byte rows.
    if sys.argv[2:] not in ([], ["--q4k-compact"]):
        sys.exit(f"usage: {sys.argv[0]} TEST_GGUF_LOADER [--q4k-compact]")
    main(sys.argv[1], sys.argv[2:] == ["--q4k-compact"])
