"""Host unit tests for M4b bmload components:
1. NIST FIPS 180-4 SHA-256 vectors on BOTH SHA-NI (if supported) and scalar paths.
2. load/http_get.inc Content-Length mismatch, 64-bit overflow wraparound, and body
   overflow refusal (confirming zero bytes are copied into destination).
3. load/gguf_check.inc::gc_dense reset across two consecutive valid dense GGUF parses.
"""
import ctypes
import hashlib
import os
import random
import struct
import sys
import unittest

lib = None
if __name__ == "__main__":
    LIB_PATH = os.path.abspath(sys.argv.pop(1) if len(sys.argv) > 1 else "build/libbmload_test.so")
    lib = ctypes.CDLL(LIB_PATH)
    lib.test_sha256_init_mode.argtypes = [ctypes.c_int]
    lib.test_sha256_init_mode.restype = ctypes.c_int
    lib.test_sha256_run.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
    lib.test_hg_run.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64]
    lib.test_hg_run.restype = ctypes.c_int
    lib.test_gc_dense_run.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.test_gc_dense_run.restype = ctypes.c_int

HG_DONE, HG_FAIL = 2, 3
HG_E_STATUS, HG_E_LENGTH, HG_E_OVERFLOW = 3, 4, 5


def make_min_dense_gguf(dim=256, hidden=256, n_layers=1, n_heads=2, n_kv=2, vocab=256):
    """Build a minimal valid Qwen3 Q8_0 GGUF buffer accepted by dense gg_parse."""
    out = bytearray()
    def put_str(s):
        b = s.encode()
        out.extend(struct.pack("<Q", len(b)))
        out.extend(b)
    def put_kv_str(k, v):
        put_str(k); out.extend(struct.pack("<I", 8)); put_str(v)
    def put_kv_u32(k, v):
        put_str(k); out.extend(struct.pack("<II", 4, v))
    def put_kv_f32(k, v):
        put_str(k); out.extend(struct.pack("<If", 6, v))
    def put_kv_str_arr(k, items):
        put_str(k); out.extend(struct.pack("<IIQ", 9, 8, len(items)))
        for it in items:
            put_str(it)

    # Tensors: token_embd, output_norm, plus layer 0 (11 tensors; tied output -> vocab embd)
    head_dim = dim // n_heads
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    # ggml types: F32=0 (4B), Q8_0=8 (34B per 32 elems)
    def q8_bytes(ne0, ne1): return (ne0 // 32) * 34 * ne1
    tensors = [
        ("token_embd.weight", (dim, vocab), 8, q8_bytes(dim, vocab)),
        ("output_norm.weight", (dim,), 0, dim * 4),
        ("blk.0.attn_norm.weight", (dim,), 0, dim * 4),
        ("blk.0.attn_q_norm.weight", (head_dim,), 0, head_dim * 4),
        ("blk.0.attn_k_norm.weight", (head_dim,), 0, head_dim * 4),
        ("blk.0.attn_q.weight", (dim, q_dim), 8, q8_bytes(dim, q_dim)),
        ("blk.0.attn_k.weight", (dim, kv_dim), 8, q8_bytes(dim, kv_dim)),
        ("blk.0.attn_v.weight", (dim, kv_dim), 8, q8_bytes(dim, kv_dim)),
        ("blk.0.attn_output.weight", (q_dim, dim), 8, q8_bytes(q_dim, dim)),
        ("blk.0.ffn_norm.weight", (dim,), 0, dim * 4),
        ("blk.0.ffn_gate.weight", (dim, hidden), 8, q8_bytes(dim, hidden)),
        ("blk.0.ffn_up.weight", (dim, hidden), 8, q8_bytes(dim, hidden)),
        ("blk.0.ffn_down.weight", (hidden, dim), 8, q8_bytes(hidden, dim)),
    ]
    n_kv_entries = 15
    out.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), n_kv_entries))
    put_kv_str("general.architecture", "qwen3")
    put_kv_u32("qwen3.block_count", n_layers)
    put_kv_u32("qwen3.embedding_length", dim)
    put_kv_u32("qwen3.feed_forward_length", hidden)
    put_kv_u32("qwen3.attention.head_count", n_heads)
    put_kv_u32("qwen3.attention.head_count_kv", n_kv)
    put_kv_u32("qwen3.attention.key_length", head_dim)
    put_kv_u32("qwen3.context_length", 512)
    put_kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
    put_kv_f32("qwen3.rope.freq_base", 1000000.0)
    put_kv_str("tokenizer.ggml.model", "gpt2")
    put_kv_u32("tokenizer.ggml.eos_token_id", 0)
    put_kv_str_arr("tokenizer.ggml.merges", [])
    put_str("tokenizer.ggml.token_type"); out.extend(struct.pack("<IIQ", 9, 5, vocab)); out.extend(struct.pack(f"<{vocab}i", *([1]*vocab)))
    put_kv_str_arr("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)])

    off = 0
    for name, dims, gtype, nbytes in tensors:
        put_str(name)
        out.extend(struct.pack("<I", len(dims)))
        for d in dims:
            out.extend(struct.pack("<Q", d))
        out.extend(struct.pack("<IQ", gtype, off))
        off += (nbytes + 31) & ~31
    while len(out) % 32:
        out.append(0)
    out.extend(b"\x00" * off)
    return bytes(out)


class BmLoadTests(unittest.TestCase):
    def _run_sha256(self, data: bytes) -> str:
        out = (ctypes.c_ubyte * 32)()
        buf = ctypes.create_string_buffer(data, len(data)) if data else None
        lib.test_sha256_run(buf, len(data), out)
        return bytes(out).hex()

    def test_sha256_nist_scalar_and_shani(self):
        vectors = [
            (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
            (b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
             "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"),
            (b"a" * 1_000_000, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"),
        ]
        rng = random.Random(216)
        extra = [rng.randbytes(n) for n in (1, 55, 56, 63, 64, 65, 127, 128, 129, 1023, 4096, 65537)]
        for force_scalar in (1, 0):
            active_ni = lib.test_sha256_init_mode(force_scalar)
            mode = "SHA-NI" if active_ni else "scalar"
            for msg, want in vectors:
                self.assertEqual(self._run_sha256(msg), want, f"{mode} NIST vector len={len(msg)}")
            for msg in extra:
                self.assertEqual(self._run_sha256(msg), hashlib.sha256(msg).hexdigest(), f"{mode} len={len(msg)}")

    def test_http_get_content_length_and_overflow_refusal(self):
        sentinel = b"\xa5" * 128
        # 1. Valid 200 with exact Content-Length == 16 copies exactly 16 bytes
        dst = ctypes.create_string_buffer(sentinel, len(sentinel))
        wire = b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n0123456789abcdef"
        rc = lib.test_hg_run(wire, len(wire), dst, 16)
        self.assertEqual(rc, 1)
        self.assertEqual(ctypes.c_ubyte.in_dll(lib, "hg_phase").value, HG_DONE)
        self.assertEqual(dst.raw[:16], b"0123456789abcdef")
        self.assertEqual(dst.raw[16:], b"\xa5" * 112)

        # 2. Content-Length > allocated expected size is refused BEFORE any copy
        for bad_clen in (17, 4096, 2**64 + 16, 2**65 + 16):
            dst = ctypes.create_string_buffer(sentinel, len(sentinel))
            wire = f"HTTP/1.1 200 OK\r\nContent-Length: {bad_clen}\r\n\r\n".encode() + b"Z" * 32
            rc = lib.test_hg_run(wire, len(wire), dst, 16)
            self.assertEqual(rc, 0, f"accepted Content-Length={bad_clen}")
            self.assertEqual(ctypes.c_ubyte.in_dll(lib, "hg_phase").value, HG_FAIL)
            self.assertEqual(ctypes.c_ubyte.in_dll(lib, "hg_err").value, HG_E_LENGTH)
            self.assertEqual(dst.raw, sentinel, f"wrote bytes on rejected Content-Length={bad_clen}")

        # 3. Body exceeding expected length is refused BEFORE any copy
        dst = ctypes.create_string_buffer(sentinel, len(sentinel))
        wire = b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n" + b"X" * 24
        rc = lib.test_hg_run(wire, len(wire), dst, 16)
        self.assertEqual(rc, 0)
        self.assertEqual(ctypes.c_ubyte.in_dll(lib, "hg_phase").value, HG_FAIL)
        self.assertEqual(ctypes.c_ubyte.in_dll(lib, "hg_err").value, HG_E_OVERFLOW)
        self.assertEqual(dst.raw, sentinel)

    def test_gc_dense_two_consecutive_models(self):
        gguf1 = make_min_dense_gguf(dim=256, hidden=256, n_layers=1)
        gguf2 = make_min_dense_gguf(dim=256, hidden=256, n_layers=1)
        buf1 = ctypes.create_string_buffer(gguf1, len(gguf1))
        buf2 = ctypes.create_string_buffer(gguf2, len(gguf2))
        rc1 = lib.test_gc_dense_run(buf1, len(gguf1))
        rc2 = lib.test_gc_dense_run(buf2, len(gguf2))
        self.assertEqual(rc1, 0, f"first dense parse failed rc={rc1}")
        self.assertEqual(rc2, 0, f"second dense parse failed rc={rc2} (stale parser state)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
