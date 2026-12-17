"""Compare the assembly scan with the dispatched encoder (make bpe-check)."""
import ctypes as c
from pathlib import Path
import struct
import sys


TOK_WORK_SLOTS = 131072
BPE_OS_SLOTS = 1024
CANARY = 0xDECAFBAD
HT_SLOTS = 1 << 19
EMPTY = 0xFFFFFFFF


def fixture():
    """Real hash table layout with overlapping pairs and chained merges."""
    byte_ids = (c.c_uint32 * 256)(*range(256))
    table = bytearray(struct.pack("<QII", 0, 0, EMPTY) * HT_SLOTS)
    pairs = [
        (ord("a"), ord("a"), 256), (256, ord("a"), 257), (256, 256, 258),
        (0, 255, 259), (0xC3, 0xA9, 260),                         # é
        (0xE7, 0x8C, 261), (261, 0xAB, 262),                      # 猫
        (0xF0, 0x9F, 263), (263, 0x98, 264), (264, 0x80, 265),    # 😀
    ]
    for rank, (left, right, merged) in enumerate(pairs):
        key = (left << 32) | right
        slot = ((key * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)) >> 45
        while struct.unpack_from("<I", table, slot * 16 + 12)[0] != EMPTY:
            slot = (slot + 1) & (HT_SLOTS - 1)
        struct.pack_into("<QII", table, slot * 16, key, merged, rank)
    return byte_ids, (c.c_char * len(table)).from_buffer(table)


def bind(path, byte_ids, table):
    lib = c.CDLL(str(Path(path).resolve()))
    lib.bind_bpe.argtypes = [c.c_void_p, c.c_void_p, c.c_uint64]
    lib.bind_bpe.restype = None
    lib.bind_bpe(byte_ids, table, HT_SLOTS - 1)
    for fn in (lib.tok_bpe_scan, lib.tok_encode_bpe):
        fn.argtypes = [c.c_char_p, c.c_size_t, c.c_void_p, c.c_size_t]
        fn.restype = c.c_int64
    return lib


def encode(fn, data, capacity):
    out = (c.c_uint32 * (capacity + 2))()
    out[0] = out[-1] = CANARY
    size = fn(data, len(data), c.byref(out, 4), capacity)
    assert out[0] == out[-1] == CANARY, (len(data), capacity)
    assert -1 <= size <= capacity, (len(data), capacity, size)
    return None if size == -1 else out[1:1 + size]


def scan_pieces(host, data, capacity):
    ids = []
    while data:
        size = host.pretok_next(data, len(data))
        assert 0 < size <= len(data), size
        piece = encode(host.tok_bpe_scan, data[:size], capacity - len(ids))
        if piece is None:
            return None
        ids.extend(piece)
        data = data[size:]
    return ids


def check_host(host, cases):
    mode = c.c_uint64.in_dll(host, "g_tok_pretok")
    host.pretok_next.argtypes = [c.c_char_p, c.c_size_t]
    host.pretok_next.restype = c.c_size_t
    # The odd tail makes an incorrect tie rule change IDs even at equal counts.
    leftmost = [258] * 7 + [256, 257]
    assert encode(host.tok_bpe_scan, b"a" * 33, 33) == leftmost
    for pretok in (0, 1):
        mode.value = pretok
        for case, data in cases:
            def scan(capacity):
                if pretok:
                    return scan_pieces(host, data, capacity)
                return encode(host.tok_bpe_scan, data, capacity)

            count = len(scan(len(data)))
            for cap in sorted({len(data), count, max(0, count - 1)}):
                assert encode(host.tok_encode_bpe, data, cap) == scan(cap), (case, pretok, cap)
    mode.value = 0
    print("PASS hosted scan/tree: threshold, leftmost ties, raw bytes, UTF-8, caps, default and pretok")

    # One merge: the output fits in n-1 slots, but the oversized scan can only
    # use the caller's buffer. With a slot per byte, that same scan succeeds.
    for n in (TOK_WORK_SLOTS, TOK_WORK_SLOTS + 1):
        data = b"z" * (n - 2) + b"aa"
        ids = [ord("z")] * (n - 2) + [256]
        for cap, want in ((n, ids), (n - 1, ids if n == TOK_WORK_SLOTS else None)):
            assert encode(host.tok_bpe_scan, data, cap) == want, (n, cap, "scan")
            assert encode(host.tok_encode_bpe, data, cap) == want, (n, cap, "dispatch")
    print(f"PASS hosted workspace: {TOK_WORK_SLOTS}/{TOK_WORK_SLOTS + 1}, fit and rejection")


def check_os(os, cases):
    work = (c.c_char * (32 * BPE_OS_SLOTS)).in_dll(os, "bpe_os_work")
    guard = (c.c_char * 32).in_dll(os, "bpe_work_guard")
    assert c.addressof(guard) == c.addressof(work) + len(work)
    untouched = b"\xa5" * len(work)
    for case, data in cases:
        for cap in sorted({len(data), max(0, len(data) - 1)}):
            expected = encode(os.tok_bpe_scan, data, cap)
            work.raw = untouched
            guard.raw = b"\x5a" * len(guard)
            assert encode(os.tok_encode_bpe, data, cap) == expected, (case, cap)
            assert guard.raw == b"\x5a" * len(guard), (case, cap, "workspace overrun")
            # Parity alone could pass with a scan on both sides.
            uses_tree = 32 <= len(data) <= min(BPE_OS_SLOTS, cap)
            assert (work.raw != untouched) == uses_tree, (case, cap, "workspace dispatch")
    print("PASS OS scan/tree: production .bss guard, 1023/1024/1025, short and output-limited fallback")


def check_full_table(lib, byte_ids, label):
    """A merge hash table with zero empty slots must terminate instead of looping."""
    full_slots = 8
    raw = bytearray(struct.pack("<QII", (999 << 32) | 998, 256, 0) * full_slots)
    buf = (c.c_char * len(raw)).from_buffer(raw)
    lib.bind_bpe(byte_ids, buf, full_slots - 1)
    assert encode(lib.tok_bpe_scan, b"bc", 2) == [ord("b"), ord("c")], (label, "scan")
    assert encode(lib.tok_encode_bpe, b"bc" * 16, 32) == [ord("b"), ord("c")] * 16, (label, "tree")


def main(host_path, os_path):
    byte_ids, table = fixture()
    cases = [(f"tie/{n}", b"a" * n) for n in (31, 32, 33, 63, 64, 65, 1023, 1024, 1025)]
    cases += [
        ("empty", b""),
        ("all bytes", bytes(range(256))),
        ("NUL/FF", b"\0\xff" * 34),
        ("mixed UTF-8", ("a" * 33 + " café 猫😀 Ada 9\r\n").encode() * 7),
    ]
    host = bind(host_path, byte_ids, table)
    os_lib = bind(os_path, byte_ids, table)
    check_host(host, cases)
    check_os(os_lib, cases)
    check_full_table(host, byte_ids, "host")
    check_full_table(os_lib, byte_ids, "os")
    print("PASS full merge table: bounded probe terminates on scan and tree (host and OS)")


if __name__ == "__main__":
    main(*sys.argv[1:])
