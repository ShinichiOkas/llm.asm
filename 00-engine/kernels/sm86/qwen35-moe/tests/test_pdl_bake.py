"""Automated host unit tests for host_pdl.inc::bake_dec_pdl (QMD v5 PDL patching & relink boundary safety)."""
import ctypes
import os
import struct
import sys
import unittest

LIB_PATH = os.path.abspath(sys.argv.pop(1) if len(sys.argv) > 1 else "build/libpdl_test.so")
lib = ctypes.CDLL(LIB_PATH)
lib.pdl_test_run.argtypes = []
lib.pdl_test_run.restype = None

QMD_STRIDE = 1024
MAX_SLOTS = 16
DW14, DW19, DW20, DW21, DW22 = 14, 19, 20, 21, 22
PROG_OFF = 48 * 4
PROGRAM_BASE = 0x7000000000


def _u64(sym):
    return ctypes.c_uint64.in_dll(lib, sym)


def _buf(sym, size):
    return (ctypes.c_ubyte * size).in_dll(lib, sym)


def _sym_addrs():
    arr = (ctypes.c_uint64 * 11).in_dll(lib, "pdl_test_syms")
    return [arr[i] for i in range(11)]


def _sass_begin():
    return ctypes.addressof(ctypes.c_uint64.in_dll(lib, "pdl_test_sass_begin"))


def run_bake(slot_syms, dec_fwd_cnt):
    qmd_host = _buf("pdl_test_qmd_host", MAX_SLOTS * QMD_STRIDE)
    v5_pool = _buf("pdl_test_v5_pool", MAX_SLOTS * QMD_STRIDE)
    ctypes.memset(qmd_host, 0, MAX_SLOTS * QMD_STRIDE)
    ctypes.memset(v5_pool, 0, MAX_SLOTS * QMD_STRIDE)

    sb = _sass_begin()
    _u64("pdl_test_dec_pool").value = 0x10000000
    _u64("pdl_test_dec_tot_cnt").value = len(slot_syms)
    _u64("pdl_test_dec_fwd_cnt").value = dec_fwd_cnt
    _u64("pdl_test_program").value = PROGRAM_BASE

    raw_host = bytearray(MAX_SLOTS * QMD_STRIDE)
    for i, sym in enumerate(slot_syms):
        prog_addr = PROGRAM_BASE + (sym - sb)
        struct.pack_into("<Q", raw_host, i * QMD_STRIDE + PROG_OFF, prog_addr)
    ctypes.memmove(qmd_host, bytes(raw_host), len(raw_host))

    lib.pdl_test_run()

    out = bytes(v5_pool)
    slots = []
    for i in range(MAX_SLOTS):
        base = i * QMD_STRIDE
        slots.append({
            "dw14": struct.unpack_from("<I", out, base + DW14 * 4)[0],
            "dw19": struct.unpack_from("<I", out, base + DW19 * 4)[0],
            "dw20": struct.unpack_from("<I", out, base + DW20 * 4)[0],
            "dw21": struct.unpack_from("<I", out, base + DW21 * 4)[0],
            "dw22": struct.unpack_from("<I", out, base + DW22 * 4)[0],
        })
    return slots


def is_parent(s):
    return (s["dw19"] & 0xc0000000) == 0xc0000000 and (s["dw22"] & 0x04000000) != 0


def is_child(s):
    return (s["dw22"] & 0x08000000) != 0 and (s["dw14"] & 0xc0000000) == 0xc0000000


def is_untouched(s):
    return all(v == 0 for v in s.values())


class BakeDecPdlTests(unittest.TestCase):
    def test_relink_boundary_and_last_node_never_patched(self):
        syms = _sym_addrs()
        wl = syms[3]  # k_moe_down_q5k_q8_shared_2w_ef (whitelisted, 35B MoE last-layer kernel)
        # 8 slots, dec_fwd_cnt = 5 -> relink slot is index 4, last node is index 7.
        # Every single slot holds a whitelisted kernel to stress both boundaries maximally.
        slots = run_bake([wl] * 8, dec_fwd_cnt=5)

        # Allowed edges: 0->1 (latch 1), 1->2 (latch 2), 2->3 (latch 3), 5->6 (latch 4).
        # Forbidden edges: 3->4 (relink child), 4->5 (relink parent), 6->7 (last-node child).
        self.assertTrue(is_parent(slots[0]) and is_child(slots[1]))
        self.assertEqual(slots[0]["dw20"], slots[1]["dw21"])
        self.assertTrue(is_parent(slots[1]) and is_child(slots[2]))
        self.assertEqual(slots[1]["dw20"], slots[2]["dw21"])
        self.assertTrue(is_parent(slots[2]) and is_child(slots[3]))
        self.assertEqual(slots[2]["dw20"], slots[3]["dw21"])

        # Slot 3 must NOT be a parent of relink slot 4; relink slot 4 must be completely untouched!
        self.assertFalse(is_parent(slots[3]), f"slot dec_fwd_cnt-2 became parent of relink slot: {slots[3]}")
        self.assertTrue(is_untouched(slots[4]), f"relink slot dec_fwd_cnt-1 was patched: {slots[4]}")

        # Edge 5->6 after relink boundary IS patched, while slot 6->7 (last node) is NOT!
        self.assertTrue(is_parent(slots[5]) and is_child(slots[6]))
        self.assertEqual(slots[5]["dw20"], slots[6]["dw21"])
        self.assertFalse(is_parent(slots[6]), f"slot dec_tot_cnt-2 became parent of last node: {slots[6]}")
        self.assertTrue(is_untouched(slots[7]), f"last node dec_tot_cnt-1 was patched: {slots[7]}")

    def test_whitelist_filtering_and_all_10_symbols(self):
        syms = _sym_addrs()
        non_wl = syms[10]
        # Verify every one of the 10 whitelisted symbols (including k_delta128_conv4_smem_norm) gets PDL
        for idx in range(10):
            slots = run_bake([non_wl, syms[idx], non_wl], dec_fwd_cnt=99)
            self.assertTrue(is_parent(slots[0]) and is_child(slots[1]), f"whitelist index {idx} missed")
            self.assertEqual((slots[0]["dw20"], slots[1]["dw21"]), (1, 1))
            self.assertTrue(is_untouched(slots[2]))
        # Non-whitelisted child is never patched
        slots = run_bake([syms[0], non_wl, syms[0]], dec_fwd_cnt=99)
        self.assertTrue(is_untouched(slots[0]))
        self.assertTrue(is_untouched(slots[1]))
        self.assertTrue(is_untouched(slots[2]))

    def test_tiny_pools_safe(self):
        syms = _sym_addrs()
        for n in (0, 1, 2):
            slots = run_bake([syms[0]] * n, dec_fwd_cnt=n)
            for i in range(MAX_SLOTS):
                self.assertTrue(is_untouched(slots[i]), f"n={n} modified slot {i}: {slots[i]}")


if __name__ == "__main__":
    unittest.main()
