"""Self-tests and in-tree dense kernel differential tests for sass_emu.py (no GPU or nvdisasm required)."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
DENSE_OBJ = TESTS_DIR.parents[1] / "dense/build/kernels_sm86.o"
sys.path.insert(0, str(TESTS_DIR))
import sass_emu


class SassEmuSelfTest(unittest.TestCase):
    def test_parse_dis_and_execute_cta(self):
        dis = "\n".join([
            "/*0000*/ S2R R0, SR_TID.X ;",
            "/*0010*/ IADD3 R1, R0, 0x2a, RZ ;",
            "/*0020*/ SHF.L.U32 R4, R0, 0x2, RZ ;",
            "/*0030*/ MOV R2, c[0x0][0x160] ;",
            "/*0040*/ MOV R3, c[0x0][0x164] ;",
            "/*0050*/ IADD3 R2, P0, R2, R4, RZ ;",
            "/*0060*/ IADD3.X R3, R3, RZ, RZ, P0, !PT ;",
            "/*0070*/ STG.E [R2.64], R1 ;",
            "/*0080*/ EXIT ;",
        ])
        with tempfile.NamedTemporaryFile("w", suffix=".dis") as f:
            f.write(dis)
            f.flush()
            insns = sass_emu.parse_dis(f.name)
        self.assertEqual(len(insns), 9)
        mem = sass_emu.Memory()
        va = mem.alloc(32 * 4)
        mem.put(va, np.zeros(32, dtype=np.uint32))
        cbuf = bytearray(0x200)
        struct.pack_into("<Q", cbuf, 0x160, va)
        k = sass_emu.Kernels()
        k.code = insns
        sass_emu.Cta(k, 0, (0, 0, 0), (1, 1, 1), 32, bytes(cbuf), mem, 0x100, 16).run()
        np.testing.assert_array_equal(mem.get(va, np.uint32, 32), np.arange(32, dtype=np.uint32) + 42)

    def test_iadd3_carry_across_4gib_boundary(self):
        dis = "\n".join([
            "/*0000*/ S2R R0, SR_TID.X ;",
            "/*0010*/ MOV R2, 0xfffffffc ;",
            "/*0020*/ MOV R3, 0x1 ;",
            "/*0030*/ SHF.L.U32 R4, R0, 0x2, RZ ;",
            "/*0040*/ IADD3 R2, P0, R2, R4, RZ ;",
            "/*0050*/ IADD3.X R3, R3, RZ, RZ, P0, !PT ;",
            "/*0060*/ MOV R6, c[0x0][0x160] ;",
            "/*0070*/ MOV R7, c[0x0][0x164] ;",
            "/*0080*/ IADD3 R6, P1, R6, R4, RZ ;",
            "/*0090*/ IADD3.X R7, R7, RZ, RZ, P1, !PT ;",
            "/*00a0*/ STG.E [R6.64], R3 ;",
            "/*00b0*/ EXIT ;",
        ])
        with tempfile.NamedTemporaryFile("w", suffix=".dis") as f:
            f.write(dis)
            f.flush()
            insns = sass_emu.parse_dis(f.name)
        mem = sass_emu.Memory()
        va = mem.alloc(32 * 4)
        mem.put(va, np.zeros(32, dtype=np.uint32))
        cbuf = bytearray(0x200)
        struct.pack_into("<Q", cbuf, 0x160, va)
        k = sass_emu.Kernels()
        k.code = insns
        sass_emu.Cta(k, 0, (0, 0, 0), (1, 1, 1), 32, bytes(cbuf), mem, 0x100, 16).run()
        expected = np.array([1] + [2] * 31, dtype=np.uint32)
        np.testing.assert_array_equal(mem.get(va, np.uint32, 32), expected)

    def test_predicated_off_collective_hmma_is_skipped(self):
        dis = "\n".join([
            "/*0000*/ S2R R0, SR_TID.X ;",
            "/*0010*/ MOV R4, 0x3f800000 ;",
            "/*0020*/ ISETP.EQ.U32.AND P0, PT, RZ, 0x1, PT ;",
            "/*0030*/ @P0 HMMA.16816.F32 R4, R8, R12, RZ ;",
            "/*0040*/ SHF.L.U32 R16, R0, 0x2, RZ ;",
            "/*0050*/ MOV R2, c[0x0][0x160] ;",
            "/*0060*/ MOV R3, c[0x0][0x164] ;",
            "/*0070*/ IADD3 R2, P1, R2, R16, RZ ;",
            "/*0080*/ IADD3.X R3, R3, RZ, RZ, P1, !PT ;",
            "/*0090*/ STG.E [R2.64], R4 ;",
            "/*00a0*/ EXIT ;",
        ])
        with tempfile.NamedTemporaryFile("w", suffix=".dis") as f:
            f.write(dis)
            f.flush()
            insns = sass_emu.parse_dis(f.name)
        mem = sass_emu.Memory()
        va = mem.alloc(32 * 4)
        mem.put(va, np.zeros(32, dtype=np.uint32))
        cbuf = bytearray(0x200)
        struct.pack_into("<Q", cbuf, 0x160, va)
        k = sass_emu.Kernels()
        k.code = insns
        sass_emu.Cta(k, 0, (0, 0, 0), (1, 1, 1), 32, bytes(cbuf), mem, 0x100, 24).run()
        np.testing.assert_array_equal(mem.get(va, np.uint32, 32), np.full(32, 0x3f800000, dtype=np.uint32))

    def test_sm86_codec_f2fp_pack_ab_spelling(self):
        tc = str(TESTS_DIR.parents[3] / "tools/sass-toolchain")
        if tc not in sys.path:
            sys.path.insert(0, tc)
        from codec import assemble, instructions
        src = "\n".join([
            "S2R R0, SR_TID.X",
            "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160]",
            "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164]",
            "IMAD.MOV.U32 R4, RZ, RZ, 0x3fc00000",
            "IMAD.MOV.U32 R5, RZ, RZ, 0xc0000000",
            "F2FP.PACK_AB R6, R4, R5",
            "IMAD.WIDE.U32 R2, R0, 0x4, R2",
            "STG.E [R2.64], R6",
            "EXIT",
        ])
        raw = assemble(src, 0, "SM86")
        k = sass_emu.Kernels()
        for insn in instructions(raw, 0, "SM86"):
            k.code[insn.pc] = sass_emu._parse_insn(insn.pc, insn.text("SM86").split(" | ", 1)[0])
        mem = sass_emu.Memory()
        va = mem.alloc(32 * 4)
        mem.put(va, np.zeros(32, dtype=np.uint32))
        cbuf = bytearray(0x200)
        struct.pack_into("<Q", cbuf, 0x160, va)
        sass_emu.Cta(k, 0, (0, 0, 0), (1, 1, 1), 32, bytes(cbuf), mem, 0x100, 16).run()
        got = mem.get(va, np.float16, 64).reshape(32, 2)
        np.testing.assert_array_equal(got[:, 0], np.full(32, -2.0, dtype=np.float16))
        np.testing.assert_array_equal(got[:, 1], np.full(32, 1.5, dtype=np.float16))

    def test_sm86_f2i_ntz_rounds_to_nearest_even(self):
        # S_F2I_S32_RN (F2I.NTZ): .NTZ is not a rounding mode; no TRUNC, FLOOR
        # or CEIL means round to nearest even. Lane t converts (t - 16) * 0.75.
        tc = str(TESTS_DIR.parents[3] / "tools/sass-toolchain")
        if tc not in sys.path:
            sys.path.insert(0, tc)
        from codec import assemble, instructions
        src = "\n".join([
            "S2R R0, SR_TID.X",
            "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160]",
            "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164]",
            "IADD3 R4, R0, -0x10, RZ",
            "I2FP.F32.S32 R4, R4",
            "IMAD.MOV.U32 R6, RZ, RZ, 0x3f400000",
            "FMUL R4, R4, R6",
            "F2I.NTZ R5, R4",
            "IMAD.WIDE.U32 R2, R0, 0x4, R2",
            "STG.E [R2.64], R5",
            "EXIT",
        ])
        raw = assemble(src, 0, "SM86")
        k = sass_emu.Kernels()
        for insn in instructions(raw, 0, "SM86"):
            k.code[insn.pc] = sass_emu._parse_insn(insn.pc, insn.text("SM86").split(" | ", 1)[0])
        mem = sass_emu.Memory()
        va = mem.alloc(32 * 4)
        mem.put(va, np.zeros(32, dtype=np.uint32))
        cbuf = bytearray(0x200)
        struct.pack_into("<Q", cbuf, 0x160, va)
        sass_emu.Cta(k, 0, (0, 0, 0), (1, 1, 1), 32, bytes(cbuf), mem, 0x100, 16).run()
        x = (np.arange(32, dtype=np.float32) - 16) * np.float32(0.75)
        np.testing.assert_array_equal(mem.get(va, np.int32, 32), np.rint(x).astype(np.int32))


class DenseKernelDifferentialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DENSE_OBJ.exists():
            raise unittest.SkipTest(f"build {DENSE_OBJ} first (make -C 00-engine/kernels/sm86/dense build/kernels_sm86.o)")
        cls.kernels = sass_emu.Kernels.from_object(DENSE_OBJ, arch="SM86")

    def test_k_embed_dequant_matches_numpy(self):
        rng = np.random.default_rng(101)
        dim = 320  # non-multiple of 256 to exercise multi-CTA tail guard
        vocab, tok_id = 4, 2
        n_groups = dim // 32
        row_stride = dim + n_groups * 2
        emb = bytearray(vocab * row_stride)
        q_rows = rng.integers(-127, 128, size=(vocab, dim), dtype=np.int8)
        scales = rng.uniform(0.01, 0.25, size=(vocab, n_groups)).astype(np.float16)
        for v in range(vocab):
            base = v * row_stride
            emb[base:base + dim] = q_rows[v].tobytes()
            emb[base + dim:base + row_stride] = scales[v].tobytes()

        mem = sass_emu.Memory()
        emb_va = mem.alloc(len(emb))
        mem.write(emb_va, bytes(emb))
        out_va = mem.alloc(dim * 4)
        mem.put(out_va, np.full(dim, -999.0, dtype=np.float32))
        state_va = mem.alloc(16)
        mem.put(state_va, np.array([tok_id, 0, 0, 0], dtype=np.uint32))

        params = struct.pack("<QQQII", emb_va, out_va, state_va, dim, row_stride)
        self.kernels.launch("k_embed_dequant", ((dim + 255) // 256, 1, 1), 256, params, mem)
        got = mem.get(out_va, np.float32, dim)
        ref = q_rows[tok_id].astype(np.float32) * np.repeat(scales[tok_id].astype(np.float32), 32)
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)

    def test_k_swiglu_vec_matches_numpy(self):
        rng = np.random.default_rng(202)
        H = 300  # non-multiple of 256
        gate = rng.uniform(-4.0, 4.0, size=H).astype(np.float32)
        up = rng.uniform(-2.0, 2.0, size=H).astype(np.float32)

        mem = sass_emu.Memory()
        gate_va = mem.alloc(H * 4)
        up_va = mem.alloc(H * 4)
        mem.put(gate_va, gate)
        mem.put(up_va, up)

        params = struct.pack("<QQI", gate_va, up_va, H)
        self.kernels.launch("k_swiglu_vec", ((H + 255) // 256, 1, 1), 256, params, mem)
        got = mem.get(gate_va, np.float32, H)
        ref = (gate / (1.0 + np.exp(-gate))) * up
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

    def test_k_rmsnorm_matches_numpy(self):
        rng = np.random.default_rng(303)
        dim = 1024  # fast 1-pass path (8 warps, BAR.SYNC, SHFL.BFLY, MUFU.RSQ)
        eps = np.float32(1e-6)
        x = rng.normal(0.0, 1.5, size=dim).astype(np.float32)
        w = rng.uniform(0.5, 1.5, size=dim).astype(np.float32)

        mem = sass_emu.Memory()
        out_va = mem.alloc(dim * 4)
        in_va = mem.alloc(dim * 4)
        w_va = mem.alloc(dim * 4)
        mem.put(in_va, x)
        mem.put(w_va, w)
        mem.put(out_va, np.zeros(dim, dtype=np.float32))

        params = struct.pack("<QQQIff", out_va, in_va, w_va, dim, float(eps), float(1.0 / dim))
        self.kernels.launch("k_rmsnorm", (1, 1, 1), 256, params, mem)
        got = mem.get(out_va, np.float32, dim)
        ref = x * (1.0 / np.sqrt(np.mean(x * x) + eps)) * w
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

    def test_k_argmax_p1_matches_numpy(self):
        rng = np.random.default_rng(404)
        vocab = 4096
        logits = rng.normal(0.0, 3.0, size=vocab).astype(np.float32)
        logits[2719] = 42.5

        mem = sass_emu.Memory()
        logits_va = mem.alloc(vocab * 4)
        scratch_va = mem.alloc(512)
        mem.put(logits_va, logits)
        mem.put(scratch_va, np.zeros(128, dtype=np.uint32))

        params = struct.pack("<QQI", logits_va, scratch_va, vocab)
        self.kernels.launch("k_argmax_p1", (4, 1, 1), 256, params, mem)
        vals = mem.get(scratch_va, np.float32, 4)
        idxs = mem.get(scratch_va + 256, np.uint32, 4)
        best_block = int(np.argmax(vals))
        self.assertEqual(int(idxs[best_block]), 2719)
        self.assertAlmostEqual(float(vals[best_block]), 42.5, places=5)


if __name__ == "__main__":
    unittest.main()
