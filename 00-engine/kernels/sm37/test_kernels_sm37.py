"""Check the SM37 kernel pack and sass_sm37.inc against the SASS toolchain.

Run with `make test` in this directory, which builds the objects first.
- k_smoke must equal tools/sass-toolchain/hello_sm37.sass, which the
  toolchain's tests hold to CUDA 11.4 ptxas's bytes.
- The step 4b and 4c kernels must equal what CUDA 11.4 ptxas compiles from
  kernels_sm37.ptx, when PTXAS_SM37 names that ptxas.
- Each kernel of the pack runs on the SM37 emulator, and its results must
  equal the NumPy replicas of reference_sm37.py bit for bit (needs NumPy).
- test_sass_sm37.asm must equal test_sass_sm37.sass: every macro, with
  edge-case operands, labels, branches and alignment.
- Bad operands must stop NASM.
`make verify-sass TARGET=nvidia-gk210 NVDISASM=...` in 00-engine checks the
pack against CUDA 11.4 nvdisasm as well.
"""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent.parent / "tools" / "sass-toolchain"
BUILD = HERE / "build"
NASM = os.environ.get("NASM", "nasm")
sys.path.insert(0, str(TOOLS))

import kepler  # noqa: E402
from images import read_image  # noqa: E402

try:
    import numpy as np
    import kepler_emu as ke
    import reference_sm37 as ref
except ImportError:          # NumPy is missing: the emulator tests skip
    np = None

PTXAS = os.environ.get("PTXAS_SM37")
STEP_4B = ["k_embed_dequant", "k_rmsnorm", "k_matvec_q8_0", "k_argmax_p1", "k_argmax_p2"]
STEP_4C = ["k_matvec_swiglu_q8_0", "k_matvec_q8_0_4w", "k_fused_qk_rope_gqa"]
# Static shared memory of each kernel, in bytes: what the host passes at launch.
SHARED = {"k_rmsnorm": 36, "k_argmax_p1": 64, "k_matvec_q8_0_4w": 16,
          "k_fused_qk_rope_gqa": 9856}


def kernels(obj):
    """{name: bytes} for each k_* entry of a NASM object, in address order."""
    image = read_image(obj)
    bounds = [start for start, _ in image.entries] + [len(image.data)]
    return image, {name: image.data[bounds[i]:bounds[i + 1]]
                   for i, (_, name) in enumerate(image.entries)}


def without_padding(code):
    """A kernel's code without the NOP groups that K_ALIGN put after it."""
    nop_group = kepler.assemble("\n".join(["NOP | sched=0x00"] * 7))
    while code.endswith(nop_group) and len(code) > 64:
        code = code[:-64]
    return code


def assemble_with_nasm(body):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "t.asm"
        src.write_text(f'bits 64\n%include "sass_sm37.inc"\nsection .rodata align=256\n{body}\n')
        return subprocess.run([NASM, "-Werror", "-f", "elf64", f"-I{HERE}/", "-o",
                               Path(tmp) / "t.o", src], capture_output=True, text=True)


class KernelPackTests(unittest.TestCase):
    def test_smoke_kernel_matches_ptxas(self):
        _, ks = kernels(BUILD / "kernels_sm37.o")
        listing = (TOOLS / "hello_sm37.sass").read_text()
        self.assertEqual(without_padding(ks["k_smoke"]), kepler.assemble(listing))

    @unittest.skipUnless(PTXAS, "set PTXAS_SM37 to CUDA 11.4 ptxas to compare with it")
    @unittest.skipUnless(np, "NumPy is needed to read the cubin")
    def test_step_4b_4c_kernels_match_ptxas(self):
        _, ks = kernels(BUILD / "kernels_sm37.o")
        with tempfile.TemporaryDirectory() as tmp:
            cubin = Path(tmp) / "kernels_sm37.cubin"
            subprocess.run([PTXAS, "-arch=sm_37", HERE / "kernels_sm37.ptx", "-o", cubin],
                           check=True)
            compiled = ke.load_cubin(cubin.read_bytes())
        self.assertEqual(sorted(compiled), sorted(STEP_4B + STEP_4C))
        for name in STEP_4B + STEP_4C:
            with self.subTest(kernel=name):
                self.assertEqual(without_padding(ks[name]), compiled[name].code)
                self.assertEqual(SHARED.get(name, 0), compiled[name].shared)
                self.assertEqual(compiled[name].banks, {})

    def test_pack_layout(self):
        image, ks = kernels(BUILD / "kernels_sm37.o")
        self.assertTrue(ks)
        for start, name in image.entries:
            with self.subTest(kernel=name):
                self.assertEqual(start % 256, 0)
        ops = list(kepler.instructions(image.data))
        self.assertEqual(kepler.assemble("\n".join(op.text() for op in ops)), image.data)

    def test_macros_match_toolchain(self):
        image, ks = kernels(BUILD / "test_sass_sm37.o")
        self.assertEqual([s for s, _ in image.entries], [0, 0x100, 0x200, 0x300])
        listing = (HERE / "test_sass_sm37.sass").read_text()
        self.assertEqual(image.data, kepler.assemble(listing))

    def test_bad_operands_stop_the_build(self):
        good = "K_MOV_C0 R1, 0x44, 0x30\nK_END_KERNEL\nK_PACK_END"
        self.assertEqual(assemble_with_nasm(good).returncode, 0, assemble_with_nasm(good).stderr)
        for body in ["K_MOV_C0 R1, 0x42, 0x30",          # unaligned constant offset
                     "K_MOV_C0 R1, 0x8000, 0x30",        # beyond the signed 14-bit word index
                     "K_MOV_C0 256, 0x44, 0x30",         # no such register
                     "K_MOV_C0 R1, 0x44, 0x100",         # schedule byte
                     "K_EXIT 0x2e, 16",                  # guard
                     "K_ISCADD_CC_C0 R2, R0, 0x140, 32, 0x20",
                     "K_ISCADD_C0 R2, R0, 0x140, 32, 0x20",
                     "K_IMAD_I R0, R1, 0x80000, R2, 0x20",       # signed 20-bit immediate
                     "K_PRMT_I R0, R1, -0x80001, R2, 0x20",
                     "K_IADD32I R0, R1, 0x100000000, 0x20",      # 32-bit immediate
                     "K_LOP32I_AND R0, R1, -0x80000001, 0x20",
                     "K_SHF_L R0, RZ, 64, R1, 0x20",             # shift
                     "K_LDS R0, R1, 0x1000000, 0x20",            # 24-bit offset
                     "K_STS R1, -0x800001, R0, 0x20",
                     "K_TEXDEPBAR 64, 0x20",
                     "K_I2F_F32_S8 R0, R1, 4, 0x20",             # byte select
                     "K_SHFL_BFLY_I PT, R0, R1, 32, 0x1f, 0x20",  # lane
                     "K_SHFL_BFLY_I PT, R0, R1, 1, 0x2000, 0x20",
                     "K_SHFL_BFLY_I 8, R0, R1, 1, 0x1f, 0x20",   # predicate
                     "K_ISETP_NE_AND P0, 8, R0, RZ, PRED_PT, 0x20",
                     "K_ISETP_NE_AND P0, PT, R0, RZ, 16, 0x20",  # source predicate
                     "K_SEL R0, R1, R2, 16, 0x20",
                     "K_ISETP_NE_AND_C0 P0, PT, R0, 0x166, PRED_PT, 0x20",
                     "K_FFMA_R_C0 R0, R1, R2, 0x8000, 0x20",
                     "K_LDG_E_128_P R2, R4, 0x20",               # quad not 4-aligned
                     "K_LDG_E_128_T R252, R4, 0x20",             # quad past R254
                     "K_LDG_E_64_T R3, R4, 0x20",                # odd pair
                     "K_LDG_E_U16_P R0, R5, 0x20",               # odd address pair
                     "K_LD_E R0, R254, 0x0, 0x20",               # address pair reaches RZ
                     "K_ST_E R3, 0x0, R0, 0x20",
                     "K_ST_E_128 R2, 0x0, R6, 0x20",
                     "K_SSY .x, 0x20, PRED_P0\n.x:",             # SSY takes no guard
                     "K_FADD_I R0, R1, 0x3f800001, 0x20",        # low 12 bits of an FP immediate
                     "K_FADD_I R0, R1, 0x100000000, 0x20",       # not 32-bit
                     "K_FMNMX_I R0, R1, 0x42a00000, 16, 0x20",   # source predicate
                     "K_FMUL32I R0, R1, 0x100000000, 0x20",
                     "K_LDG_E_U16_T R0, R3, 0x20",               # odd address pair
                     "K_LDS_128 R2, R4, 0x0, 0x20",              # quad not 4-aligned
                     "K_LDS_128 R252, R4, 0x0, 0x20",            # quad reaches RZ
                     "K_SHL_I R0, R1, 0x80000, 0x20",            # signed 20-bit immediate
                     "K_IMUL_C0 R0, R1, 0x19e, 0x20",            # unaligned constant offset
                     "K_ICMP_EQ_C0 R0, R1, 0x8000, R2, 0x20",
                     "K_ISETP_GE_U32_AND_I P0, PT, R0, 0x80000, PRED_PT, 0x20",
                     "K_FMNMX R0, R1, R2, 16, 0x20",             # source predicate
                     "K_ST_E_64 R2, 0x0, R5, 0x20",              # odd value pair
                     "K_LD_E_128 R2, R4, 0x0, 0x20",             # quad not 4-aligned
                     "K_LDG_E_64_P R1, R4, 0x20",                # odd destination pair
                     "K_STS_64 R0, 0x0, R3, 0x20",               # odd value pair
                     "K_EXIT 0x2e\nK_PACK_END"]:         # group left open
            with self.subTest(body=body):
                if "K_PACK_END" not in body:
                    body += "\nK_END_KERNEL\nK_PACK_END"
                self.assertNotEqual(assemble_with_nasm(body).returncode, 0)



@unittest.skipUnless(np, "NumPy is needed to run the kernels on the emulator")
class KernelRunTests(unittest.TestCase):
    """The NASM pack's step 4b and 4c kernels on the SM37 emulator, against the NumPy
    replicas bit for bit, and against float64 within a tolerance."""

    @classmethod
    def setUpClass(cls):
        cls.image, _ = kernels(BUILD / "kernels_sm37.o")
        cls.entry = {name: start for start, name in cls.image.entries}

    def launch(self, name, grid, block, params, mem):
        ke.Emulator(mem).run(self.image.data, grid, block, params,
                             shared=SHARED.get(name, 0), entry=self.entry[name])

    def assertBits(self, got, want):
        np.testing.assert_array_equal(got.view(np.uint32), np.asarray(want, np.float32).view(np.uint32))

    def test_embed_dequant(self):
        rng = np.random.default_rng(1)
        for dim in (256, 288, 4096):
            with self.subTest(dim=dim):
                data, q, s = ref.q8_rows(rng, 5, dim + (-dim) % 32)
                mem = ke.Memory()
                emb, out = mem.put(data), mem.alloc(4 * dim)
                state = mem.put(np.array([3, 0, 0, 0], np.uint32))
                self.launch("k_embed_dequant", (-(-dim // 256),), (256,),
                            struct.pack("<QQQII", emb, out, state, dim, data.shape[1]), mem)
                self.assertBits(mem.get(out, np.float32, dim), ref.embed(q, s, 3, dim))

    def test_rmsnorm(self):
        rng = np.random.default_rng(2)
        for dim in (64, 1024, 2052, 4096):
            with self.subTest(dim=dim):
                x = rng.standard_normal(dim).astype(np.float32)
                w = rng.standard_normal(dim).astype(np.float32)
                eps, inv_dim = np.float32(1e-5), np.float32(1.0 / dim)
                mem = ke.Memory()
                px, pw, out = mem.put(x), mem.put(w), mem.alloc(4 * dim)
                self.launch("k_rmsnorm", (1,), (256,),
                            struct.pack("<QQQIff", out, px, pw, dim, eps, inv_dim), mem)
                got = mem.get(out, np.float32, dim)
                self.assertBits(got, ref.rmsnorm(x, w, eps, inv_dim))
                x64 = x.astype(np.float64)
                exact = x64 / np.sqrt((x64 ** 2).mean() + 1e-5) * w
                np.testing.assert_allclose(got, exact, rtol=1e-5, atol=1e-6)

    def test_matvec_q8_0(self):
        rng = np.random.default_rng(3)
        for rows, k, add_res in ((4, 256, 0), (13, 512, 1), (64, 2048, 0)):
            with self.subTest(rows=rows, k=k, add_res=add_res):
                data, q, s = ref.q8_rows(rng, rows, k)
                x = rng.standard_normal(k).astype(np.float32)
                y_old = rng.standard_normal(rows).astype(np.float32)
                mem = ke.Memory()
                pw, px, py = mem.put(data), mem.put(x), mem.put(y_old)
                self.launch("k_matvec_q8_0", (-(-rows // 4),), (128,),
                            struct.pack("<QQQIIII", py, pw, px, rows, k, data.shape[1], add_res), mem)
                got = mem.get(py, np.float32, rows)
                self.assertBits(got, ref.matvec(q, s, x, y_old if add_res else None))
                w64 = q.astype(np.float64) * np.repeat(s.astype(np.float64), 32, axis=1)
                exact = w64 @ x + (y_old if add_res else 0)
                np.testing.assert_allclose(got, exact, rtol=1e-4, atol=1e-4 * np.sqrt(k))

    def test_matvec_q8_0_zero_width(self):
        q = np.empty((1, 0), np.int8)
        scales = np.empty((1, 0), np.float16)
        x = np.empty(0, np.float32)
        for add_res in (0, 1):
            with self.subTest(add_res=add_res):
                out = np.array([-1.25, 3.25, -2.5], dtype=np.float32)
                mem = ke.Memory()
                py = mem.put(out)
                end = mem.alloc(0)
                # W and x have no readable bytes. Keep sentinels around y.
                self.launch("k_matvec_q8_0", (1,), (128,),
                            struct.pack("<QQQIIII", py + 4, end, end, 1, 0, 0, add_res), mem)
                expected = out.copy()
                expected[1:2] = ref.matvec(q, scales, x, out[1:2] if add_res else None)
                self.assertBits(mem.get(py, np.float32, len(out)), expected)

    def test_matvec_swiglu_q8_0(self):
        """Partial blocks, one to eight passes, and gate sums large enough
        that -g * log2(e) is clamped at both -80 and 80."""
        rng = np.random.default_rng(6)
        for rows, k, x_scale in ((4, 256, 1.0), (13, 512, 1.0), (30, 2048, 1.0), (64, 1024, 40.0)):
            with self.subTest(rows=rows, k=k, x_scale=x_scale):
                dg, qg, sg = ref.q8_rows(rng, rows, k)
                du, qu, su = ref.q8_rows(rng, rows, k)
                x = (rng.standard_normal(k) * x_scale).astype(np.float32)
                mem = ke.Memory()
                pg, pu, px = mem.put(dg), mem.put(du), mem.put(x)
                out = mem.put(np.full(rows + 4, 1234.5, np.float32))
                self.launch("k_matvec_swiglu_q8_0", (-(-rows // 4),), (128,),
                            struct.pack("<QQQIIIIQ", out, pg, px, rows, k, dg.shape[1],
                                        0xdeadbeef, pu), mem)
                got = mem.get(out, np.float32, rows + 4)
                np.testing.assert_array_equal(got[rows:], 1234.5)    # nothing past M
                got = got[:rows]
                self.assertBits(got, ref.matvec_swiglu(qg, sg, qu, su, x))
                deq = lambda q, s: q.astype(np.float64) * np.repeat(s.astype(np.float64), 32, axis=1)
                g, u = deq(qg, sg) @ x, deq(qu, su) @ x
                t = np.clip(-g * np.log2(np.e), -80, 80)
                exact = g / (1 + np.exp2(t)) * u
                if x_scale > 1:
                    self.assertTrue((g * np.log2(np.e) > 80).any() and (g * np.log2(np.e) < -80).any())
                # The gate sum's rounding error, carried through silu (slope
                # at most 1.1) and the multiply by u.
                tol = 1e-4 * np.abs(exact) + 1e-5 * np.sqrt(k) * x_scale * (1 + np.abs(u))
                self.assertTrue((np.abs(got - exact) <= tol).all(), np.abs(got - exact) / tol)

    def test_matvec_q8_0_4w(self):
        """One to eight passes of 1024 weights, add_res, and one-row grids."""
        rng = np.random.default_rng(7)
        for rows, k, add_res in ((1, 1024, 0), (5, 2048, 1), (16, 4096, 0), (3, 8192, 1)):
            with self.subTest(rows=rows, k=k, add_res=add_res):
                data, q, s = ref.q8_rows(rng, rows, k)
                x = rng.standard_normal(k).astype(np.float32)
                y_old = rng.standard_normal(rows + 1).astype(np.float32)
                mem = ke.Memory()
                pw, px, py = mem.put(data), mem.put(x), mem.put(y_old)
                self.launch("k_matvec_q8_0_4w", (rows,), (128,),
                            struct.pack("<QQQIIII", py, pw, px, rows, k, data.shape[1], add_res), mem)
                got = mem.get(py, np.float32, rows + 1)
                self.assertBits(got[rows:], y_old[rows:])           # nothing past M
                got = got[:rows]
                self.assertBits(got, ref.matvec_4w(q, s, x, y_old[:rows] if add_res else None))
                w64 = q.astype(np.float64) * np.repeat(s.astype(np.float64), 32, axis=1)
                exact = w64 @ x + (y_old[:rows] if add_res else 0)
                np.testing.assert_allclose(got, exact, rtol=1e-4, atol=1e-4 * np.sqrt(k))

    def test_matvec_q8_0_4w_zero_width(self):
        q = np.empty((1, 0), np.int8)
        scales = np.empty((1, 0), np.float16)
        x = np.empty(0, np.float32)
        for add_res in (0, 1):
            with self.subTest(add_res=add_res):
                out = np.array([-1.25, 3.25, -2.5], dtype=np.float32)
                mem = ke.Memory()
                py = mem.put(out)
                end = mem.alloc(0)
                # W and x have no readable bytes. Keep sentinels around y.
                self.launch("k_matvec_q8_0_4w", (1,), (128,),
                            struct.pack("<QQQIIII", py + 4, end, end, 1, 0, 0, add_res), mem)
                expected = out.copy()
                expected[1:2] = ref.matvec_4w(q, scales, x, out[1:2] if add_res else None)
                self.assertBits(mem.get(py, np.float32, len(out)), expected)

    def test_matvec_swiglu_q8_0_zero_width(self):
        q = np.empty((1, 0), np.int8)
        scales = np.empty((1, 0), np.float16)
        x = np.empty(0, np.float32)
        out = np.array([-1.25, 3.25, -2.5], dtype=np.float32)
        mem = ke.Memory()
        py = mem.put(out)
        end = mem.alloc(0)
        # Neither matrix nor x has readable bytes. Keep sentinels around out.
        self.launch("k_matvec_swiglu_q8_0", (1,), (128,),
                    struct.pack("<QQQIIIIQ", py + 4, end, end, 1, 0, 0, 0xdeadbeef, end), mem)
        expected = out.copy()
        expected[1:2] = ref.matvec_swiglu(q, scales, q, scales, x)
        self.assertBits(mem.get(py, np.float32, len(out)), expected)

    def fused_attention(self, n_heads, n_kv, max_seq, pos, has_norm, rng):
        """Run k_fused_qk_rope_gqa once; check it against the replica bit for
        bit, the KV cache it leaves, and attention in float64."""
        group = n_heads // n_kv
        recip = -(-65536 // group)
        f = lambda *shape: rng.standard_normal(shape).astype(np.float32)
        q, k, v = f(n_heads, 128), f(n_kv, 128), f(n_kv, 128)
        q_norm, k_norm = 1 + 0.1 * f(128), 1 + 0.1 * f(128)
        k_cache, v_cache = f(n_kv, max_seq, 128), f(n_kv, max_seq, 128)
        angle = np.arange(max_seq)[:, None] * 1e6 ** (-np.arange(64) / 64)
        cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
        scale, eps, inv = np.float32(128 ** -0.5), np.float32(1e-6), np.float32(1 / 128)
        mem = ke.Memory()
        out = mem.put(np.full((n_heads + 1) * 128, 77.0, np.float32))
        ptrs = [mem.put(a) for a in (q, k, v, q_norm, k_norm, k_cache, v_cache, cos, sin)]
        state = mem.put(np.array([0xdead, pos, 0xdead, 0xdead], np.uint32))
        self.launch("k_fused_qk_rope_gqa", (n_heads,), (512,),
                    struct.pack("<11QIIfffII", out, *ptrs, state, max_seq * 512, recip,
                                scale, eps, inv, group, has_norm), mem)
        got = mem.get(out, np.float32, (n_heads + 1) * 128).reshape(-1, 128)
        np.testing.assert_array_equal(got[n_heads], 77.0)           # nothing past the heads
        got = got[:n_heads]
        want, want_k, want_v = ref.fused_qk_rope_gqa(q, k, v, q_norm, k_norm, k_cache, v_cache,
                                                     cos, sin, pos, recip, group, scale, eps,
                                                     inv, has_norm)
        self.assertBits(got, want)
        self.assertBits(mem.get(ptrs[5], np.float32, k_cache.size).reshape(k_cache.shape), want_k)
        self.assertBits(mem.get(ptrs[6], np.float32, v_cache.size).reshape(v_cache.shape), want_v)
        np.testing.assert_array_equal(want_v[:, pos], v)            # the cache now holds V at pos
        # float64: norm, RoPE, softmax over the cache and the new K and V.
        def norm_rope(x, w):
            x = x.astype(np.float64)
            if has_norm:
                x = x / np.sqrt((x ** 2).mean() + 1e-6) * w
            c, s = cos[pos].astype(np.float64), sin[pos].astype(np.float64)
            return np.concatenate([x[:64] * c - x[64:] * s, x[64:] * c + x[:64] * s])
        for h in range(n_heads):
            g = h // group
            keys = np.vstack([k_cache[g, :pos], norm_rope(k[g], k_norm)])
            vals = np.vstack([v_cache[g, :pos], v[g]])
            score = keys @ norm_rope(q[h], q_norm) / np.sqrt(128)
            p = np.exp(score - score.max())
            np.testing.assert_allclose(got[h], p @ vals / p.sum(), rtol=1e-4, atol=1e-5)

    def test_fused_qk_rope_gqa(self):
        """pos 0 (only the new K and V), fewer positions than warps, several
        passes of the 16 warps, groups of 1, 2 and 4 heads, and no Q/K norm."""
        rng = np.random.default_rng(8)
        for n_heads, n_kv, max_seq, pos, has_norm in ((2, 1, 4, 0, 1), (4, 2, 16, 5, 1),
                                                      (4, 4, 48, 47, 1), (8, 2, 40, 33, 0)):
            with self.subTest(n_heads=n_heads, n_kv=n_kv, pos=pos, has_norm=has_norm):
                self.fused_attention(n_heads, n_kv, max_seq, pos, has_norm, rng)

    def argmax(self, logits):
        """Run both argmax kernels; check k_argmax_p1's block winners and
        return k_argmax_p2's index."""
        mem = ke.Memory()
        pl, scratch = mem.put(logits), mem.alloc(512)
        state = mem.put(np.full(4, 0xdead, np.uint32))
        self.launch("k_argmax_p1", (64,), (256,), struct.pack("<QQI", pl, scratch, len(logits)), mem)
        vals, idxs = ref.argmax_blocks(logits)
        self.assertBits(mem.get(scratch, np.float32, 64), vals)
        np.testing.assert_array_equal(mem.get(scratch + 256, np.uint32, 64), idxs)
        self.launch("k_argmax_p2", (1,), (32,), struct.pack("<QQ", scratch, state), mem)
        got = mem.get(state, np.uint32, 4)
        self.assertEqual(got[[0, 1, 3]].tolist(), [0xdead] * 3)   # nothing else written
        return int(got[2])

    def test_argmax(self):
        rng = np.random.default_rng(4)
        for vocab, case in ((32000, "random"), (1024, "NaN"), (256, "all -inf"),
                            (70000, "two passes")):
            with self.subTest(vocab=vocab, case=case):
                logits = rng.standard_normal(vocab).astype(np.float32)
                if case == "NaN":
                    logits[::3] = np.nan
                    logits[500] = 7.0
                elif case == "all -inf":
                    logits[:] = -np.inf
                self.assertEqual(self.argmax(logits), ref.argmax(logits))

    def test_argmax_ties(self):
        """Two equal largest logits, at each point where the kernels choose
        between them: the smaller index must win. Logit i is read by thread
        (i / 4) % 256 of block (i / 4) % 16384 / 256, in pass i / 65536;
        k_argmax_p2's lane l first takes blocks l and l + 32."""
        rng = np.random.default_rng(5)
        pairs = {"one load": (17, 18),
                 "one thread, two passes": (17, 65553),
                 "one warp": (17, 81),
                 "one block, two warps": (17, 900),
                 "blocks b and b + 32": (17, 32769),
                 "blocks b and b + 2": (17, 3000),
                 "the smaller index in block b + 32": (32769, 65553)}
        for case, (i, j) in pairs.items():
            with self.subTest(case=case):
                logits = rng.standard_normal(70000).astype(np.float32)
                logits[[i, j]] = 9.0
                self.assertEqual(self.argmax(logits), min(i, j))


if __name__ == "__main__":
    unittest.main(verbosity=2)
