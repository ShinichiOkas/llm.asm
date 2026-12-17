"""A/B checks for the SM120 D6 decode cuts (kernels_sm120.asm, -DNO_D6_*).

uv run --with numpy --with gguf python3 tests/check_d6_decode.py base.o d6.o Qwen3.5-35B-A3B-Q4_K_M.gguf [check ...]

base.o is a -DSASS_SM120 build with every -DNO_D6_* flag (or the parent commit), d6.o
the build under test. D6 edits kernels in place (L2 policies, 256-bit loads, the
router's single release fence), so each check runs the same kernel name from both
objects in tests/sass_emu.py on the same inputs; every output word must match bit for
bit. The emulator also rejects a desc[URn] load or store whose URn:URn+1 do not hold an
L2 policy and a misaligned 256-bit load. check_d4_decode.py and check_d5_decode.py
cover the other edited kernels against their untouched reference kernels.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sass_emu_dec import Args, Memory, Program, launch  # noqa: E402
import check_d3_decode as d3  # noqa: E402
from check_d3_decode import same  # noqa: E402

f32 = np.float32


def tensor(name):
    return np.asarray(d3.GGUF[name].data)


# ---------------------------------------------------------------- Cut 1: attention (KV cache L2::evict_last)
def check_attn(progs, rng):
    nhead, nkv, gqa_shift, hd = 16, 2, 3, 256
    for npos in (1, 37, 300):
        q = (rng.standard_normal(nhead * hd * 2) * 0.5).astype(f32)
        kc = (rng.standard_normal(512 * nkv * hd) * 0.5).astype(np.float16)    # cache capacity 512
        vc = (rng.standard_normal(512 * nkv * hd) * 0.5).astype(np.float16)
        gate = rng.standard_normal(nhead * hd * 4).astype(f32)
        state = np.array([0, npos, 0, 0], np.uint32)
        outs = []
        for prog in progs:
            mem = Memory()
            sq, k_va, v_va, g_va = mem.alloc(q), mem.alloc(kc), mem.alloc(vc), mem.alloc(gate)
            out, st = mem.alloc(np.full(nhead * hd, 3.0, f32)), mem.alloc(state)
            xq, xds = mem.alloc(np.zeros(nhead * hd, np.int8)), mem.alloc(np.zeros(nhead * hd // 8, f32))
            a = (Args().u64(0x00, sq).u64(0x08, k_va).u64(0x10, v_va).u64(0x18, g_va).u64(0x20, out)
                 .u64(0x28, st).u32(0x30, nhead).u32(0x34, nkv).u32(0x38, gqa_shift).f32(0x3c, 1.0 / 16)
                 .u64(0x40, xq).u64(0x48, xds))
            launch(prog, mem, 'k_attn_gate_256_half_q8_1', a.b, (nhead, 1, 1), 128, 0x1400)
            outs.append(np.concatenate([mem.arr(out, f32, nhead * hd), mem.arr(xq, np.int8, nhead * hd).view(f32),
                                        mem.arr(xds, f32, nhead * hd // 8)]))
        assert not np.any(outs[0][:nhead * hd] == 3.0), 'reference left outputs unwritten'
        same(f'k_attn_gate_256_half_q8_1 D6 vs base ({npos} positions: snorm, xq, xds)', outs[1], outs[0])


# ---------------------------------------------------------------- Cut 2: router rank fold, one release per CTA
def check_router(progs, rng):
    from check_d4_decode import bf16
    for L in (0, 39):
        w = tensor(f'blk.{L}.ffn_gate_inp.weight').astype(f32).reshape(256, 2048)
        ws = tensor(f'blk.{L}.ffn_gate_inp_shexp.weight').astype(f32).reshape(1, 2048)
        nw = tensor(f'blk.{L}.post_attention_norm.weight').astype(f32).reshape(2048)
        sx = (rng.standard_normal(2048) * 0.7).astype(f32)
        sx[rng.integers(0, 2048, 8)] *= 40.0
        for name in ('k_router_norm_bf16_rank', 'k_router_bf16_rank'):
            res = []
            for prog in progs:
                mem = Memory()
                sx_va, nw_va = mem.alloc(sx), mem.alloc(nw)
                b16, s16 = mem.alloc(bf16(w)), mem.alloc(bf16(ws))
                ctr = mem.alloc(np.zeros(16, np.uint32))
                xn = mem.alloc(np.zeros(2048, f32) if 'norm' in name else sx)
                iq, isc = mem.alloc(np.zeros(2048, np.int8)), mem.alloc(np.zeros(128, f32))
                sr = mem.alloc(np.full(257, 7.0, f32))
                ids, prob = mem.alloc(np.full(8, 0xdead, np.uint32)), mem.alloc(np.full(8, 9.0, f32))
                a = (Args().u64(0x00, b16).u64(0x08, xn).u64(0x10, sr).u32(0x18, 256).u32(0x1c, 2048).u32(0x20, 8192)
                     .u64(0x28, s16).u64(0x30, sr + 256 * 4).u64(0x38, ids).u64(0x40, prob).u64(0x48, ctr)
                     .u64(0x50, sx_va).u64(0x58, nw_va).f32(0x60, 1e-6).f32(0x64, 1.0 / 2048).u64(0x68, iq).u64(0x70, isc))
                launch(prog, mem, name, a.b, (129, 1, 1), 256, 0x800)
                assert mem.arr(ctr, np.uint32, 1)[0] == 0, 'counter did not reset'
                res.append(np.concatenate([mem.arr(xn, f32, 2048), mem.arr(iq, np.int8, 2048).view(f32),
                                           mem.arr(isc, f32, 128), mem.arr(sr, f32, 257),
                                           mem.arr(ids, np.uint32, 8).view(f32), mem.arr(prob, f32, 8)]))
            assert not np.any(res[0][-8:] == 9.0) and not np.any(res[0][-273:-16] == 7.0), 'reference wrote nothing'
            same(f'router blk.{L} {name} D6 vs base (sx_norm, imma_q/sc, sroute + ssroute, sids, sprob)',
                 res[1], res[0])


CHECKS = {'attn': check_attn, 'router': check_router}


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    import gguf
    progs = (Program(sys.argv[1]), Program(sys.argv[2]))
    d3.GGUF = {t.name: t for t in gguf.GGUFReader(sys.argv[3]).tensors}
    rng = np.random.default_rng(20261213)
    for name in (sys.argv[4:] or list(CHECKS)):
        CHECKS[name](progs, rng)
    print('all requested D6 checks passed')


if __name__ == '__main__':
    main()
