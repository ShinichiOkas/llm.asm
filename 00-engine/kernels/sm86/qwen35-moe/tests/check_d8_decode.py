"""A/B checks for the SM120 D8 decode cuts (kernels_sm120.asm, -DNO_D8_*).

uv run --with numpy --with gguf python3 tests/check_d8_decode.py build/kernels.o Qwen3.5-35B-A3B-Q4_K_M.gguf [check ...]

build/kernels.o is the -DSASS_SM120 build with every D8 cut on. Each check runs the D8
kernel and the kernels it replaces (all from the same object) in tests/sass_emu.py on
real 35B tensors and seeded inputs; every output word must match bit for bit:
  router  Cut 1  k_router_norm_bf16_c130 (130 CTAs, CTA 129 publishes) vs k_router_norm_bf16
                 (129 CTAs): sx_norm, imma_q, imma_sc, sroute + ssroute
  down    Cut 1  k_moe_down_q5k_q8_shared_2w_ef vs k_moe_down_q5k_q8_shared_2w: y, all rows
  delta   Cut 2  k_delta128_conv4_smem_norm (1024 CTAs in a shuffled order) vs
                 k_delta128_conv4_smem + k_rmsnorm_swiglu_heads_q8_1_cs: out, state, conv
                 history, snorm, imma_q, imma_sc; the 48 counters end at zero
  attn    Cut 3  k_attn_gate_256_half_q8_1_qk vs k_qk_norm_rope_kv_half + k_attn_gate_256_half_q8_1
                 at pos 0..7, 100, 511, 1023 (writer CTAs last, cache row pos poisoned):
                 snorm, imma_q, imma_sc, the whole K / V cache
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sass_emu_dec import Args, Memory, Program, launch  # noqa: E402
import check_d3_decode as d3  # noqa: E402
from check_d3_decode import planar_q8, same  # noqa: E402

f32 = np.float32


def tensor(name):
    return np.asarray(d3.GGUF[name].data)


def shuffled(rng, ctas):
    ctas = list(ctas)
    rng.shuffle(ctas)
    return ctas


# ---------------------------------------------------------------- Cut 1: router on 130 CTAs, .EF MoE down
def check_router(prog, rng):
    from check_d4_decode import bf16
    for L in (0, 39):
        w = tensor(f'blk.{L}.ffn_gate_inp.weight').astype(f32).reshape(256, 2048)
        ws = tensor(f'blk.{L}.ffn_gate_inp_shexp.weight').astype(f32).reshape(1, 2048)
        nw = tensor(f'blk.{L}.post_attention_norm.weight').astype(f32).reshape(2048)
        for scale in (0.7, 30.0):
            sx = (rng.standard_normal(2048) * scale).astype(f32)
            sx[rng.integers(0, 2048, 8)] *= 40.0
            res = {}
            for name, grid in (('k_router_norm_bf16', 129), ('k_router_norm_bf16_c130', 130)):
                mem = Memory()
                sx_va, nw_va = mem.alloc(sx), mem.alloc(nw)
                b16, s16 = mem.alloc(bf16(w)), mem.alloc(bf16(ws))
                xn = mem.alloc(np.full(2048, 3.0, f32))
                iq, isc = mem.alloc(np.full(2048, 0x55, np.uint8)), mem.alloc(np.full(128, 5.0, f32))
                sr = mem.alloc(np.full(257, 7.0, f32))
                a = (Args().u64(0x00, b16).u64(0x08, xn).u64(0x10, sr).u32(0x18, 256).u32(0x1c, 2048).u32(0x20, 8192)
                     .u64(0x28, s16).u64(0x30, sr + 256 * 4).u64(0x50, sx_va).u64(0x58, nw_va).f32(0x60, 1e-6)
                     .f32(0x64, 1.0 / 2048).u64(0x68, iq).u64(0x70, isc))
                launch(prog, mem, name, a.b, (grid, 1, 1), 256, 0x400,
                       ctas=shuffled(rng, [(x, 0, 0) for x in range(grid)]))
                res[name] = np.concatenate([mem.arr(xn, f32, 2048), mem.arr(iq, np.uint8, 2048).view(f32),
                                            mem.arr(isc, f32, 128), mem.arr(sr, f32, 257)])
            ref = res['k_router_norm_bf16']
            assert not np.any(ref[:2048] == 3.0) and not np.any(ref[-257:] == 7.0), 'reference left outputs unwritten'
            same(f'router blk.{L} (x{scale}) k_router_norm_bf16_c130 vs k_router_norm_bf16 '
                 f'(sx_norm, imma_q, imma_sc, sroute + ssroute)', res['k_router_norm_bf16_c130'], ref)


def down_inputs(mem, rng, L, outliers=True):
    """Device inputs of the MoE down for layer L: Args without y (0x10), the y start."""
    from check_d7_decode import q8_1_rows
    w_va = mem.alloc(tensor(f'blk.{L}.ffn_down_exps.weight'))
    sd_va = mem.alloc(planar_q8(tensor(f'blk.{L}.ffn_down_shexp.weight')))
    x = (rng.standard_normal((8, 512)) * 0.3).astype(f32)
    if outliers:
        x[rng.integers(0, 8, 6), rng.integers(0, 512, 6)] *= 25.0
    x[5, 64:96] = 0.0
    q, ds = q8_1_rows(x)
    sids = rng.choice(256, 8, replace=False).astype(np.uint32)
    sids[6] = 255
    p = rng.random(8).astype(f32)
    p /= p.sum()
    a = (Args().u64(0x00, w_va).u64(0x08, mem.alloc(q)).u64(0x18, mem.alloc(sids)).u64(0x20, mem.alloc(p))
         .u32(0x28, 2048).u32(0x2c, 512).u32(0x30, 352).u32(0x34, 8)
         .u64(0x40, mem.alloc((rng.standard_normal(512) * 0.3).astype(f32))).u64(0x48, sd_va)
         .u64(0x50, mem.alloc(np.array([rng.standard_normal()], f32))).u32(0x58, 544).u64(0x60, mem.alloc(ds)))
    return a, rng.standard_normal(2048).astype(f32)


def check_down(prog, rng):
    for L, outliers in ((0, True), (39, False)):
        mem = Memory()
        a, y0 = down_inputs(mem, rng, L, outliers)
        outs = {}
        for name in ('k_moe_down_q5k_q8_shared_2w', 'k_moe_down_q5k_q8_shared_2w_ef'):
            y = mem.alloc(y0)
            a.u64(0x10, y)
            launch(prog, mem, name, a.b, (1024, 1, 1), 128, 0x800, ctas=shuffled(rng, [(c, 0, 0) for c in range(1024)]))
            outs[name] = mem.arr(y, f32, 2048).copy()
        ref = outs['k_moe_down_q5k_q8_shared_2w']
        assert np.all(ref != y0), 'reference left rows unwritten'
        same(f'down blk.{L} k_moe_down_q5k_q8_shared_2w_ef vs k_moe_down_q5k_q8_shared_2w (all 2048 rows)',
             outs['k_moe_down_q5k_q8_shared_2w_ef'], ref)


# ---------------------------------------------------------------- Cut 2: head norm in the delta step
def check_delta(prog, rng):
    for L in (0, 38):
        taps = tensor(f'blk.{L}.ssm_conv1d.weight').astype(f32).reshape(8192, 4)
        acoef = tensor(f'blk.{L}.ssm_a').astype(f32).reshape(32)
        dt = tensor(f'blk.{L}.ssm_dt.bias').astype(f32).reshape(32)
        snw = tensor(f'blk.{L}.ssm_norm.weight').astype(f32).reshape(128)
        sqkv = (rng.standard_normal(8192) * 0.8).astype(f32)
        hist0 = (rng.standard_normal(8192 * 3) * 0.5).astype(f32)
        state0 = (rng.standard_normal(4096 * 128) * 0.05).astype(f32)
        sa = rng.standard_normal(32).astype(f32)
        sb = rng.standard_normal(32).astype(f32)
        sz = (rng.standard_normal(4096) * 1.5).astype(f32)
        eps = f32(1e-6)
        res = {}
        for fused in (False, True):
            mem = Memory()
            x_va, t_va, h_va = mem.alloc(sqkv), mem.alloc(taps), mem.alloc(hist0)
            sa_va, sb_va, a_va, dt_va = mem.alloc(sa), mem.alloc(sb), mem.alloc(acoef), mem.alloc(dt)
            st_va, out_va = mem.alloc(state0), mem.alloc(np.full(4096, 3.0, f32))
            snw_va, sz_va, sn_va = mem.alloc(snw), mem.alloc(sz), mem.alloc(np.full(4096, 3.0, f32))
            xq_va, xds_va = mem.alloc(np.full(4096, 0x55, np.uint8)), mem.alloc(np.full(256, 5.0, f32))
            ctr = mem.alloc(np.zeros(64, np.uint32))
            a = (Args().u64(0x00, x_va).u64(0x08, t_va).u64(0x10, h_va).u64(0x18, sa_va).u64(0x20, sb_va)
                 .u64(0x28, a_va).u64(0x30, dt_va).u64(0x38, st_va).u64(0x40, out_va).u32(0x48, 16).f32(0x4c, eps))
            ctas = shuffled(rng, [(c, 0, 0) for c in range(1024)])
            if fused:
                a.u64(0x50, snw_va).u64(0x58, sz_va).u64(0x60, sn_va).u64(0x68, xq_va).u64(0x70, xds_va).u64(0x78, ctr)
                launch(prog, mem, 'k_delta128_conv4_smem_norm', a.b, (1024, 1, 1), 128, 0x800, ctas=ctas)
                assert not np.any(mem.arr(ctr, np.uint32, 64)), f'counters left at {mem.arr(ctr, np.uint32, 64)}'
            else:
                launch(prog, mem, 'k_delta128_conv4_smem', a.b, (1024, 1, 1), 128, 0x400, ctas=ctas)
                b = (Args().u64(0x00, out_va).u64(0x08, snw_va).u64(0x10, sz_va).u64(0x18, sn_va).u32(0x20, 4096)
                     .f32(0x24, eps).u64(0x28, xq_va).u64(0x30, xds_va).u64(0x38, x_va).u64(0x40, h_va))
                launch(prog, mem, 'k_rmsnorm_swiglu_heads_q8_1_cs', b.b, (32, 1, 1), 128, 0x400)
            res[fused] = dict(out=mem.arr(out_va, f32, 4096).copy(), state=mem.arr(st_va, f32, 4096 * 128).copy(),
                              hist=mem.arr(h_va, f32, 8192 * 3).copy(), snorm=mem.arr(sn_va, f32, 4096).copy(),
                              imma_q=mem.arr(xq_va, np.uint8, 4096).view(f32).copy(),
                              imma_sc=mem.arr(xds_va, f32, 256).copy())
        r, d = res[False], res[True]
        assert not np.any(r['out'] == 3.0) and not np.any(r['snorm'] == 3.0), 'reference left outputs unwritten'
        assert not np.array_equal(r['hist'], hist0), 'reference left the history unshifted'
        for k in r:
            same(f'delta+headnorm blk.{L} {k}', d[k], r[k])


# ---------------------------------------------------------------- Cut 3: q/k norm + RoPE + KV store in attention
def check_attn(prog, rng):
    L = 3
    qn = tensor(f'blk.{L}.attn_q_norm.weight').astype(f32).reshape(256)
    kn = tensor(f'blk.{L}.attn_k_norm.weight').astype(f32).reshape(256)
    nhead, nkv, hd, rd, maxseq = 16, 2, 256, 64, 1024
    for pos in (0, 1, 2, 3, 4, 5, 7, 100, 511, 1023):
        sqkv = (rng.standard_normal(nhead * 512) * 2.0).astype(f32)
        sk = (rng.standard_normal(nkv * 256) * 2.0).astype(f32)
        sv = (rng.standard_normal(nkv * 256) * 1.5).astype(f32)
        ang = pos * (1e6 ** (-np.arange(rd // 2) * 2.0 / rd))
        rope = np.zeros(1024, f32)
        rope[:rd // 2], rope[rd // 2:rd] = np.cos(ang), np.sin(ang)
        cache = [(rng.standard_normal((maxseq, nkv, 256)) * 1.0).astype(np.float16) for _ in range(2)]
        for c in cache:
            c[pos] = np.float16(-77.0)                       # row pos: must be written, never read
        state = np.array([5, pos, 1, 0], np.uint32)
        eps = f32(1e-6)
        res = {}
        for fused in (False, True):
            mem = Memory()
            x_va, k_va, v_va = mem.alloc(sqkv), mem.alloc(sk), mem.alloc(sv)
            kc, vc = mem.alloc(cache[0]), mem.alloc(cache[1])
            qn_va, kn_va, rope_va, st_va = mem.alloc(qn), mem.alloc(kn), mem.alloc(rope), mem.alloc(state)
            sq = mem.alloc(np.full(nhead * 256, 9.0, f32))
            sn = mem.alloc(np.full(nhead * 256, 3.0, f32))
            xq, xds = mem.alloc(np.full(4096, 0x55, np.uint8)), mem.alloc(np.full(256, 5.0, f32))
            a = (Args().u64(0x00, sq).u64(0x08, kc).u64(0x10, vc).u64(0x18, x_va).u64(0x20, sn).u64(0x28, st_va)
                 .u32(0x30, nhead).u32(0x34, nkv).u32(0x38, 3).f32(0x3c, 1.0 / 16).u64(0x40, xq).u64(0x48, xds))
            if fused:
                a.u64(0x50, k_va).u64(0x58, v_va).u64(0x60, qn_va).u64(0x68, kn_va).u64(0x70, rope_va).f32(0x78, eps)
                a.f32(0x7c, f32(1.0) / f32(256)).u32(0x80, rd // 2).u32(0x84, 7)
                order = [c for c in range(nhead) if c & 7] + [0, 8]
                launch(prog, mem, 'k_attn_gate_256_half_q8_1_qk', a.b, (nhead, 1, 1), 128, 0x2000,
                       ctas=[(c, 0, 0) for c in order])
            else:
                b = (Args().u64(0x00, x_va).u64(0x08, k_va).u64(0x10, v_va).u64(0x18, sq).u64(0x20, kc).u64(0x28, vc)
                     .u64(0x30, qn_va).u64(0x38, kn_va).u64(0x40, rope_va).u64(0x48, st_va).u32(0x50, nhead)
                     .u32(0x54, nkv).u32(0x58, hd).u32(0x5c, rd).f32(0x60, eps).f32(0x64, f32(1.0) / f32(256)))
                launch(prog, mem, 'k_qk_norm_rope_kv_half', b.b, (nhead + 2 * nkv, 1, 1), 128, 0x400)
                launch(prog, mem, 'k_attn_gate_256_half_q8_1', a.b, (nhead, 1, 1), 128, 0x1400)
            res[fused] = dict(snorm=mem.arr(sn, f32, nhead * 256).copy(),
                              imma_q=mem.arr(xq, np.uint8, 4096).view(f32).copy(),
                              imma_sc=mem.arr(xds, f32, 256).copy(),
                              kcache=mem.arr(kc, np.uint32, maxseq * nkv * 128).view(f32).copy(),
                              vcache=mem.arr(vc, np.uint32, maxseq * nkv * 128).view(f32).copy())
        r, d = res[False], res[True]
        assert not np.any(r['snorm'] == 3.0), 'reference left snorm unwritten'
        assert not np.array_equal(r['kcache'], cache[0].view(np.uint32).view(f32).reshape(-1)), 'reference left K row'
        for k in r:
            same(f'attn+qknorm pos {pos} {k}', d[k], r[k])


CHECKS = {'router': check_router, 'down': check_down, 'delta': check_delta, 'attn': check_attn}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    import gguf
    prog = Program(sys.argv[1])
    d3.GGUF = {t.name: t for t in gguf.GGUFReader(sys.argv[2]).tensors}
    rng = np.random.default_rng(20261210)
    for name in (sys.argv[3:] or list(CHECKS)):
        CHECKS[name](prog, rng)
    print('all requested D8 checks passed')


if __name__ == '__main__':
    main()
