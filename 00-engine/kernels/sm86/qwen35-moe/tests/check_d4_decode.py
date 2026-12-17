"""A/B checks for the SM120 D4 decode kernels (kernels_sm120.asm, -DNO_D4_*).

uv run --with numpy --with gguf python3 tests/check_d4_decode.py build/kernels.o Qwen3.5-35B-A3B-Q4_K_M.gguf [cut ...]

build/kernels.o must be the -DSASS_SM120 build. Each D4 kernel runs next to the kernel(s) it
replaces in tests/sass_emu.py on real 35B tensors and seeded inputs; every output word must
match bit for bit. tests/sm120_sched_check.py covers the schedule.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sass_emu_dec import Args, Memory, Program, launch  # noqa: E402
import check_d3_decode as d3  # noqa: E402
from check_d3_decode import planar_q8, q8_1_input, same  # noqa: E402

f32 = np.float32


def tensor(name):
    return np.asarray(d3.GGUF[name].data)


# ---------------------------------------------------------------- Cut 3: MoE down, 2 warps/row
def check_moe_down_2w(prog, rng):
    for L in (0, 39):
        mem = Memory()
        w_va = mem.alloc(tensor(f'blk.{L}.ffn_down_exps.weight'))
        sd_va = mem.alloc(planar_q8(tensor(f'blk.{L}.ffn_down_shexp.weight')))
        x = (rng.standard_normal((8, 512)) * 0.3).astype(f32)
        sids = rng.choice(256, 8, replace=False).astype(np.uint32)
        sids[5] = 255
        p = rng.random(8).astype(f32)
        p /= p.sum()
        x_va, ids_va, p_va = mem.alloc(x), mem.alloc(sids), mem.alloc(p)
        sg_va = mem.alloc((rng.standard_normal(512) * 0.3).astype(f32))
        ss_va = mem.alloc(np.array([rng.standard_normal()], f32))
        y0 = rng.standard_normal(2048).astype(f32)
        rows = [0, 1, 2, 3, 510, 511, 1020, 1021, 2044, 2045, 2046, 2047]
        outs = {}
        for name, grid, ctas, shm in (('k_moe_down_q5k_shared_accum', 512, sorted({r // 4 for r in rows}), 0x400),
                                      ('k_moe_down_q5k_shared_2w', 1024, sorted({r // 2 for r in rows}), 0x800)):
            y = mem.alloc(y0)
            a = (Args().u64(0x00, w_va).u64(0x08, x_va).u64(0x10, y).u64(0x18, ids_va).u64(0x20, p_va)
                 .u32(0x28, 2048).u32(0x2c, 512).u32(0x30, 352).u32(0x34, 8)
                 .u64(0x40, sg_va).u64(0x48, sd_va).u64(0x50, ss_va).u32(0x58, 544))
            launch(prog, mem, name, a.b, (grid, 1, 1), 128, shm, ctas=[(c, 0, 0) for c in ctas])
            outs[name] = mem.arr(y, f32, 2048)[rows].copy()
        assert not np.array_equal(outs['k_moe_down_q5k_shared_accum'], y0[rows]), 'reference kernel wrote nothing'
        same(f'moe down blk.{L} k_moe_down_q5k_shared_2w vs _accum (rows {rows})',
             outs['k_moe_down_q5k_shared_2w'], outs['k_moe_down_q5k_shared_accum'])


# ---------------------------------------------------------------- Cut 1: norm + BF16 router + rank
def bf16(w):
    w = np.ascontiguousarray(w, f32).reshape(-1)
    assert not (w.view(np.uint32) & 0xffff).any(), 'router weights must be exact in BF16'
    return (w.view(np.uint32) >> 16).astype(np.uint16)


def router_case(prog, w, ws, sx, nw, x_norm_given=None, label=''):
    """Fused kernels vs k_norm_quant256 -> k_router_bf16_gemv2048 -> k_router_rank256."""
    eps, inv_dim = f32(1e-6), f32(1.0 / 2048)
    mem = Memory()
    if sx is None:
        sx = nw = np.zeros(2048, f32)
    sx_va, nw_va = mem.alloc(sx), mem.alloc(nw)
    b16, s16 = mem.alloc(bf16(w)), mem.alloc(bf16(ws))
    ctr = mem.alloc(np.zeros(16, np.uint32))
    res = {}
    for name in ('ref', 'k_router_norm_bf16_rank', 'k_router_bf16_rank', 'k_router_norm_bf16'):
        norm = name in ('ref', 'k_router_norm_bf16_rank', 'k_router_norm_bf16')
        if x_norm_given is not None and norm:
            continue
        xin = x_norm_given if x_norm_given is not None else (res['ref'][0] if not norm else np.zeros(2048, f32))
        xn = mem.alloc(xin)
        iq, isc = mem.alloc(np.zeros(2048, np.int8)), mem.alloc(np.zeros(128, f32))
        sr = mem.alloc(np.full(257, 7.0, f32))
        ids, prob = mem.alloc(np.full(8, 0xdead, np.uint32)), mem.alloc(np.full(8, 9.0, f32))
        base = (Args().u64(0x00, b16).u64(0x08, xn).u64(0x10, sr).u32(0x18, 256).u32(0x1c, 2048).u32(0x20, 8192)
                .u64(0x28, s16).u64(0x30, sr + 256 * 4))
        if name == 'ref' or (x_norm_given is not None and name == 'k_router_bf16_rank' and 'ref' not in res):
            if x_norm_given is None:
                a = (Args().u64(0x00, sx_va).u64(0x08, nw_va).u64(0x10, xn).u32(0x18, 2048).f32(0x1c, eps)
                     .f32(0x20, inv_dim).u64(0x28, iq).u64(0x30, isc))
                launch(prog, mem, 'k_norm_quant256', a.b, (1, 1, 1), 256)
            launch(prog, mem, 'k_router_bf16_gemv2048', base.b, (129, 1, 1), 256)
            a = (Args().u64(0x00, sr).u64(0x08, ids).u64(0x10, prob).u32(0x18, 256).u32(0x1c, 8).f32(0x20, 1.0))
            launch(prog, mem, 'k_router_rank256', a.b, (32, 1, 1), 256)
            res['ref'] = (mem.arr(xn, f32, 2048).copy(), mem.arr(iq, np.int8, 2048).copy(), mem.arr(isc, f32, 128).copy(),
                          mem.arr(sr, f32, 257).copy(), mem.arr(ids, np.uint32, 8).copy(), mem.arr(prob, f32, 8).copy())
            if name == 'ref':
                continue
            xn = mem.alloc(x_norm_given)
            iq, isc = mem.alloc(np.zeros(2048, np.int8)), mem.alloc(np.zeros(128, f32))
            sr = mem.alloc(np.full(257, 7.0, f32))
            ids, prob = mem.alloc(np.full(8, 0xdead, np.uint32)), mem.alloc(np.full(8, 9.0, f32))
            base = (Args().u64(0x00, b16).u64(0x08, xn).u64(0x10, sr).u32(0x18, 256).u32(0x1c, 2048).u32(0x20, 8192)
                    .u64(0x28, s16).u64(0x30, sr + 256 * 4))
        a = Args(); a.b[:] = base.b
        a.u64(0x38, ids).u64(0x40, prob).u64(0x48, ctr)
        if norm:
            a.u64(0x50, sx_va).u64(0x58, nw_va).f32(0x60, eps).f32(0x64, inv_dim).u64(0x68, iq).u64(0x70, isc)
        launch(prog, mem, name, a.b, (129, 1, 1), 256, 0x800)
        assert mem.arr(ctr, np.uint32, 1)[0] == 0, 'counter did not reset'
        res[name] = (mem.arr(xn, f32, 2048).copy(), mem.arr(iq, np.int8, 2048).copy(), mem.arr(isc, f32, 128).copy(),
                     mem.arr(sr, f32, 257).copy(), mem.arr(ids, np.uint32, 8).copy(), mem.arr(prob, f32, 8).copy())
    ref = res['ref']
    for name, r in res.items():
        if name == 'ref':
            continue
        norm = name != 'k_router_bf16_rank'
        if norm:
            same(f'{label} {name} sx_norm', r[0], ref[0])
            assert np.array_equal(r[1], ref[1]), f'{name} imma_q differs'
            same(f'{label} {name} imma_sc (d, s)', r[2], ref[2])
        same(f'{label} {name} sroute + ssroute', r[3], ref[3])
        if name != 'k_router_norm_bf16':
            assert np.array_equal(r[4], ref[4]), f'{name} sids {r[4]} vs {ref[4]}'
            same(f'{label} {name} sids {list(r[4])} + sprob', r[5], ref[5])
    return ref


def check_router(prog, rng):
    for L in (0, 39):
        w = tensor(f'blk.{L}.ffn_gate_inp.weight').astype(f32).reshape(256, 2048)
        ws = tensor(f'blk.{L}.ffn_gate_inp_shexp.weight').astype(f32).reshape(1, 2048)
        nw = tensor(f'blk.{L}.post_attention_norm.weight').astype(f32).reshape(2048)
        sx = (rng.standard_normal(2048) * 0.7).astype(f32)
        sx[rng.integers(0, 2048, 8)] *= 40.0
        router_case(prog, w, ws, sx, nw, label=f'blk.{L}')
    # Ties and signed zeros through the rank: duplicate rows, +0 / -0 logits in the top 8.
    w = tensor('blk.0.ffn_gate_inp.weight').astype(f32).reshape(256, 2048)
    ws = tensor('blk.0.ffn_gate_inp_shexp.weight').astype(f32).reshape(1, 2048)
    for case in range(3):
        wt = np.abs(w) * f32(1.0)
        x = -(np.abs(rng.standard_normal(2048)).astype(f32) + f32(0.01))     # every positive row -> negative logit
        hot = rng.choice(256, 12, replace=False)
        wt[hot[0]] = 0.0                                                  # 0 * negative x = -0 terms -> -0 logit
        wt[hot[1]] = -0.0                                                 # -0 * negative = +0 -> +0 logit
        wt[hot[2]] = wt[hot[3]] * f32(0.001)
        wt[hot[4]] = wt[hot[2]]                                           # tie with hot[2]
        wt[hot[5]] = wt[hot[2]]                                           # triple tie
        if case == 1:
            wt[hot[6]] = 0.0                                              # second -0
        if case == 2:
            wt[hot[7]] = -0.0
            wt[hot[8]] = wt[hot[2]] * f32(0.5)
        wt = (wt.view(np.uint32) & 0xffff0000).view(f32)
        ref = router_case(prog, wt, ws, None, None, x_norm_given=x, label=f'ties case {case}')
        print(f'     ties case {case}: top-8 ids {list(ref[4])} logits {list(ref[5])}')


# ---------------------------------------------------------------- Cut 4: Q8 GEMVs with L1 X
def check_q8_l1(prog, rng):
    gemv_args = d3.gemv_args
    w = planar_q8(tensor('blk.0.attn_qkv.weight')[:64])
    xq, xsc = q8_1_input(rng, 2048)
    for flags in (0, 1, 2, 3):
        mem = Memory()
        w_va, xq_va, xsc_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xsc)
        y0 = rng.standard_normal(64).astype(f32)
        ya, yb = mem.alloc(y0), mem.alloc(y0)
        sc = mem.alloc(np.array([0.37], f32))
        for name, y in (('k_gemv_q8_dp4a', ya), ('k_gemv_q8_dp4a_k2048_l1', yb)):
            launch(prog, mem, name, gemv_args(w_va, y, 64, 2048, 2176, flags, sc, xq_va, xsc_va).b, (16, 1, 1), 128)
        same(f'k2048_l1 single matrix flags={flags} (attn_qkv rows 0..63)', mem.arr(yb, f32, 64), mem.arr(ya, f32, 64))
    names = ['blk.0.attn_qkv.weight', 'blk.0.attn_gate.weight', 'blk.0.ssm_alpha.weight', 'blk.0.ssm_beta.weight']
    mem = Memory()
    ws = [mem.alloc(planar_q8(tensor(n)[:16])) for n in names]
    xq_va, xsc_va = mem.alloc(xq), mem.alloc(xsc)
    outs = {}
    for name in ('k_gemv_q8_dp4a', 'k_gemv_q8_dp4a_k2048_l1'):
        ys = [mem.alloc(np.zeros(16, f32)) for _ in range(4)]
        a = gemv_args(ws[0], ys[0], 16, 2048, 2176, 4, 0, xq_va, xsc_va)
        a.u64(0x30, ws[1]).u64(0x38, ys[1]).u32(0x40, 32).u32(0x44, 62)
        a.u64(0x48, ws[2]).u64(0x50, ys[2]).u32(0x58, 48).u64(0x60, ws[3]).u64(0x68, ys[3])
        launch(prog, mem, name, a.b, (16, 1, 1), 128)
        outs[name] = np.concatenate([mem.arr(y, f32, 16) for y in ys])
    same('k2048_l1 multi_proj (qkv/gate/alpha/beta, total_M = 62)', outs['k_gemv_q8_dp4a_k2048_l1'], outs['k_gemv_q8_dp4a'])
    mem = Memory()
    w_va, xq_va, xsc_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xsc)
    outs = {}
    for name in ('k_gemv_q8_dp4a', 'k_gemv_q8_dp4a_k2048_l1'):
        y = mem.alloc(np.full(64, 7.0, f32))
        launch(prog, mem, name, gemv_args(w_va, y, 62, 2048, 2176, 0, 0, xq_va, xsc_va).b, (16, 1, 1), 128)
        outs[name] = mem.arr(y, f32, 64)
    same('k2048_l1 M = 62 (rows 62/63 untouched)', outs['k_gemv_q8_dp4a_k2048_l1'], outs['k_gemv_q8_dp4a'])
    for tname in ('blk.0.ssm_out.weight', 'blk.3.attn_output.weight'):
        rows = np.r_[0:24, 2040:2048]
        w = planar_q8(tensor(tname)[rows])
        xq, xsc = q8_1_input(rng, 4096)
        for flags in (1, 0, 2, 3):
            mem = Memory()
            w_va, xq_va, xsc_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xsc)
            y0 = rng.standard_normal(32).astype(f32)
            sc = mem.alloc(np.array([-0.81], f32))
            outs = {}
            for name, grid, block in (('k_gemv_q8_dp4a', 8, 128), ('k_gemv_q8_dp4a_k4096_l1', 16, 64)):
                y = mem.alloc(y0)
                launch(prog, mem, name, gemv_args(w_va, y, 32, 4096, 4352, flags, sc, xq_va, xsc_va).b, (grid, 1, 1), block)
                outs[name] = mem.arr(y, f32, 32)
            same(f'k4096_l1 vs k_gemv_q8_dp4a ({tname.split(".")[2]}, flags={flags})',
                 outs['k_gemv_q8_dp4a_k4096_l1'], outs['k_gemv_q8_dp4a'])


# ---------------------------------------------------------------- Cut 5: MoE gate/up, two slots, X from L1
def check_moe_gu(prog, rng):
    for L in (0, 39):
        mem = Memory()
        g_va = mem.alloc(tensor(f'blk.{L}.ffn_gate_exps.weight'))
        u_va = mem.alloc(tensor(f'blk.{L}.ffn_up_exps.weight'))
        sg_w = mem.alloc(planar_q8(tensor(f'blk.{L}.ffn_gate_shexp.weight')))
        su_w = mem.alloc(planar_q8(tensor(f'blk.{L}.ffn_up_shexp.weight')))
        xq, xds = q8_1_input(rng, 2048)
        xq_va, xds_va = mem.alloc(xq), mem.alloc(xds)
        sids = rng.choice(256, 8, replace=False).astype(np.uint32)
        logits = np.sort(rng.standard_normal(8).astype(f32))[::-1].copy()
        ids_va = mem.alloc(sids)
        ctas = [(0, 0, 0), (5, 0, 0), (127, 3, 0), (64, 7, 0), (31, 5, 0), (0, 8, 0), (127, 8, 0)]
        outs = {}
        for name in ('k_moe_gu_shared_dp4a_softmax', 'k_moe_gu_shared_dp4a_l1p2'):
            sup, sgate = mem.alloc(np.zeros(8 * 512, f32)), mem.alloc(np.zeros(512, f32))
            p_va = mem.alloc(logits)
            a = (Args().u64(0x00, sup).u64(0x08, g_va).u64(0x10, xq_va).u32(0x18, 512).u32(0x1c, 2048)
                 .u32(0x20, 1152).u64(0x28, u_va).u64(0x30, xds_va).u64(0x38, ids_va).u64(0x40, p_va)
                 .f32(0x48, 1.0).u64(0x50, sgate).u64(0x58, sg_w).u64(0x60, su_w).u32(0x68, 2176))
            launch(prog, mem, name, a.b, (128, 9, 1), 128, ctas=ctas)
            s_ = mem.arr(sup, f32, 8 * 512).reshape(8, 512)
            outs[name] = np.concatenate([s_[r, 4 * c:4 * c + 4] for c, r, _ in ctas if r < 8]
                                        + [mem.arr(sgate, f32, 512)[4 * c:4 * c + 4] for c, r, _ in ctas if r == 8]
                                        + [mem.arr(p_va, f32, 8)])
        assert np.abs(outs['k_moe_gu_shared_dp4a_softmax'][:20]).sum() > 0, 'reference wrote nothing'
        same(f'moe gate/up blk.{L} k_moe_gu_shared_dp4a_l1p2 vs _softmax (sup, sgate, sprob)',
             outs['k_moe_gu_shared_dp4a_l1p2'], outs['k_moe_gu_shared_dp4a_softmax'])


# ---------------------------------------------------------------- Cut 2: conv4 folded into the delta step
def check_delta_conv4(prog, rng):
    for L in (0, 38):
        taps = tensor(f'blk.{L}.ssm_conv1d.weight').astype(f32).reshape(8192, 4)
        acoef = tensor(f'blk.{L}.ssm_a').astype(f32).reshape(32)
        dt = tensor(f'blk.{L}.ssm_dt.bias').astype(f32).reshape(32)
        sn = tensor(f'blk.{L}.ssm_norm.weight').astype(f32).reshape(128)
        sqkv = (rng.standard_normal(8192) * 0.8).astype(f32)
        hist0 = (rng.standard_normal(8192 * 3) * 0.5).astype(f32)
        state0 = (rng.standard_normal(4096 * 128) * 0.05).astype(f32)
        sa = rng.standard_normal(32).astype(f32)
        sb = rng.standard_normal(32).astype(f32)
        sz = rng.standard_normal(4096).astype(f32)
        eps = f32(1e-6)
        ctas = [0, 1, 31, 32, 255, 256, 511, 512, 513, 767, 1023]
        res = {}
        for path in ('ref', 'd4'):
            mem = Memory()
            x_va, t_va, h_va = mem.alloc(sqkv), mem.alloc(taps), mem.alloc(hist0)
            sa_va, sb_va, a_va, dt_va = mem.alloc(sa), mem.alloc(sb), mem.alloc(acoef), mem.alloc(dt)
            st_va, out_va = mem.alloc(state0), mem.alloc(np.full(4096, 3.0, f32))
            sz_va, sn_va = mem.alloc(sz), mem.alloc(sn)
            snorm, iq, isc = mem.alloc(np.zeros(4096, f32)), mem.alloc(np.zeros(4096, np.int8)), mem.alloc(np.zeros(256, f32))
            if path == 'ref':
                sq, sk, sv = mem.alloc(np.zeros(2048, f32)), mem.alloc(np.zeros(2048, f32)), mem.alloc(np.zeros(4096, f32))
                a = (Args().u64(0x00, x_va).u64(0x08, t_va).u64(0x10, h_va).u64(0x18, sq).u64(0x20, sk).u64(0x28, sv)
                     .u32(0x30, 8192).u32(0x34, 2048).u32(0x38, 4096).u32(0x3c, 16).u32(0x40, 1).f32(0x44, eps))
                launch(prog, mem, 'k_conv4_l2_dec', a.b, (160, 1, 1), 32)
                a = (Args().u64(0x00, sq).u64(0x08, sk).u64(0x10, sv).u64(0x18, sa_va).u64(0x20, sb_va).u64(0x28, a_va)
                     .u64(0x30, dt_va).u64(0x38, st_va).u64(0x40, out_va).u32(0x48, 16).u32(0x4c, 32).u32(0x50, 4096)
                     .u32(0x54, 1))
                launch(prog, mem, 'k_delta128_dec', a.b, (1024, 1, 1), 128, ctas=[(c, 0, 0) for c in ctas])
                a = (Args().u64(0x00, out_va).u64(0x08, sn_va).u64(0x10, sz_va).u64(0x18, snorm).u32(0x20, 4096)
                     .f32(0x24, eps).u64(0x28, iq).u64(0x30, isc))
                launch(prog, mem, 'k_rmsnorm_swiglu_heads_q8_1', a.b, (32, 1, 1), 128)
            else:
                a = (Args().u64(0x00, x_va).u64(0x08, t_va).u64(0x10, h_va).u64(0x18, sa_va).u64(0x20, sb_va)
                     .u64(0x28, a_va).u64(0x30, dt_va).u64(0x38, st_va).u64(0x40, out_va).u32(0x48, 16).f32(0x4c, eps))
                launch(prog, mem, 'k_delta128_conv4_dec', a.b, (1024, 1, 1), 128, ctas=[(c, 0, 0) for c in ctas])
                a = (Args().u64(0x00, out_va).u64(0x08, sn_va).u64(0x10, sz_va).u64(0x18, snorm).u32(0x20, 4096)
                     .f32(0x24, eps).u64(0x28, iq).u64(0x30, isc).u64(0x38, x_va).u64(0x40, h_va))
                launch(prog, mem, 'k_rmsnorm_swiglu_heads_q8_1_cs', a.b, (32, 1, 1), 128)
            rows = np.concatenate([np.arange(4 * c, 4 * c + 4) for c in ctas])
            hist = mem.arr(h_va, f32, 8192 * 3).reshape(8192, 3)
            res[path] = dict(out=mem.arr(out_va, f32, 4096)[rows].copy(),
                             state=mem.arr(st_va, f32, 4096 * 128).reshape(4096, 128)[rows].copy(),
                             hist_qk=hist[:4096].copy(), hist_v=hist[4096 + rows].copy(),
                             snorm=mem.arr(snorm, f32, 4096).copy(), iq=mem.arr(iq, np.int8, 4096).copy(),
                             isc=mem.arr(isc, f32, 256).copy())
        r, d = res['ref'], res['d4']
        assert not np.array_equal(r['hist_qk'], hist0.reshape(8192, 3)[:4096]), 'reference left the history'
        for k in ('out', 'state', 'hist_qk', 'hist_v', 'snorm', 'isc'):
            same(f'delta+conv4 blk.{L} {k}', d[k], r[k])
        assert np.array_equal(d['iq'], r['iq']), 'imma_q differs'
        print(f'ok   delta+conv4 blk.{L} imma_q: 4096 bytes identical (CTAs {ctas})')


# ---------------------------------------------------------------- Cut 6: LM head + argmax
def lm_head_case(prog, w, xq, xds, G):
    M = w.shape[0]
    mem = Memory()
    w_va, xq_va, xds_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xds)
    logits, scr = mem.alloc(np.zeros(M, f32)), mem.alloc(np.zeros(256, np.uint32))
    out_a, out_b = mem.alloc(np.zeros(4, np.uint32)), mem.alloc(np.zeros(4, np.uint32))
    a = (Args().u64(0x00, logits).u64(0x08, w_va).u64(0x10, xq_va).u32(0x18, M).u32(0x1c, 2048).u32(0x20, 1680)
         .u32(0x24, 0).u64(0x28, xds_va))
    launch(prog, mem, 'k_matvec_q6_k_q8_1', a.b, ((M + 3) // 4, 1, 1), 128)
    launch(prog, mem, 'k_argmax_fast_p1', Args().u64(0x00, logits).u64(0x08, scr).u32(0x10, M).b, (128, 1, 1), 256)
    launch(prog, mem, 'k_argmax_fast_p2', Args().u64(0x00, scr).u64(0x08, out_a).u32(0x10, 128).b, (1, 1, 1), 128)
    scratch, ctr = mem.alloc(np.zeros(2 * G, np.uint32)), mem.alloc(np.zeros(4, np.uint32))
    a.u64(0x30, scratch).u64(0x38, out_b).u64(0x40, ctr).u32(0x48, G)
    launch(prog, mem, 'k_matvec_q6_k_q8_1_argmax', a.b, (G, 1, 1), 128)
    assert mem.arr(ctr, np.uint32, 1)[0] == 0, 'counter did not reset'
    lg = mem.arr(logits, f32, M).copy()
    return int(mem.arr(out_a, np.uint32, 1)[0]), int(mem.arr(out_b, np.uint32, 1)[0]), lg


def check_lm_head(prog, rng):
    full = tensor('output.weight')
    rows = np.sort(rng.choice(full.shape[0], 2048, replace=False))
    w = np.ascontiguousarray(full[rows])
    xq, xds = q8_1_input(rng, 2048)
    for G in (7, 130):
        ref, got, lg = lm_head_case(prog, w, xq, xds, G)
        assert ref == int(np.argmax(lg)), 'reference argmax'
        if got != ref:
            raise SystemExit(f'FAIL lm head argmax G={G}: {got} vs {ref}')
        print(f'ok   lm head + argmax G={G}: token {got} (2048 real output.weight rows)')
    # Late winner: move the winning row to id 1999 (CTA 499 % G, warp 3).
    w3 = w.copy()
    w3[[ref, 1999]] = w3[[1999, ref]]
    for G in (7, 130):
        r3, g3, _ = lm_head_case(prog, w3, xq, xds, G)
        assert r3 == 1999, r3
        if g3 != r3:
            raise SystemExit(f'FAIL lm head late winner G={G}: {g3} vs {r3}')
        print(f'ok   lm head late winner G={G}: token {g3}')
    # Ties: copy the winning row to a lower id in another CTA / warp and to a higher id.
    a = ref
    for lo, hi in ((a // 3, min(a + 777, 2047)), (5, 2046), (a - 1 if a else 1, 2047)):
        w2 = w.copy()
        if lo == a or hi == a:
            continue
        w2[lo] = w[a]
        w2[hi] = w[a]
        for G in (7, 130):
            r2, g2, lg2 = lm_head_case(prog, w2, xq, xds, G)
            assert lg2[lo] == lg2[a] == lg2[hi] and r2 == min(lo, a), (r2, lo, a)
            if g2 != r2:
                raise SystemExit(f'FAIL lm head tie G={G}: {g2} vs {r2}')
            print(f'ok   lm head tie (rows {lo}, {a}, {hi} equal) G={G}: token {g2}')


CHECKS = {'router': check_router, 'moe_down': check_moe_down_2w, 'q8': check_q8_l1, 'moe_gu': check_moe_gu,
          'delta': check_delta_conv4, 'lm_head': check_lm_head}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    import gguf
    prog = Program(sys.argv[1])
    d3.GGUF = {t.name: t for t in gguf.GGUFReader(sys.argv[2]).tensors}
    rng = np.random.default_rng(20261211)
    for name in (sys.argv[3:] or list(CHECKS)):
        CHECKS[name](prog, rng)
    print('all requested D4 checks passed')


if __name__ == '__main__':
    main()
