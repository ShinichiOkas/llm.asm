"""A/B checks for the SM120 D5 decode kernels (kernels_sm120.asm, -DNO_D5_*).

uv run --with numpy --with gguf python3 tests/check_d5_decode.py build/kernels.o Qwen3.5-35B-A3B-Q4_K_M.gguf [cut ...]

build/kernels.o must be the -DSASS_SM120 build. Each D5 kernel runs next to the D4 kernel
it replaces in tests/sass_emu.py on real 35B tensors and seeded inputs; every output word
must match bit for bit. tests/sm120_sched_check.py covers the schedule.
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


# ---------------------------------------------------------------- Cut 1: balanced MoE gate/up
def check_moe_gu_bal(prog, rng):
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
        # l1p2: routed (x, rank), shared CTA x covers rows 4x..4x+3 at y == 8.
        routed = [(0, 0), (5, 0), (127, 3), (64, 7), (31, 5), (100, 1), (77, 2), (3, 4), (126, 6)]
        sh_ctas = [0, 1, 63, 64, 126, 127]
        rows = sorted({4 * c + i for c in sh_ctas for i in range(4)})
        ref_ctas = [(x, r, 0) for x, r in routed] + [(c, 8, 0) for c in sh_ctas]
        # bal: routed (x, rank + 2), shared row = y * 256 + 2x + slot.
        bal_ctas = sorted({(x, r + 2, 0) for x, r in routed} | {((row % 256) // 2, row // 256, 0) for row in rows})
        outs = {}
        for name, grid, ctas in (('k_moe_gu_shared_dp4a_l1p2', 9, ref_ctas), ('k_moe_gu_shared_dp4a_bal', 10, bal_ctas)):
            sup, sgate = mem.alloc(np.full(8 * 512, 5.0, f32)), mem.alloc(np.full(512, 5.0, f32))
            p_va = mem.alloc(logits)
            a = (Args().u64(0x00, sup).u64(0x08, g_va).u64(0x10, xq_va).u32(0x18, 512).u32(0x1c, 2048)
                 .u32(0x20, 1152).u64(0x28, u_va).u64(0x30, xds_va).u64(0x38, ids_va).u64(0x40, p_va)
                 .f32(0x48, 1.0).u64(0x50, sgate).u64(0x58, sg_w).u64(0x60, su_w).u32(0x68, 2176))
            launch(prog, mem, name, a.b, (128, grid, 1), 128, ctas=ctas)
            s_ = mem.arr(sup, f32, 8 * 512).reshape(8, 512)
            outs[name] = np.concatenate([s_[r, 4 * x:4 * x + 4] for x, r in routed]
                                        + [mem.arr(sgate, f32, 512)[rows], mem.arr(p_va, f32, 8)])
        ref = outs['k_moe_gu_shared_dp4a_l1p2']
        assert not np.any(ref == 5.0), 'reference left outputs unwritten'
        same(f'moe gate/up blk.{L} k_moe_gu_shared_dp4a_bal vs l1p2 ({len(routed)} routed CTAs, '
             f'{len(rows)} shared rows, sprob)', outs['k_moe_gu_shared_dp4a_bal'], ref)


# ---------------------------------------------------------------- Cut 2: MoE down, 4 warps/row
def check_moe_down_4w(prog, rng):
    for L in (0, 39):
        mem = Memory()
        w_va = mem.alloc(tensor(f'blk.{L}.ffn_down_exps.weight'))
        sd_va = mem.alloc(planar_q8(tensor(f'blk.{L}.ffn_down_shexp.weight')))
        x = (rng.standard_normal((8, 512)) * 0.3).astype(f32)
        sids = rng.choice(256, 8, replace=False).astype(np.uint32)
        sids[6] = 255
        p = rng.random(8).astype(f32)
        p /= p.sum()
        x_va, ids_va, p_va = mem.alloc(x), mem.alloc(sids), mem.alloc(p)
        sg_va = mem.alloc((rng.standard_normal(512) * 0.3).astype(f32))
        ss_va = mem.alloc(np.array([rng.standard_normal()], f32))
        y0 = rng.standard_normal(2048).astype(f32)
        rows = [0, 1, 2, 3, 510, 511, 1023, 1024, 2044, 2045, 2046, 2047]
        outs = {}
        for name, grid, ctas, shm in (('k_moe_down_q5k_shared_2w', 1024, sorted({r // 2 for r in rows}), 0x800),
                                      ('k_moe_down_q5k_shared_4w', 2048, rows, 0x800)):
            y = mem.alloc(y0)
            a = (Args().u64(0x00, w_va).u64(0x08, x_va).u64(0x10, y).u64(0x18, ids_va).u64(0x20, p_va)
                 .u32(0x28, 2048).u32(0x2c, 512).u32(0x30, 352).u32(0x34, 8)
                 .u64(0x40, sg_va).u64(0x48, sd_va).u64(0x50, ss_va).u32(0x58, 544))
            launch(prog, mem, name, a.b, (grid, 1, 1), 128, shm, ctas=[(c, 0, 0) for c in ctas])
            outs[name] = mem.arr(y, f32, 2048)[rows].copy()
        assert not np.array_equal(outs['k_moe_down_q5k_shared_2w'], y0[rows]), 'reference kernel wrote nothing'
        same(f'moe down blk.{L} k_moe_down_q5k_shared_4w vs 2w (rows {rows})',
             outs['k_moe_down_q5k_shared_4w'], outs['k_moe_down_q5k_shared_2w'])


# ---------------------------------------------------------------- Cut 3: router with c0 line prefetch
def check_router_pf(prog, rng):
    from check_d4_decode import bf16
    for L in (0, 39):
        w = tensor(f'blk.{L}.ffn_gate_inp.weight').astype(f32).reshape(256, 2048)
        ws = tensor(f'blk.{L}.ffn_gate_inp_shexp.weight').astype(f32).reshape(1, 2048)
        nw = tensor(f'blk.{L}.post_attention_norm.weight').astype(f32).reshape(2048)
        sx = (rng.standard_normal(2048) * 0.7).astype(f32)
        sx[rng.integers(0, 2048, 8)] *= 40.0
        mem = Memory()
        sx_va, nw_va = mem.alloc(sx), mem.alloc(nw)
        b16, s16 = mem.alloc(bf16(w)), mem.alloc(bf16(ws))
        ctr = mem.alloc(np.zeros(16, np.uint32))
        res = {}
        for name in ('k_router_norm_bf16_rank', 'k_router_norm_bf16_rank_pf'):
            xn, iq, isc = mem.alloc(np.zeros(2048, f32)), mem.alloc(np.zeros(2048, np.int8)), mem.alloc(np.zeros(128, f32))
            sr = mem.alloc(np.full(257, 7.0, f32))
            ids, prob = mem.alloc(np.full(8, 0xdead, np.uint32)), mem.alloc(np.full(8, 9.0, f32))
            a = (Args().u64(0x00, b16).u64(0x08, xn).u64(0x10, sr).u32(0x18, 256).u32(0x1c, 2048).u32(0x20, 8192)
                 .u64(0x28, s16).u64(0x30, sr + 256 * 4).u64(0x38, ids).u64(0x40, prob).u64(0x48, ctr)
                 .u64(0x50, sx_va).u64(0x58, nw_va).f32(0x60, 1e-6).f32(0x64, 1.0 / 2048).u64(0x68, iq).u64(0x70, isc))
            launch(prog, mem, name, a.b, (129, 1, 1), 256, 0x800)
            assert mem.arr(ctr, np.uint32, 1)[0] == 0, 'counter did not reset'
            res[name] = np.concatenate([mem.arr(xn, f32, 2048), mem.arr(iq, np.int8, 2048).view(f32),
                                        mem.arr(isc, f32, 128), mem.arr(sr, f32, 257),
                                        mem.arr(ids, np.uint32, 8).view(f32), mem.arr(prob, f32, 8)])
        assert not np.any(res['k_router_norm_bf16_rank'][-8:] == 9.0), 'reference wrote nothing'
        same(f'router blk.{L} k_router_norm_bf16_rank_pf vs D4 (sx_norm, imma_q/sc, sroute, sids, sprob)',
             res['k_router_norm_bf16_rank_pf'], res['k_router_norm_bf16_rank'])


# ---------------------------------------------------------------- Cut 4: delta step, q/k conv split over the warps
def check_delta_smem(prog, rng):
    for L in (0, 38):
        taps = tensor(f'blk.{L}.ssm_conv1d.weight').astype(f32).reshape(8192, 4)
        acoef = tensor(f'blk.{L}.ssm_a').astype(f32).reshape(32)
        dt = tensor(f'blk.{L}.ssm_dt.bias').astype(f32).reshape(32)
        sqkv = (rng.standard_normal(8192) * 0.8).astype(f32)
        hist0 = (rng.standard_normal(8192 * 3) * 0.5).astype(f32)
        state0 = (rng.standard_normal(4096 * 128) * 0.05).astype(f32)
        sa = rng.standard_normal(32).astype(f32)
        sb = rng.standard_normal(32).astype(f32)
        ctas = [0, 1, 31, 32, 255, 256, 511, 512, 513, 767, 992, 1023]
        rows = np.concatenate([np.arange(4 * c, 4 * c + 4) for c in ctas])
        res = {}
        for name in ('k_delta128_conv4_dec', 'k_delta128_conv4_smem'):
            mem = Memory()
            x_va, t_va, h_va = mem.alloc(sqkv), mem.alloc(taps), mem.alloc(hist0)
            sa_va, sb_va, a_va, dt_va = mem.alloc(sa), mem.alloc(sb), mem.alloc(acoef), mem.alloc(dt)
            st_va, out_va = mem.alloc(state0), mem.alloc(np.full(4096, 3.0, f32))
            a = (Args().u64(0x00, x_va).u64(0x08, t_va).u64(0x10, h_va).u64(0x18, sa_va).u64(0x20, sb_va)
                 .u64(0x28, a_va).u64(0x30, dt_va).u64(0x38, st_va).u64(0x40, out_va).u32(0x48, 16).f32(0x4c, f32(1e-6)))
            launch(prog, mem, name, a.b, (1024, 1, 1), 128, ctas=[(c, 0, 0) for c in ctas])
            res[name] = dict(out=mem.arr(out_va, f32, 4096)[rows].copy(),
                             state=mem.arr(st_va, f32, 4096 * 128).reshape(4096, 128)[rows].copy(),
                             hist=mem.arr(h_va, f32, 8192 * 3).copy())
        r, d = res['k_delta128_conv4_dec'], res['k_delta128_conv4_smem']
        assert not np.any(r['out'] == 3.0), 'reference left outputs unwritten'
        for k in ('out', 'state', 'hist'):
            same(f'delta step blk.{L} k_delta128_conv4_smem vs D4 {k} (CTAs {ctas})', d[k], r[k])


# ---------------------------------------------------------------- Cut 5: LM head + argmax at 46 registers
def lm_head_token(prog, name, w, xq, xds, G):
    M = w.shape[0]
    mem = Memory()
    w_va, xq_va, xds_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xds)
    out = mem.alloc(np.zeros(4, np.uint32))
    a = (Args().u64(0x00, mem.alloc(np.zeros(4, f32))).u64(0x08, w_va).u64(0x10, xq_va).u32(0x18, M).u32(0x1c, 2048)
         .u32(0x20, 1680).u32(0x24, 0).u64(0x28, xds_va))
    if name == 'ref':
        logits, scr = mem.alloc(np.zeros(M, f32)), mem.alloc(np.zeros(256, np.uint32))
        a.u64(0x00, logits)
        launch(prog, mem, 'k_matvec_q6_k_q8_1', a.b, ((M + 3) // 4, 1, 1), 128)
        launch(prog, mem, 'k_argmax_fast_p1', Args().u64(0x00, logits).u64(0x08, scr).u32(0x10, M).b, (128, 1, 1), 256)
        launch(prog, mem, 'k_argmax_fast_p2', Args().u64(0x00, scr).u64(0x08, out).u32(0x10, 128).b, (1, 1, 1), 128)
    else:
        scratch, ctr = mem.alloc(np.full(2 * G, 0xffffffff, np.uint32)), mem.alloc(np.zeros(4, np.uint32))
        a.u64(0x30, scratch).u64(0x38, out).u64(0x40, ctr).u32(0x48, G)
        launch(prog, mem, name, a.b, (G, 1, 1), 128)
        assert mem.arr(ctr, np.uint32, 1)[0] == 0, 'counter did not reset'
    return int(mem.arr(out, np.uint32, 1)[0])


def check_lm_head_46(prog, rng):
    full = tensor('output.weight')
    rows = np.sort(rng.choice(full.shape[0], 2048, replace=False))
    w = np.ascontiguousarray(full[rows])
    xq, xds = q8_1_input(rng, 2048)
    ref = lm_head_token(prog, 'ref', w, xq, xds, 0)
    w3 = w.copy()
    w3[[ref, 1999]] = w3[[1999, ref]]                 # late winner: id 1999
    w2 = w.copy()
    lo, hi = ref // 3, min(ref + 777, 2047)
    w2[lo] = w[ref]
    w2[hi] = w[ref]                                   # three equal rows: lowest id wins
    cases = [('real rows', w, ref), ('late winner', w3, 1999), (f'tie rows {lo}, {ref}, {hi}', w2, lo)]
    for label, ww, want in cases:
        for G in (7, 130, 1700):
            got = lm_head_token(prog, 'k_matvec_q6_k_q8_1_argmax46', ww, xq, xds, G)
            d4 = lm_head_token(prog, 'k_matvec_q6_k_q8_1_argmax', ww, xq, xds, G) if G <= 1408 else want
            if got != want or d4 != want:
                raise SystemExit(f'FAIL lm head 46r {label} G={G}: {got} (D4 {d4}) vs {want}')
            print(f'ok   lm head 46r {label} G={G}: token {got} (3-QMD reference and D4 agree)')
    # Winner in CTA 1500 (row 6000 of 6784, G = 1700): a merge slot past D4's 1408.
    rows = np.sort(rng.choice(full.shape[0], 6784, replace=False))
    w = np.ascontiguousarray(full[rows])
    ref = lm_head_token(prog, 'ref', w, xq, xds, 0)
    w[[ref, 6000]] = w[[6000, ref]]
    ref = lm_head_token(prog, 'ref', w, xq, xds, 0)
    assert ref == 6000, ref
    got = lm_head_token(prog, 'k_matvec_q6_k_q8_1_argmax46', w, xq, xds, 1700)
    if got != ref:
        raise SystemExit(f'FAIL lm head 46r winner in CTA 1500: {got} vs {ref}')
    print(f'ok   lm head 46r 6784 rows, winner row 6000 (CTA 1500) G=1700: token {got}')


# ---------------------------------------------------------------- Cut 6a: K = 4096 Q8 GEMV, 2 warps/row
def check_k4096_w2(prog, rng):
    for tname in ('blk.0.ssm_out.weight', 'blk.3.attn_output.weight', 'blk.38.ssm_out.weight'):
        rows = np.r_[0:24, 2040:2048]
        w = planar_q8(tensor(tname)[rows])
        xq, xsc = q8_1_input(rng, 4096)
        for flags in (1, 0, 2, 3):
            mem = Memory()
            w_va, xq_va, xsc_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xsc)
            y0 = rng.standard_normal(32).astype(f32)
            sc = mem.alloc(np.array([-0.81], f32))
            outs = {}
            for name, grid, block in (('k_gemv_q8_dp4a_k4096_l1', 16, 64), ('k_gemv_q8_dp4a_k4096_l1w2', 16, 128)):
                y = mem.alloc(y0)
                launch(prog, mem, name, d3.gemv_args(w_va, y, 32, 4096, 4352, flags, sc, xq_va, xsc_va).b,
                       (grid, 1, 1), block)
                outs[name] = mem.arr(y, f32, 32)
            assert not np.array_equal(outs['k_gemv_q8_dp4a_k4096_l1'], y0), 'reference wrote nothing'
            same(f'k4096 2 warps/row vs D4 l1 ({tname.split(".")[1]}.{tname.split(".")[2]}, flags={flags})',
                 outs['k_gemv_q8_dp4a_k4096_l1w2'], outs['k_gemv_q8_dp4a_k4096_l1'])


CHECKS = {'moe_gu': check_moe_gu_bal, 'moe_down': check_moe_down_4w, 'router': check_router_pf,
          'delta': check_delta_smem, 'lm_head': check_lm_head_46, 'k4096': check_k4096_w2}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    import gguf
    prog = Program(sys.argv[1])
    d3.GGUF = {t.name: t for t in gguf.GGUFReader(sys.argv[2]).tensors}
    rng = np.random.default_rng(20261212)
    for name in (sys.argv[3:] or list(CHECKS)):
        CHECKS[name](prog, rng)
    print('all requested D5 checks passed')


if __name__ == '__main__':
    main()
