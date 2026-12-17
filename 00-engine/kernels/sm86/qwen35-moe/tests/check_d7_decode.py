"""A/B checks for the SM120 D7 decode cuts (kernels_sm120.asm, -DNO_D7_*).

uv run --with numpy --with gguf python3 tests/check_d7_decode.py build/kernels.o Qwen3.5-35B-A3B-Q4_K_M.gguf [check ...]

build/kernels.o is the -DSASS_SM120 build with every D7 cut on. Each check runs the D7
kernel and the kernel (or kernels) it replaces from the same object in tests/sass_emu.py
on real 35B tensors and seeded inputs:
  k4096   Cut 3a  k_gemv_q8_dp4a_k4096_2w_l2 vs k_gemv_q8_dp4a_k4096_l1     bit-identical
  norm    Cut 3b  k_norm_quant256_l2el vs k_norm_quant256                   bit-identical
  rank    Cut 1   k_router_norm_bf16 + k_moe_gu_shared_dp4a_bal_rank vs
                  k_router_norm_bf16_rank + k_moe_gu_shared_dp4a_bal (real router and expert
                  tensors), and crafted tie / signed-zero logits vs a NumPy rank fed to
                  k_moe_gu_shared_dp4a_bal                                 bit-identical
  gu_q8   Cut 2a  k_moe_gu_q8out(_rank) vs k_moe_gu_shared_dp4a_bal(_rank): sgate bit-identical;
                  sup_q8 / sup_ds bit-identical to the Q8_1 quantization (NumPy, the kernel's
                  op order) of bal's FP32 sup rows; _rank's sids / sprob bit-identical
  down_q8 Cut 2b  k_moe_down_q5k_q8_shared_2w vs (1) the exact Q5_K x Q8_1 sum in float64 on
                  the same int8 / scale inputs (< 1e-5 of the MoE delta) and (2)
                  k_moe_down_q5k_shared_2w on the unquantized FP32 sup (reported: the int8
                  quantization of the activations; 3e-2 sanity bound)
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


# ---------------------------------------------------------------- Cut 3a: K = 4096, 2 warps/row, L2 policies
def check_k4096(prog, rng):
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
            for name, grid, block in (('k_gemv_q8_dp4a_k4096_l1', 16, 64), ('k_gemv_q8_dp4a_k4096_2w_l2', 16, 128)):
                y = mem.alloc(y0)
                launch(prog, mem, name, d3.gemv_args(w_va, y, 32, 4096, 4352, flags, sc, xq_va, xsc_va).b,
                       (grid, 1, 1), block)
                outs[name] = mem.arr(y, f32, 32)
            assert not np.array_equal(outs['k_gemv_q8_dp4a_k4096_l1'], y0), 'reference wrote nothing'
            same(f'k4096 2w_l2 vs l1 ({tname.split(".")[1]}.{tname.split(".")[2]}, flags={flags})',
                 outs['k_gemv_q8_dp4a_k4096_2w_l2'], outs['k_gemv_q8_dp4a_k4096_l1'])


# ---------------------------------------------------------------- Cut 3b: input norm with L2::evict_last
def check_norm(prog, rng):
    for L in (1, 20, 39):
        nw = tensor(f'blk.{L}.attn_norm.weight').astype(f32).reshape(2048)
        for scale in (0.7, 30.0):
            sx = (rng.standard_normal(2048) * scale).astype(f32)
            sx[rng.integers(0, 2048, 8)] *= 40.0
            res = {}
            for name in ('k_norm_quant256', 'k_norm_quant256_l2el'):
                mem = Memory()
                x_va, w_va = mem.alloc(sx), mem.alloc(nw)
                y = mem.alloc(np.full(2048, 3.0, f32))
                iq, isc = mem.alloc(np.zeros(2048, np.int8)), mem.alloc(np.full(128, 5.0, f32))
                a = (Args().u64(0x00, x_va).u64(0x08, w_va).u64(0x10, y).u32(0x18, 2048).f32(0x1c, 1e-6)
                     .f32(0x20, 1.0 / 2048).u64(0x28, iq).u64(0x30, isc))
                launch(prog, mem, name, a.b, (1, 1, 1), 256)
                res[name] = np.concatenate([mem.arr(y, f32, 2048), mem.arr(iq, np.int8, 2048).view(f32),
                                            mem.arr(isc, f32, 128)])
            assert not np.any(res['k_norm_quant256'][:2048] == 3.0), 'reference left outputs unwritten'
            same(f'input norm blk.{L} (x{scale}) k_norm_quant256_l2el vs k_norm_quant256 (sx_norm, imma_q, imma_sc)',
                 res['k_norm_quant256_l2el'], res['k_norm_quant256'])


# ---------------------------------------------------------------- Cut 1: rank inside MoE gate/up
GU_ROUTED = [(0, 0), (5, 0), (127, 3), (64, 7), (31, 5), (100, 1), (77, 2), (3, 4), (126, 6)]
GU_SHARED = [(0, 0), (1, 0), (63, 0), (64, 1), (126, 1), (127, 1)]


def gu_args(sup, g_va, xq_va, xds_va, ids_va, p_va, u_va, sgate, sg_w, su_w, sroute=0):
    return (Args().u64(0x00, sup).u64(0x08, g_va).u64(0x10, xq_va).u32(0x18, 512).u32(0x1c, 2048)
            .u32(0x20, 1152).u64(0x28, u_va).u64(0x30, xds_va).u64(0x38, ids_va).u64(0x40, p_va)
            .f32(0x48, 1.0).u64(0x50, sgate).u64(0x58, sg_w).u64(0x60, su_w).u32(0x68, 2176).u64(0x70, sroute))


def gu_layer(mem, L):
    return (mem.alloc(tensor(f'blk.{L}.ffn_gate_exps.weight')), mem.alloc(tensor(f'blk.{L}.ffn_up_exps.weight')),
            mem.alloc(planar_q8(tensor(f'blk.{L}.ffn_gate_shexp.weight'))),
            mem.alloc(planar_q8(tensor(f'blk.{L}.ffn_up_shexp.weight'))))


def run_gu(prog, mem, name, wts, xq_va, xds_va, ids_va, p_va, sroute=0, ctas=None):
    g_va, u_va, sg_w, su_w = wts
    sup, sgate = mem.alloc(np.full(8 * 512, 5.0, f32)), mem.alloc(np.full(512, 5.0, f32))
    if ctas is None:
        ctas = [(x, r + 2, 0) for x, r in GU_ROUTED] + [(x, y, 0) for x, y in GU_SHARED]
    a = gu_args(sup, g_va, xq_va, xds_va, ids_va, p_va, u_va, sgate, sg_w, su_w, sroute)
    launch(prog, mem, name, a.b, (128, 10, 1), 128, 0x800, ctas=ctas)
    s_ = mem.arr(sup, f32, 8 * 512).reshape(8, 512)
    rows = sorted({y * 256 + 2 * x + k for x, y in GU_SHARED for k in (0, 1)})
    return np.concatenate([s_[r, 4 * x:4 * x + 4] for x, r in GU_ROUTED] + [mem.arr(sgate, f32, 512)[rows]])


def check_rank(prog, rng):
    from check_d4_decode import bf16
    for L in (0, 39):
        w = tensor(f'blk.{L}.ffn_gate_inp.weight').astype(f32).reshape(256, 2048)
        ws = tensor(f'blk.{L}.ffn_gate_inp_shexp.weight').astype(f32).reshape(1, 2048)
        nw = tensor(f'blk.{L}.post_attention_norm.weight').astype(f32).reshape(2048)
        sx = (rng.standard_normal(2048) * 0.7).astype(f32)
        sx[rng.integers(0, 2048, 8)] *= 40.0
        mem = Memory()
        wts = gu_layer(mem, L)
        sx_va, nw_va = mem.alloc(sx), mem.alloc(nw)
        b16, s16 = mem.alloc(bf16(w)), mem.alloc(bf16(ws))
        res = {}
        for name in ('k_router_norm_bf16_rank', 'k_router_norm_bf16'):
            ctr = mem.alloc(np.zeros(16, np.uint32))
            xn, iq, isc = mem.alloc(np.zeros(2048, f32)), mem.alloc(np.zeros(2048, np.int8)), mem.alloc(np.zeros(128, f32))
            sr = mem.alloc(np.full(257, 7.0, f32))
            ids, prob = mem.alloc(np.full(8, 0xdead, np.uint32)), mem.alloc(np.full(8, 9.0, f32))
            a = (Args().u64(0x00, b16).u64(0x08, xn).u64(0x10, sr).u32(0x18, 256).u32(0x1c, 2048).u32(0x20, 8192)
                 .u64(0x28, s16).u64(0x30, sr + 256 * 4).u64(0x38, ids).u64(0x40, prob).u64(0x48, ctr)
                 .u64(0x50, sx_va).u64(0x58, nw_va).f32(0x60, 1e-6).f32(0x64, 1.0 / 2048).u64(0x68, iq).u64(0x70, isc))
            launch(prog, mem, name, a.b, (129, 1, 1), 256, 0x800)
            if name.endswith('_rank'):
                gu = run_gu(prog, mem, 'k_moe_gu_shared_dp4a_bal', wts, iq, isc, ids, prob)
            else:
                assert np.all(mem.arr(ids, np.uint32, 8) == 0xdead), 'rank-free router wrote sids'
                gu = run_gu(prog, mem, 'k_moe_gu_shared_dp4a_bal_rank', wts, iq, isc, ids, prob, sroute=sr)
            res[name] = (np.concatenate([mem.arr(xn, f32, 2048), mem.arr(iq, np.int8, 2048).view(f32),
                                         mem.arr(isc, f32, 128), mem.arr(sr, f32, 257)]),
                         mem.arr(ids, np.uint32, 8).copy(), mem.arr(prob, f32, 8).copy(), gu)
        r, d = res['k_router_norm_bf16_rank'], res['k_router_norm_bf16']
        assert not np.any(r[3] == 5.0) and not np.any(r[2] == 9.0), 'reference left outputs unwritten'
        same(f'rank blk.{L} router outputs (sx_norm, imma_q/sc, sroute + ssroute)', d[0], r[0])
        assert np.array_equal(d[1], r[1]), f'sids {d[1]} vs {r[1]}'
        same(f'rank blk.{L} sids {[int(v) for v in d[1]]} + normalized sprob', d[2], r[2])
        same(f'rank blk.{L} sup ({len(GU_ROUTED)} routed CTAs, one per rank) + sgate rows', d[3], r[3])
    # Crafted logits: ties inside and across 32-id blocks at the top-8 edge, -0 / +0, all equal.
    cases = {}
    x = np.round(rng.standard_normal(256), 1).astype(f32)
    cases['rounded (many ties)'] = x
    x = np.full(256, -3.0, f32); x[[7, 40, 41, 200, 255, 128, 129, 130, 131, 33]] = 2.5
    cases['10-way tie for 8 slots'] = x
    x = -np.abs(rng.standard_normal(256)).astype(f32) - 1; x[[3, 99, 160, 250]] = -0.0; x[[64, 65, 180]] = 0.0
    cases['signed zeros on top'] = x
    cases['all equal'] = np.full(256, 0.25, f32)
    x = rng.standard_normal(256).astype(f32); x[np.arange(0, 256, 32)] = 9.0
    cases['block leaders tie'] = x
    mem = Memory()
    wts = gu_layer(mem, 7)
    xq, xds = q8_1_input(rng, 2048)
    xq_va, xds_va = mem.alloc(xq), mem.alloc(xds)
    for label, x in cases.items():
        order = np.lexsort((np.arange(256), -x.astype(np.float64)))[:8]
        ids_ref, p_ref = mem.alloc(order.astype(np.uint32)), mem.alloc(x[order].copy())
        ref = run_gu(prog, mem, 'k_moe_gu_shared_dp4a_bal', wts, xq_va, xds_va, ids_ref, p_ref)
        sr = mem.alloc(np.concatenate([x, [f32(0.5)]]).astype(f32))
        ids, prob = mem.alloc(np.full(8, 0xdead, np.uint32)), mem.alloc(np.full(8, 9.0, f32))
        got = run_gu(prog, mem, 'k_moe_gu_shared_dp4a_bal_rank', wts, xq_va, xds_va, ids, prob, sroute=sr)
        assert np.array_equal(mem.arr(ids, np.uint32, 8), order), f'{label}: sids {mem.arr(ids, np.uint32, 8)} vs {order}'
        same(f'rank {label}: sids {[int(v) for v in order]} + sprob', mem.arr(prob, f32, 8), mem.arr(p_ref, f32, 8))
        same(f'rank {label}: sup + sgate rows', got, ref)


# ---------------------------------------------------------------- Cut 2: Q8_1 sup + Q5_K x Q8_1 down
INV_127 = np.array([0x3c010204], np.uint32).view(f32)[0]


def q8_1_block(v):
    v = np.asarray(v, f32).reshape(32)
    lane = np.arange(32)
    amax, tot = np.abs(v), v.copy()
    for d in (16, 8, 4, 2, 1):
        amax = np.maximum(amax, amax[lane ^ d])
        tot = (tot + tot[lane ^ d]).astype(f32)
    amax, tot = f32(amax[0]), f32(tot[0])
    d = f32(amax * INV_127)
    inv = f32(f32(np.float64(1.0) / np.float64(amax)) * f32(127.0)) if amax > 0 else f32(0.0)
    q = ((v.astype(np.float64) * np.float64(inv) + 12582912.0).astype(f32).view(np.uint32) & 0xff).astype(np.uint8)
    return q.view(np.int8), d, f32(tot * f32(0.25))


def q8_1_rows(x):
    """[8, 512] f32 -> (q int8 [8, 512], ds f32 [8, 16, 2])."""
    q = np.zeros((8, 512), np.int8)
    ds = np.zeros((8, 16, 2), f32)
    for r in range(8):
        for b in range(16):
            q[r, 32 * b:32 * b + 32], ds[r, b, 0], ds[r, b, 1] = q8_1_block(x[r, 32 * b:32 * b + 32])
    return q, ds


def check_gu_q8(prog, rng):
    for L in (0, 39):
        mem = Memory()
        wts = gu_layer(mem, L)
        xq, xds = q8_1_input(rng, 2048)
        xq_va, xds_va = mem.alloc(xq), mem.alloc(xds)
        logits = rng.standard_normal(256).astype(f32)
        order = np.lexsort((np.arange(256), -logits.astype(np.float64)))[:8]
        q8_ctas = [(0, 2), (7, 5), (15, 9), (3, 8)]          # routed: rows 32x.. of rank y - 2
        sh_ctas = [(0, 0), (15, 1), (9, 1)]                  # shared: rows y * 256 + 16x + s
        ref_ctas = [(8 * x + i, y, 0) for x, y in q8_ctas for i in range(8)]
        ref_ctas += [(8 * x + i, y, 0) for x, y in sh_ctas for i in range(8)]
        outs = {}
        names = [n for n in ('k_moe_gu_shared_dp4a_bal', 'k_moe_gu_q8out', 'k_moe_gu_q8out_rank') if n in prog.sym]
        for name in names:
            sup, sgate = mem.alloc(np.full(8 * 512, 5.0, f32)), mem.alloc(np.full(512, 5.0, f32))
            supq, supd = mem.alloc(np.full(8 * 512, 0x55, np.uint8)), mem.alloc(np.full(8 * 16 * 2, 7.0, f32))
            if name.endswith('_rank'):
                ids, prob = mem.alloc(np.full(8, 0xdead, np.uint32)), mem.alloc(np.full(8, 9.0, f32))
            else:
                ids, prob = mem.alloc(order.astype(np.uint32)), mem.alloc(logits[order].copy())
            sr = mem.alloc(np.concatenate([logits, [f32(0.5)]]).astype(f32))
            a = gu_args(sup, wts[0], xq_va, xds_va, ids, prob, wts[1], sgate, wts[2], wts[3], sr)
            a.u64(0x78, supq).u64(0x80, supd)
            if name == 'k_moe_gu_shared_dp4a_bal':
                launch(prog, mem, name, a.b, (128, 10, 1), 128, 0x800, ctas=ref_ctas)
            else:
                launch(prog, mem, name, a.b, (16, 10, 1), 1024, 0x2000,
                       ctas=[(x, y, 0) for x, y in q8_ctas + sh_ctas])
            outs[name] = dict(sup=mem.arr(sup, f32, 4096).reshape(8, 512).copy(), sgate=mem.arr(sgate, f32, 512).copy(),
                              q=mem.arr(supq, np.int8, 4096).reshape(8, 512).copy(),
                              ds=mem.arr(supd, f32, 256).reshape(8, 16, 2).copy(),
                              ids=mem.arr(ids, np.uint32, 8).copy(), prob=mem.arr(prob, f32, 8).copy())
        ref = outs['k_moe_gu_shared_dp4a_bal']
        rows = sorted({y * 256 + 16 * x + k for x, y in sh_ctas for k in range(16)})
        assert not np.any(ref['sgate'][rows] == 5.0), 'reference left sgate unwritten'
        for name in names[1:]:
            got = outs[name]
            same(f'gu_q8 blk.{L} {name} sgate ({len(rows)} shared rows) vs bal', got['sgate'][rows], ref['sgate'][rows])
            if name.endswith('_rank'):
                assert np.array_equal(got['ids'], order), f'sids {got["ids"]} vs {order}'
                same(f'gu_q8 blk.{L} {name} sids + sprob vs bal (CTA (0, 2) softmax)', got['prob'], ref['prob'])
            for x, y in q8_ctas:
                r = y - 2
                v = ref['sup'][r, 32 * x:32 * x + 32]
                assert not np.any(v == 5.0), 'reference left sup unwritten'
                q, d, s4 = q8_1_block(v)
                assert np.array_equal(got['q'][r, 32 * x:32 * x + 32], q), f'{name} q rank {r} block {x}'
                same(f'gu_q8 blk.{L} {name} rank {r} block {x}: 32 int8 bit-identical, (d, sum/4)',
                     got['ds'][r, x], np.array([d, s4], f32))


def q5k_unpack(rows):
    """Q5_K rows [n, 352] -> d, dmin [n, 2], sc, m [n, 2, 8], q5 [n, 512] (0..31)."""
    n = rows.shape[0]
    b = rows.reshape(n, 2, 176)
    d = b[:, :, 0:2].copy().view(np.float16).astype(np.float64)[..., 0]
    dmin = b[:, :, 2:4].copy().view(np.float16).astype(np.float64)[..., 0]
    q = b[:, :, 4:16].astype(np.int64)
    sc, m = np.zeros((n, 2, 8), np.int64), np.zeros((n, 2, 8), np.int64)
    for j in range(8):
        if j < 4:
            sc[..., j], m[..., j] = q[..., j] & 63, q[..., j + 4] & 63
        else:
            sc[..., j] = (q[..., j + 4] & 0xf) | ((q[..., j - 4] >> 6) << 4)
            m[..., j] = (q[..., j + 4] >> 4) | ((q[..., j] >> 6) << 4)
    qh, qs = b[:, :, 16:48].astype(np.int64), b[:, :, 48:176].astype(np.int64)
    q5 = np.zeros((n, 2, 256), np.int64)
    for c in range(4):
        ql = qs[:, :, 32 * c:32 * c + 32]
        q5[:, :, 64 * c:64 * c + 32] = (ql & 0xf) + 16 * ((qh >> (2 * c)) & 1)
        q5[:, :, 64 * c + 32:64 * c + 64] = (ql >> 4) + 16 * ((qh >> (2 * c + 1)) & 1)
    return d, dmin, sc, m, q5.reshape(n, 512)


def check_down_q8(prog, rng):
    import gguf
    for L, outliers in ((0, True), (39, True), (0, False), (39, False)):
        W = tensor(f'blk.{L}.ffn_down_exps.weight')
        mem = Memory()
        w_va = mem.alloc(W)
        sd = tensor(f'blk.{L}.ffn_down_shexp.weight')
        sd_va = mem.alloc(planar_q8(sd))
        x = (rng.standard_normal((8, 512)) * 0.3).astype(f32)
        if outliers:
            x[rng.integers(0, 8, 6), rng.integers(0, 512, 6)] *= 25.0             # outliers
        x[5, 64:96] = 0.0                                                         # an all-zero block
        q, ds = q8_1_rows(x)
        sids = rng.choice(256, 8, replace=False).astype(np.uint32)
        sids[6] = 255
        p = rng.random(8).astype(f32)
        p /= p.sum()
        ids_va, p_va = mem.alloc(sids), mem.alloc(p)
        x_va, q_va, ds_va = mem.alloc(x), mem.alloc(q), mem.alloc(ds)
        sg = (rng.standard_normal(512) * 0.3).astype(f32)
        sg_va = mem.alloc(sg)
        ss = np.array([rng.standard_normal()], f32)
        ss_va = mem.alloc(ss)
        y0 = rng.standard_normal(2048).astype(f32)
        rows = np.array([0, 1, 2, 3, 510, 511, 1023, 1024, 1500, 2044, 2045, 2046, 2047])
        outs = {}
        for name, xa in (('k_moe_down_q5k_shared_2w', x_va), ('k_moe_down_q5k_q8_shared_2w', q_va)):
            y = mem.alloc(y0)
            a = (Args().u64(0x00, w_va).u64(0x08, xa).u64(0x10, y).u64(0x18, ids_va).u64(0x20, p_va)
                 .u32(0x28, 2048).u32(0x2c, 512).u32(0x30, 352).u32(0x34, 8)
                 .u64(0x40, sg_va).u64(0x48, sd_va).u64(0x50, ss_va).u32(0x58, 544).u64(0x60, ds_va))
            launch(prog, mem, name, a.b, (1024, 1, 1), 128, 0x800, ctas=sorted({(int(r) // 2, 0, 0) for r in rows}))
            outs[name] = mem.arr(y, f32, 2048)[rows].astype(np.float64)
        # (1) exact Q5_K x Q8_1 in float64 on the same int8 / (d, sum/4) inputs (kernel's formula)
        ref = y0[rows].astype(np.float64)
        sdq = planar_q8(sd)
        sd_q = sdq[:, :512].view(np.int8).astype(np.float64)
        sd_d = sdq[:, 512:544].copy().view(np.float16).astype(np.float64)
        sig = 1.0 / (1.0 + np.exp(-np.float64(ss[0])))
        exact = []
        for n in rows:
            routed = 0.0
            for r in range(8):
                d, dmin, sc, m, q5 = q5k_unpack(W[sids[r], n][None])
                acc = 0.0
                for j in range(16):
                    s_, jj = divmod(j, 8)
                    dot = float(np.dot(q5[0, 32 * j:32 * j + 32], q[r, 32 * j:32 * j + 32].astype(np.int64)))
                    acc += d[0, s_] * sc[0, s_, jj] * np.float64(ds[r, j, 0]) * dot
                    acc -= dmin[0, s_] * m[0, s_, jj] * 4.0 * np.float64(ds[r, j, 1])
                routed += np.float64(p[r]) * acc
            shared = sum(sd_d[n, b] * np.dot(sd_q[n, 32 * b:32 * b + 32], sg[32 * b:32 * b + 32].astype(np.float64))
                         for b in range(16))
            exact.append(np.float64(y0[n]) + routed + sig * shared)
        exact = np.array(exact)
        got, f32ref = outs['k_moe_down_q5k_q8_shared_2w'], outs['k_moe_down_q5k_shared_2w']
        delta = np.abs(f32ref - y0[rows]).max()
        e1 = np.abs(got - exact).max() / delta
        e2 = np.abs(got - f32ref).max() / delta
        # the float64 reference on dequantized (not quantized) x, as a sanity check of the FP32 kernel
        print(f'     down_q8 blk.{L}{" (6 x25 outliers)" if outliers else ""}: MoE delta max {delta:.4g}; |q8 kernel - exact Q5_KxQ8_1| / delta = {e1:.3g}; '
              f'|q8 kernel - FP32 2w| / delta = {e2:.3g} (per row: {np.round(np.abs(got - f32ref) / delta, 5).tolist()})')
        deq = gguf.quants.dequantize(W[sids].reshape(8 * 2048, 352)[np.array([r * 2048 + n for r in range(8) for n in rows[:2]])],
                                     gguf.GGMLQuantizationType.Q5_K).reshape(8, 2, 512)
        d_, dm_, sc_, m_, q5_ = q5k_unpack(W[sids[0], rows[0]][None])
        mine = (d_[0][:, None, None] * sc_[0][:, :, None] * q5_[0].reshape(2, 8, 32)
                - (dm_[0][:, None] * m_[0])[:, :, None]).reshape(512)
        assert np.allclose(mine, deq[0, 0], rtol=0, atol=1e-6), 'q5k_unpack disagrees with gguf.quants.dequantize'
        # Bar: the kernel computes Q5_K x Q8_1 (< 1e-5 of the MoE delta from the float64 sum).
        # Against unquantized FP32 activations the difference is the int8 quantization of x
        # (llama.cpp's MMVQ path carries the same); it is reported, with a 3e-2 sanity bound.
        if not (e1 < 1e-5 and e2 < 3e-2):
            raise SystemExit(f'FAIL down_q8 blk.{L}: exact {e1:.3g} (bar 1e-5), FP32 {e2:.3g} (bound 3e-2)')
        print(f'ok   down_q8 blk.{L} k_moe_down_q5k_q8_shared_2w ({len(rows)} rows): Q5_K x Q8_1 error {e1:.3g} '
              f'of the MoE delta (< 1e-5); vs FP32 activations {e2:.3g}')


CHECKS = {'k4096': check_k4096, 'norm': check_norm, 'rank': check_rank, 'gu_q8': check_gu_q8, 'down_q8': check_down_q8}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    import gguf
    prog = Program(sys.argv[1])
    d3.GGUF = {t.name: t for t in gguf.GGUFReader(sys.argv[2]).tensors}
    rng = np.random.default_rng(20261214)
    for name in (sys.argv[3:] or list(CHECKS)):
        CHECKS[name](prog, rng)
    print('all requested D7 checks passed')


if __name__ == '__main__':
    main()
