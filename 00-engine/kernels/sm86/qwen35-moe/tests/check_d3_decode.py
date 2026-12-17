"""A/B checks for the SM120 D3 decode kernels (kernels_sm120.asm, -DNO_D3_*).

uv run --with numpy --with gguf python3 tests/check_d3_decode.py build/kernels.o Qwen3.5-35B-A3B-Q4_K_M.gguf

build/kernels.o must be the -DSASS_SM120 build. Each D3 kernel runs next to the kernel it
replaces in tests/sass_emu.py (a CPU emulator of the pack's SASS subset, SM120
encodings) on real 35B tensors and seeded inputs, and every output word must match bit
for bit. The emulator ignores timing; tests/sm120_sched_check.py covers the schedule.
"""
import struct
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sass_emu_dec import Args, Memory, Program, launch  # noqa: E402

f32 = np.float32
GGUF = None


def tensor(name):
    return np.asarray(GGUF[name].data)


def planar_q8(rows):
    """GGUF Q8_0 rows [n, k/32*34] -> k_q8_planar rows (k int8, then k/32 fp16 scales)."""
    n, rb = rows.shape
    k = rb // 34 * 32
    blk = rows.reshape(n, k // 32, 34)
    out = np.zeros((n, rb), np.uint8)
    out[:, :k] = blk[:, :, 2:].reshape(n, k)
    out[:, k:k + k // 16] = blk[:, :, :2].reshape(n, k // 16)
    return out


def q8_1_input(rng, k):
    xq = rng.integers(-127, 128, k).astype(np.int8)
    d = (rng.random(k // 32) * 0.02 + 1e-3).astype(f32)
    s = (d * xq.reshape(-1, 32).sum(1) * 0.125).astype(f32)   # k_quant_q8_1_vec's s_x8 (each of 8 lanes adds it)
    return xq, np.stack([d, s], 1).reshape(-1).astype(f32)


def same(name, a, b):
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    bad = np.nonzero(a.view(np.uint32) != b.view(np.uint32))[0]
    if len(bad):
        raise SystemExit(f'FAIL {name}: {len(bad)}/{a.size} words differ, first at {bad[0]}: {a[bad[0]]!r} vs {b[bad[0]]!r}')
    print(f'ok   {name}: {a.size} outputs bit-identical')


# ---------------------------------------------------------------- Cut 1: BF16 router
def check_router(prog, rng, layers):
    changed = 0
    total = 0
    for L in range(layers):
        for nm in (f'blk.{L}.ffn_gate_inp.weight', f'blk.{L}.ffn_gate_inp_shexp.weight'):
            w = tensor(nm).astype(f32).reshape(-1)
            low = w.view(np.uint32) & 0xffff
            if low.any():
                raise SystemExit(f'FAIL router: {nm} has {int((low != 0).sum())} weights with low bits set (host keeps F32)')
            changed += int((w.astype(np.float16).astype(f32) != w).sum())
            total += w.size
    print(f'ok   router: all {total} ROUTER/SROUTER weights of {layers} layers are exact in BF16 '
          f'(FP16 would round {changed} of them)')
    for L in (0, layers - 1):
        w = tensor(f'blk.{L}.ffn_gate_inp.weight').astype(f32).reshape(256, 2048)
        ws = tensor(f'blk.{L}.ffn_gate_inp_shexp.weight').astype(f32).reshape(1, 2048)
        x = (rng.standard_normal(2048) * 0.5).astype(f32)
        mem = Memory()
        w_va, ws_va, x_va = mem.alloc(w), mem.alloc(ws), mem.alloc(x)
        b16 = mem.alloc(np.zeros(256 * 2048 // 2, np.uint32))
        s16 = mem.alloc(np.zeros(2048 // 2, np.uint32))
        launch(prog, mem, 'k_f32_to_bf16', Args().u64(0, b16).u64(8, w_va).b, (256, 1, 1), 256)
        launch(prog, mem, 'k_f32_to_bf16', Args().u64(0, s16).u64(8, ws_va).b, (1, 1, 1), 256)
        got = mem.arr(b16, np.uint16, 256 * 2048)
        want = (w.view(np.uint32) >> 16).astype(np.uint16).reshape(-1)
        assert np.array_equal(got, want), 'k_f32_to_bf16 copy differs'
        ya, yb = mem.alloc(np.zeros(257, f32)), mem.alloc(np.zeros(257, f32))
        base = Args().u64(0x08, x_va).u32(0x18, 256).u32(0x1c, 2048).u32(0x20, 8192)
        a = Args(); a.b[:] = base.b
        a.u64(0x00, w_va).u64(0x10, ya).u64(0x28, ws_va).u64(0x30, ya + 256 * 4)
        launch(prog, mem, 'k_router_gemv2048', a.b, (257, 1, 1), 256)
        a = Args(); a.b[:] = base.b
        a.u64(0x00, b16).u64(0x10, yb).u64(0x28, s16).u64(0x30, yb + 256 * 4)
        launch(prog, mem, 'k_router_bf16_gemv2048', a.b, (129, 1, 1), 256)
        same(f'router blk.{L} k_router_bf16_gemv2048 vs k_router_gemv2048 (sroute + ssroute)',
             mem.arr(yb, f32, 257), mem.arr(ya, f32, 257))
        ref = w.astype(np.float64) @ x.astype(np.float64)
        assert np.allclose(mem.arr(ya, f32, 256), ref, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- Cuts 2, 3: Q8 GEMVs
def gemv_args(w_va, y_va, m, k, rs, flags, scale_va, xq_va, xsc_va):
    return (Args().u64(0x00, w_va).u64(0x10, y_va).u32(0x18, m).u32(0x1c, k).u32(0x20, rs)
            .u32(0x24, flags).u64(0x28, scale_va).u64(0x70, xq_va).u64(0x78, xsc_va))


def check_k2048(prog, rng):
    w = planar_q8(tensor('blk.0.attn_qkv.weight')[:64])
    xq, xsc = q8_1_input(rng, 2048)
    for flags in (0, 1, 2, 3):
        mem = Memory()
        w_va, xq_va, xsc_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xsc)
        y0 = rng.standard_normal(64).astype(f32)
        ya, yb = mem.alloc(y0), mem.alloc(y0)
        sc = mem.alloc(np.array([0.37], f32))
        for name, y in (('k_gemv_q8_dp4a', ya), ('k_gemv_q8_dp4a_k2048', yb)):
            launch(prog, mem, name, gemv_args(w_va, y, 64, 2048, 2176, flags, sc, xq_va, xsc_va).b, (16, 1, 1), 128, 0xc00)
        same(f'k2048 single matrix flags={flags} (attn_qkv rows 0..63)', mem.arr(yb, f32, 64), mem.arr(ya, f32, 64))
        if flags == 0:
            d = w[:, 2048:2176].copy().view(np.float16).astype(np.float64)
            ref = (w[:, :2048].view(np.int8).astype(np.float64).reshape(64, 64, 32) * xq.reshape(64, 32)).sum(2)
            ref = (ref * d * xsc[0::2]).sum(1)
            assert np.allclose(mem.arr(ya, f32, 64), ref, rtol=1e-4, atol=1e-4), 'emulator vs numpy reference'
    # multi_proj: attn_qkv (16 rows), attn_gate (16), ssm_alpha (16), ssm_beta (16): flags = 4
    names = ['blk.0.attn_qkv.weight', 'blk.0.attn_gate.weight', 'blk.0.ssm_alpha.weight', 'blk.0.ssm_beta.weight']
    mem = Memory()
    ws = [mem.alloc(planar_q8(tensor(n)[:16])) for n in names]
    xq_va, xsc_va = mem.alloc(xq), mem.alloc(xsc)
    outs = {}
    for name in ('k_gemv_q8_dp4a', 'k_gemv_q8_dp4a_k2048'):
        ys = [mem.alloc(np.zeros(16, f32)) for _ in range(4)]
        a = gemv_args(ws[0], ys[0], 16, 2048, 2176, 4, 0, xq_va, xsc_va)
        a.u64(0x30, ws[1]).u64(0x38, ys[1]).u32(0x40, 32).u32(0x44, 64)
        a.u64(0x48, ws[2]).u64(0x50, ys[2]).u32(0x58, 48).u64(0x60, ws[3]).u64(0x68, ys[3])
        launch(prog, mem, name, a.b, (16, 1, 1), 128, 0xc00)
        outs[name] = np.concatenate([mem.arr(y, f32, 16) for y in ys])
    same('k2048 multi_proj (qkv/gate/alpha/beta, 4 x 16 rows)', outs['k_gemv_q8_dp4a_k2048'], outs['k_gemv_q8_dp4a'])
    # M = 62: the last CTA's warps 2 and 3 have no row (they stage X, then exit after the barrier)
    mem = Memory()
    w_va, xq_va, xsc_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xsc)
    outs = {}
    for name in ('k_gemv_q8_dp4a', 'k_gemv_q8_dp4a_k2048'):
        y = mem.alloc(np.full(64, 7.0, f32))
        launch(prog, mem, name, gemv_args(w_va, y, 62, 2048, 2176, 0, 0, xq_va, xsc_va).b, (16, 1, 1), 128, 0xc00)
        outs[name] = mem.arr(y, f32, 64)
    same('k2048 M = 62 (partial last CTA, rows 62/63 untouched)', outs['k_gemv_q8_dp4a_k2048'], outs['k_gemv_q8_dp4a'])


def check_k4096(prog, rng):
    for tname in ('blk.0.ssm_out.weight', 'blk.3.attn_output.weight'):
        rows = np.r_[0:24, 2040:2048]
        w = planar_q8(tensor(tname)[rows])
        xq, xsc = q8_1_input(rng, 4096)
        for flags in (1, 0, 2):
            mem = Memory()
            w_va, xq_va, xsc_va = mem.alloc(w), mem.alloc(xq), mem.alloc(xsc)
            y0 = rng.standard_normal(32).astype(f32)
            sc = mem.alloc(np.array([-0.81], f32))
            outs = {}
            for name, grid, block in (('k_gemv_q8_dp4a_k4096', 8, 128), ('k_gemv_q8_dp4a_k4096_2w', 32, 64),
                                      ('k_gemv_q8_dp4a_k4096_4w', 32, 128), ('k_gemv_q8_dp4a', 8, 128)):
                y = mem.alloc(y0)
                launch(prog, mem, name, gemv_args(w_va, y, 32, 4096, 4352, flags, sc, xq_va, xsc_va).b, (grid, 1, 1), block)
                outs[name] = mem.arr(y, f32, 32)
            for name in ('k_gemv_q8_dp4a_k4096_2w', 'k_gemv_q8_dp4a_k4096_4w'):
                same(f'{name} vs k_gemv_q8_dp4a_k4096 ({tname.split(".")[2]}, flags={flags})', outs[name], outs['k_gemv_q8_dp4a_k4096'])
            same(f'k_gemv_q8_dp4a_k4096 vs k_gemv_q8_dp4a ({tname.split(".")[2]}, flags={flags})',
                 outs['k_gemv_q8_dp4a_k4096'], outs['k_gemv_q8_dp4a'])


# ---------------------------------------------------------------- Cut 4: MoE down
def check_moe_down(prog, rng):
    for L in (0, 39):
        mem = Memory()
        w_va = mem.alloc(tensor(f'blk.{L}.ffn_down_exps.weight'))
        sd_va = mem.alloc(planar_q8(tensor(f'blk.{L}.ffn_down_shexp.weight')))
        x = (rng.standard_normal((8, 512)) * 0.3).astype(f32)
        sids = rng.choice(256, 8, replace=False).astype(np.uint32)
        sids[3] = 255
        p = rng.random(8).astype(f32)
        p /= p.sum()
        x_va, ids_va, p_va = mem.alloc(x), mem.alloc(sids), mem.alloc(p)
        sg_va = mem.alloc((rng.standard_normal(512) * 0.3).astype(f32))
        ss_va = mem.alloc(np.array([rng.standard_normal()], f32))
        y0 = rng.standard_normal(2048).astype(f32)
        ctas = [0, 1, 255, 300, 511]
        outs = {}
        for name in ('k_moe_down_q5k_shared_accum', 'k_moe_down_q5k_shared_pf'):
            y = mem.alloc(y0)
            a = (Args().u64(0x00, w_va).u64(0x08, x_va).u64(0x10, y).u64(0x18, ids_va).u64(0x20, p_va)
                 .u32(0x28, 2048).u32(0x2c, 512).u32(0x30, 352).u32(0x34, 8)
                 .u64(0x40, sg_va).u64(0x48, sd_va).u64(0x50, ss_va).u32(0x58, 544))
            launch(prog, mem, name, a.b, (512, 1, 1), 128, ctas=[(c, 0, 0) for c in ctas])
            outs[name] = np.concatenate([mem.arr(y, f32, 2048)[4 * c:4 * c + 4] for c in ctas])
        same(f'moe down blk.{L} k_moe_down_q5k_shared_pf vs _accum (rows of CTAs {ctas})',
             outs['k_moe_down_q5k_shared_pf'], outs['k_moe_down_q5k_shared_accum'])
        rows = [4 * c + i for c in ctas for i in range(4)]
        ref = reference_down(L, rows, sids, p, x, mem.arr(sg_va, f32, 512), float(mem.arr(ss_va, f32, 1)[0]), y0)
        assert np.allclose(outs['k_moe_down_q5k_shared_accum'], ref, rtol=1e-4, atol=1e-5), 'emulator vs numpy reference'


def dequant(name, rows, qtype):
    from gguf import quants
    return quants.dequantize(rows, qtype).astype(np.float64)


def reference_down(L, rows, sids, p, x, sg, ss, y0):
    import gguf
    w = tensor(f'blk.{L}.ffn_down_exps.weight')
    sd = dequant('', tensor(f'blk.{L}.ffn_down_shexp.weight')[rows], gguf.GGMLQuantizationType.Q8_0)
    out = []
    for i, row in enumerate(rows):
        routed = sum(float(p[r]) * float(dequant('', w[sids[r], row][None], gguf.GGMLQuantizationType.Q5_K)[0] @ x[r]) for r in range(8))
        out.append(y0[row] + routed + float(sd[i] @ sg) / (1.0 + np.exp(-ss)))
    return np.array(out)


# ---------------------------------------------------------------- Cut 5: MoE gate/up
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
        ctas = [(0, 0, 0), (5, 0, 0), (127, 3, 0), (64, 7, 0), (0, 8, 0), (127, 8, 0)]
        outs = {}
        for name in ('k_moe_gu_shared_dp4a_softmax', 'k_moe_gu_shared_dp4a_smem'):
            sup, sgate = mem.alloc(np.zeros(8 * 512, f32)), mem.alloc(np.zeros(512, f32))
            p_va = mem.alloc(logits)
            a = (Args().u64(0x00, sup).u64(0x08, g_va).u64(0x10, xq_va).u32(0x18, 512).u32(0x1c, 2048)
                 .u32(0x20, 1152).u64(0x28, u_va).u64(0x30, xds_va).u64(0x38, ids_va).u64(0x40, p_va)
                 .f32(0x48, 1.0).u64(0x50, sgate).u64(0x58, sg_w).u64(0x60, su_w).u32(0x68, 2176))
            launch(prog, mem, name, a.b, (128, 9, 1), 128, 0xc00, ctas=ctas)
            s = mem.arr(sup, f32, 8 * 512).reshape(8, 512)
            outs[name] = np.concatenate([s[r, 4 * c:4 * c + 4] for c, r, _ in ctas if r < 8]
                                        + [mem.arr(sgate, f32, 512)[4 * c:4 * c + 4] for c, r, _ in ctas if r == 8]
                                        + [mem.arr(p_va, f32, 8)])
        same(f'moe gate/up blk.{L} k_moe_gu_shared_dp4a_smem vs _softmax (sup, sgate, sprob)',
             outs['k_moe_gu_shared_dp4a_smem'], outs['k_moe_gu_shared_dp4a_softmax'])
        import gguf
        xr = (xq.reshape(-1, 32).astype(np.float64) * xds[0::2, None]).reshape(-1)
        ref = []
        for c, r, _ in ctas:
            if r == 8:
                continue
            rows = slice(4 * c, 4 * c + 4)
            g = dequant('', tensor(f'blk.{L}.ffn_gate_exps.weight')[sids[r], rows], gguf.GGMLQuantizationType.Q4_K) @ xr
            u = dequant('', tensor(f'blk.{L}.ffn_up_exps.weight')[sids[r], rows], gguf.GGMLQuantizationType.Q4_K) @ xr
            ref.append(g / (1.0 + np.exp(-g)) * u)
        n = len(ref) * 4
        assert np.allclose(outs['k_moe_gu_shared_dp4a_softmax'][:n], np.concatenate(ref), rtol=2e-3, atol=1e-4), \
            'emulator vs numpy reference'


def main():
    global GGUF
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    import gguf
    prog = Program(sys.argv[1])
    GGUF = {t.name: t for t in gguf.GGUFReader(sys.argv[2]).tensors}
    layers = sum(1 for n in GGUF if n.endswith('.ffn_gate_inp.weight'))
    rng = np.random.default_rng(20261210)
    check_router(prog, rng, layers)
    check_k2048(prog, rng)
    check_k4096(prog, rng)
    check_moe_down(prog, rng)
    check_moe_gu(prog, rng)
    print('all D3 checks passed')


if __name__ == '__main__':
    main()
