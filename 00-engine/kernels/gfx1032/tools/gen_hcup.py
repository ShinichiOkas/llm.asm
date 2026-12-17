#!/usr/bin/env python3
"""gen_hcup.py - write hcup_kernel.s: the up half of a Qwen4 hyper-connection mix (RDNA2).

One wave per output i < 2048 (grid 2048 * 32, groups of 256). With the Q6_K
up matrix U [8192][256] (rows repacked to 224 bytes: ql[128] qh[64] sc[16] d):
  h = silu(s_in * li[0..255])
  g_t = U[t * 2048 + i] . h,   t < 4
  out[i] = s_out * sum_t xn[t * 2048 + i] * sigmoid(g_t)
Lane l holds elements n * 128 + l + 32 m (n < 2, m < 4) of h and of each row.
kernarg: +0 U, +8 li, +16 xn [4][2048], +24 out [2048], +32 f32 s_in, +36 f32 s_out
"""
o = []
e = o.append
e("// kd: name=hcup karg=40 lds=0 vgprs=72 rsrc2=RSRC2_KARG_TGIDX")
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")
e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
e("  s_load_dwordx2 s[12:13], s[0:1], 0x20")
e("  v_lshrrev_b32 v1, 5, v0")
e("  v_readfirstlane_b32 s14, v1")
e("  v_and_b32 v1, 31, v0")              # lane
e("  v_lshlrev_b32 v2, 2, v1")
e("  s_lshl_b32 s15, s2, 3")
e("  s_add_u32 s15, s15, s14")            # i
e("  s_lshl_b32 s16, s15, 2")             # i * 4
e("  s_waitcnt lgkmcnt(0)")
for m in range(8):
    e(f"  global_load_dword v{8 + m}, v2, s[6:7] offset:{128 * m}")
for t in range(4):
    e(f"  v_mov_b32 v4, {t * 8192}")
    e("  v_add_nc_u32 v4, s16, v4")
    e(f"  global_load_dword v{16 + t}, v4, s[8:9]")
OFF = [0, 32, 128, 64, 96, 160]          # n = 0: ql a, ql b, qh; n = 1: same
for t in range(4):
    sb = 20 + 2 * t
    e(f"  s_mul_i32 s17, s15, 224")
    e(f"  s_add_u32 s17, s17, {t * 2048 * 224}")
    e(f"  s_add_u32 s{sb}, s4, s17")
    e(f"  s_addc_u32 s{sb + 1}, s5, 0")
    e(f"  s_load_dwordx4 s[{28 + 8 * t}:{31 + 8 * t}], s[{sb}:{sb + 1}], 0xc0")
    e(f"  s_load_dword s{32 + 8 * t}, s[{sb}:{sb + 1}], 0xd0")
    for k, off in enumerate(OFF):
        e(f"  global_load_ubyte v{24 + 6 * t + k}, v1, s[{sb}:{sb + 1}] offset:{off}")
e("  v_cmp_le_u32 s60, 16, v1")            # lanes 16..31 take the odd scale
e("  s_mov_b32 s61, 0xbfb8aa3b")
e("  s_waitcnt vmcnt(28)")                 # li[0..7] ready; overlap silu(li) with xn + U loads
for m in range(8):                         # h = silu(s_in * li)
    v = 8 + m
    e(f"  v_mul_f32 v{v}, s12, v{v}")
    e(f"  v_mul_f32 v48, s61, v{v}")
    e("  v_exp_f32 v48, v48")
    e("  v_add_f32 v48, 1.0, v48")
    e("  v_rcp_f32 v48, v48")
    e(f"  v_mul_f32 v{v}, v{v}, v48")
for t in range(4):
    acc = 61 + t
    if t == 0:
        e(f"  s_waitcnt vmcnt({(3 - t) * 6}) lgkmcnt(0)")
    else:
        e(f"  s_waitcnt vmcnt({(3 - t) * 6})")
    e(f"  v_mov_b32 v{acc}, 0")
    for n in range(2):
        va, vb, vh = (24 + 6 * t + 3 * n + k for k in range(3))
        for mm in range(4):
            src = va if mm % 2 == 0 else vb
            lo = 0 if mm < 2 else 4
            e(f"  v_bfe_u32 v49, v{src}, {lo}, 4")
            e(f"  v_bfe_u32 v50, v{vh}, {2 * mm}, 2")
            e("  v_lshl_or_b32 v49, v50, 4, v49")
            e("  v_subrev_nc_u32 v49, 32, v49")
            e("  v_cvt_f32_i32 v49, v49")
            e(f"  v_mul_f32 v49, v49, v{8 + 4 * n + mm}")
            k0 = n * 8 + 2 * mm
            for kk, vd in ((k0, 51), (k0 + 1, 52)):
                sd = 28 + 8 * t + kk // 4
                e(f"  s_bfe_i32 s17, s{sd}, {((kk % 4) * 8) | (8 << 16)}")
                e(f"  v_cvt_f32_i32 v{vd}, s17")
            e("  v_cndmask_b32_e64 v51, v51, v52, s60")
            e(f"  v_fmac_f32 v{acc}, v49, v51")
for k in (16, 8, 4, 2, 1):
    for t in range(4):
        e(f"  ds_swizzle_b32 v{53 + t}, v{61 + t} offset:swizzle(SWAP,{k})")
    e("  s_waitcnt lgkmcnt(0)")
    for t in range(4):
        e(f"  v_add_f32 v{61 + t}, v{61 + t}, v{53 + t}")
e("  s_mov_b32 exec_lo, 1")
for t in range(4):
    acc = 61 + t
    e(f"  v_cvt_f32_f16 v53, s{32 + 8 * t}")
    e(f"  v_mul_f32 v{acc}, v{acc}, v53")
    e(f"  v_mul_f32 v{acc}, s61, v{acc}")
    e(f"  v_exp_f32 v{acc}, v{acc}")
    e(f"  v_add_f32 v{acc}, 1.0, v{acc}")
    e(f"  v_rcp_f32 v{acc}, v{acc}")
e("  v_mul_f32 v5, v16, v61")
e("  v_fmac_f32 v5, v17, v62")
e("  v_fmac_f32 v5, v18, v63")
e("  v_fmac_f32 v5, v19, v64")
e("  v_mul_f32 v5, s13, v5")
e("  v_mov_b32 v6, s16")
e("  global_store_dword v6, v5, s[10:11]")
e("  s_endpgm")
print("\n".join(o))
