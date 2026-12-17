#!/usr/bin/env python3
"""gen_hcup_mt.py - write hcup_mt_kernel.s: hcup (see gen_hcup.py) for up to 4 tokens.

One wave per output i < 2048 (grid 2048 * 32). Each Q6_K up row is decoded
once and used for all tokens:
  h_t = silu(s_in * li_t), g_{t,s} = U[s * 2048 + i] . h_t (s < 4 streams)
  out_t[i] = s_out * sum_s xn_t[s * 2048 + i] * sigmoid(g_{t,s})
kernarg: +0 U, +8 li, +16 xn, +24 out, +32 f32 s_in, +36 f32 s_out,
         +40 u32 li stride, +44 u32 xn stride, +48 u32 out stride, +52 u32 ntok
"""
o = []
e = o.append
NT = 4
e("// kd: name=hcup_mt karg=56 lds=0 vgprs=120 rsrc2=RSRC2_KARG_TGIDX")
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")
H, XN, Q, ACC, RED = 8, 40, 56, 80, 104
TQ, TH, TW, TS0, TS1, TX = 96, 97, 98, 99, 100, 101


def h(t, m):
    return H + 8 * t + m


def acc(s, t):
    return ACC + 4 * s + t


e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
e("  s_load_dwordx2 s[16:17], s[0:1], 0x30")
e("  v_lshrrev_b32 v1, 5, v0")
e("  v_readfirstlane_b32 s18, v1")
e("  v_and_b32 v1, 31, v0")              # lane
e("  v_lshlrev_b32 v2, 2, v1")
e("  s_lshl_b32 s19, s2, 3")
e("  s_add_u32 s19, s19, s18")            # i
e("  s_lshl_b32 s21, s19, 2")             # i * 4
e("  s_waitcnt lgkmcnt(0)")
e("  s_sub_u32 s22, s17, 1")              # last token
for t in range(NT):
    e(f"  s_min_u32 s20, s22, {t}")
    e("  s_mul_i32 s23, s20, s14")
    e(f"  s_add_u32 s{26 + 2 * t}, s6, s23")
    e(f"  s_addc_u32 s{27 + 2 * t}, s7, 0")
    e("  s_mul_i32 s23, s20, s15")
    e(f"  s_add_u32 s{34 + 2 * t}, s8, s23")
    e(f"  s_addc_u32 s{35 + 2 * t}, s9, 0")
    e(f"  s_mul_i32 s23, s16, {t}")
    e(f"  s_add_u32 s{42 + 2 * t}, s10, s23")
    e(f"  s_addc_u32 s{43 + 2 * t}, s11, 0")
for t in range(NT):
    for m in range(8):
        e(f"  global_load_dword v{h(t, m)}, v2, s[{26 + 2 * t}:{27 + 2 * t}] offset:{128 * m}")
    for s in range(4):
        e(f"  v_mov_b32 v{TX}, {s * 8192}")
        e(f"  v_add_nc_u32 v{TX}, s21, v{TX}")
        e(f"  global_load_dword v{XN + 4 * t + s}, v{TX}, s[{34 + 2 * t}:{35 + 2 * t}]")
OFF = [0, 32, 128, 64, 96, 160]          # n = 0: ql a, ql b, qh; n = 1: same
for s in range(4):
    sb = 50 + 2 * s
    e("  s_mul_i32 s23, s19, 224")
    e(f"  s_add_u32 s23, s23, {s * 2048 * 224}")
    e(f"  s_add_u32 s{sb}, s4, s23")
    e(f"  s_addc_u32 s{sb + 1}, s5, 0")
    e(f"  s_load_dwordx4 s[{60 + 8 * s}:{63 + 8 * s}], s[{sb}:{sb + 1}], 0xc0")
    e(f"  s_load_dword s{64 + 8 * s}, s[{sb}:{sb + 1}], 0xd0")
    for k, off in enumerate(OFF):
        e(f"  global_load_ubyte v{Q + 6 * s + k}, v1, s[{sb}:{sb + 1}] offset:{off}")
e("  v_cmp_le_u32 s92, 16, v1")            # lanes 16..31 take the odd scale
e("  s_mov_b32 s93, 0xbfb8aa3b")
e("  s_waitcnt vmcnt(0) lgkmcnt(0)")
for t in range(NT):
    for m in range(8):                     # h = silu(s_in * li)
        v = h(t, m)
        e(f"  v_mul_f32 v{v}, s12, v{v}")
        e(f"  v_mul_f32 v{TQ}, s93, v{v}")
        e(f"  v_exp_f32 v{TQ}, v{TQ}")
        e(f"  v_add_f32 v{TQ}, 1.0, v{TQ}")
        e(f"  v_rcp_f32 v{TQ}, v{TQ}")
        e(f"  v_mul_f32 v{v}, v{v}, v{TQ}")
for s in range(4):
    for t in range(NT):
        e(f"  v_mov_b32 v{acc(s, t)}, 0")
    for n in range(2):
        va, vb, vh = (Q + 6 * s + 3 * n + k for k in range(3))
        for mm in range(4):
            src = va if mm % 2 == 0 else vb
            lo = 0 if mm < 2 else 4
            e(f"  v_bfe_u32 v{TQ}, v{src}, {lo}, 4")
            e(f"  v_bfe_u32 v{TH}, v{vh}, {2 * mm}, 2")
            e(f"  v_lshl_or_b32 v{TQ}, v{TH}, 4, v{TQ}")
            e(f"  v_subrev_nc_u32 v{TQ}, 32, v{TQ}")
            e(f"  v_cvt_f32_i32 v{TQ}, v{TQ}")
            k0 = n * 8 + 2 * mm
            for kk, vd in ((k0, TS0), (k0 + 1, TS1)):
                sd = 60 + 8 * s + kk // 4
                e(f"  s_bfe_i32 s23, s{sd}, {((kk % 4) * 8) | (8 << 16)}")
                e(f"  v_cvt_f32_i32 v{vd}, s23")
            e(f"  v_cndmask_b32_e64 v{TS0}, v{TS0}, v{TS1}, s92")
            e(f"  v_mul_f32 v{TW}, v{TQ}, v{TS0}")
            for t in range(NT):
                e(f"  v_fmac_f32 v{acc(s, t)}, v{TW}, v{h(t, 4 * n + mm)}")
for k in (16, 8, 4, 2, 1):
    for i in range(16):
        e(f"  ds_swizzle_b32 v{RED + i}, v{ACC + i} offset:swizzle(SWAP,{k})")
    e("  s_waitcnt lgkmcnt(0)")
    for i in range(16):
        e(f"  v_add_f32 v{ACC + i}, v{ACC + i}, v{RED + i}")
e("  s_mov_b32 exec_lo, 1")
for s in range(4):
    e(f"  v_cvt_f32_f16 v{TQ}, s{64 + 8 * s}")
    for t in range(NT):
        a = acc(s, t)
        e(f"  v_mul_f32 v{a}, v{a}, v{TQ}")
        e(f"  v_mul_f32 v{a}, s93, v{a}")
        e(f"  v_exp_f32 v{a}, v{a}")
        e(f"  v_add_f32 v{a}, 1.0, v{a}")
        e(f"  v_rcp_f32 v{a}, v{a}")
e(f"  v_mov_b32 v{TX}, s21")
for t in range(NT):
    e(f"  s_cmp_le_u32 s17, {t}")
    e("  s_cbranch_scc1 .Ldone")
    e(f"  v_mul_f32 v{TW}, v{XN + 4 * t}, v{acc(0, t)}")
    for s in range(1, 4):
        e(f"  v_fmac_f32 v{TW}, v{XN + 4 * t + s}, v{acc(s, t)}")
    e(f"  v_mul_f32 v{TW}, s13, v{TW}")
    e(f"  global_store_dword v{TX}, v{TW}, s[{42 + 2 * t}:{43 + 2 * t}]")
e(".Ldone:")
e("  s_endpgm")
print("\n".join(o))
