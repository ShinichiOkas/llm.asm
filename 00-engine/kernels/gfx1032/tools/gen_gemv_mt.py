#!/usr/bin/env python3
"""gen_gemv_mt.py - multi-token GEMV kernels for batched prefill (RDNA2 wave32).

  tools/gen_gemv_mt.py q8  > gemv_q8_mt_kernel.s
  tools/gen_gemv_mt.py q5k > gemv_q5k_mt_kernel.s

y_t[r] = sum_k W[r][k] x_t[k] for up to 4 tokens t per launch, so every weight
byte is read once for 4 tokens. One wave = 4 rows, 8 waves per 256-thread
workgroup, grid N * 8 work-items (N % 4 == 0; the last workgroup may be
partial). Each lane owns one 32-value sub-block per iteration (1024 columns
per iteration, K % 1024 == 0) and keeps that sub-block of all 4 tokens' x in
registers; a weight value is decoded once and multiplied into 4 sums.

kernarg: +0 W0, +8 W1, +16 x, +24 y, +32 u32 K, +36 u32 ntok (1..4),
         +40 u32 x stride, +44 u32 y stride (bytes), +48 W2, +56 W3
  q8:  W0 = Q8_0-SoA q bytes [N][K], W1 = f16 scales [N][K / 32]
  q5k: W0 = Q, W1 = QH, W2 = S, W3 = D (repacked Q5_K, see gen_gemv_k.py)
Tokens t >= ntok read token ntok - 1 and store nothing.
"""
import sys

kind = sys.argv[1]
assert kind in ("q8", "q5k")
o = []
e = o.append
NT = 4
X = 16                                   # v16..v143: x of 4 tokens (32 each)


def xr(t, i):
    return X + 32 * t + i


if kind == "q8":
    e("// kd: name=gemv_q8_mt karg=48 lds=0 vgprs=208 rsrc2=RSRC2_KARG_TGIDX")
    regions = [("Q", 4, None, 64, 32, 0x400), ("SC", 6, 4, 72, 2, 0x40)]   # name, kpair, K>>sh, first, lane mult, adv
    per_row = 9
    RB = 144
    ACC, T, SX, C, TMP, TA = 180, 196, 200, 204, 205, 206
else:
    e("// kd: name=gemv_q5k_mt karg=64 lds=0 vgprs=208 rsrc2=RSRC2_KARG_TGIDX")
    regions = [("Q", 4, 1, 64, 16, 0x200), ("QH", 6, 3, 72, 4, 0x80),
               ("S", 40, 4, 80, 2, 0x40), ("D", 42, 6, 88, None, 0x10)]
    per_row = 7
    RB = 144
    ACC, T, SX, C, TMP, TS, TA, TB = 172, 188, 192, 196, 197, 198, 199, 200
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")

e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
if kind == "q5k":
    e("  s_load_dwordx4 s[40:43], s[0:1], 0x30")
e("  v_lshrrev_b32 v1, 5, v0")
e("  v_readfirstlane_b32 s16, v1")
e("  v_and_b32 v1, 31, v0")
e("  s_lshl_b32 s17, s2, 5")
e("  s_lshl_b32 s16, s16, 2")
e("  s_add_u32 s16, s17, s16")            # first row of this wave
e("  v_lshlrev_b32 v2, 7, v1")            # x: lane * 128
lane_reg = {}
vr = 3
for name, kp, sh, first, mult, adv in regions:
    if mult is None:                       # D: (lane / 8) * 4
        e(f"  v_lshrrev_b32 v{vr}, 3, v1")
        e(f"  v_lshlrev_b32 v{vr}, 2, v{vr}")
    else:
        e(f"  v_lshlrev_b32 v{vr}, {mult.bit_length() - 1}, v1")
    lane_reg[name] = vr
    vr += 1
for i in range(16):
    e(f"  v_mov_b32 v{ACC + i}, 0")
e("  s_mov_b32 s27, 0x0f0f0f0f")
if kind == "q8":
    e("  s_mov_b32 s29, 0x80808080")
    e("  s_mov_b32 s30, 0xc3000000")      # -128.0
else:
    e("  s_mov_b32 s29, 0x10101010")
e("  s_movk_i32 s20, 0x1000")             # x advance
adv_sg = {}
for k, (name, *_r) in enumerate(regions):
    adv_sg[name] = 21 + k
    e(f"  s_movk_i32 s{21 + k}, 0x{regions[k][5]:x}")
e("  s_waitcnt lgkmcnt(0)")
e("  s_lshr_b32 s18, s12, 10")            # iterations
e("  s_sub_u32 s19, s13, 1")              # last token
for t in range(NT):
    e(f"  s_min_u32 s17, s19, {t}")
    e("  s_mul_i32 s17, s17, s14")
    e(f"  s_add_u32 s{48 + 2 * t}, s8, s17")
    e(f"  s_addc_u32 s{49 + 2 * t}, s9, 0")
    e(f"  s_mul_i32 s17, s15, {t}")
    e(f"  s_add_u32 s{56 + 2 * t}, s10, s17")
    e(f"  s_addc_u32 s{57 + 2 * t}, s11, 0")
for name, kp, sh, first, mult, adv in regions:
    if sh is None:
        e("  s_mov_b32 s26, s12")
    else:
        e(f"  s_lshr_b32 s26, s12, {sh}")
    e("  s_mul_i32 s17, s16, s26")
    e(f"  s_add_u32 s{first}, s{kp}, s17")
    e(f"  s_addc_u32 s{first + 1}, s{kp + 1}, 0")
    for r in range(1, 4):
        b = first + 2 * r
        e(f"  s_add_u32 s{b}, s{b - 2}, s26")
        e(f"  s_addc_u32 s{b + 1}, s{b - 1}, 0")


def pair(name, r):
    first = [g for g in regions if g[0] == name][0][3]
    return f"s[{first + 2 * r}:{first + 2 * r + 1}]"


def rb(r):
    return RB + per_row * r


if kind == "q8":
    e("  s_cmp_eq_u32 s18, 0")
    e("  s_cbranch_scc0 .Lloop")
    e("  s_mov_b32 s18, 1")
    e("  s_mov_b32 exec_lo, 0xffff")
e(".Lloop:")
for t in range(NT):
    for i in range(8):
        e(f"  global_load_dwordx4 v[{xr(t, 4 * i)}:{xr(t, 4 * i + 3)}], v2, s[{48 + 2 * t}:{49 + 2 * t}] offset:{16 * i}")
for r in range(4):
    b = rb(r)
    if kind == "q8":
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v{lane_reg['Q']}, {pair('Q', r)}")
        e(f"  global_load_dwordx4 v[{b + 4}:{b + 7}], v{lane_reg['Q']}, {pair('Q', r)} offset:16")
        e(f"  global_load_ushort v{b + 8}, v{lane_reg['SC']}, {pair('SC', r)}")
    else:
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v{lane_reg['Q']}, {pair('Q', r)}")
        e(f"  global_load_dword v{b + 4}, v{lane_reg['QH']}, {pair('QH', r)}")
        e(f"  global_load_ushort v{b + 5}, v{lane_reg['S']}, {pair('S', r)}")
        e(f"  global_load_dword v{b + 6}, v{lane_reg['D']}, {pair('D', r)}")
e("  s_waitcnt vmcnt(0)")
for t in range(NT):
    e(f"  v_add_f32 v{SX + t}, v{xr(t, 0)}, v{xr(t, 1)}")
    for i in range(2, 32):
        e(f"  v_add_f32 v{SX + t}, v{xr(t, i)}, v{SX + t}")


def dot4(src, xoff):
    for bb in range(4):
        e(f"  v_cvt_f32_ubyte{bb} v{C}, v{src}")
        for t in range(NT):
            e(f"  v_fmac_f32 v{T + t}, v{C}, v{xr(t, xoff + bb)}")


for r in range(4):
    b = rb(r)
    for t in range(NT):
        e(f"  v_mov_b32 v{T + t}, 0")
    if kind == "q8":
        for w in range(8):
            e(f"  v_xor_b32 v{TMP}, s29, v{b + w}")       # q + 128 as unsigned bytes
            dot4(TMP, 4 * w)
        for t in range(NT):
            e(f"  v_fmac_f32 v{T + t}, s30, v{SX + t}")
        e(f"  v_cvt_f32_f16 v{TA}, v{b + 8}")
        for t in range(NT):
            e(f"  v_fmac_f32 v{ACC + 4 * r + t}, v{TA}, v{T + t}")
    else:
        for w in range(4):
            e(f"  v_and_b32 v{TMP}, s27, v{b + w}")
            e(f"  v_lshlrev_b32 v{TS}, {4 - w}, v{b + 4}")
            e(f"  v_and_or_b32 v{TMP}, v{TS}, s29, v{TMP}")
            dot4(TMP, 4 * w)
            e(f"  v_lshrrev_b32 v{TMP}, 4, v{b + w}")
            e(f"  v_and_b32 v{TMP}, s27, v{TMP}")
            hs = b + 4
            if w:
                e(f"  v_lshrrev_b32 v{TS}, {w}, v{b + 4}")
                hs = TS
            e(f"  v_and_or_b32 v{TMP}, v{hs}, s29, v{TMP}")
            dot4(TMP, 16 + 4 * w)
        e(f"  v_cvt_f32_f16 v{TA}, v{b + 6}")             # d
        e(f"  v_cvt_f32_ubyte0 v{C}, v{b + 5}")           # sc
        e(f"  v_mul_f32 v{TA}, v{TA}, v{C}")
        e(f"  v_lshrrev_b32 v{TB}, 16, v{b + 6}")
        e(f"  v_cvt_f32_f16 v{TB}, v{TB}")                # dmin
        e(f"  v_cvt_f32_ubyte1 v{C}, v{b + 5}")           # m
        e(f"  v_mul_f32 v{TB}, v{TB}, v{C}")
        for t in range(NT):
            a = ACC + 4 * r + t
            e(f"  v_fmac_f32 v{a}, v{TA}, v{T + t}")
            e(f"  v_mul_f32 v{C}, v{TB}, v{SX + t}")
            e(f"  v_sub_f32 v{a}, v{a}, v{C}")
e("  v_add_nc_u32 v2, s20, v2")
for name, *_r in regions:
    e(f"  v_add_nc_u32 v{lane_reg[name]}, s{adv_sg[name]}, v{lane_reg[name]}")
e("  s_sub_u32 s18, s18, 1")
e("  s_cmp_lg_u32 s18, 0")
e("  s_cbranch_scc1 .Lloop")
if kind == "q8":
    e("  s_mov_b32 exec_lo, -1")
# reduce the 16 sums over the wave (temporaries: the x registers)
for m in (16, 8, 4, 2, 1):
    for i in range(16):
        e(f"  ds_swizzle_b32 v{X + i}, v{ACC + i} offset:swizzle(SWAP,{m})")
    e("  s_waitcnt lgkmcnt(0)")
    for i in range(16):
        e(f"  v_add_f32 v{ACC + i}, v{ACC + i}, v{X + i}")
e("  s_mov_b32 exec_lo, 1")
e("  v_mov_b32 v2, 0")
e("  s_lshl_b32 s17, s16, 2")
for t in range(NT):
    e(f"  s_cmp_le_u32 s13, {t}")
    e(f"  s_cbranch_scc1 .Ldone")
    for r in range(4):
        e(f"  v_mov_b32 v{32 + r}, v{ACC + 4 * r + t}")
    e(f"  s_add_u32 s24, s{56 + 2 * t}, s17")
    e(f"  s_addc_u32 s25, s{57 + 2 * t}, 0")
    e("  global_store_dwordx4 v2, v[32:35], s[24:25]")
e(".Ldone:")
e("  s_endpgm")
print("\n".join(o))
