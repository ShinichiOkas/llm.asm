#!/usr/bin/env python3
"""gen_gemv_dmt.py - multi-token GEMV for dense f32 / f16 / bf16 weights (RDNA2 wave32).

  tools/gen_gemv_dmt.py f32  > gemv_f32_mt_kernel.s   (also f16, bf16)

y_t[r] = sum_k W[r][k] x_t[k] for up to 4 tokens per launch. One wave = one
row (grid N * 32 work-items, any N; workgroups of 256 = 8 rows, the last one
may be partial). Lane l takes columns 4l..4l+3 of every 128-column step
(K % 256 == 0: two steps per loop iteration).

kernarg: +0 W [N][K], +16 x, +24 y, +32 u32 K, +36 u32 ntok (1..4),
         +40 u32 x stride, +44 u32 y stride (bytes)
"""
import sys

kind = sys.argv[1]
assert kind in ("f32", "f16", "bf16")
o = []
e = o.append
NT = 4
e(f"// kd: name=gemv_{kind}_mt karg=48 lds=0 vgprs=96 rsrc2=RSRC2_KARG_TGIDX")
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")
WB = 4 if kind == "f32" else 2           # bytes per weight
X0 = 16                                  # x: 2 steps x 4 tokens x 4 = v16..v47
W0 = 48                                  # w: 2 steps x 4 = v48..v55 (raw)
WF = 56                                  # w as f32: v56..v63
ACC = 64                                 # v64..v67
RED = 68                                 # v68..v71
e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
e("  v_lshrrev_b32 v1, 5, v0")
e("  v_readfirstlane_b32 s16, v1")
e("  v_and_b32 v1, 31, v0")
e("  s_lshl_b32 s17, s2, 3")
e("  s_add_u32 s16, s17, s16")              # row
e("  v_lshlrev_b32 v2, 4, v1")              # x: lane * 16
e(f"  v_lshlrev_b32 v3, {(4 * WB).bit_length() - 1}, v1")   # w: lane * 4 * WB
for t in range(NT):
    e(f"  v_mov_b32 v{ACC + t}, 0")
e("  s_waitcnt lgkmcnt(0)")
e("  s_lshr_b32 s18, s12, 8")               # iterations of 256 columns
e("  s_sub_u32 s19, s13, 1")
for t in range(NT):
    e(f"  s_min_u32 s17, s19, {t}")
    e("  s_mul_i32 s17, s17, s14")
    e(f"  s_add_u32 s{48 + 2 * t}, s8, s17")
    e(f"  s_addc_u32 s{49 + 2 * t}, s9, 0")
    e(f"  s_mul_i32 s17, s15, {t}")
    e(f"  s_add_u32 s{56 + 2 * t}, s10, s17")
    e(f"  s_addc_u32 s{57 + 2 * t}, s11, 0")
e(f"  s_mul_i32 s17, s16, s12")
if WB == 4:
    e("  s_lshl_b32 s17, s17, 2")
else:
    e("  s_lshl_b32 s17, s17, 1")
e("  s_add_u32 s20, s4, s17")
e("  s_addc_u32 s21, s5, 0")
e("  s_movk_i32 s22, 0x400")                 # x advance per iteration (256 floats)
e(f"  s_movk_i32 s23, 0x{256 * WB:x}")       # w advance
e(".Lloop:")
for st in range(2):
    xo = 512 * st
    for t in range(NT):
        b = X0 + 16 * st + 4 * t
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v2, s[{48 + 2 * t}:{49 + 2 * t}] offset:{xo}")
    wo = 128 * WB * st
    b = W0 + 4 * st
    if WB == 4:
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, s[20:21] offset:{wo}")
    else:
        e(f"  global_load_dwordx2 v[{b}:{b + 1}], v3, s[20:21] offset:{wo}")
e("  s_waitcnt vmcnt(0)")
for st in range(2):
    b = W0 + 4 * st
    f = WF + 4 * st
    if kind == "f32":
        wv = [b + i for i in range(4)]
    elif kind == "f16":
        e(f"  v_cvt_f32_f16 v{f}, v{b}")
        e(f"  v_lshrrev_b32 v{f + 1}, 16, v{b}")
        e(f"  v_cvt_f32_f16 v{f + 1}, v{f + 1}")
        e(f"  v_cvt_f32_f16 v{f + 2}, v{b + 1}")
        e(f"  v_lshrrev_b32 v{f + 3}, 16, v{b + 1}")
        e(f"  v_cvt_f32_f16 v{f + 3}, v{f + 3}")
        wv = [f + i for i in range(4)]
    else:
        e(f"  v_lshlrev_b32 v{f}, 16, v{b}")
        e(f"  v_and_b32 v{f + 1}, 0xffff0000, v{b}")
        e(f"  v_lshlrev_b32 v{f + 2}, 16, v{b + 1}")
        e(f"  v_and_b32 v{f + 3}, 0xffff0000, v{b + 1}")
        wv = [f + i for i in range(4)]
    for t in range(NT):
        xb = X0 + 16 * st + 4 * t
        for i in range(4):
            e(f"  v_fmac_f32 v{ACC + t}, v{wv[i]}, v{xb + i}")
e("  v_add_nc_u32 v2, s22, v2")
e("  v_add_nc_u32 v3, s23, v3")
e("  s_sub_u32 s18, s18, 1")
e("  s_cmp_lg_u32 s18, 0")
e("  s_cbranch_scc1 .Lloop")
for m in (16, 8, 4, 2, 1):
    for t in range(NT):
        e(f"  ds_swizzle_b32 v{RED + t}, v{ACC + t} offset:swizzle(SWAP,{m})")
    e("  s_waitcnt lgkmcnt(0)")
    for t in range(NT):
        e(f"  v_add_f32 v{ACC + t}, v{ACC + t}, v{RED + t}")
e("  s_mov_b32 exec_lo, 1")
e("  v_mov_b32 v2, 0")
e("  s_lshl_b32 s17, s16, 2")
for t in range(NT):
    e(f"  s_cmp_le_u32 s13, {t}")
    e("  s_cbranch_scc1 .Ldone")
    e(f"  s_add_u32 s24, s{56 + 2 * t}, s17")
    e(f"  s_addc_u32 s25, s{57 + 2 * t}, 0")
    e(f"  global_store_dword v2, v{ACC + t}, s[24:25]")
e(".Ldone:")
e("  s_endpgm")
print("\n".join(o))
