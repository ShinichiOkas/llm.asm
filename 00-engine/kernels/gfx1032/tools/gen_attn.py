#!/usr/bin/env python3
"""gen_attn.py - write attn256s_kernel.s and attncomb_kernel.s: QSA attention split over keys.

attn256s: group g = split * 16 + h (grid 16 * 17 * 256): q head h (dim 256, kv head h / 8)
against cells [split * 128, min(count, split * 128 + 128)) of the list (count at +0, cells
follow). Writes part[h * 17 + split] (1040 bytes): unnormalised softmax(q K^T scale) V (256
f32) relative to its max, then max and sum. Groups past the count exit at once.
attncomb: group h: combines the ceil(count / 128) parts, * sigmoid(gate),
gate = qg[h * 512 + 256 + t].
attn256s kernarg: +0 q [16][256], +8 K cache, +16 V cache ([kvh][max_seq][256] f16), +24 part,
  +32 P, +40 u32 max_seq, +44 f32 scale, +48 qg, +56 cell list (same as attn256's).
attncomb kernarg: +0 part, +8 out [16][256], +16 qg, +24 cell list
"""
NS, CH, PB = 17, 128, 1040
LOG2E, NLOG2E = "0x3fb8aa3b", "0xbfb8aa3b"


def swz(e, v, t, op, n=5):
    for k in (16, 8, 4, 2, 1)[:n]:
        e(f"  ds_swizzle_b32 v{t}, v{v} offset:swizzle(SWAP,{k})")
        e("  s_waitcnt lgkmcnt(0)")
        e(f"  {op} v{v}, v{v}, v{t}")


def split():
    o = []
    e = o.append
    e("// kd: name=attn256s karg=64 lds=1664 vgprs=72 rsrc2=RSRC2_KARG_TGIDX")
    for line in __doc__.strip().splitlines()[2:]:
        e("// doc: " + line if line else "// doc:")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
    e("  s_load_dwordx4 s[16:19], s[0:1], 0x30")
    e("  v_lshlrev_b32 v1, 2, v0")             # 4 t
    e("  v_lshrrev_b32 v2, 5, v0")
    e("  v_readfirstlane_b32 s27, v2")          # wave
    e("  v_and_b32 v2, 31, v0")                 # lane
    e("  s_and_b32 s30, s2, 15")                # h
    e("  s_lshr_b32 s31, s2, 4")                # split
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_mov_b64 s[36:37], s[10:11]")         # save part_base (A_APART) for fused comb
    e("  s_mov_b32 s28, s18")
    e("  s_mov_b32 s29, s19")
    e("  s_load_dword s19, s[28:29], 0x0")      # count
    e(f"  s_mul_i32 s33, s31, {CH}")             # start
    e("  s_lshr_b32 s20, s30, 3")
    e("  s_mul_i32 s20, s20, s14")
    e("  s_lshl_b32 s21, s20, 8")                # SoA Q8_0 q base: [kvh][max_seq][256] i8
    e("  s_lshl_b32 s26, s14, 9")                # 2 * max_seq * 256
    e("  s_lshl_b32 s25, s20, 4")                # kvh * max_seq * 16
    e("  s_add_u32 s26, s26, s25")               # SoA Q8_0 d base offset
    e("  s_add_u32 s48, s6, s26")                # K_d base
    e("  s_addc_u32 s49, s7, 0")
    e("  s_add_u32 s50, s8, s26")                # V_d base
    e("  s_addc_u32 s51, s9, 0")
    e("  s_add_u32 s6, s6, s21")                 # K_q base
    e("  s_addc_u32 s7, s7, 0")
    e("  s_add_u32 s8, s8, s21")                 # V_q base
    e("  s_addc_u32 s9, s9, 0")
    e("  s_lshl_b32 s21, s30, 10")
    e("  s_add_u32 s4, s4, s21")
    e("  s_addc_u32 s5, s5, 0")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_cmp_ge_u32 s33, s19")
    e("  s_cbranch_scc1 .Lend")
    e("  s_sub_u32 s34, s19, s33")
    e(f"  s_min_u32 s34, s34, {CH}")             # n
    e("  global_load_dword v3, v1, s[4:5]")
    e("  s_waitcnt vmcnt(0)")
    e("  ds_write_b32 v1, v3")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  v_lshlrev_b32 v4, 5, v2")
    e("  v_lshlrev_b32 v9, 3, v2")               # lane's 8 i8s of a K row
    e("  v_lshrrev_b32 v68, 2, v2")
    e("  v_lshlrev_b32 v68, 1, v68")             # 2 * (lane >> 2): lane's f16 K scale offset
    e("  v_mov_b32 v70, v0")                     # dim t: V i8 byte of this thread
    e("  s_lshl_b32 s26, s27, 1")
    e("  v_mov_b32 v71, s26")                    # 2 * wave: wave's f16 V scale offset
    e("  ds_read_b128 v[20:23], v4")
    e("  ds_read_b128 v[24:27], v4 offset:16")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_lshl_b32 s22, s27, 2")               # first key of this wave
    e(".Lscore:")
    e("  s_cmp_ge_u32 s22, s34")
    e("  s_cbranch_scc1 .Lscored")
    e("  s_add_u32 s23, s22, s33")
    e("  s_lshl_b32 s23, s23, 2")
    e("  s_add_u32 s23, s23, 4")
    e("  s_load_dwordx4 s[40:43], s[28:29], s23")
    e("  s_waitcnt lgkmcnt(0)")
    for u in range(4):
        e(f"  s_add_u32 s24, s22, {u}")
        e("  s_cmp_lt_u32 s24, s34")
        e(f"  s_cselect_b32 s{40 + u}, s{40 + u}, 0")
        e(f"  s_lshl_b32 s{44 + u}, s{40 + u}, 4")
        e(f"  s_lshl_b32 s{40 + u}, s{40 + u}, 8")
    for u in range(4):
        e(f"  v_add_nc_u32 v5, s{40 + u}, v9")
        e(f"  global_load_dwordx2 v[{32 + 2 * u}:{33 + 2 * u}], v5, s[6:7]")
        e(f"  v_add_nc_u32 v5, s{44 + u}, v68")
        e(f"  global_load_ushort v{40 + u}, v5, s[48:49]")
    e("  s_waitcnt vmcnt(0)")
    for u in range(4):
        d = 60 + u
        r0, r1 = 32 + 2 * u, 33 + 2 * u
        e(f"  v_cvt_f32_f16 v{40 + u}, v{40 + u}")
        for b in range(4):
            e(f"  v_bfe_i32 v{44 + b}, v{r0}, {8 * b}, 8")
            e(f"  v_cvt_f32_i32 v{44 + b}, v{44 + b}")
        e(f"  v_mul_f32 v{d}, v44, v20")
        e(f"  v_fmac_f32 v{d}, v45, v21")
        e(f"  v_fmac_f32 v{d}, v46, v22")
        e(f"  v_fmac_f32 v{d}, v47, v23")
        for b in range(4):
            e(f"  v_bfe_i32 v{44 + b}, v{r1}, {8 * b}, 8")
            e(f"  v_cvt_f32_i32 v{44 + b}, v{44 + b}")
        e(f"  v_fmac_f32 v{d}, v44, v24")
        e(f"  v_fmac_f32 v{d}, v45, v25")
        e(f"  v_fmac_f32 v{d}, v46, v26")
        e(f"  v_fmac_f32 v{d}, v47, v27")
        e(f"  v_mul_f32 v{d}, v{d}, v{40 + u}")
    for k in (16, 8, 4, 2, 1):
        for u in range(4):
            e(f"  ds_swizzle_b32 v{64 + u}, v{60 + u} offset:swizzle(SWAP,{k})")
        e("  s_waitcnt lgkmcnt(0)")
        for u in range(4):
            e(f"  v_add_f32 v{60 + u}, v{60 + u}, v{64 + u}")
    e("  s_lshl_b32 s23, s22, 2")
    e("  v_mov_b32 v7, s23")
    for u in range(4):
        e(f"  v_mul_f32 v{60 + u}, s15, v{60 + u}")
        e(f"  ds_write_b32 v7, v{60 + u} offset:{1024 + 4 * u}")
    e("  s_add_u32 s22, s22, 32")
    e("  s_branch .Lscore")
    e(".Lscored:")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    # max over n <= 128 scores: thread t < n
    e("  v_mov_b32 v6, 0xff800000")
    e("  v_cmp_gt_u32 vcc_lo, s34, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  ds_read_b32 v6, v1 offset:1024")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_mov_b32 exec_lo, s24")
    swz(e, 6, 7, "v_max_f32")
    e("  v_lshrrev_b32 v10, 5, v0")
    e("  v_lshlrev_b32 v10, 2, v10")            # 4 * wave
    e("  ds_write_b32 v10, v6 offset:1600")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  v_mov_b32 v11, 0")
    e("  ds_read_b128 v[12:15], v11 offset:1600")
    e("  ds_read_b128 v[16:19], v11 offset:1616")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_max_f32 v12, v12, v13")
    for r in range(14, 20):
        e(f"  v_max_f32 v12, v{r}, v12")       # v12 = max
    e("  v_mov_b32 v6, 0")
    e("  v_cmp_gt_u32 vcc_lo, s34, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  ds_read_b32 v8, v1 offset:1024")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_sub_f32 v8, v8, v12")
    e(f"  v_mul_f32 v8, {LOG2E}, v8")
    e("  v_exp_f32 v8, v8")
    e("  v_mov_b32 v6, v8")
    e("  ds_write_b32 v1, v8 offset:1024")
    e("  s_mov_b32 exec_lo, s24")
    # zero the 8 slots after n for the unrolled PV loop
    e("  v_cmp_gt_u32 vcc_lo, 8, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  s_lshl_b32 s23, s34, 2")
    e("  v_add_nc_u32 v9, s23, v1")
    e("  v_mov_b32 v8, 0")
    e("  ds_write_b32 v9, v8 offset:1024")
    e("  s_mov_b32 exec_lo, s24")
    swz(e, 6, 7, "v_add_f32")
    e("  ds_write_b32 v10, v6 offset:1632")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  ds_read_b128 v[16:19], v11 offset:1632")
    e("  ds_read_b128 v[60:63], v11 offset:1648")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_add_f32 v13, v16, v17")
    for r in (18, 19, 60, 61, 62, 63):
        e(f"  v_add_f32 v13, v{r}, v13")       # v13 = sum
    # PV: thread = dim
    e("  v_mov_b32 v6, 0")
    e("  s_mov_b32 s22, 0")
    e(".Lpv:")
    e("  s_add_u32 s23, s22, s33")
    e("  s_lshl_b32 s23, s23, 2")
    e("  s_add_u32 s23, s23, 4")
    e("  s_load_dwordx8 s[40:47], s[28:29], s23")
    e("  s_lshl_b32 s25, s22, 2")
    e("  v_mov_b32 v7, s25")
    e("  ds_read_b128 v[50:53], v7 offset:1024")
    e("  ds_read_b128 v[54:57], v7 offset:1040")
    e("  s_waitcnt lgkmcnt(0)")
    for u in range(8):
        e(f"  s_add_u32 s24, s22, {u}")
        e("  s_cmp_lt_u32 s24, s34")
        e(f"  s_cselect_b32 s{40 + u}, s{40 + u}, 0")
        e(f"  s_lshl_b32 s{40 + u}, s{40 + u}, 4")
    for u in range(8):
        e(f"  v_lshl_add_u32 v{30 + u}, s{40 + u}, 4, v70")
        e(f"  global_load_sbyte v{40 + u}, v{30 + u}, s[8:9]")
        e(f"  v_add_nc_u32 v{30 + u}, s{40 + u}, v71")
        e(f"  global_load_ushort v{20 + u}, v{30 + u}, s[50:51]")
    e("  s_waitcnt vmcnt(0)")
    for u in range(8):
        e(f"  v_cvt_f32_i32 v{40 + u}, v{40 + u}")
        e(f"  v_cvt_f32_f16 v{20 + u}, v{20 + u}")
        e(f"  v_mul_f32 v{20 + u}, v{50 + u}, v{20 + u}")
        e(f"  v_fmac_f32 v6, v{20 + u}, v{40 + u}")
    e("  s_add_u32 s22, s22, 8")
    e("  s_cmp_lt_u32 s22, s34")
    e("  s_cbranch_scc1 .Lpv")
    # Fused attncomb: s35 = nsplits = ceil(count / 128)
    e(f"  s_add_u32 s35, s19, {CH - 1}")
    e("  s_lshr_b32 s35, s35, 7")
    e("  s_cmp_eq_u32 s35, 1")
    e("  s_cbranch_scc0 .Lmulti")
    # Single-split fast path (count <= 128): skip A_APART and atomic completely
    e("  s_lshl_b32 s21, s30, 10")
    e("  s_add_u32 s6, s12, s21")               # out + h * 1024
    e("  s_addc_u32 s7, s13, 0")
    e("  s_lshl_b32 s21, s30, 11")
    e("  s_add_u32 s8, s16, s21")               # qg + h * 2048
    e("  s_addc_u32 s9, s17, 0")
    e("  v_add_nc_u32 v5, 0x400, v1")
    e("  global_load_dword v40, v5, s[8:9]")
    e("  v_rcp_f32 v14, v13")
    e("  v_mul_f32 v6, v6, v14")
    e("  s_waitcnt vmcnt(0)")
    e(f"  v_mul_f32 v40, {NLOG2E}, v40")
    e("  v_exp_f32 v40, v40")
    e("  v_add_f32 v40, 1.0, v40")
    e("  v_rcp_f32 v40, v40")
    e("  v_mul_f32 v6, v6, v40")
    e("  global_store_dword v1, v6, s[6:7]")
    e("  s_endpgm")
    # Multi-split path: write part with glc, lock-free atomic per head h, last split combines
    e(".Lmulti:")
    e(f"  s_mul_i32 s23, s30, {NS * PB}")
    e("  s_add_u32 s4, s36, s23")               # part_head = part_base + h * NS * PB
    e("  s_addc_u32 s5, s37, 0")
    e(f"  s_mul_i32 s25, s31, {PB}")
    e("  s_add_u32 s10, s4, s25")               # part_split
    e("  s_addc_u32 s11, s5, 0")
    e("  global_store_dword v1, v6, s[10:11] glc")
    e("  v_cmp_eq_u32 vcc_lo, 0, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  v_mov_b32 v14, 0")
    e("  global_store_dwordx2 v14, v[12:13], s[10:11] offset:1024 glc")
    e("  s_mov_b32 exec_lo, s24")
    e("  s_waitcnt_vscnt null, 0x0")
    e("  s_barrier")
    e("  v_cmp_eq_u32 vcc_lo, 0, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  s_cbranch_execz .Lskip_atom")
    e("  s_lshl_b32 s38, s30, 2")
    e(f"  s_add_u32 s38, s38, {16 * NS * PB}")  # counter[h] at end of A_APART
    e("  v_mov_b32 v14, s38")
    e("  v_mov_b32 v16, 1")
    e("  global_atomic_add v15, v14, v16, s[36:37] glc")
    e("  s_waitcnt vmcnt(0)")
    e("  v_readfirstlane_b32 s38, v15")
    e("  s_sub_u32 s39, s35, 1")
    e("  s_cmp_eq_u32 s38, s39")
    e("  s_cselect_b32 s38, 1, 0")
    e("  v_mov_b32 v15, s38")
    e("  ds_write_b32 v11, v15")                # LDS[0] = is_last (v11 == 0)
    e("  s_cmp_eq_u32 s38, 0")
    e("  s_cbranch_scc1 .Lskip_atom")
    e("  v_mov_b32 v16, 0")
    e("  global_store_dword v14, v16, s[36:37] glc")
    e(".Lskip_atom:")
    e("  s_mov_b32 exec_lo, s24")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  ds_read_b32 v15, v11")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_readfirstlane_b32 s38, v15")
    e("  s_cmp_eq_u32 s38, 0")
    e("  s_cbranch_scc1 .Lend")
    # Last split of head h: combine all s35 parts (exact attncomb math, glc loads)
    e("  s_lshl_b32 s21, s30, 10")
    e("  s_add_u32 s6, s12, s21")               # out + h * 1024
    e("  s_addc_u32 s7, s13, 0")
    e("  s_lshl_b32 s21, s30, 11")
    e("  s_add_u32 s8, s16, s21")               # qg + h * 2048
    e("  s_addc_u32 s9, s17, 0")
    e("  v_add_nc_u32 v5, 0x400, v1")
    e("  global_load_dword v40, v5, s[8:9]")
    e("  v_mov_b32 v10, 0xf149f2ca")
    e("  v_mov_b32 v11, 0")
    e("  v_cmp_gt_u32 vcc_lo, s35, v2")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e(f"  v_mul_u32_u24 v3, {PB}, v2")
    e("  global_load_dwordx2 v[10:11], v3, s[4:5] offset:1024 glc")
    e("  s_waitcnt vmcnt(0)")
    e("  s_mov_b32 exec_lo, s24")
    e("  v_mov_b32 v12, v10")
    swz(e, 12, 7, "v_max_f32")
    e("  v_sub_f32 v13, v10, v12")
    e(f"  v_mul_f32 v13, {LOG2E}, v13")
    e("  v_exp_f32 v13, v13")
    e("  v_mul_f32 v14, v13, v11")
    swz(e, 14, 7, "v_add_f32")
    e("  v_mov_b32 v3, v1")
    for s in range(NS):
        e(f"  s_cmp_le_u32 s35, {s}")
        e("  s_cbranch_scc1 .Lw")
        e(f"  global_load_dword v{20 + s}, v3, s[4:5] glc")
        e(f"  v_add_nc_u32 v3, {PB}, v3")
    e(".Lw:")
    e("  s_waitcnt vmcnt(0)")
    e("  v_mov_b32 v6, 0")
    for s in range(NS):
        e(f"  s_cmp_le_u32 s35, {s}")
        e("  s_cbranch_scc1 .Ld")
        e(f"  v_readlane_b32 s30, v13, {s}")
        e(f"  v_fmac_f32 v6, s30, v{20 + s}")
    e(".Ld:")
    e("  v_rcp_f32 v14, v14")
    e("  v_mul_f32 v6, v6, v14")
    e(f"  v_mul_f32 v40, {NLOG2E}, v40")
    e("  v_exp_f32 v40, v40")
    e("  v_add_f32 v40, 1.0, v40")
    e("  v_rcp_f32 v40, v40")
    e("  v_mul_f32 v6, v6, v40")
    e("  global_store_dword v1, v6, s[6:7]")
    e(".Lend:")
    e("  s_endpgm")
    return o


def comb():
    o = []
    e = o.append
    e("// kd: name=attncomb karg=32 lds=0 vgprs=48 rsrc2=RSRC2_KARG_TGIDX")
    e("// doc: see attn256s_kernel.s (tools/gen_attn.py)")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  v_lshlrev_b32 v1, 2, v0")
    e("  v_and_b32 v2, 31, v0")                 # lane
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_load_dword s19, s[10:11], 0x0")      # count
    e(f"  s_mul_i32 s20, s2, {NS * PB}")
    e("  s_add_u32 s4, s4, s20")
    e("  s_addc_u32 s5, s5, 0")                 # part of head h
    e("  s_lshl_b32 s21, s2, 10")
    e("  s_add_u32 s6, s6, s21")
    e("  s_addc_u32 s7, s7, 0")                 # out
    e("  s_lshl_b32 s21, s2, 11")
    e("  s_add_u32 s8, s8, s21")
    e("  s_addc_u32 s9, s9, 0")                 # qg
    e("  v_add_nc_u32 v5, 0x400, v1")
    e("  global_load_dword v40, v5, s[8:9]")    # gate
    e("  s_waitcnt lgkmcnt(0)")
    e(f"  s_add_u32 s19, s19, {CH - 1}")
    e("  s_lshr_b32 s19, s19, 7")               # parts
    # lane s < parts: m, l of part s
    e("  v_mov_b32 v10, 0xf149f2ca")            # -1e30
    e("  v_mov_b32 v11, 0")
    e("  v_cmp_gt_u32 vcc_lo, s19, v2")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e(f"  v_mul_u32_u24 v3, {PB}, v2")
    e("  global_load_dwordx2 v[10:11], v3, s[4:5] offset:1024")
    e("  s_waitcnt vmcnt(0)")
    e("  s_mov_b32 exec_lo, s24")
    e("  v_mov_b32 v12, v10")
    swz(e, 12, 7, "v_max_f32")                  # v12 = M
    e("  v_sub_f32 v13, v10, v12")
    e(f"  v_mul_f32 v13, {LOG2E}, v13")
    e("  v_exp_f32 v13, v13")                   # w of part lane
    e("  v_mul_f32 v14, v13, v11")
    swz(e, 14, 7, "v_add_f32")                  # v14 = L
    e("  v_mov_b32 v3, v1")
    for s in range(NS):
        e(f"  s_cmp_le_u32 s19, {s}")
        e("  s_cbranch_scc1 .Lw")
        e(f"  global_load_dword v{20 + s}, v3, s[4:5]")
        e(f"  v_add_nc_u32 v3, {PB}, v3")
    e(".Lw:")
    e("  s_waitcnt vmcnt(0)")
    e("  v_mov_b32 v6, 0")
    for s in range(NS):
        e(f"  s_cmp_le_u32 s19, {s}")
        e("  s_cbranch_scc1 .Ld")
        e(f"  v_readlane_b32 s30, v13, {s}")
        e(f"  v_fmac_f32 v6, s30, v{20 + s}")
    e(".Ld:")
    e("  v_rcp_f32 v14, v14")
    e("  v_mul_f32 v6, v6, v14")
    e(f"  v_mul_f32 v40, {NLOG2E}, v40")
    e("  v_exp_f32 v40, v40")
    e("  v_add_f32 v40, 1.0, v40")
    e("  v_rcp_f32 v40, v40")
    e("  v_mul_f32 v6, v6, v40")
    e("  global_store_dword v1, v6, s[6:7]")
    e("  s_endpgm")
    return o


open("attn256s_kernel.s", "w").write("\n".join(split()) + "\n")
open("attncomb_kernel.s", "w").write("\n".join(comb()) + "\n")
