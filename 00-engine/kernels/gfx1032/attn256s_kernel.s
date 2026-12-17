// kd: name=attn256s karg=64 lds=1664 vgprs=72 rsrc2=RSRC2_KARG_TGIDX
// doc: attn256s: group g = split * 16 + h (grid 16 * 17 * 256): q head h (dim 256, kv head h / 8)
// doc: against cells [split * 128, min(count, split * 128 + 128)) of the list (count at +0, cells
// doc: follow). Writes part[h * 17 + split] (1040 bytes): unnormalised softmax(q K^T scale) V (256
// doc: f32) relative to its max, then max and sum. Groups past the count exit at once.
// doc: attncomb: group h: combines the ceil(count / 128) parts, * sigmoid(gate),
// doc: gate = qg[h * 512 + 256 + t].
// doc: attn256s kernarg: +0 q [16][256], +8 K cache, +16 V cache ([kvh][max_seq][256] f16), +24 part,
// doc:   +32 P, +40 u32 max_seq, +44 f32 scale, +48 qg, +56 cell list (same as attn256's).
// doc: attncomb kernarg: +0 part, +8 out [16][256], +16 qg, +24 cell list
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dwordx4 s[16:19], s[0:1], 0x30
  v_lshlrev_b32 v1, 2, v0
  v_lshrrev_b32 v2, 5, v0
  v_readfirstlane_b32 s27, v2
  v_and_b32 v2, 31, v0
  s_and_b32 s30, s2, 15
  s_lshr_b32 s31, s2, 4
  s_waitcnt lgkmcnt(0)
  s_mov_b64 s[36:37], s[10:11]
  s_mov_b32 s28, s18
  s_mov_b32 s29, s19
  s_load_dword s19, s[28:29], 0x0
  s_mul_i32 s33, s31, 128
  s_lshr_b32 s20, s30, 3
  s_mul_i32 s20, s20, s14
  s_lshl_b32 s21, s20, 8
  s_lshl_b32 s26, s14, 9
  s_lshl_b32 s25, s20, 4
  s_add_u32 s26, s26, s25
  s_add_u32 s48, s6, s26
  s_addc_u32 s49, s7, 0
  s_add_u32 s50, s8, s26
  s_addc_u32 s51, s9, 0
  s_add_u32 s6, s6, s21
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s21, s30, 10
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s33, s19
  s_cbranch_scc1 .Lend
  s_sub_u32 s34, s19, s33
  s_min_u32 s34, s34, 128
  global_load_dword v3, v1, s[4:5]
  s_waitcnt vmcnt(0)
  ds_write_b32 v1, v3
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_lshlrev_b32 v4, 5, v2
  v_lshlrev_b32 v9, 3, v2
  v_lshrrev_b32 v68, 2, v2
  v_lshlrev_b32 v68, 1, v68
  v_mov_b32 v70, v0
  s_lshl_b32 s26, s27, 1
  v_mov_b32 v71, s26
  ds_read_b128 v[20:23], v4
  ds_read_b128 v[24:27], v4 offset:16
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s22, s27, 2
.Lscore:
  s_cmp_ge_u32 s22, s34
  s_cbranch_scc1 .Lscored
  s_add_u32 s23, s22, s33
  s_lshl_b32 s23, s23, 2
  s_add_u32 s23, s23, 4
  s_load_dwordx4 s[40:43], s[28:29], s23
  s_waitcnt lgkmcnt(0)
  s_add_u32 s24, s22, 0
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s40, s40, 0
  s_lshl_b32 s44, s40, 4
  s_lshl_b32 s40, s40, 8
  s_add_u32 s24, s22, 1
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s41, s41, 0
  s_lshl_b32 s45, s41, 4
  s_lshl_b32 s41, s41, 8
  s_add_u32 s24, s22, 2
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s42, s42, 0
  s_lshl_b32 s46, s42, 4
  s_lshl_b32 s42, s42, 8
  s_add_u32 s24, s22, 3
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s43, s43, 0
  s_lshl_b32 s47, s43, 4
  s_lshl_b32 s43, s43, 8
  v_add_nc_u32 v5, s40, v9
  global_load_dwordx2 v[32:33], v5, s[6:7]
  v_add_nc_u32 v5, s44, v68
  global_load_ushort v40, v5, s[48:49]
  v_add_nc_u32 v5, s41, v9
  global_load_dwordx2 v[34:35], v5, s[6:7]
  v_add_nc_u32 v5, s45, v68
  global_load_ushort v41, v5, s[48:49]
  v_add_nc_u32 v5, s42, v9
  global_load_dwordx2 v[36:37], v5, s[6:7]
  v_add_nc_u32 v5, s46, v68
  global_load_ushort v42, v5, s[48:49]
  v_add_nc_u32 v5, s43, v9
  global_load_dwordx2 v[38:39], v5, s[6:7]
  v_add_nc_u32 v5, s47, v68
  global_load_ushort v43, v5, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16 v40, v40
  v_bfe_i32 v44, v32, 0, 8
  v_cvt_f32_i32 v44, v44
  v_bfe_i32 v45, v32, 8, 8
  v_cvt_f32_i32 v45, v45
  v_bfe_i32 v46, v32, 16, 8
  v_cvt_f32_i32 v46, v46
  v_bfe_i32 v47, v32, 24, 8
  v_cvt_f32_i32 v47, v47
  v_mul_f32 v60, v44, v20
  v_fmac_f32 v60, v45, v21
  v_fmac_f32 v60, v46, v22
  v_fmac_f32 v60, v47, v23
  v_bfe_i32 v44, v33, 0, 8
  v_cvt_f32_i32 v44, v44
  v_bfe_i32 v45, v33, 8, 8
  v_cvt_f32_i32 v45, v45
  v_bfe_i32 v46, v33, 16, 8
  v_cvt_f32_i32 v46, v46
  v_bfe_i32 v47, v33, 24, 8
  v_cvt_f32_i32 v47, v47
  v_fmac_f32 v60, v44, v24
  v_fmac_f32 v60, v45, v25
  v_fmac_f32 v60, v46, v26
  v_fmac_f32 v60, v47, v27
  v_mul_f32 v60, v60, v40
  v_cvt_f32_f16 v41, v41
  v_bfe_i32 v44, v34, 0, 8
  v_cvt_f32_i32 v44, v44
  v_bfe_i32 v45, v34, 8, 8
  v_cvt_f32_i32 v45, v45
  v_bfe_i32 v46, v34, 16, 8
  v_cvt_f32_i32 v46, v46
  v_bfe_i32 v47, v34, 24, 8
  v_cvt_f32_i32 v47, v47
  v_mul_f32 v61, v44, v20
  v_fmac_f32 v61, v45, v21
  v_fmac_f32 v61, v46, v22
  v_fmac_f32 v61, v47, v23
  v_bfe_i32 v44, v35, 0, 8
  v_cvt_f32_i32 v44, v44
  v_bfe_i32 v45, v35, 8, 8
  v_cvt_f32_i32 v45, v45
  v_bfe_i32 v46, v35, 16, 8
  v_cvt_f32_i32 v46, v46
  v_bfe_i32 v47, v35, 24, 8
  v_cvt_f32_i32 v47, v47
  v_fmac_f32 v61, v44, v24
  v_fmac_f32 v61, v45, v25
  v_fmac_f32 v61, v46, v26
  v_fmac_f32 v61, v47, v27
  v_mul_f32 v61, v61, v41
  v_cvt_f32_f16 v42, v42
  v_bfe_i32 v44, v36, 0, 8
  v_cvt_f32_i32 v44, v44
  v_bfe_i32 v45, v36, 8, 8
  v_cvt_f32_i32 v45, v45
  v_bfe_i32 v46, v36, 16, 8
  v_cvt_f32_i32 v46, v46
  v_bfe_i32 v47, v36, 24, 8
  v_cvt_f32_i32 v47, v47
  v_mul_f32 v62, v44, v20
  v_fmac_f32 v62, v45, v21
  v_fmac_f32 v62, v46, v22
  v_fmac_f32 v62, v47, v23
  v_bfe_i32 v44, v37, 0, 8
  v_cvt_f32_i32 v44, v44
  v_bfe_i32 v45, v37, 8, 8
  v_cvt_f32_i32 v45, v45
  v_bfe_i32 v46, v37, 16, 8
  v_cvt_f32_i32 v46, v46
  v_bfe_i32 v47, v37, 24, 8
  v_cvt_f32_i32 v47, v47
  v_fmac_f32 v62, v44, v24
  v_fmac_f32 v62, v45, v25
  v_fmac_f32 v62, v46, v26
  v_fmac_f32 v62, v47, v27
  v_mul_f32 v62, v62, v42
  v_cvt_f32_f16 v43, v43
  v_bfe_i32 v44, v38, 0, 8
  v_cvt_f32_i32 v44, v44
  v_bfe_i32 v45, v38, 8, 8
  v_cvt_f32_i32 v45, v45
  v_bfe_i32 v46, v38, 16, 8
  v_cvt_f32_i32 v46, v46
  v_bfe_i32 v47, v38, 24, 8
  v_cvt_f32_i32 v47, v47
  v_mul_f32 v63, v44, v20
  v_fmac_f32 v63, v45, v21
  v_fmac_f32 v63, v46, v22
  v_fmac_f32 v63, v47, v23
  v_bfe_i32 v44, v39, 0, 8
  v_cvt_f32_i32 v44, v44
  v_bfe_i32 v45, v39, 8, 8
  v_cvt_f32_i32 v45, v45
  v_bfe_i32 v46, v39, 16, 8
  v_cvt_f32_i32 v46, v46
  v_bfe_i32 v47, v39, 24, 8
  v_cvt_f32_i32 v47, v47
  v_fmac_f32 v63, v44, v24
  v_fmac_f32 v63, v45, v25
  v_fmac_f32 v63, v46, v26
  v_fmac_f32 v63, v47, v27
  v_mul_f32 v63, v63, v43
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  s_lshl_b32 s23, s22, 2
  v_mov_b32 v7, s23
  v_mul_f32 v60, s15, v60
  ds_write_b32 v7, v60 offset:1024
  v_mul_f32 v61, s15, v61
  ds_write_b32 v7, v61 offset:1028
  v_mul_f32 v62, s15, v62
  ds_write_b32 v7, v62 offset:1032
  v_mul_f32 v63, s15, v63
  ds_write_b32 v7, v63 offset:1036
  s_add_u32 s22, s22, 32
  s_branch .Lscore
.Lscored:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v6, 0xff800000
  v_cmp_gt_u32 vcc_lo, s34, v0
  s_and_saveexec_b32 s24, vcc_lo
  ds_read_b32 v6, v1 offset:1024
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s24
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  v_lshrrev_b32 v10, 5, v0
  v_lshlrev_b32 v10, 2, v10
  ds_write_b32 v10, v6 offset:1600
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v11, 0
  ds_read_b128 v[12:15], v11 offset:1600
  ds_read_b128 v[16:19], v11 offset:1616
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v13
  v_max_f32 v12, v14, v12
  v_max_f32 v12, v15, v12
  v_max_f32 v12, v16, v12
  v_max_f32 v12, v17, v12
  v_max_f32 v12, v18, v12
  v_max_f32 v12, v19, v12
  v_mov_b32 v6, 0
  v_cmp_gt_u32 vcc_lo, s34, v0
  s_and_saveexec_b32 s24, vcc_lo
  ds_read_b32 v8, v1 offset:1024
  s_waitcnt lgkmcnt(0)
  v_sub_f32 v8, v8, v12
  v_mul_f32 v8, 0x3fb8aa3b, v8
  v_exp_f32 v8, v8
  v_mov_b32 v6, v8
  ds_write_b32 v1, v8 offset:1024
  s_mov_b32 exec_lo, s24
  v_cmp_gt_u32 vcc_lo, 8, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_lshl_b32 s23, s34, 2
  v_add_nc_u32 v9, s23, v1
  v_mov_b32 v8, 0
  ds_write_b32 v9, v8 offset:1024
  s_mov_b32 exec_lo, s24
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_write_b32 v10, v6 offset:1632
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[16:19], v11 offset:1632
  ds_read_b128 v[60:63], v11 offset:1648
  s_waitcnt lgkmcnt(0)
  v_add_f32 v13, v16, v17
  v_add_f32 v13, v18, v13
  v_add_f32 v13, v19, v13
  v_add_f32 v13, v60, v13
  v_add_f32 v13, v61, v13
  v_add_f32 v13, v62, v13
  v_add_f32 v13, v63, v13
  v_mov_b32 v6, 0
  s_mov_b32 s22, 0
.Lpv:
  s_add_u32 s23, s22, s33
  s_lshl_b32 s23, s23, 2
  s_add_u32 s23, s23, 4
  s_load_dwordx8 s[40:47], s[28:29], s23
  s_lshl_b32 s25, s22, 2
  v_mov_b32 v7, s25
  ds_read_b128 v[50:53], v7 offset:1024
  ds_read_b128 v[54:57], v7 offset:1040
  s_waitcnt lgkmcnt(0)
  s_add_u32 s24, s22, 0
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s40, s40, 0
  s_lshl_b32 s40, s40, 4
  s_add_u32 s24, s22, 1
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s41, s41, 0
  s_lshl_b32 s41, s41, 4
  s_add_u32 s24, s22, 2
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s42, s42, 0
  s_lshl_b32 s42, s42, 4
  s_add_u32 s24, s22, 3
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s43, s43, 0
  s_lshl_b32 s43, s43, 4
  s_add_u32 s24, s22, 4
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s44, s44, 0
  s_lshl_b32 s44, s44, 4
  s_add_u32 s24, s22, 5
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s45, s45, 0
  s_lshl_b32 s45, s45, 4
  s_add_u32 s24, s22, 6
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s46, s46, 0
  s_lshl_b32 s46, s46, 4
  s_add_u32 s24, s22, 7
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s47, s47, 0
  s_lshl_b32 s47, s47, 4
  v_lshl_add_u32 v30, s40, 4, v70
  global_load_sbyte v40, v30, s[8:9]
  v_add_nc_u32 v30, s40, v71
  global_load_ushort v20, v30, s[50:51]
  v_lshl_add_u32 v31, s41, 4, v70
  global_load_sbyte v41, v31, s[8:9]
  v_add_nc_u32 v31, s41, v71
  global_load_ushort v21, v31, s[50:51]
  v_lshl_add_u32 v32, s42, 4, v70
  global_load_sbyte v42, v32, s[8:9]
  v_add_nc_u32 v32, s42, v71
  global_load_ushort v22, v32, s[50:51]
  v_lshl_add_u32 v33, s43, 4, v70
  global_load_sbyte v43, v33, s[8:9]
  v_add_nc_u32 v33, s43, v71
  global_load_ushort v23, v33, s[50:51]
  v_lshl_add_u32 v34, s44, 4, v70
  global_load_sbyte v44, v34, s[8:9]
  v_add_nc_u32 v34, s44, v71
  global_load_ushort v24, v34, s[50:51]
  v_lshl_add_u32 v35, s45, 4, v70
  global_load_sbyte v45, v35, s[8:9]
  v_add_nc_u32 v35, s45, v71
  global_load_ushort v25, v35, s[50:51]
  v_lshl_add_u32 v36, s46, 4, v70
  global_load_sbyte v46, v36, s[8:9]
  v_add_nc_u32 v36, s46, v71
  global_load_ushort v26, v36, s[50:51]
  v_lshl_add_u32 v37, s47, 4, v70
  global_load_sbyte v47, v37, s[8:9]
  v_add_nc_u32 v37, s47, v71
  global_load_ushort v27, v37, s[50:51]
  s_waitcnt vmcnt(0)
  v_cvt_f32_i32 v40, v40
  v_cvt_f32_f16 v20, v20
  v_mul_f32 v20, v50, v20
  v_fmac_f32 v6, v20, v40
  v_cvt_f32_i32 v41, v41
  v_cvt_f32_f16 v21, v21
  v_mul_f32 v21, v51, v21
  v_fmac_f32 v6, v21, v41
  v_cvt_f32_i32 v42, v42
  v_cvt_f32_f16 v22, v22
  v_mul_f32 v22, v52, v22
  v_fmac_f32 v6, v22, v42
  v_cvt_f32_i32 v43, v43
  v_cvt_f32_f16 v23, v23
  v_mul_f32 v23, v53, v23
  v_fmac_f32 v6, v23, v43
  v_cvt_f32_i32 v44, v44
  v_cvt_f32_f16 v24, v24
  v_mul_f32 v24, v54, v24
  v_fmac_f32 v6, v24, v44
  v_cvt_f32_i32 v45, v45
  v_cvt_f32_f16 v25, v25
  v_mul_f32 v25, v55, v25
  v_fmac_f32 v6, v25, v45
  v_cvt_f32_i32 v46, v46
  v_cvt_f32_f16 v26, v26
  v_mul_f32 v26, v56, v26
  v_fmac_f32 v6, v26, v46
  v_cvt_f32_i32 v47, v47
  v_cvt_f32_f16 v27, v27
  v_mul_f32 v27, v57, v27
  v_fmac_f32 v6, v27, v47
  s_add_u32 s22, s22, 8
  s_cmp_lt_u32 s22, s34
  s_cbranch_scc1 .Lpv
  s_add_u32 s35, s19, 127
  s_lshr_b32 s35, s35, 7
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lmulti
  s_lshl_b32 s21, s30, 10
  s_add_u32 s6, s12, s21
  s_addc_u32 s7, s13, 0
  s_lshl_b32 s21, s30, 11
  s_add_u32 s8, s16, s21
  s_addc_u32 s9, s17, 0
  v_add_nc_u32 v5, 0x400, v1
  global_load_dword v40, v5, s[8:9]
  v_rcp_f32 v14, v13
  v_mul_f32 v6, v6, v14
  s_waitcnt vmcnt(0)
  v_mul_f32 v40, 0xbfb8aa3b, v40
  v_exp_f32 v40, v40
  v_add_f32 v40, 1.0, v40
  v_rcp_f32 v40, v40
  v_mul_f32 v6, v6, v40
  global_store_dword v1, v6, s[6:7]
  s_endpgm
.Lmulti:
  s_mul_i32 s23, s30, 17680
  s_add_u32 s4, s36, s23
  s_addc_u32 s5, s37, 0
  s_mul_i32 s25, s31, 1040
  s_add_u32 s10, s4, s25
  s_addc_u32 s11, s5, 0
  global_store_dword v1, v6, s[10:11] glc
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  v_mov_b32 v14, 0
  global_store_dwordx2 v14, v[12:13], s[10:11] offset:1024 glc
  s_mov_b32 exec_lo, s24
  s_waitcnt_vscnt null, 0x0
  s_barrier
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lskip_atom
  s_lshl_b32 s38, s30, 2
  s_add_u32 s38, s38, 282880
  v_mov_b32 v14, s38
  v_mov_b32 v16, 1
  global_atomic_add v15, v14, v16, s[36:37] glc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s38, v15
  s_sub_u32 s39, s35, 1
  s_cmp_eq_u32 s38, s39
  s_cselect_b32 s38, 1, 0
  v_mov_b32 v15, s38
  ds_write_b32 v11, v15
  s_cmp_eq_u32 s38, 0
  s_cbranch_scc1 .Lskip_atom
  v_mov_b32 v16, 0
  global_store_dword v14, v16, s[36:37] glc
.Lskip_atom:
  s_mov_b32 exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b32 v15, v11
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s38, v15
  s_cmp_eq_u32 s38, 0
  s_cbranch_scc1 .Lend
  s_lshl_b32 s21, s30, 10
  s_add_u32 s6, s12, s21
  s_addc_u32 s7, s13, 0
  s_lshl_b32 s21, s30, 11
  s_add_u32 s8, s16, s21
  s_addc_u32 s9, s17, 0
  v_add_nc_u32 v5, 0x400, v1
  global_load_dword v40, v5, s[8:9]
  v_mov_b32 v10, 0xf149f2ca
  v_mov_b32 v11, 0
  v_cmp_gt_u32 vcc_lo, s35, v2
  s_and_saveexec_b32 s24, vcc_lo
  v_mul_u32_u24 v3, 1040, v2
  global_load_dwordx2 v[10:11], v3, s[4:5] offset:1024 glc
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s24
  v_mov_b32 v12, v10
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  v_sub_f32 v13, v10, v12
  v_mul_f32 v13, 0x3fb8aa3b, v13
  v_exp_f32 v13, v13
  v_mul_f32 v14, v13, v11
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  v_mov_b32 v3, v1
  s_cmp_le_u32 s35, 0
  s_cbranch_scc1 .Lw
  global_load_dword v20, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 1
  s_cbranch_scc1 .Lw
  global_load_dword v21, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 2
  s_cbranch_scc1 .Lw
  global_load_dword v22, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 3
  s_cbranch_scc1 .Lw
  global_load_dword v23, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 4
  s_cbranch_scc1 .Lw
  global_load_dword v24, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 5
  s_cbranch_scc1 .Lw
  global_load_dword v25, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 6
  s_cbranch_scc1 .Lw
  global_load_dword v26, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 7
  s_cbranch_scc1 .Lw
  global_load_dword v27, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 8
  s_cbranch_scc1 .Lw
  global_load_dword v28, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 9
  s_cbranch_scc1 .Lw
  global_load_dword v29, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 10
  s_cbranch_scc1 .Lw
  global_load_dword v30, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 11
  s_cbranch_scc1 .Lw
  global_load_dword v31, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 12
  s_cbranch_scc1 .Lw
  global_load_dword v32, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 13
  s_cbranch_scc1 .Lw
  global_load_dword v33, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 14
  s_cbranch_scc1 .Lw
  global_load_dword v34, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 15
  s_cbranch_scc1 .Lw
  global_load_dword v35, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s35, 16
  s_cbranch_scc1 .Lw
  global_load_dword v36, v3, s[4:5] glc
  v_add_nc_u32 v3, 1040, v3
.Lw:
  s_waitcnt vmcnt(0)
  v_mov_b32 v6, 0
  s_cmp_le_u32 s35, 0
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 0
  v_fmac_f32 v6, s30, v20
  s_cmp_le_u32 s35, 1
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 1
  v_fmac_f32 v6, s30, v21
  s_cmp_le_u32 s35, 2
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 2
  v_fmac_f32 v6, s30, v22
  s_cmp_le_u32 s35, 3
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 3
  v_fmac_f32 v6, s30, v23
  s_cmp_le_u32 s35, 4
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 4
  v_fmac_f32 v6, s30, v24
  s_cmp_le_u32 s35, 5
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 5
  v_fmac_f32 v6, s30, v25
  s_cmp_le_u32 s35, 6
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 6
  v_fmac_f32 v6, s30, v26
  s_cmp_le_u32 s35, 7
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 7
  v_fmac_f32 v6, s30, v27
  s_cmp_le_u32 s35, 8
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 8
  v_fmac_f32 v6, s30, v28
  s_cmp_le_u32 s35, 9
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 9
  v_fmac_f32 v6, s30, v29
  s_cmp_le_u32 s35, 10
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 10
  v_fmac_f32 v6, s30, v30
  s_cmp_le_u32 s35, 11
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 11
  v_fmac_f32 v6, s30, v31
  s_cmp_le_u32 s35, 12
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 12
  v_fmac_f32 v6, s30, v32
  s_cmp_le_u32 s35, 13
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 13
  v_fmac_f32 v6, s30, v33
  s_cmp_le_u32 s35, 14
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 14
  v_fmac_f32 v6, s30, v34
  s_cmp_le_u32 s35, 15
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 15
  v_fmac_f32 v6, s30, v35
  s_cmp_le_u32 s35, 16
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 16
  v_fmac_f32 v6, s30, v36
.Ld:
  v_rcp_f32 v14, v14
  v_mul_f32 v6, v6, v14
  v_mul_f32 v40, 0xbfb8aa3b, v40
  v_exp_f32 v40, v40
  v_add_f32 v40, 1.0, v40
  v_rcp_f32 v40, v40
  v_mul_f32 v6, v6, v40
  global_store_dword v1, v6, s[6:7]
.Lend:
  s_endpgm
