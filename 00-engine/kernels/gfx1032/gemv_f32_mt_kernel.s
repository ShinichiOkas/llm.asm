// kd: name=gemv_f32_mt karg=48 lds=0 vgprs=96 rsrc2=RSRC2_KARG_TGIDX
// doc:   tools/gen_gemv_dmt.py f32  > gemv_f32_mt_kernel.s   (also f16, bf16)
// doc:
// doc: y_t[r] = sum_k W[r][k] x_t[k] for up to 4 tokens per launch. One wave = one
// doc: row (grid N * 32 work-items, any N; workgroups of 256 = 8 rows, the last one
// doc: may be partial). Lane l takes columns 4l..4l+3 of every 128-column step
// doc: (K % 256 == 0: two steps per loop iteration).
// doc:
// doc: kernarg: +0 W [N][K], +16 x, +24 y, +32 u32 K, +36 u32 ntok (1..4),
// doc:          +40 u32 x stride, +44 u32 y stride (bytes)
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s16, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s17, s2, 3
  s_add_u32 s16, s17, s16
  v_lshlrev_b32 v2, 4, v1
  v_lshlrev_b32 v3, 4, v1
  v_mov_b32 v64, 0
  v_mov_b32 v65, 0
  v_mov_b32 v66, 0
  v_mov_b32 v67, 0
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s18, s12, 8
  s_sub_u32 s19, s13, 1
  s_min_u32 s17, s19, 0
  s_mul_i32 s17, s17, s14
  s_add_u32 s48, s8, s17
  s_addc_u32 s49, s9, 0
  s_mul_i32 s17, s15, 0
  s_add_u32 s56, s10, s17
  s_addc_u32 s57, s11, 0
  s_min_u32 s17, s19, 1
  s_mul_i32 s17, s17, s14
  s_add_u32 s50, s8, s17
  s_addc_u32 s51, s9, 0
  s_mul_i32 s17, s15, 1
  s_add_u32 s58, s10, s17
  s_addc_u32 s59, s11, 0
  s_min_u32 s17, s19, 2
  s_mul_i32 s17, s17, s14
  s_add_u32 s52, s8, s17
  s_addc_u32 s53, s9, 0
  s_mul_i32 s17, s15, 2
  s_add_u32 s60, s10, s17
  s_addc_u32 s61, s11, 0
  s_min_u32 s17, s19, 3
  s_mul_i32 s17, s17, s14
  s_add_u32 s54, s8, s17
  s_addc_u32 s55, s9, 0
  s_mul_i32 s17, s15, 3
  s_add_u32 s62, s10, s17
  s_addc_u32 s63, s11, 0
  s_mul_i32 s17, s16, s12
  s_lshl_b32 s17, s17, 2
  s_add_u32 s20, s4, s17
  s_addc_u32 s21, s5, 0
  s_movk_i32 s22, 0x400
  s_movk_i32 s23, 0x400
.Lloop:
  global_load_dwordx4 v[16:19], v2, s[48:49] offset:0
  global_load_dwordx4 v[20:23], v2, s[50:51] offset:0
  global_load_dwordx4 v[24:27], v2, s[52:53] offset:0
  global_load_dwordx4 v[28:31], v2, s[54:55] offset:0
  global_load_dwordx4 v[48:51], v3, s[20:21] offset:0
  global_load_dwordx4 v[32:35], v2, s[48:49] offset:512
  global_load_dwordx4 v[36:39], v2, s[50:51] offset:512
  global_load_dwordx4 v[40:43], v2, s[52:53] offset:512
  global_load_dwordx4 v[44:47], v2, s[54:55] offset:512
  global_load_dwordx4 v[52:55], v3, s[20:21] offset:512
  s_waitcnt vmcnt(0)
  v_fmac_f32 v64, v48, v16
  v_fmac_f32 v64, v49, v17
  v_fmac_f32 v64, v50, v18
  v_fmac_f32 v64, v51, v19
  v_fmac_f32 v65, v48, v20
  v_fmac_f32 v65, v49, v21
  v_fmac_f32 v65, v50, v22
  v_fmac_f32 v65, v51, v23
  v_fmac_f32 v66, v48, v24
  v_fmac_f32 v66, v49, v25
  v_fmac_f32 v66, v50, v26
  v_fmac_f32 v66, v51, v27
  v_fmac_f32 v67, v48, v28
  v_fmac_f32 v67, v49, v29
  v_fmac_f32 v67, v50, v30
  v_fmac_f32 v67, v51, v31
  v_fmac_f32 v64, v52, v32
  v_fmac_f32 v64, v53, v33
  v_fmac_f32 v64, v54, v34
  v_fmac_f32 v64, v55, v35
  v_fmac_f32 v65, v52, v36
  v_fmac_f32 v65, v53, v37
  v_fmac_f32 v65, v54, v38
  v_fmac_f32 v65, v55, v39
  v_fmac_f32 v66, v52, v40
  v_fmac_f32 v66, v53, v41
  v_fmac_f32 v66, v54, v42
  v_fmac_f32 v66, v55, v43
  v_fmac_f32 v67, v52, v44
  v_fmac_f32 v67, v53, v45
  v_fmac_f32 v67, v54, v46
  v_fmac_f32 v67, v55, v47
  v_add_nc_u32 v2, s22, v2
  v_add_nc_u32 v3, s23, v3
  s_sub_u32 s18, s18, 1
  s_cmp_lg_u32 s18, 0
  s_cbranch_scc1 .Lloop
  ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v64, v64, v68
  v_add_f32 v65, v65, v69
  v_add_f32 v66, v66, v70
  v_add_f32 v67, v67, v71
  ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v64, v64, v68
  v_add_f32 v65, v65, v69
  v_add_f32 v66, v66, v70
  v_add_f32 v67, v67, v71
  ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v64, v64, v68
  v_add_f32 v65, v65, v69
  v_add_f32 v66, v66, v70
  v_add_f32 v67, v67, v71
  ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v64, v64, v68
  v_add_f32 v65, v65, v69
  v_add_f32 v66, v66, v70
  v_add_f32 v67, v67, v71
  ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v64, v64, v68
  v_add_f32 v65, v65, v69
  v_add_f32 v66, v66, v70
  v_add_f32 v67, v67, v71
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
  s_lshl_b32 s17, s16, 2
  s_cmp_le_u32 s13, 0
  s_cbranch_scc1 .Ldone
  s_add_u32 s24, s56, s17
  s_addc_u32 s25, s57, 0
  global_store_dword v2, v64, s[24:25]
  s_cmp_le_u32 s13, 1
  s_cbranch_scc1 .Ldone
  s_add_u32 s24, s58, s17
  s_addc_u32 s25, s59, 0
  global_store_dword v2, v65, s[24:25]
  s_cmp_le_u32 s13, 2
  s_cbranch_scc1 .Ldone
  s_add_u32 s24, s60, s17
  s_addc_u32 s25, s61, 0
  global_store_dword v2, v66, s[24:25]
  s_cmp_le_u32 s13, 3
  s_cbranch_scc1 .Ldone
  s_add_u32 s24, s62, s17
  s_addc_u32 s25, s63, 0
  global_store_dword v2, v67, s[24:25]
.Ldone:
  s_endpgm
