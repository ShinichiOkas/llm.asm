// kd: name=hcup_mt karg=56 lds=0 vgprs=120 rsrc2=RSRC2_KARG_TGIDX
// doc: One wave per output i < 2048 (grid 2048 * 32). Each Q6_K up row is decoded
// doc: once and used for all tokens:
// doc:   h_t = silu(s_in * li_t), g_{t,s} = U[s * 2048 + i] . h_t (s < 4 streams)
// doc:   out_t[i] = s_out * sum_s xn_t[s * 2048 + i] * sigmoid(g_{t,s})
// doc: kernarg: +0 U, +8 li, +16 xn, +24 out, +32 f32 s_in, +36 f32 s_out,
// doc:          +40 u32 li stride, +44 u32 xn stride, +48 u32 out stride, +52 u32 ntok
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dwordx2 s[16:17], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s18, v1
  v_and_b32 v1, 31, v0
  v_lshlrev_b32 v2, 2, v1
  s_lshl_b32 s19, s2, 3
  s_add_u32 s19, s19, s18
  s_lshl_b32 s21, s19, 2
  s_waitcnt lgkmcnt(0)
  s_sub_u32 s22, s17, 1
  s_min_u32 s20, s22, 0
  s_mul_i32 s23, s20, s14
  s_add_u32 s26, s6, s23
  s_addc_u32 s27, s7, 0
  s_mul_i32 s23, s20, s15
  s_add_u32 s34, s8, s23
  s_addc_u32 s35, s9, 0
  s_mul_i32 s23, s16, 0
  s_add_u32 s42, s10, s23
  s_addc_u32 s43, s11, 0
  s_min_u32 s20, s22, 1
  s_mul_i32 s23, s20, s14
  s_add_u32 s28, s6, s23
  s_addc_u32 s29, s7, 0
  s_mul_i32 s23, s20, s15
  s_add_u32 s36, s8, s23
  s_addc_u32 s37, s9, 0
  s_mul_i32 s23, s16, 1
  s_add_u32 s44, s10, s23
  s_addc_u32 s45, s11, 0
  s_min_u32 s20, s22, 2
  s_mul_i32 s23, s20, s14
  s_add_u32 s30, s6, s23
  s_addc_u32 s31, s7, 0
  s_mul_i32 s23, s20, s15
  s_add_u32 s38, s8, s23
  s_addc_u32 s39, s9, 0
  s_mul_i32 s23, s16, 2
  s_add_u32 s46, s10, s23
  s_addc_u32 s47, s11, 0
  s_min_u32 s20, s22, 3
  s_mul_i32 s23, s20, s14
  s_add_u32 s32, s6, s23
  s_addc_u32 s33, s7, 0
  s_mul_i32 s23, s20, s15
  s_add_u32 s40, s8, s23
  s_addc_u32 s41, s9, 0
  s_mul_i32 s23, s16, 3
  s_add_u32 s48, s10, s23
  s_addc_u32 s49, s11, 0
  global_load_dword v8, v2, s[26:27] offset:0
  global_load_dword v9, v2, s[26:27] offset:128
  global_load_dword v10, v2, s[26:27] offset:256
  global_load_dword v11, v2, s[26:27] offset:384
  global_load_dword v12, v2, s[26:27] offset:512
  global_load_dword v13, v2, s[26:27] offset:640
  global_load_dword v14, v2, s[26:27] offset:768
  global_load_dword v15, v2, s[26:27] offset:896
  v_mov_b32 v101, 0
  v_add_nc_u32 v101, s21, v101
  global_load_dword v40, v101, s[34:35]
  v_mov_b32 v101, 8192
  v_add_nc_u32 v101, s21, v101
  global_load_dword v41, v101, s[34:35]
  v_mov_b32 v101, 16384
  v_add_nc_u32 v101, s21, v101
  global_load_dword v42, v101, s[34:35]
  v_mov_b32 v101, 24576
  v_add_nc_u32 v101, s21, v101
  global_load_dword v43, v101, s[34:35]
  global_load_dword v16, v2, s[28:29] offset:0
  global_load_dword v17, v2, s[28:29] offset:128
  global_load_dword v18, v2, s[28:29] offset:256
  global_load_dword v19, v2, s[28:29] offset:384
  global_load_dword v20, v2, s[28:29] offset:512
  global_load_dword v21, v2, s[28:29] offset:640
  global_load_dword v22, v2, s[28:29] offset:768
  global_load_dword v23, v2, s[28:29] offset:896
  v_mov_b32 v101, 0
  v_add_nc_u32 v101, s21, v101
  global_load_dword v44, v101, s[36:37]
  v_mov_b32 v101, 8192
  v_add_nc_u32 v101, s21, v101
  global_load_dword v45, v101, s[36:37]
  v_mov_b32 v101, 16384
  v_add_nc_u32 v101, s21, v101
  global_load_dword v46, v101, s[36:37]
  v_mov_b32 v101, 24576
  v_add_nc_u32 v101, s21, v101
  global_load_dword v47, v101, s[36:37]
  global_load_dword v24, v2, s[30:31] offset:0
  global_load_dword v25, v2, s[30:31] offset:128
  global_load_dword v26, v2, s[30:31] offset:256
  global_load_dword v27, v2, s[30:31] offset:384
  global_load_dword v28, v2, s[30:31] offset:512
  global_load_dword v29, v2, s[30:31] offset:640
  global_load_dword v30, v2, s[30:31] offset:768
  global_load_dword v31, v2, s[30:31] offset:896
  v_mov_b32 v101, 0
  v_add_nc_u32 v101, s21, v101
  global_load_dword v48, v101, s[38:39]
  v_mov_b32 v101, 8192
  v_add_nc_u32 v101, s21, v101
  global_load_dword v49, v101, s[38:39]
  v_mov_b32 v101, 16384
  v_add_nc_u32 v101, s21, v101
  global_load_dword v50, v101, s[38:39]
  v_mov_b32 v101, 24576
  v_add_nc_u32 v101, s21, v101
  global_load_dword v51, v101, s[38:39]
  global_load_dword v32, v2, s[32:33] offset:0
  global_load_dword v33, v2, s[32:33] offset:128
  global_load_dword v34, v2, s[32:33] offset:256
  global_load_dword v35, v2, s[32:33] offset:384
  global_load_dword v36, v2, s[32:33] offset:512
  global_load_dword v37, v2, s[32:33] offset:640
  global_load_dword v38, v2, s[32:33] offset:768
  global_load_dword v39, v2, s[32:33] offset:896
  v_mov_b32 v101, 0
  v_add_nc_u32 v101, s21, v101
  global_load_dword v52, v101, s[40:41]
  v_mov_b32 v101, 8192
  v_add_nc_u32 v101, s21, v101
  global_load_dword v53, v101, s[40:41]
  v_mov_b32 v101, 16384
  v_add_nc_u32 v101, s21, v101
  global_load_dword v54, v101, s[40:41]
  v_mov_b32 v101, 24576
  v_add_nc_u32 v101, s21, v101
  global_load_dword v55, v101, s[40:41]
  s_mul_i32 s23, s19, 224
  s_add_u32 s23, s23, 0
  s_add_u32 s50, s4, s23
  s_addc_u32 s51, s5, 0
  s_load_dwordx4 s[60:63], s[50:51], 0xc0
  s_load_dword s64, s[50:51], 0xd0
  global_load_ubyte v56, v1, s[50:51] offset:0
  global_load_ubyte v57, v1, s[50:51] offset:32
  global_load_ubyte v58, v1, s[50:51] offset:128
  global_load_ubyte v59, v1, s[50:51] offset:64
  global_load_ubyte v60, v1, s[50:51] offset:96
  global_load_ubyte v61, v1, s[50:51] offset:160
  s_mul_i32 s23, s19, 224
  s_add_u32 s23, s23, 458752
  s_add_u32 s52, s4, s23
  s_addc_u32 s53, s5, 0
  s_load_dwordx4 s[68:71], s[52:53], 0xc0
  s_load_dword s72, s[52:53], 0xd0
  global_load_ubyte v62, v1, s[52:53] offset:0
  global_load_ubyte v63, v1, s[52:53] offset:32
  global_load_ubyte v64, v1, s[52:53] offset:128
  global_load_ubyte v65, v1, s[52:53] offset:64
  global_load_ubyte v66, v1, s[52:53] offset:96
  global_load_ubyte v67, v1, s[52:53] offset:160
  s_mul_i32 s23, s19, 224
  s_add_u32 s23, s23, 917504
  s_add_u32 s54, s4, s23
  s_addc_u32 s55, s5, 0
  s_load_dwordx4 s[76:79], s[54:55], 0xc0
  s_load_dword s80, s[54:55], 0xd0
  global_load_ubyte v68, v1, s[54:55] offset:0
  global_load_ubyte v69, v1, s[54:55] offset:32
  global_load_ubyte v70, v1, s[54:55] offset:128
  global_load_ubyte v71, v1, s[54:55] offset:64
  global_load_ubyte v72, v1, s[54:55] offset:96
  global_load_ubyte v73, v1, s[54:55] offset:160
  s_mul_i32 s23, s19, 224
  s_add_u32 s23, s23, 1376256
  s_add_u32 s56, s4, s23
  s_addc_u32 s57, s5, 0
  s_load_dwordx4 s[84:87], s[56:57], 0xc0
  s_load_dword s88, s[56:57], 0xd0
  global_load_ubyte v74, v1, s[56:57] offset:0
  global_load_ubyte v75, v1, s[56:57] offset:32
  global_load_ubyte v76, v1, s[56:57] offset:128
  global_load_ubyte v77, v1, s[56:57] offset:64
  global_load_ubyte v78, v1, s[56:57] offset:96
  global_load_ubyte v79, v1, s[56:57] offset:160
  v_cmp_le_u32 s92, 16, v1
  s_mov_b32 s93, 0xbfb8aa3b
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32 v8, s12, v8
  v_mul_f32 v96, s93, v8
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v8, v8, v96
  v_mul_f32 v9, s12, v9
  v_mul_f32 v96, s93, v9
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v9, v9, v96
  v_mul_f32 v10, s12, v10
  v_mul_f32 v96, s93, v10
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v10, v10, v96
  v_mul_f32 v11, s12, v11
  v_mul_f32 v96, s93, v11
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v11, v11, v96
  v_mul_f32 v12, s12, v12
  v_mul_f32 v96, s93, v12
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v12, v12, v96
  v_mul_f32 v13, s12, v13
  v_mul_f32 v96, s93, v13
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v13, v13, v96
  v_mul_f32 v14, s12, v14
  v_mul_f32 v96, s93, v14
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v14, v14, v96
  v_mul_f32 v15, s12, v15
  v_mul_f32 v96, s93, v15
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v15, v15, v96
  v_mul_f32 v16, s12, v16
  v_mul_f32 v96, s93, v16
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v16, v16, v96
  v_mul_f32 v17, s12, v17
  v_mul_f32 v96, s93, v17
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v17, v17, v96
  v_mul_f32 v18, s12, v18
  v_mul_f32 v96, s93, v18
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v18, v18, v96
  v_mul_f32 v19, s12, v19
  v_mul_f32 v96, s93, v19
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v19, v19, v96
  v_mul_f32 v20, s12, v20
  v_mul_f32 v96, s93, v20
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v20, v20, v96
  v_mul_f32 v21, s12, v21
  v_mul_f32 v96, s93, v21
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v21, v21, v96
  v_mul_f32 v22, s12, v22
  v_mul_f32 v96, s93, v22
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v22, v22, v96
  v_mul_f32 v23, s12, v23
  v_mul_f32 v96, s93, v23
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v23, v23, v96
  v_mul_f32 v24, s12, v24
  v_mul_f32 v96, s93, v24
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v24, v24, v96
  v_mul_f32 v25, s12, v25
  v_mul_f32 v96, s93, v25
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v25, v25, v96
  v_mul_f32 v26, s12, v26
  v_mul_f32 v96, s93, v26
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v26, v26, v96
  v_mul_f32 v27, s12, v27
  v_mul_f32 v96, s93, v27
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v27, v27, v96
  v_mul_f32 v28, s12, v28
  v_mul_f32 v96, s93, v28
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v28, v28, v96
  v_mul_f32 v29, s12, v29
  v_mul_f32 v96, s93, v29
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v29, v29, v96
  v_mul_f32 v30, s12, v30
  v_mul_f32 v96, s93, v30
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v30, v30, v96
  v_mul_f32 v31, s12, v31
  v_mul_f32 v96, s93, v31
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v31, v31, v96
  v_mul_f32 v32, s12, v32
  v_mul_f32 v96, s93, v32
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v32, v32, v96
  v_mul_f32 v33, s12, v33
  v_mul_f32 v96, s93, v33
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v33, v33, v96
  v_mul_f32 v34, s12, v34
  v_mul_f32 v96, s93, v34
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v34, v34, v96
  v_mul_f32 v35, s12, v35
  v_mul_f32 v96, s93, v35
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v35, v35, v96
  v_mul_f32 v36, s12, v36
  v_mul_f32 v96, s93, v36
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v36, v36, v96
  v_mul_f32 v37, s12, v37
  v_mul_f32 v96, s93, v37
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v37, v37, v96
  v_mul_f32 v38, s12, v38
  v_mul_f32 v96, s93, v38
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v38, v38, v96
  v_mul_f32 v39, s12, v39
  v_mul_f32 v96, s93, v39
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v39, v39, v96
  v_mov_b32 v80, 0
  v_mov_b32 v81, 0
  v_mov_b32 v82, 0
  v_mov_b32 v83, 0
  v_bfe_u32 v96, v56, 0, 4
  v_bfe_u32 v97, v58, 0, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s60, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s60, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v80, v98, v8
  v_fmac_f32 v81, v98, v16
  v_fmac_f32 v82, v98, v24
  v_fmac_f32 v83, v98, v32
  v_bfe_u32 v96, v57, 0, 4
  v_bfe_u32 v97, v58, 2, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s60, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s60, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v80, v98, v9
  v_fmac_f32 v81, v98, v17
  v_fmac_f32 v82, v98, v25
  v_fmac_f32 v83, v98, v33
  v_bfe_u32 v96, v56, 4, 4
  v_bfe_u32 v97, v58, 4, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s61, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s61, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v80, v98, v10
  v_fmac_f32 v81, v98, v18
  v_fmac_f32 v82, v98, v26
  v_fmac_f32 v83, v98, v34
  v_bfe_u32 v96, v57, 4, 4
  v_bfe_u32 v97, v58, 6, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s61, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s61, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v80, v98, v11
  v_fmac_f32 v81, v98, v19
  v_fmac_f32 v82, v98, v27
  v_fmac_f32 v83, v98, v35
  v_bfe_u32 v96, v59, 0, 4
  v_bfe_u32 v97, v61, 0, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s62, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s62, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v80, v98, v12
  v_fmac_f32 v81, v98, v20
  v_fmac_f32 v82, v98, v28
  v_fmac_f32 v83, v98, v36
  v_bfe_u32 v96, v60, 0, 4
  v_bfe_u32 v97, v61, 2, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s62, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s62, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v80, v98, v13
  v_fmac_f32 v81, v98, v21
  v_fmac_f32 v82, v98, v29
  v_fmac_f32 v83, v98, v37
  v_bfe_u32 v96, v59, 4, 4
  v_bfe_u32 v97, v61, 4, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s63, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s63, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v80, v98, v14
  v_fmac_f32 v81, v98, v22
  v_fmac_f32 v82, v98, v30
  v_fmac_f32 v83, v98, v38
  v_bfe_u32 v96, v60, 4, 4
  v_bfe_u32 v97, v61, 6, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s63, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s63, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v80, v98, v15
  v_fmac_f32 v81, v98, v23
  v_fmac_f32 v82, v98, v31
  v_fmac_f32 v83, v98, v39
  v_mov_b32 v84, 0
  v_mov_b32 v85, 0
  v_mov_b32 v86, 0
  v_mov_b32 v87, 0
  v_bfe_u32 v96, v62, 0, 4
  v_bfe_u32 v97, v64, 0, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s68, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s68, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v84, v98, v8
  v_fmac_f32 v85, v98, v16
  v_fmac_f32 v86, v98, v24
  v_fmac_f32 v87, v98, v32
  v_bfe_u32 v96, v63, 0, 4
  v_bfe_u32 v97, v64, 2, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s68, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s68, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v84, v98, v9
  v_fmac_f32 v85, v98, v17
  v_fmac_f32 v86, v98, v25
  v_fmac_f32 v87, v98, v33
  v_bfe_u32 v96, v62, 4, 4
  v_bfe_u32 v97, v64, 4, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s69, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s69, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v84, v98, v10
  v_fmac_f32 v85, v98, v18
  v_fmac_f32 v86, v98, v26
  v_fmac_f32 v87, v98, v34
  v_bfe_u32 v96, v63, 4, 4
  v_bfe_u32 v97, v64, 6, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s69, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s69, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v84, v98, v11
  v_fmac_f32 v85, v98, v19
  v_fmac_f32 v86, v98, v27
  v_fmac_f32 v87, v98, v35
  v_bfe_u32 v96, v65, 0, 4
  v_bfe_u32 v97, v67, 0, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s70, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s70, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v84, v98, v12
  v_fmac_f32 v85, v98, v20
  v_fmac_f32 v86, v98, v28
  v_fmac_f32 v87, v98, v36
  v_bfe_u32 v96, v66, 0, 4
  v_bfe_u32 v97, v67, 2, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s70, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s70, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v84, v98, v13
  v_fmac_f32 v85, v98, v21
  v_fmac_f32 v86, v98, v29
  v_fmac_f32 v87, v98, v37
  v_bfe_u32 v96, v65, 4, 4
  v_bfe_u32 v97, v67, 4, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s71, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s71, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v84, v98, v14
  v_fmac_f32 v85, v98, v22
  v_fmac_f32 v86, v98, v30
  v_fmac_f32 v87, v98, v38
  v_bfe_u32 v96, v66, 4, 4
  v_bfe_u32 v97, v67, 6, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s71, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s71, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v84, v98, v15
  v_fmac_f32 v85, v98, v23
  v_fmac_f32 v86, v98, v31
  v_fmac_f32 v87, v98, v39
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  v_bfe_u32 v96, v68, 0, 4
  v_bfe_u32 v97, v70, 0, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s76, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s76, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v88, v98, v8
  v_fmac_f32 v89, v98, v16
  v_fmac_f32 v90, v98, v24
  v_fmac_f32 v91, v98, v32
  v_bfe_u32 v96, v69, 0, 4
  v_bfe_u32 v97, v70, 2, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s76, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s76, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v88, v98, v9
  v_fmac_f32 v89, v98, v17
  v_fmac_f32 v90, v98, v25
  v_fmac_f32 v91, v98, v33
  v_bfe_u32 v96, v68, 4, 4
  v_bfe_u32 v97, v70, 4, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s77, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s77, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v88, v98, v10
  v_fmac_f32 v89, v98, v18
  v_fmac_f32 v90, v98, v26
  v_fmac_f32 v91, v98, v34
  v_bfe_u32 v96, v69, 4, 4
  v_bfe_u32 v97, v70, 6, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s77, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s77, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v88, v98, v11
  v_fmac_f32 v89, v98, v19
  v_fmac_f32 v90, v98, v27
  v_fmac_f32 v91, v98, v35
  v_bfe_u32 v96, v71, 0, 4
  v_bfe_u32 v97, v73, 0, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s78, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s78, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v88, v98, v12
  v_fmac_f32 v89, v98, v20
  v_fmac_f32 v90, v98, v28
  v_fmac_f32 v91, v98, v36
  v_bfe_u32 v96, v72, 0, 4
  v_bfe_u32 v97, v73, 2, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s78, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s78, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v88, v98, v13
  v_fmac_f32 v89, v98, v21
  v_fmac_f32 v90, v98, v29
  v_fmac_f32 v91, v98, v37
  v_bfe_u32 v96, v71, 4, 4
  v_bfe_u32 v97, v73, 4, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s79, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s79, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v88, v98, v14
  v_fmac_f32 v89, v98, v22
  v_fmac_f32 v90, v98, v30
  v_fmac_f32 v91, v98, v38
  v_bfe_u32 v96, v72, 4, 4
  v_bfe_u32 v97, v73, 6, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s79, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s79, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v88, v98, v15
  v_fmac_f32 v89, v98, v23
  v_fmac_f32 v90, v98, v31
  v_fmac_f32 v91, v98, v39
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  v_bfe_u32 v96, v74, 0, 4
  v_bfe_u32 v97, v76, 0, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s84, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s84, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v92, v98, v8
  v_fmac_f32 v93, v98, v16
  v_fmac_f32 v94, v98, v24
  v_fmac_f32 v95, v98, v32
  v_bfe_u32 v96, v75, 0, 4
  v_bfe_u32 v97, v76, 2, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s84, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s84, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v92, v98, v9
  v_fmac_f32 v93, v98, v17
  v_fmac_f32 v94, v98, v25
  v_fmac_f32 v95, v98, v33
  v_bfe_u32 v96, v74, 4, 4
  v_bfe_u32 v97, v76, 4, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s85, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s85, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v92, v98, v10
  v_fmac_f32 v93, v98, v18
  v_fmac_f32 v94, v98, v26
  v_fmac_f32 v95, v98, v34
  v_bfe_u32 v96, v75, 4, 4
  v_bfe_u32 v97, v76, 6, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s85, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s85, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v92, v98, v11
  v_fmac_f32 v93, v98, v19
  v_fmac_f32 v94, v98, v27
  v_fmac_f32 v95, v98, v35
  v_bfe_u32 v96, v77, 0, 4
  v_bfe_u32 v97, v79, 0, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s86, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s86, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v92, v98, v12
  v_fmac_f32 v93, v98, v20
  v_fmac_f32 v94, v98, v28
  v_fmac_f32 v95, v98, v36
  v_bfe_u32 v96, v78, 0, 4
  v_bfe_u32 v97, v79, 2, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s86, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s86, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v92, v98, v13
  v_fmac_f32 v93, v98, v21
  v_fmac_f32 v94, v98, v29
  v_fmac_f32 v95, v98, v37
  v_bfe_u32 v96, v77, 4, 4
  v_bfe_u32 v97, v79, 4, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s87, 524288
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s87, 524296
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v92, v98, v14
  v_fmac_f32 v93, v98, v22
  v_fmac_f32 v94, v98, v30
  v_fmac_f32 v95, v98, v38
  v_bfe_u32 v96, v78, 4, 4
  v_bfe_u32 v97, v79, 6, 2
  v_lshl_or_b32 v96, v97, 4, v96
  v_subrev_nc_u32 v96, 32, v96
  v_cvt_f32_i32 v96, v96
  s_bfe_i32 s23, s87, 524304
  v_cvt_f32_i32 v99, s23
  s_bfe_i32 s23, s87, 524312
  v_cvt_f32_i32 v100, s23
  v_cndmask_b32_e64 v99, v99, v100, s92
  v_mul_f32 v98, v96, v99
  v_fmac_f32 v92, v98, v15
  v_fmac_f32 v93, v98, v23
  v_fmac_f32 v94, v98, v31
  v_fmac_f32 v95, v98, v39
  ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v104
  v_add_f32 v81, v81, v105
  v_add_f32 v82, v82, v106
  v_add_f32 v83, v83, v107
  v_add_f32 v84, v84, v108
  v_add_f32 v85, v85, v109
  v_add_f32 v86, v86, v110
  v_add_f32 v87, v87, v111
  v_add_f32 v88, v88, v112
  v_add_f32 v89, v89, v113
  v_add_f32 v90, v90, v114
  v_add_f32 v91, v91, v115
  v_add_f32 v92, v92, v116
  v_add_f32 v93, v93, v117
  v_add_f32 v94, v94, v118
  v_add_f32 v95, v95, v119
  ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v104
  v_add_f32 v81, v81, v105
  v_add_f32 v82, v82, v106
  v_add_f32 v83, v83, v107
  v_add_f32 v84, v84, v108
  v_add_f32 v85, v85, v109
  v_add_f32 v86, v86, v110
  v_add_f32 v87, v87, v111
  v_add_f32 v88, v88, v112
  v_add_f32 v89, v89, v113
  v_add_f32 v90, v90, v114
  v_add_f32 v91, v91, v115
  v_add_f32 v92, v92, v116
  v_add_f32 v93, v93, v117
  v_add_f32 v94, v94, v118
  v_add_f32 v95, v95, v119
  ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v104
  v_add_f32 v81, v81, v105
  v_add_f32 v82, v82, v106
  v_add_f32 v83, v83, v107
  v_add_f32 v84, v84, v108
  v_add_f32 v85, v85, v109
  v_add_f32 v86, v86, v110
  v_add_f32 v87, v87, v111
  v_add_f32 v88, v88, v112
  v_add_f32 v89, v89, v113
  v_add_f32 v90, v90, v114
  v_add_f32 v91, v91, v115
  v_add_f32 v92, v92, v116
  v_add_f32 v93, v93, v117
  v_add_f32 v94, v94, v118
  v_add_f32 v95, v95, v119
  ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v104
  v_add_f32 v81, v81, v105
  v_add_f32 v82, v82, v106
  v_add_f32 v83, v83, v107
  v_add_f32 v84, v84, v108
  v_add_f32 v85, v85, v109
  v_add_f32 v86, v86, v110
  v_add_f32 v87, v87, v111
  v_add_f32 v88, v88, v112
  v_add_f32 v89, v89, v113
  v_add_f32 v90, v90, v114
  v_add_f32 v91, v91, v115
  v_add_f32 v92, v92, v116
  v_add_f32 v93, v93, v117
  v_add_f32 v94, v94, v118
  v_add_f32 v95, v95, v119
  ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v104
  v_add_f32 v81, v81, v105
  v_add_f32 v82, v82, v106
  v_add_f32 v83, v83, v107
  v_add_f32 v84, v84, v108
  v_add_f32 v85, v85, v109
  v_add_f32 v86, v86, v110
  v_add_f32 v87, v87, v111
  v_add_f32 v88, v88, v112
  v_add_f32 v89, v89, v113
  v_add_f32 v90, v90, v114
  v_add_f32 v91, v91, v115
  v_add_f32 v92, v92, v116
  v_add_f32 v93, v93, v117
  v_add_f32 v94, v94, v118
  v_add_f32 v95, v95, v119
  s_mov_b32 exec_lo, 1
  v_cvt_f32_f16 v96, s64
  v_mul_f32 v80, v80, v96
  v_mul_f32 v80, s93, v80
  v_exp_f32 v80, v80
  v_add_f32 v80, 1.0, v80
  v_rcp_f32 v80, v80
  v_mul_f32 v81, v81, v96
  v_mul_f32 v81, s93, v81
  v_exp_f32 v81, v81
  v_add_f32 v81, 1.0, v81
  v_rcp_f32 v81, v81
  v_mul_f32 v82, v82, v96
  v_mul_f32 v82, s93, v82
  v_exp_f32 v82, v82
  v_add_f32 v82, 1.0, v82
  v_rcp_f32 v82, v82
  v_mul_f32 v83, v83, v96
  v_mul_f32 v83, s93, v83
  v_exp_f32 v83, v83
  v_add_f32 v83, 1.0, v83
  v_rcp_f32 v83, v83
  v_cvt_f32_f16 v96, s72
  v_mul_f32 v84, v84, v96
  v_mul_f32 v84, s93, v84
  v_exp_f32 v84, v84
  v_add_f32 v84, 1.0, v84
  v_rcp_f32 v84, v84
  v_mul_f32 v85, v85, v96
  v_mul_f32 v85, s93, v85
  v_exp_f32 v85, v85
  v_add_f32 v85, 1.0, v85
  v_rcp_f32 v85, v85
  v_mul_f32 v86, v86, v96
  v_mul_f32 v86, s93, v86
  v_exp_f32 v86, v86
  v_add_f32 v86, 1.0, v86
  v_rcp_f32 v86, v86
  v_mul_f32 v87, v87, v96
  v_mul_f32 v87, s93, v87
  v_exp_f32 v87, v87
  v_add_f32 v87, 1.0, v87
  v_rcp_f32 v87, v87
  v_cvt_f32_f16 v96, s80
  v_mul_f32 v88, v88, v96
  v_mul_f32 v88, s93, v88
  v_exp_f32 v88, v88
  v_add_f32 v88, 1.0, v88
  v_rcp_f32 v88, v88
  v_mul_f32 v89, v89, v96
  v_mul_f32 v89, s93, v89
  v_exp_f32 v89, v89
  v_add_f32 v89, 1.0, v89
  v_rcp_f32 v89, v89
  v_mul_f32 v90, v90, v96
  v_mul_f32 v90, s93, v90
  v_exp_f32 v90, v90
  v_add_f32 v90, 1.0, v90
  v_rcp_f32 v90, v90
  v_mul_f32 v91, v91, v96
  v_mul_f32 v91, s93, v91
  v_exp_f32 v91, v91
  v_add_f32 v91, 1.0, v91
  v_rcp_f32 v91, v91
  v_cvt_f32_f16 v96, s88
  v_mul_f32 v92, v92, v96
  v_mul_f32 v92, s93, v92
  v_exp_f32 v92, v92
  v_add_f32 v92, 1.0, v92
  v_rcp_f32 v92, v92
  v_mul_f32 v93, v93, v96
  v_mul_f32 v93, s93, v93
  v_exp_f32 v93, v93
  v_add_f32 v93, 1.0, v93
  v_rcp_f32 v93, v93
  v_mul_f32 v94, v94, v96
  v_mul_f32 v94, s93, v94
  v_exp_f32 v94, v94
  v_add_f32 v94, 1.0, v94
  v_rcp_f32 v94, v94
  v_mul_f32 v95, v95, v96
  v_mul_f32 v95, s93, v95
  v_exp_f32 v95, v95
  v_add_f32 v95, 1.0, v95
  v_rcp_f32 v95, v95
  v_mov_b32 v101, s21
  s_cmp_le_u32 s17, 0
  s_cbranch_scc1 .Ldone
  v_mul_f32 v98, v40, v80
  v_fmac_f32 v98, v41, v84
  v_fmac_f32 v98, v42, v88
  v_fmac_f32 v98, v43, v92
  v_mul_f32 v98, s13, v98
  global_store_dword v101, v98, s[42:43]
  s_cmp_le_u32 s17, 1
  s_cbranch_scc1 .Ldone
  v_mul_f32 v98, v44, v81
  v_fmac_f32 v98, v45, v85
  v_fmac_f32 v98, v46, v89
  v_fmac_f32 v98, v47, v93
  v_mul_f32 v98, s13, v98
  global_store_dword v101, v98, s[44:45]
  s_cmp_le_u32 s17, 2
  s_cbranch_scc1 .Ldone
  v_mul_f32 v98, v48, v82
  v_fmac_f32 v98, v49, v86
  v_fmac_f32 v98, v50, v90
  v_fmac_f32 v98, v51, v94
  v_mul_f32 v98, s13, v98
  global_store_dword v101, v98, s[46:47]
  s_cmp_le_u32 s17, 3
  s_cbranch_scc1 .Ldone
  v_mul_f32 v98, v52, v83
  v_fmac_f32 v98, v53, v87
  v_fmac_f32 v98, v54, v91
  v_fmac_f32 v98, v55, v95
  v_mul_f32 v98, s13, v98
  global_store_dword v101, v98, s[48:49]
.Ldone:
  s_endpgm
