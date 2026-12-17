// kd: name=hcup karg=40 lds=0 vgprs=72 rsrc2=RSRC2_KARG_TGIDX
// doc: One wave per output i < 2048 (grid 2048 * 32, groups of 256). With the Q6_K
// doc: up matrix U [8192][256] (rows repacked to 224 bytes: ql[128] qh[64] sc[16] d):
// doc:   h = silu(s_in * li[0..255])
// doc:   g_t = U[t * 2048 + i] . h,   t < 4
// doc:   out[i] = s_out * sum_t xn[t * 2048 + i] * sigmoid(g_t)
// doc: Lane l holds elements n * 128 + l + 32 m (n < 2, m < 4) of h and of each row.
// doc: kernarg: +0 U, +8 li, +16 xn [4][2048], +24 out [2048], +32 f32 s_in, +36 f32 s_out
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx2 s[12:13], s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s14, v1
  v_and_b32 v1, 31, v0
  v_lshlrev_b32 v2, 2, v1
  s_lshl_b32 s15, s2, 3
  s_add_u32 s15, s15, s14
  s_lshl_b32 s16, s15, 2
  s_waitcnt lgkmcnt(0)
  global_load_dword v8, v2, s[6:7] offset:0
  global_load_dword v9, v2, s[6:7] offset:128
  global_load_dword v10, v2, s[6:7] offset:256
  global_load_dword v11, v2, s[6:7] offset:384
  global_load_dword v12, v2, s[6:7] offset:512
  global_load_dword v13, v2, s[6:7] offset:640
  global_load_dword v14, v2, s[6:7] offset:768
  global_load_dword v15, v2, s[6:7] offset:896
  v_mov_b32 v4, 0
  v_add_nc_u32 v4, s16, v4
  global_load_dword v16, v4, s[8:9]
  v_mov_b32 v4, 8192
  v_add_nc_u32 v4, s16, v4
  global_load_dword v17, v4, s[8:9]
  v_mov_b32 v4, 16384
  v_add_nc_u32 v4, s16, v4
  global_load_dword v18, v4, s[8:9]
  v_mov_b32 v4, 24576
  v_add_nc_u32 v4, s16, v4
  global_load_dword v19, v4, s[8:9]
  s_mul_i32 s17, s15, 224
  s_add_u32 s17, s17, 0
  s_add_u32 s20, s4, s17
  s_addc_u32 s21, s5, 0
  s_load_dwordx4 s[28:31], s[20:21], 0xc0
  s_load_dword s32, s[20:21], 0xd0
  global_load_ubyte v24, v1, s[20:21] offset:0
  global_load_ubyte v25, v1, s[20:21] offset:32
  global_load_ubyte v26, v1, s[20:21] offset:128
  global_load_ubyte v27, v1, s[20:21] offset:64
  global_load_ubyte v28, v1, s[20:21] offset:96
  global_load_ubyte v29, v1, s[20:21] offset:160
  s_mul_i32 s17, s15, 224
  s_add_u32 s17, s17, 458752
  s_add_u32 s22, s4, s17
  s_addc_u32 s23, s5, 0
  s_load_dwordx4 s[36:39], s[22:23], 0xc0
  s_load_dword s40, s[22:23], 0xd0
  global_load_ubyte v30, v1, s[22:23] offset:0
  global_load_ubyte v31, v1, s[22:23] offset:32
  global_load_ubyte v32, v1, s[22:23] offset:128
  global_load_ubyte v33, v1, s[22:23] offset:64
  global_load_ubyte v34, v1, s[22:23] offset:96
  global_load_ubyte v35, v1, s[22:23] offset:160
  s_mul_i32 s17, s15, 224
  s_add_u32 s17, s17, 917504
  s_add_u32 s24, s4, s17
  s_addc_u32 s25, s5, 0
  s_load_dwordx4 s[44:47], s[24:25], 0xc0
  s_load_dword s48, s[24:25], 0xd0
  global_load_ubyte v36, v1, s[24:25] offset:0
  global_load_ubyte v37, v1, s[24:25] offset:32
  global_load_ubyte v38, v1, s[24:25] offset:128
  global_load_ubyte v39, v1, s[24:25] offset:64
  global_load_ubyte v40, v1, s[24:25] offset:96
  global_load_ubyte v41, v1, s[24:25] offset:160
  s_mul_i32 s17, s15, 224
  s_add_u32 s17, s17, 1376256
  s_add_u32 s26, s4, s17
  s_addc_u32 s27, s5, 0
  s_load_dwordx4 s[52:55], s[26:27], 0xc0
  s_load_dword s56, s[26:27], 0xd0
  global_load_ubyte v42, v1, s[26:27] offset:0
  global_load_ubyte v43, v1, s[26:27] offset:32
  global_load_ubyte v44, v1, s[26:27] offset:128
  global_load_ubyte v45, v1, s[26:27] offset:64
  global_load_ubyte v46, v1, s[26:27] offset:96
  global_load_ubyte v47, v1, s[26:27] offset:160
  v_cmp_le_u32 s60, 16, v1
  s_mov_b32 s61, 0xbfb8aa3b
  s_waitcnt vmcnt(28)
  v_mul_f32 v8, s12, v8
  v_mul_f32 v48, s61, v8
  v_exp_f32 v48, v48
  v_add_f32 v48, 1.0, v48
  v_rcp_f32 v48, v48
  v_mul_f32 v8, v8, v48
  v_mul_f32 v9, s12, v9
  v_mul_f32 v48, s61, v9
  v_exp_f32 v48, v48
  v_add_f32 v48, 1.0, v48
  v_rcp_f32 v48, v48
  v_mul_f32 v9, v9, v48
  v_mul_f32 v10, s12, v10
  v_mul_f32 v48, s61, v10
  v_exp_f32 v48, v48
  v_add_f32 v48, 1.0, v48
  v_rcp_f32 v48, v48
  v_mul_f32 v10, v10, v48
  v_mul_f32 v11, s12, v11
  v_mul_f32 v48, s61, v11
  v_exp_f32 v48, v48
  v_add_f32 v48, 1.0, v48
  v_rcp_f32 v48, v48
  v_mul_f32 v11, v11, v48
  v_mul_f32 v12, s12, v12
  v_mul_f32 v48, s61, v12
  v_exp_f32 v48, v48
  v_add_f32 v48, 1.0, v48
  v_rcp_f32 v48, v48
  v_mul_f32 v12, v12, v48
  v_mul_f32 v13, s12, v13
  v_mul_f32 v48, s61, v13
  v_exp_f32 v48, v48
  v_add_f32 v48, 1.0, v48
  v_rcp_f32 v48, v48
  v_mul_f32 v13, v13, v48
  v_mul_f32 v14, s12, v14
  v_mul_f32 v48, s61, v14
  v_exp_f32 v48, v48
  v_add_f32 v48, 1.0, v48
  v_rcp_f32 v48, v48
  v_mul_f32 v14, v14, v48
  v_mul_f32 v15, s12, v15
  v_mul_f32 v48, s61, v15
  v_exp_f32 v48, v48
  v_add_f32 v48, 1.0, v48
  v_rcp_f32 v48, v48
  v_mul_f32 v15, v15, v48
  s_waitcnt vmcnt(18) lgkmcnt(0)
  v_mov_b32 v61, 0
  v_bfe_u32 v49, v24, 0, 4
  v_bfe_u32 v50, v26, 0, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v8
  s_bfe_i32 s17, s28, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s28, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v61, v49, v51
  v_bfe_u32 v49, v25, 0, 4
  v_bfe_u32 v50, v26, 2, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v9
  s_bfe_i32 s17, s28, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s28, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v61, v49, v51
  v_bfe_u32 v49, v24, 4, 4
  v_bfe_u32 v50, v26, 4, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v10
  s_bfe_i32 s17, s29, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s29, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v61, v49, v51
  v_bfe_u32 v49, v25, 4, 4
  v_bfe_u32 v50, v26, 6, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v11
  s_bfe_i32 s17, s29, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s29, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v61, v49, v51
  v_bfe_u32 v49, v27, 0, 4
  v_bfe_u32 v50, v29, 0, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v12
  s_bfe_i32 s17, s30, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s30, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v61, v49, v51
  v_bfe_u32 v49, v28, 0, 4
  v_bfe_u32 v50, v29, 2, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v13
  s_bfe_i32 s17, s30, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s30, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v61, v49, v51
  v_bfe_u32 v49, v27, 4, 4
  v_bfe_u32 v50, v29, 4, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v14
  s_bfe_i32 s17, s31, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s31, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v61, v49, v51
  v_bfe_u32 v49, v28, 4, 4
  v_bfe_u32 v50, v29, 6, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v15
  s_bfe_i32 s17, s31, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s31, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v61, v49, v51
  s_waitcnt vmcnt(12)
  v_mov_b32 v62, 0
  v_bfe_u32 v49, v30, 0, 4
  v_bfe_u32 v50, v32, 0, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v8
  s_bfe_i32 s17, s36, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s36, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v62, v49, v51
  v_bfe_u32 v49, v31, 0, 4
  v_bfe_u32 v50, v32, 2, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v9
  s_bfe_i32 s17, s36, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s36, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v62, v49, v51
  v_bfe_u32 v49, v30, 4, 4
  v_bfe_u32 v50, v32, 4, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v10
  s_bfe_i32 s17, s37, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s37, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v62, v49, v51
  v_bfe_u32 v49, v31, 4, 4
  v_bfe_u32 v50, v32, 6, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v11
  s_bfe_i32 s17, s37, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s37, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v62, v49, v51
  v_bfe_u32 v49, v33, 0, 4
  v_bfe_u32 v50, v35, 0, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v12
  s_bfe_i32 s17, s38, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s38, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v62, v49, v51
  v_bfe_u32 v49, v34, 0, 4
  v_bfe_u32 v50, v35, 2, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v13
  s_bfe_i32 s17, s38, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s38, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v62, v49, v51
  v_bfe_u32 v49, v33, 4, 4
  v_bfe_u32 v50, v35, 4, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v14
  s_bfe_i32 s17, s39, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s39, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v62, v49, v51
  v_bfe_u32 v49, v34, 4, 4
  v_bfe_u32 v50, v35, 6, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v15
  s_bfe_i32 s17, s39, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s39, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v62, v49, v51
  s_waitcnt vmcnt(6)
  v_mov_b32 v63, 0
  v_bfe_u32 v49, v36, 0, 4
  v_bfe_u32 v50, v38, 0, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v8
  s_bfe_i32 s17, s44, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s44, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v63, v49, v51
  v_bfe_u32 v49, v37, 0, 4
  v_bfe_u32 v50, v38, 2, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v9
  s_bfe_i32 s17, s44, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s44, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v63, v49, v51
  v_bfe_u32 v49, v36, 4, 4
  v_bfe_u32 v50, v38, 4, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v10
  s_bfe_i32 s17, s45, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s45, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v63, v49, v51
  v_bfe_u32 v49, v37, 4, 4
  v_bfe_u32 v50, v38, 6, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v11
  s_bfe_i32 s17, s45, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s45, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v63, v49, v51
  v_bfe_u32 v49, v39, 0, 4
  v_bfe_u32 v50, v41, 0, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v12
  s_bfe_i32 s17, s46, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s46, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v63, v49, v51
  v_bfe_u32 v49, v40, 0, 4
  v_bfe_u32 v50, v41, 2, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v13
  s_bfe_i32 s17, s46, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s46, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v63, v49, v51
  v_bfe_u32 v49, v39, 4, 4
  v_bfe_u32 v50, v41, 4, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v14
  s_bfe_i32 s17, s47, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s47, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v63, v49, v51
  v_bfe_u32 v49, v40, 4, 4
  v_bfe_u32 v50, v41, 6, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v15
  s_bfe_i32 s17, s47, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s47, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v63, v49, v51
  s_waitcnt vmcnt(0)
  v_mov_b32 v64, 0
  v_bfe_u32 v49, v42, 0, 4
  v_bfe_u32 v50, v44, 0, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v8
  s_bfe_i32 s17, s52, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s52, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v64, v49, v51
  v_bfe_u32 v49, v43, 0, 4
  v_bfe_u32 v50, v44, 2, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v9
  s_bfe_i32 s17, s52, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s52, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v64, v49, v51
  v_bfe_u32 v49, v42, 4, 4
  v_bfe_u32 v50, v44, 4, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v10
  s_bfe_i32 s17, s53, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s53, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v64, v49, v51
  v_bfe_u32 v49, v43, 4, 4
  v_bfe_u32 v50, v44, 6, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v11
  s_bfe_i32 s17, s53, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s53, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v64, v49, v51
  v_bfe_u32 v49, v45, 0, 4
  v_bfe_u32 v50, v47, 0, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v12
  s_bfe_i32 s17, s54, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s54, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v64, v49, v51
  v_bfe_u32 v49, v46, 0, 4
  v_bfe_u32 v50, v47, 2, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v13
  s_bfe_i32 s17, s54, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s54, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v64, v49, v51
  v_bfe_u32 v49, v45, 4, 4
  v_bfe_u32 v50, v47, 4, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v14
  s_bfe_i32 s17, s55, 524288
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s55, 524296
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v64, v49, v51
  v_bfe_u32 v49, v46, 4, 4
  v_bfe_u32 v50, v47, 6, 2
  v_lshl_or_b32 v49, v50, 4, v49
  v_subrev_nc_u32 v49, 32, v49
  v_cvt_f32_i32 v49, v49
  v_mul_f32 v49, v49, v15
  s_bfe_i32 s17, s55, 524304
  v_cvt_f32_i32 v51, s17
  s_bfe_i32 s17, s55, 524312
  v_cvt_f32_i32 v52, s17
  v_cndmask_b32_e64 v51, v51, v52, s60
  v_fmac_f32 v64, v49, v51
  ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v61, v61, v53
  v_add_f32 v62, v62, v54
  v_add_f32 v63, v63, v55
  v_add_f32 v64, v64, v56
  ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v61, v61, v53
  v_add_f32 v62, v62, v54
  v_add_f32 v63, v63, v55
  v_add_f32 v64, v64, v56
  ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v61, v61, v53
  v_add_f32 v62, v62, v54
  v_add_f32 v63, v63, v55
  v_add_f32 v64, v64, v56
  ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v61, v61, v53
  v_add_f32 v62, v62, v54
  v_add_f32 v63, v63, v55
  v_add_f32 v64, v64, v56
  ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v61, v61, v53
  v_add_f32 v62, v62, v54
  v_add_f32 v63, v63, v55
  v_add_f32 v64, v64, v56
  s_mov_b32 exec_lo, 1
  v_cvt_f32_f16 v53, s32
  v_mul_f32 v61, v61, v53
  v_mul_f32 v61, s61, v61
  v_exp_f32 v61, v61
  v_add_f32 v61, 1.0, v61
  v_rcp_f32 v61, v61
  v_cvt_f32_f16 v53, s40
  v_mul_f32 v62, v62, v53
  v_mul_f32 v62, s61, v62
  v_exp_f32 v62, v62
  v_add_f32 v62, 1.0, v62
  v_rcp_f32 v62, v62
  v_cvt_f32_f16 v53, s48
  v_mul_f32 v63, v63, v53
  v_mul_f32 v63, s61, v63
  v_exp_f32 v63, v63
  v_add_f32 v63, 1.0, v63
  v_rcp_f32 v63, v63
  v_cvt_f32_f16 v53, s56
  v_mul_f32 v64, v64, v53
  v_mul_f32 v64, s61, v64
  v_exp_f32 v64, v64
  v_add_f32 v64, 1.0, v64
  v_rcp_f32 v64, v64
  v_mul_f32 v5, v16, v61
  v_fmac_f32 v5, v17, v62
  v_fmac_f32 v5, v18, v63
  v_fmac_f32 v5, v19, v64
  v_mul_f32 v5, s13, v5
  v_mov_b32 v6, s16
  global_store_dword v6, v5, s[10:11]
  s_endpgm
