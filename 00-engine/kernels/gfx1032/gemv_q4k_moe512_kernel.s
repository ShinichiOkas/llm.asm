// kd: name=gemv_q4k_moe512 karg=52 lds=0 vgprs=96
// doc: y[r] (+)= W[r] . x, W in repacked Q4_K (Q nibbles, S sc/m bytes, D f16 d|dmin).
// doc: kernarg +0 Q, +8 S, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc, +48 D
// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.
// doc: MoE variant: the weights of expert ids[slot] start at table[ids[slot]], one
// doc: [Q | S/SC | D] block of N rows per expert. slot = workgroup id / 32.
// doc: kernarg +0 u64 table[n_expert], +8 u32 ids[], +16 x, +24 y, +32 iters, +36 K,
// doc:         +40 acc, +44 u32 N, +48 u32 x stride per slot (bytes); y += slot * N * 4
// doc: K = 512 (iters = 1): lanes 0-15 take rows r..r+3, lanes 16-31 rows r+4..r+7;
// doc: grid N*4 per slot, N % 64 == 0, N / 64 == 32 workgroups per slot.
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx2 s[12:13], s[0:1], 0x20
  s_load_dword s39, s[0:1], 0x28
  s_load_dwordx2 s[42:43], s[0:1], 0x2c
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s14, v1
  s_lshr_b32 s38, s2, 5
  s_and_b32 s2, s2, 31
  v_and_b32 v1, 15, v0
  v_bfe_u32 v7, v0, 4, 1
  s_lshl_b32 s15, s2, 6
  s_lshl_b32 s14, s14, 3
  s_add_u32 s14, s15, s14
  v_lshlrev_b32 v2, 7, v1
  v_lshlrev_b32 v3, 4, v1
  v_lshlrev_b32 v4, 1, v1
  v_lshrrev_b32 v5, 3, v1
  v_lshlrev_b32 v5, 2, v5
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_movk_i32 s32, 0x200
  s_movk_i32 s33, 0x40
  s_movk_i32 s34, 0x10
  s_movk_i32 s35, 0x1000
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s20, s38, 2
  s_load_dword s20, s[6:7], s20
  s_mul_i32 s21, s38, s42
  s_lshl_b32 s21, s21, 2
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  s_mul_i32 s21, s38, s43
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s20, s20, 3
  s_load_dwordx2 s[4:5], s[4:5], s20
  s_mul_i32 s21, s42, s13
  s_lshl_b32 s26, s14, 2
  s_add_u32 s24, s10, s26
  s_addc_u32 s25, s11, 0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u64 s[4:5], 0
  s_cbranch_scc1 .Lzero_out
  s_lshr_b32 s22, s21, 1
  s_add_u32 s6, s4, s22
  s_addc_u32 s7, s5, 0
  s_lshr_b32 s22, s21, 4
  s_add_u32 s40, s6, s22
  s_addc_u32 s41, s7, 0
  s_lshr_b32 s26, s13, 1
  s_mul_i32 s15, s14, s26
  s_add_u32 s16, s4, s15
  s_addc_u32 s17, s5, 0
  s_add_u32 s18, s16, s26
  s_addc_u32 s19, s17, 0
  s_add_u32 s20, s18, s26
  s_addc_u32 s21, s19, 0
  s_add_u32 s22, s20, s26
  s_addc_u32 s23, s21, 0
  s_lshr_b32 s26, s13, 4
  s_mul_i32 s15, s14, s26
  s_add_u32 s44, s6, s15
  s_addc_u32 s45, s7, 0
  s_add_u32 s46, s44, s26
  s_addc_u32 s47, s45, 0
  s_add_u32 s48, s46, s26
  s_addc_u32 s49, s47, 0
  s_add_u32 s50, s48, s26
  s_addc_u32 s51, s49, 0
  s_lshr_b32 s26, s13, 6
  s_mul_i32 s15, s14, s26
  s_add_u32 s52, s40, s15
  s_addc_u32 s53, s41, 0
  s_add_u32 s54, s52, s26
  s_addc_u32 s55, s53, 0
  s_add_u32 s56, s54, s26
  s_addc_u32 s57, s55, 0
  s_add_u32 s58, s56, s26
  s_addc_u32 s59, s57, 0
  s_lshl_b32 s26, s13, 1
  v_mul_u32_u24 v12, s26, v7
  v_add_nc_u32 v3, v3, v12
  s_lshr_b32 s26, s13, 2
  v_mul_u32_u24 v12, s26, v7
  v_add_nc_u32 v4, v4, v12
  s_lshr_b32 s26, s13, 4
  v_mul_u32_u24 v12, s26, v7
  v_add_nc_u32 v5, v5, v12
.Lloop:
  global_load_dwordx4 v[16:19], v2, s[8:9] offset:0
  global_load_dwordx4 v[20:23], v2, s[8:9] offset:16
  global_load_dwordx4 v[24:27], v2, s[8:9] offset:32
  global_load_dwordx4 v[28:31], v2, s[8:9] offset:48
  global_load_dwordx4 v[32:35], v2, s[8:9] offset:64
  global_load_dwordx4 v[36:39], v2, s[8:9] offset:80
  global_load_dwordx4 v[40:43], v2, s[8:9] offset:96
  global_load_dwordx4 v[44:47], v2, s[8:9] offset:112
  global_load_dwordx4 v[52:55], v3, s[16:17]
  global_load_ushort v56, v4, s[44:45]
  global_load_dword v57, v5, s[52:53]
  global_load_dwordx4 v[58:61], v3, s[18:19]
  global_load_ushort v62, v4, s[46:47]
  global_load_dword v63, v5, s[54:55]
  global_load_dwordx4 v[64:67], v3, s[20:21]
  global_load_ushort v68, v4, s[48:49]
  global_load_dword v69, v5, s[56:57]
  global_load_dwordx4 v[70:73], v3, s[22:23]
  global_load_ushort v74, v4, s[50:51]
  global_load_dword v75, v5, s[58:59]
  s_waitcnt vmcnt(0)
  v_add_f32 v84, v16, v17
  v_add_f32 v84, v18, v84
  v_add_f32 v84, v19, v84
  v_add_f32 v84, v20, v84
  v_add_f32 v84, v21, v84
  v_add_f32 v84, v22, v84
  v_add_f32 v84, v23, v84
  v_add_f32 v84, v24, v84
  v_add_f32 v84, v25, v84
  v_add_f32 v84, v26, v84
  v_add_f32 v84, v27, v84
  v_add_f32 v84, v28, v84
  v_add_f32 v84, v29, v84
  v_add_f32 v84, v30, v84
  v_add_f32 v84, v31, v84
  v_add_f32 v84, v32, v84
  v_add_f32 v84, v33, v84
  v_add_f32 v84, v34, v84
  v_add_f32 v84, v35, v84
  v_add_f32 v84, v36, v84
  v_add_f32 v84, v37, v84
  v_add_f32 v84, v38, v84
  v_add_f32 v84, v39, v84
  v_add_f32 v84, v40, v84
  v_add_f32 v84, v41, v84
  v_add_f32 v84, v42, v84
  v_add_f32 v84, v43, v84
  v_add_f32 v84, v44, v84
  v_add_f32 v84, v45, v84
  v_add_f32 v84, v46, v84
  v_add_f32 v84, v47, v84
  v_mov_b32 v85, 0
  v_and_b32 v87, s27, v52
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v16
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v17
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v18
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v19
  v_lshrrev_b32 v87, 4, v52
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v32
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v33
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v34
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v35
  v_and_b32 v87, s27, v53
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v20
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v21
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v22
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v23
  v_lshrrev_b32 v87, 4, v53
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v36
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v37
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v38
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v39
  v_and_b32 v87, s27, v54
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v24
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v25
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v26
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v27
  v_lshrrev_b32 v87, 4, v54
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v40
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v41
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v42
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v43
  v_and_b32 v87, s27, v55
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v28
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v29
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v30
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v31
  v_lshrrev_b32 v87, 4, v55
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v44
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v45
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v46
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v47
  v_cvt_f32_f16 v76, v57
  v_cvt_f32_ubyte0 v86, v56
  v_mul_f32 v76, v76, v86
  v_fmac_f32 v88, v76, v85
  v_lshrrev_b32 v77, 16, v57
  v_cvt_f32_f16 v77, v77
  v_cvt_f32_ubyte1 v86, v56
  v_mul_f32 v77, v77, v86
  v_mul_f32 v77, v77, v84
  v_sub_f32 v88, v88, v77
  v_mov_b32 v85, 0
  v_and_b32 v87, s27, v58
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v16
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v17
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v18
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v19
  v_lshrrev_b32 v87, 4, v58
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v32
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v33
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v34
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v35
  v_and_b32 v87, s27, v59
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v20
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v21
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v22
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v23
  v_lshrrev_b32 v87, 4, v59
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v36
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v37
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v38
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v39
  v_and_b32 v87, s27, v60
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v24
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v25
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v26
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v27
  v_lshrrev_b32 v87, 4, v60
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v40
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v41
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v42
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v43
  v_and_b32 v87, s27, v61
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v28
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v29
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v30
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v31
  v_lshrrev_b32 v87, 4, v61
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v44
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v45
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v46
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v47
  v_cvt_f32_f16 v76, v63
  v_cvt_f32_ubyte0 v86, v62
  v_mul_f32 v76, v76, v86
  v_fmac_f32 v89, v76, v85
  v_lshrrev_b32 v77, 16, v63
  v_cvt_f32_f16 v77, v77
  v_cvt_f32_ubyte1 v86, v62
  v_mul_f32 v77, v77, v86
  v_mul_f32 v77, v77, v84
  v_sub_f32 v89, v89, v77
  v_mov_b32 v85, 0
  v_and_b32 v87, s27, v64
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v16
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v17
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v18
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v19
  v_lshrrev_b32 v87, 4, v64
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v32
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v33
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v34
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v35
  v_and_b32 v87, s27, v65
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v20
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v21
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v22
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v23
  v_lshrrev_b32 v87, 4, v65
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v36
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v37
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v38
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v39
  v_and_b32 v87, s27, v66
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v24
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v25
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v26
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v27
  v_lshrrev_b32 v87, 4, v66
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v40
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v41
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v42
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v43
  v_and_b32 v87, s27, v67
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v28
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v29
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v30
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v31
  v_lshrrev_b32 v87, 4, v67
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v44
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v45
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v46
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v47
  v_cvt_f32_f16 v76, v69
  v_cvt_f32_ubyte0 v86, v68
  v_mul_f32 v76, v76, v86
  v_fmac_f32 v90, v76, v85
  v_lshrrev_b32 v77, 16, v69
  v_cvt_f32_f16 v77, v77
  v_cvt_f32_ubyte1 v86, v68
  v_mul_f32 v77, v77, v86
  v_mul_f32 v77, v77, v84
  v_sub_f32 v90, v90, v77
  v_mov_b32 v85, 0
  v_and_b32 v87, s27, v70
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v16
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v17
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v18
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v19
  v_lshrrev_b32 v87, 4, v70
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v32
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v33
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v34
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v35
  v_and_b32 v87, s27, v71
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v20
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v21
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v22
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v23
  v_lshrrev_b32 v87, 4, v71
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v36
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v37
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v38
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v39
  v_and_b32 v87, s27, v72
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v24
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v25
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v26
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v27
  v_lshrrev_b32 v87, 4, v72
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v40
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v41
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v42
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v43
  v_and_b32 v87, s27, v73
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v28
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v29
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v30
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v31
  v_lshrrev_b32 v87, 4, v73
  v_and_b32 v87, s27, v87
  v_cvt_f32_ubyte0 v86, v87
  v_fmac_f32 v85, v86, v44
  v_cvt_f32_ubyte1 v86, v87
  v_fmac_f32 v85, v86, v45
  v_cvt_f32_ubyte2 v86, v87
  v_fmac_f32 v85, v86, v46
  v_cvt_f32_ubyte3 v86, v87
  v_fmac_f32 v85, v86, v47
  v_cvt_f32_f16 v76, v75
  v_cvt_f32_ubyte0 v86, v74
  v_mul_f32 v76, v76, v86
  v_fmac_f32 v91, v76, v85
  v_lshrrev_b32 v77, 16, v75
  v_cvt_f32_f16 v77, v77
  v_cvt_f32_ubyte1 v86, v74
  v_mul_f32 v77, v77, v86
  v_mul_f32 v77, v77, v84
  v_sub_f32 v91, v91, v77
  v_add_nc_u32 v2, s35, v2
  v_add_nc_u32 v3, s32, v3
  v_add_nc_u32 v4, s33, v4
  v_add_nc_u32 v5, s34, v5
  s_sub_u32 s12, s12, 1
  s_cmp_lg_u32 s12, 0
  s_cbranch_scc1 .Lloop
  ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v92
  v_add_f32 v89, v89, v93
  v_add_f32 v90, v90, v94
  v_add_f32 v91, v91, v95
  ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v92
  v_add_f32 v89, v89, v93
  v_add_f32 v90, v90, v94
  v_add_f32 v91, v91, v95
  ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v92
  v_add_f32 v89, v89, v93
  v_add_f32 v90, v90, v94
  v_add_f32 v91, v91, v95
  ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v92
  v_add_f32 v89, v89, v93
  v_add_f32 v90, v90, v94
  v_add_f32 v91, v91, v95
.Lzero_out:
  s_mov_b32 exec_lo, 0x10001
  v_lshlrev_b32 v2, 4, v7
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc1 .Lstore
  global_load_dwordx4 v[92:95], v2, s[24:25]
  s_waitcnt vmcnt(0)
  v_add_f32 v88, v88, v92
  v_add_f32 v89, v89, v93
  v_add_f32 v90, v90, v94
  v_add_f32 v91, v91, v95
.Lstore:
  global_store_dwordx4 v2, v[88:91], s[24:25]
  s_endpgm
