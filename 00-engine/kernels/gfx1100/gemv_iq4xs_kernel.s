// kd: name=gemv_iq4xs karg=56 lds=0 vgprs=112
// doc: y[r] (+)= W[r] . x, W in repacked IQ4_XS (Q nibbles, SC i8 per 32, D f16 per 256).
// doc: kernarg +0 Q, +8 SC, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc, +48 D
// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.
// doc: rows of the loop interleaved by tools/ilp_rows.py (bit-identical results; see the tool's docstring)
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[12:13], s[0:1], 0x20
  s_load_b32 s39, s[0:1], 0x28
  s_load_b64 s[40:41], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s14, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s15, s2, 5
  s_lshl_b32 s14, s14, 2
  s_add_u32 s14, s15, s14
  v_lshlrev_b32 v2, 7, v1
  v_lshlrev_b32 v3, 4, v1
  v_mov_b32 v4, v1
  v_lshrrev_b32 v5, 3, v1
  v_lshlrev_b32 v5, 1, v5
  v_mov_b32 v8, 0x3f2d1801
  v_mov_b32 v9, 0x766a5d4f
  v_mov_b32 v10, 0xa6998d81
  v_mov_b32 v11, 0xf1d9c5b5
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_mov_b32 s28, 0x07070707
  s_mov_b32 s29, 0xc3000000
  s_mov_b32 s30, 0x01010101
  s_movk_i32 s32, 0x200
  s_movk_i32 s33, 0x20
  s_movk_i32 s34, 0x8
  s_movk_i32 s35, 0x1000
  s_waitcnt lgkmcnt(0)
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
  s_lshr_b32 s26, s13, 5
  s_mul_i32 s15, s14, s26
  s_add_u32 s44, s6, s15
  s_addc_u32 s45, s7, 0
  s_add_u32 s46, s44, s26
  s_addc_u32 s47, s45, 0
  s_add_u32 s48, s46, s26
  s_addc_u32 s49, s47, 0
  s_add_u32 s50, s48, s26
  s_addc_u32 s51, s49, 0
  s_lshr_b32 s26, s13, 7
  s_mul_i32 s15, s14, s26
  s_add_u32 s52, s40, s15
  s_addc_u32 s53, s41, 0
  s_add_u32 s54, s52, s26
  s_addc_u32 s55, s53, 0
  s_add_u32 s56, s54, s26
  s_addc_u32 s57, s55, 0
  s_add_u32 s58, s56, s26
  s_addc_u32 s59, s57, 0
  s_lshl_b32 s26, s14, 2
  s_add_u32 s24, s10, s26
  s_addc_u32 s25, s11, 0
.Lloop:
  global_load_b128 v[16:19], v2, s[8:9] offset:0
  global_load_b128 v[20:23], v2, s[8:9] offset:16
  global_load_b128 v[24:27], v2, s[8:9] offset:32
  global_load_b128 v[28:31], v2, s[8:9] offset:48
  global_load_b128 v[32:35], v2, s[8:9] offset:64
  global_load_b128 v[36:39], v2, s[8:9] offset:80
  global_load_b128 v[40:43], v2, s[8:9] offset:96
  global_load_b128 v[44:47], v2, s[8:9] offset:112
  global_load_b128 v[52:55], v3, s[16:17]
  global_load_i8 v56, v4, s[44:45]
  global_load_u16 v57, v5, s[52:53]
  global_load_b128 v[58:61], v3, s[18:19]
  global_load_i8 v62, v4, s[46:47]
  global_load_u16 v63, v5, s[54:55]
  global_load_b128 v[64:67], v3, s[20:21]
  global_load_i8 v68, v4, s[48:49]
  global_load_u16 v69, v5, s[56:57]
  global_load_b128 v[70:73], v3, s[22:23]
  global_load_i8 v74, v4, s[50:51]
  global_load_u16 v75, v5, s[58:59]
  s_waitcnt vmcnt(0)
  v_add_f32 v84, v16, v17
  v_mov_b32 v85, 0
  v_mov_b32 v48, 0
  v_mov_b32 v99, 0
  v_mov_b32 v108, 0
  v_and_b32 v87, s27, v52
  v_and_b32 v50, s27, v58
  v_and_b32 v101, s27, v64
  v_and_b32 v110, s27, v70
  v_and_b32 v78, s28, v87
  v_and_b32 v12, s28, v50
  v_and_b32 v83, s28, v101
  v_and_b32 v104, s28, v110
  v_perm_b32 v79, v9, v8, v78
  v_perm_b32 v13, v9, v8, v12
  v_perm_b32 v96, v9, v8, v83
  v_perm_b32 v105, v9, v8, v104
  v_perm_b32 v80, v11, v10, v78
  v_perm_b32 v14, v11, v10, v12
  v_add_f32 v84, v18, v84
  v_perm_b32 v97, v11, v10, v83
  v_perm_b32 v106, v11, v10, v104
  v_lshrrev_b32 v78, 3, v87
  v_lshrrev_b32 v12, 3, v50
  v_lshrrev_b32 v83, 3, v101
  v_lshrrev_b32 v104, 3, v110
  v_and_b32 v78, s30, v78
  v_and_b32 v12, s30, v12
  v_and_b32 v83, s30, v83
  v_and_b32 v104, s30, v104
  v_lshlrev_b32 v81, 8, v78
  v_lshlrev_b32 v15, 8, v12
  v_lshlrev_b32 v98, 8, v83
  v_lshlrev_b32 v107, 8, v104
  v_sub_nc_u32 v81, v81, v78
  v_sub_nc_u32 v15, v15, v12
  v_sub_nc_u32 v98, v98, v83
  v_sub_nc_u32 v107, v107, v104
  v_add_f32 v84, v19, v84
  v_bfi_b32 v79, v81, v80, v79
  v_bfi_b32 v13, v15, v14, v13
  v_bfi_b32 v96, v98, v97, v96
  v_bfi_b32 v105, v107, v106, v105
  v_cvt_f32_ubyte0 v86, v79
  v_cvt_f32_ubyte0 v49, v13
  v_cvt_f32_ubyte0 v100, v96
  v_cvt_f32_ubyte0 v109, v105
  v_fmac_f32 v85, v86, v16
  v_fmac_f32 v48, v49, v16
  v_fmac_f32 v99, v100, v16
  v_fmac_f32 v108, v109, v16
  v_cvt_f32_ubyte1 v86, v79
  v_cvt_f32_ubyte1 v49, v13
  v_cvt_f32_ubyte1 v100, v96
  v_cvt_f32_ubyte1 v109, v105
  v_fmac_f32 v85, v86, v17
  v_fmac_f32 v48, v49, v17
  v_add_f32 v84, v20, v84
  v_fmac_f32 v99, v100, v17
  v_fmac_f32 v108, v109, v17
  v_cvt_f32_ubyte2 v86, v79
  v_cvt_f32_ubyte2 v49, v13
  v_cvt_f32_ubyte2 v100, v96
  v_cvt_f32_ubyte2 v109, v105
  v_fmac_f32 v85, v86, v18
  v_fmac_f32 v48, v49, v18
  v_fmac_f32 v99, v100, v18
  v_fmac_f32 v108, v109, v18
  v_cvt_f32_ubyte3 v86, v79
  v_cvt_f32_ubyte3 v49, v13
  v_cvt_f32_ubyte3 v100, v96
  v_cvt_f32_ubyte3 v109, v105
  v_fmac_f32 v85, v86, v19
  v_fmac_f32 v48, v49, v19
  v_fmac_f32 v99, v100, v19
  v_fmac_f32 v108, v109, v19
  v_add_f32 v84, v21, v84
  v_lshrrev_b32 v87, 4, v52
  v_lshrrev_b32 v50, 4, v58
  v_lshrrev_b32 v101, 4, v64
  v_lshrrev_b32 v110, 4, v70
  v_and_b32 v87, s27, v87
  v_and_b32 v50, s27, v50
  v_and_b32 v101, s27, v101
  v_and_b32 v110, s27, v110
  v_and_b32 v78, s28, v87
  v_and_b32 v12, s28, v50
  v_and_b32 v83, s28, v101
  v_and_b32 v104, s28, v110
  v_perm_b32 v79, v9, v8, v78
  v_perm_b32 v13, v9, v8, v12
  v_perm_b32 v96, v9, v8, v83
  v_perm_b32 v105, v9, v8, v104
  v_perm_b32 v80, v11, v10, v78
  v_perm_b32 v14, v11, v10, v12
  v_add_f32 v84, v22, v84
  v_perm_b32 v97, v11, v10, v83
  v_perm_b32 v106, v11, v10, v104
  v_lshrrev_b32 v78, 3, v87
  v_lshrrev_b32 v12, 3, v50
  v_lshrrev_b32 v83, 3, v101
  v_lshrrev_b32 v104, 3, v110
  v_and_b32 v78, s30, v78
  v_and_b32 v12, s30, v12
  v_and_b32 v83, s30, v83
  v_and_b32 v104, s30, v104
  v_lshlrev_b32 v81, 8, v78
  v_lshlrev_b32 v15, 8, v12
  v_lshlrev_b32 v98, 8, v83
  v_lshlrev_b32 v107, 8, v104
  v_sub_nc_u32 v81, v81, v78
  v_sub_nc_u32 v15, v15, v12
  v_sub_nc_u32 v98, v98, v83
  v_sub_nc_u32 v107, v107, v104
  v_add_f32 v84, v23, v84
  v_bfi_b32 v79, v81, v80, v79
  v_bfi_b32 v13, v15, v14, v13
  v_bfi_b32 v96, v98, v97, v96
  v_bfi_b32 v105, v107, v106, v105
  v_cvt_f32_ubyte0 v86, v79
  v_cvt_f32_ubyte0 v49, v13
  v_cvt_f32_ubyte0 v100, v96
  v_cvt_f32_ubyte0 v109, v105
  v_fmac_f32 v85, v86, v32
  v_fmac_f32 v48, v49, v32
  v_fmac_f32 v99, v100, v32
  v_fmac_f32 v108, v109, v32
  v_cvt_f32_ubyte1 v86, v79
  v_cvt_f32_ubyte1 v49, v13
  v_cvt_f32_ubyte1 v100, v96
  v_cvt_f32_ubyte1 v109, v105
  v_fmac_f32 v85, v86, v33
  v_fmac_f32 v48, v49, v33
  v_add_f32 v84, v24, v84
  v_fmac_f32 v99, v100, v33
  v_fmac_f32 v108, v109, v33
  v_cvt_f32_ubyte2 v86, v79
  v_cvt_f32_ubyte2 v49, v13
  v_cvt_f32_ubyte2 v100, v96
  v_cvt_f32_ubyte2 v109, v105
  v_fmac_f32 v85, v86, v34
  v_fmac_f32 v48, v49, v34
  v_fmac_f32 v99, v100, v34
  v_fmac_f32 v108, v109, v34
  v_cvt_f32_ubyte3 v86, v79
  v_cvt_f32_ubyte3 v49, v13
  v_cvt_f32_ubyte3 v100, v96
  v_cvt_f32_ubyte3 v109, v105
  v_fmac_f32 v85, v86, v35
  v_fmac_f32 v48, v49, v35
  v_fmac_f32 v99, v100, v35
  v_fmac_f32 v108, v109, v35
  v_add_f32 v84, v25, v84
  v_and_b32 v87, s27, v53
  v_and_b32 v50, s27, v59
  v_and_b32 v101, s27, v65
  v_and_b32 v110, s27, v71
  v_and_b32 v78, s28, v87
  v_and_b32 v12, s28, v50
  v_and_b32 v83, s28, v101
  v_and_b32 v104, s28, v110
  v_perm_b32 v79, v9, v8, v78
  v_perm_b32 v13, v9, v8, v12
  v_perm_b32 v96, v9, v8, v83
  v_perm_b32 v105, v9, v8, v104
  v_perm_b32 v80, v11, v10, v78
  v_perm_b32 v14, v11, v10, v12
  v_perm_b32 v97, v11, v10, v83
  v_perm_b32 v106, v11, v10, v104
  v_lshrrev_b32 v78, 3, v87
  v_lshrrev_b32 v12, 3, v50
  v_add_f32 v84, v26, v84
  v_lshrrev_b32 v83, 3, v101
  v_lshrrev_b32 v104, 3, v110
  v_and_b32 v78, s30, v78
  v_and_b32 v12, s30, v12
  v_and_b32 v83, s30, v83
  v_and_b32 v104, s30, v104
  v_lshlrev_b32 v81, 8, v78
  v_lshlrev_b32 v15, 8, v12
  v_lshlrev_b32 v98, 8, v83
  v_lshlrev_b32 v107, 8, v104
  v_sub_nc_u32 v81, v81, v78
  v_sub_nc_u32 v15, v15, v12
  v_sub_nc_u32 v98, v98, v83
  v_sub_nc_u32 v107, v107, v104
  v_bfi_b32 v79, v81, v80, v79
  v_bfi_b32 v13, v15, v14, v13
  v_bfi_b32 v96, v98, v97, v96
  v_bfi_b32 v105, v107, v106, v105
  v_add_f32 v84, v27, v84
  v_cvt_f32_ubyte0 v86, v79
  v_cvt_f32_ubyte0 v49, v13
  v_cvt_f32_ubyte0 v100, v96
  v_cvt_f32_ubyte0 v109, v105
  v_fmac_f32 v85, v86, v20
  v_fmac_f32 v48, v49, v20
  v_fmac_f32 v99, v100, v20
  v_fmac_f32 v108, v109, v20
  v_cvt_f32_ubyte1 v86, v79
  v_cvt_f32_ubyte1 v49, v13
  v_cvt_f32_ubyte1 v100, v96
  v_cvt_f32_ubyte1 v109, v105
  v_fmac_f32 v85, v86, v21
  v_fmac_f32 v48, v49, v21
  v_fmac_f32 v99, v100, v21
  v_fmac_f32 v108, v109, v21
  v_cvt_f32_ubyte2 v86, v79
  v_cvt_f32_ubyte2 v49, v13
  v_add_f32 v84, v28, v84
  v_cvt_f32_ubyte2 v100, v96
  v_cvt_f32_ubyte2 v109, v105
  v_fmac_f32 v85, v86, v22
  v_fmac_f32 v48, v49, v22
  v_fmac_f32 v99, v100, v22
  v_fmac_f32 v108, v109, v22
  v_cvt_f32_ubyte3 v86, v79
  v_cvt_f32_ubyte3 v49, v13
  v_cvt_f32_ubyte3 v100, v96
  v_cvt_f32_ubyte3 v109, v105
  v_fmac_f32 v85, v86, v23
  v_fmac_f32 v48, v49, v23
  v_fmac_f32 v99, v100, v23
  v_fmac_f32 v108, v109, v23
  v_lshrrev_b32 v87, 4, v53
  v_lshrrev_b32 v50, 4, v59
  v_lshrrev_b32 v101, 4, v65
  v_lshrrev_b32 v110, 4, v71
  v_add_f32 v84, v29, v84
  v_and_b32 v87, s27, v87
  v_and_b32 v50, s27, v50
  v_and_b32 v101, s27, v101
  v_and_b32 v110, s27, v110
  v_and_b32 v78, s28, v87
  v_and_b32 v12, s28, v50
  v_and_b32 v83, s28, v101
  v_and_b32 v104, s28, v110
  v_perm_b32 v79, v9, v8, v78
  v_perm_b32 v13, v9, v8, v12
  v_perm_b32 v96, v9, v8, v83
  v_perm_b32 v105, v9, v8, v104
  v_perm_b32 v80, v11, v10, v78
  v_perm_b32 v14, v11, v10, v12
  v_perm_b32 v97, v11, v10, v83
  v_perm_b32 v106, v11, v10, v104
  v_lshrrev_b32 v78, 3, v87
  v_lshrrev_b32 v12, 3, v50
  v_add_f32 v84, v30, v84
  v_lshrrev_b32 v83, 3, v101
  v_lshrrev_b32 v104, 3, v110
  v_and_b32 v78, s30, v78
  v_and_b32 v12, s30, v12
  v_and_b32 v83, s30, v83
  v_and_b32 v104, s30, v104
  v_lshlrev_b32 v81, 8, v78
  v_lshlrev_b32 v15, 8, v12
  v_lshlrev_b32 v98, 8, v83
  v_lshlrev_b32 v107, 8, v104
  v_sub_nc_u32 v81, v81, v78
  v_sub_nc_u32 v15, v15, v12
  v_sub_nc_u32 v98, v98, v83
  v_sub_nc_u32 v107, v107, v104
  v_bfi_b32 v79, v81, v80, v79
  v_bfi_b32 v13, v15, v14, v13
  v_bfi_b32 v96, v98, v97, v96
  v_bfi_b32 v105, v107, v106, v105
  v_add_f32 v84, v31, v84
  v_cvt_f32_ubyte0 v86, v79
  v_cvt_f32_ubyte0 v49, v13
  v_cvt_f32_ubyte0 v100, v96
  v_cvt_f32_ubyte0 v109, v105
  v_fmac_f32 v85, v86, v36
  v_fmac_f32 v48, v49, v36
  v_fmac_f32 v99, v100, v36
  v_fmac_f32 v108, v109, v36
  v_cvt_f32_ubyte1 v86, v79
  v_cvt_f32_ubyte1 v49, v13
  v_cvt_f32_ubyte1 v100, v96
  v_cvt_f32_ubyte1 v109, v105
  v_fmac_f32 v85, v86, v37
  v_fmac_f32 v48, v49, v37
  v_fmac_f32 v99, v100, v37
  v_fmac_f32 v108, v109, v37
  v_cvt_f32_ubyte2 v86, v79
  v_cvt_f32_ubyte2 v49, v13
  v_add_f32 v84, v32, v84
  v_cvt_f32_ubyte2 v100, v96
  v_cvt_f32_ubyte2 v109, v105
  v_fmac_f32 v85, v86, v38
  v_fmac_f32 v48, v49, v38
  v_fmac_f32 v99, v100, v38
  v_fmac_f32 v108, v109, v38
  v_cvt_f32_ubyte3 v86, v79
  v_cvt_f32_ubyte3 v49, v13
  v_cvt_f32_ubyte3 v100, v96
  v_cvt_f32_ubyte3 v109, v105
  v_fmac_f32 v85, v86, v39
  v_fmac_f32 v48, v49, v39
  v_fmac_f32 v99, v100, v39
  v_fmac_f32 v108, v109, v39
  v_and_b32 v87, s27, v54
  v_and_b32 v50, s27, v60
  v_and_b32 v101, s27, v66
  v_and_b32 v110, s27, v72
  v_add_f32 v84, v33, v84
  v_and_b32 v78, s28, v87
  v_and_b32 v12, s28, v50
  v_and_b32 v83, s28, v101
  v_and_b32 v104, s28, v110
  v_perm_b32 v79, v9, v8, v78
  v_perm_b32 v13, v9, v8, v12
  v_perm_b32 v96, v9, v8, v83
  v_perm_b32 v105, v9, v8, v104
  v_perm_b32 v80, v11, v10, v78
  v_perm_b32 v14, v11, v10, v12
  v_perm_b32 v97, v11, v10, v83
  v_perm_b32 v106, v11, v10, v104
  v_lshrrev_b32 v78, 3, v87
  v_lshrrev_b32 v12, 3, v50
  v_lshrrev_b32 v83, 3, v101
  v_lshrrev_b32 v104, 3, v110
  v_and_b32 v78, s30, v78
  v_and_b32 v12, s30, v12
  v_add_f32 v84, v34, v84
  v_and_b32 v83, s30, v83
  v_and_b32 v104, s30, v104
  v_lshlrev_b32 v81, 8, v78
  v_lshlrev_b32 v15, 8, v12
  v_lshlrev_b32 v98, 8, v83
  v_lshlrev_b32 v107, 8, v104
  v_sub_nc_u32 v81, v81, v78
  v_sub_nc_u32 v15, v15, v12
  v_sub_nc_u32 v98, v98, v83
  v_sub_nc_u32 v107, v107, v104
  v_bfi_b32 v79, v81, v80, v79
  v_bfi_b32 v13, v15, v14, v13
  v_bfi_b32 v96, v98, v97, v96
  v_bfi_b32 v105, v107, v106, v105
  v_cvt_f32_ubyte0 v86, v79
  v_cvt_f32_ubyte0 v49, v13
  v_cvt_f32_ubyte0 v100, v96
  v_cvt_f32_ubyte0 v109, v105
  v_add_f32 v84, v35, v84
  v_fmac_f32 v85, v86, v24
  v_fmac_f32 v48, v49, v24
  v_fmac_f32 v99, v100, v24
  v_fmac_f32 v108, v109, v24
  v_cvt_f32_ubyte1 v86, v79
  v_cvt_f32_ubyte1 v49, v13
  v_cvt_f32_ubyte1 v100, v96
  v_cvt_f32_ubyte1 v109, v105
  v_fmac_f32 v85, v86, v25
  v_fmac_f32 v48, v49, v25
  v_fmac_f32 v99, v100, v25
  v_fmac_f32 v108, v109, v25
  v_cvt_f32_ubyte2 v86, v79
  v_cvt_f32_ubyte2 v49, v13
  v_cvt_f32_ubyte2 v100, v96
  v_cvt_f32_ubyte2 v109, v105
  v_fmac_f32 v85, v86, v26
  v_fmac_f32 v48, v49, v26
  v_add_f32 v84, v36, v84
  v_fmac_f32 v99, v100, v26
  v_fmac_f32 v108, v109, v26
  v_cvt_f32_ubyte3 v86, v79
  v_cvt_f32_ubyte3 v49, v13
  v_cvt_f32_ubyte3 v100, v96
  v_cvt_f32_ubyte3 v109, v105
  v_fmac_f32 v85, v86, v27
  v_fmac_f32 v48, v49, v27
  v_fmac_f32 v99, v100, v27
  v_fmac_f32 v108, v109, v27
  v_lshrrev_b32 v87, 4, v54
  v_lshrrev_b32 v50, 4, v60
  v_lshrrev_b32 v101, 4, v66
  v_lshrrev_b32 v110, 4, v72
  v_and_b32 v87, s27, v87
  v_and_b32 v50, s27, v50
  v_and_b32 v101, s27, v101
  v_and_b32 v110, s27, v110
  v_add_f32 v84, v37, v84
  v_and_b32 v78, s28, v87
  v_and_b32 v12, s28, v50
  v_and_b32 v83, s28, v101
  v_and_b32 v104, s28, v110
  v_perm_b32 v79, v9, v8, v78
  v_perm_b32 v13, v9, v8, v12
  v_perm_b32 v96, v9, v8, v83
  v_perm_b32 v105, v9, v8, v104
  v_perm_b32 v80, v11, v10, v78
  v_perm_b32 v14, v11, v10, v12
  v_perm_b32 v97, v11, v10, v83
  v_perm_b32 v106, v11, v10, v104
  v_lshrrev_b32 v78, 3, v87
  v_lshrrev_b32 v12, 3, v50
  v_lshrrev_b32 v83, 3, v101
  v_lshrrev_b32 v104, 3, v110
  v_and_b32 v78, s30, v78
  v_and_b32 v12, s30, v12
  v_add_f32 v84, v38, v84
  v_and_b32 v83, s30, v83
  v_and_b32 v104, s30, v104
  v_lshlrev_b32 v81, 8, v78
  v_lshlrev_b32 v15, 8, v12
  v_lshlrev_b32 v98, 8, v83
  v_lshlrev_b32 v107, 8, v104
  v_sub_nc_u32 v81, v81, v78
  v_sub_nc_u32 v15, v15, v12
  v_sub_nc_u32 v98, v98, v83
  v_sub_nc_u32 v107, v107, v104
  v_bfi_b32 v79, v81, v80, v79
  v_bfi_b32 v13, v15, v14, v13
  v_bfi_b32 v96, v98, v97, v96
  v_bfi_b32 v105, v107, v106, v105
  v_cvt_f32_ubyte0 v86, v79
  v_cvt_f32_ubyte0 v49, v13
  v_cvt_f32_ubyte0 v100, v96
  v_cvt_f32_ubyte0 v109, v105
  v_add_f32 v84, v39, v84
  v_fmac_f32 v85, v86, v40
  v_fmac_f32 v48, v49, v40
  v_fmac_f32 v99, v100, v40
  v_fmac_f32 v108, v109, v40
  v_cvt_f32_ubyte1 v86, v79
  v_cvt_f32_ubyte1 v49, v13
  v_cvt_f32_ubyte1 v100, v96
  v_cvt_f32_ubyte1 v109, v105
  v_fmac_f32 v85, v86, v41
  v_fmac_f32 v48, v49, v41
  v_fmac_f32 v99, v100, v41
  v_fmac_f32 v108, v109, v41
  v_cvt_f32_ubyte2 v86, v79
  v_cvt_f32_ubyte2 v49, v13
  v_cvt_f32_ubyte2 v100, v96
  v_cvt_f32_ubyte2 v109, v105
  v_fmac_f32 v85, v86, v42
  v_fmac_f32 v48, v49, v42
  v_add_f32 v84, v40, v84
  v_fmac_f32 v99, v100, v42
  v_fmac_f32 v108, v109, v42
  v_cvt_f32_ubyte3 v86, v79
  v_cvt_f32_ubyte3 v49, v13
  v_cvt_f32_ubyte3 v100, v96
  v_cvt_f32_ubyte3 v109, v105
  v_fmac_f32 v85, v86, v43
  v_fmac_f32 v48, v49, v43
  v_fmac_f32 v99, v100, v43
  v_fmac_f32 v108, v109, v43
  v_and_b32 v87, s27, v55
  v_and_b32 v50, s27, v61
  v_and_b32 v101, s27, v67
  v_and_b32 v110, s27, v73
  v_and_b32 v78, s28, v87
  v_and_b32 v12, s28, v50
  v_and_b32 v83, s28, v101
  v_and_b32 v104, s28, v110
  v_add_f32 v84, v41, v84
  v_perm_b32 v79, v9, v8, v78
  v_perm_b32 v13, v9, v8, v12
  v_perm_b32 v96, v9, v8, v83
  v_perm_b32 v105, v9, v8, v104
  v_perm_b32 v80, v11, v10, v78
  v_perm_b32 v14, v11, v10, v12
  v_perm_b32 v97, v11, v10, v83
  v_perm_b32 v106, v11, v10, v104
  v_lshrrev_b32 v78, 3, v87
  v_lshrrev_b32 v12, 3, v50
  v_lshrrev_b32 v83, 3, v101
  v_lshrrev_b32 v104, 3, v110
  v_and_b32 v78, s30, v78
  v_and_b32 v12, s30, v12
  v_and_b32 v83, s30, v83
  v_and_b32 v104, s30, v104
  v_lshlrev_b32 v81, 8, v78
  v_lshlrev_b32 v15, 8, v12
  v_add_f32 v84, v42, v84
  v_lshlrev_b32 v98, 8, v83
  v_lshlrev_b32 v107, 8, v104
  v_sub_nc_u32 v81, v81, v78
  v_sub_nc_u32 v15, v15, v12
  v_sub_nc_u32 v98, v98, v83
  v_sub_nc_u32 v107, v107, v104
  v_bfi_b32 v79, v81, v80, v79
  v_bfi_b32 v13, v15, v14, v13
  v_bfi_b32 v96, v98, v97, v96
  v_bfi_b32 v105, v107, v106, v105
  v_cvt_f32_ubyte0 v86, v79
  v_cvt_f32_ubyte0 v49, v13
  v_cvt_f32_ubyte0 v100, v96
  v_cvt_f32_ubyte0 v109, v105
  v_fmac_f32 v85, v86, v28
  v_fmac_f32 v48, v49, v28
  v_fmac_f32 v99, v100, v28
  v_fmac_f32 v108, v109, v28
  v_add_f32 v84, v43, v84
  v_cvt_f32_ubyte1 v86, v79
  v_cvt_f32_ubyte1 v49, v13
  v_cvt_f32_ubyte1 v100, v96
  v_cvt_f32_ubyte1 v109, v105
  v_fmac_f32 v85, v86, v29
  v_fmac_f32 v48, v49, v29
  v_fmac_f32 v99, v100, v29
  v_fmac_f32 v108, v109, v29
  v_cvt_f32_ubyte2 v86, v79
  v_cvt_f32_ubyte2 v49, v13
  v_cvt_f32_ubyte2 v100, v96
  v_cvt_f32_ubyte2 v109, v105
  v_fmac_f32 v85, v86, v30
  v_fmac_f32 v48, v49, v30
  v_fmac_f32 v99, v100, v30
  v_fmac_f32 v108, v109, v30
  v_cvt_f32_ubyte3 v86, v79
  v_cvt_f32_ubyte3 v49, v13
  v_add_f32 v84, v44, v84
  v_cvt_f32_ubyte3 v100, v96
  v_cvt_f32_ubyte3 v109, v105
  v_fmac_f32 v85, v86, v31
  v_fmac_f32 v48, v49, v31
  v_fmac_f32 v99, v100, v31
  v_fmac_f32 v108, v109, v31
  v_lshrrev_b32 v87, 4, v55
  v_lshrrev_b32 v50, 4, v61
  v_lshrrev_b32 v101, 4, v67
  v_lshrrev_b32 v110, 4, v73
  v_and_b32 v87, s27, v87
  v_and_b32 v50, s27, v50
  v_and_b32 v101, s27, v101
  v_and_b32 v110, s27, v110
  v_and_b32 v78, s28, v87
  v_and_b32 v12, s28, v50
  v_and_b32 v83, s28, v101
  v_and_b32 v104, s28, v110
  v_add_f32 v84, v45, v84
  v_perm_b32 v79, v9, v8, v78
  v_perm_b32 v13, v9, v8, v12
  v_perm_b32 v96, v9, v8, v83
  v_perm_b32 v105, v9, v8, v104
  v_perm_b32 v80, v11, v10, v78
  v_perm_b32 v14, v11, v10, v12
  v_perm_b32 v97, v11, v10, v83
  v_perm_b32 v106, v11, v10, v104
  v_lshrrev_b32 v78, 3, v87
  v_lshrrev_b32 v12, 3, v50
  v_lshrrev_b32 v83, 3, v101
  v_lshrrev_b32 v104, 3, v110
  v_and_b32 v78, s30, v78
  v_and_b32 v12, s30, v12
  v_and_b32 v83, s30, v83
  v_and_b32 v104, s30, v104
  v_lshlrev_b32 v81, 8, v78
  v_lshlrev_b32 v15, 8, v12
  v_add_f32 v84, v46, v84
  v_lshlrev_b32 v98, 8, v83
  v_lshlrev_b32 v107, 8, v104
  v_sub_nc_u32 v81, v81, v78
  v_sub_nc_u32 v15, v15, v12
  v_sub_nc_u32 v98, v98, v83
  v_sub_nc_u32 v107, v107, v104
  v_bfi_b32 v79, v81, v80, v79
  v_bfi_b32 v13, v15, v14, v13
  v_bfi_b32 v96, v98, v97, v96
  v_bfi_b32 v105, v107, v106, v105
  v_cvt_f32_ubyte0 v86, v79
  v_cvt_f32_ubyte0 v49, v13
  v_cvt_f32_ubyte0 v100, v96
  v_cvt_f32_ubyte0 v109, v105
  v_fmac_f32 v85, v86, v44
  v_fmac_f32 v48, v49, v44
  v_fmac_f32 v99, v100, v44
  v_fmac_f32 v108, v109, v44
  v_add_f32 v84, v47, v84
  v_cvt_f32_ubyte1 v86, v79
  v_cvt_f32_ubyte1 v49, v13
  v_cvt_f32_ubyte1 v100, v96
  v_cvt_f32_ubyte1 v109, v105
  v_fmac_f32 v85, v86, v45
  v_fmac_f32 v48, v49, v45
  v_fmac_f32 v99, v100, v45
  v_fmac_f32 v108, v109, v45
  v_cvt_f32_ubyte2 v86, v79
  v_cvt_f32_ubyte2 v49, v13
  v_cvt_f32_ubyte2 v100, v96
  v_cvt_f32_ubyte2 v109, v105
  v_fmac_f32 v85, v86, v46
  v_fmac_f32 v48, v49, v46
  v_fmac_f32 v99, v100, v46
  v_fmac_f32 v108, v109, v46
  v_cvt_f32_ubyte3 v86, v79
  v_cvt_f32_ubyte3 v49, v13
  v_cvt_f32_ubyte3 v100, v96
  v_cvt_f32_ubyte3 v109, v105
  v_fmac_f32 v85, v86, v47
  v_fmac_f32 v48, v49, v47
  v_fmac_f32 v99, v100, v47
  v_fmac_f32 v108, v109, v47
  v_fmac_f32 v85, s29, v84
  v_fmac_f32 v48, s29, v84
  v_fmac_f32 v99, s29, v84
  v_fmac_f32 v108, s29, v84
  v_cvt_f32_i32 v76, v56
  v_cvt_f32_i32 v6, v62
  v_cvt_f32_i32 v51, v68
  v_cvt_f32_i32 v102, v74
  v_cvt_f32_f16 v77, v57
  v_cvt_f32_f16 v7, v63
  v_cvt_f32_f16 v82, v69
  v_cvt_f32_f16 v103, v75
  v_mul_f32 v76, v76, v77
  v_mul_f32 v6, v6, v7
  v_mul_f32 v51, v51, v82
  v_mul_f32 v102, v102, v103
  v_fmac_f32 v88, v76, v85
  v_fmac_f32 v89, v6, v48
  v_fmac_f32 v90, v51, v99
  v_fmac_f32 v91, v102, v108
  v_add_nc_u32 v2, s35, v2
  v_add_nc_u32 v3, s32, v3
  v_add_nc_u32 v4, s33, v4
  v_add_nc_u32 v5, s34, v5
  s_sub_u32 s12, s12, 1
  s_cmp_lg_u32 s12, 0
  s_cbranch_scc1 .Lloop
  ds_swizzle_b32 v86, v88 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v86
  ds_swizzle_b32 v86, v88 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v86
  ds_swizzle_b32 v86, v88 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v86
  ds_swizzle_b32 v86, v88 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v86
  ds_swizzle_b32 v86, v88 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v86
  ds_swizzle_b32 v86, v89 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v89, v89, v86
  ds_swizzle_b32 v86, v89 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v89, v89, v86
  ds_swizzle_b32 v86, v89 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v89, v89, v86
  ds_swizzle_b32 v86, v89 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v89, v89, v86
  ds_swizzle_b32 v86, v89 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v89, v89, v86
  ds_swizzle_b32 v86, v90 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v90, v90, v86
  ds_swizzle_b32 v86, v90 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v90, v90, v86
  ds_swizzle_b32 v86, v90 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v90, v90, v86
  ds_swizzle_b32 v86, v90 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v90, v90, v86
  ds_swizzle_b32 v86, v90 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v90, v90, v86
  ds_swizzle_b32 v86, v91 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v91, v91, v86
  ds_swizzle_b32 v86, v91 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v91, v91, v86
  ds_swizzle_b32 v86, v91 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v91, v91, v86
  ds_swizzle_b32 v86, v91 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v91, v91, v86
  ds_swizzle_b32 v86, v91 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v91, v91, v86
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc1 .Lstore
  global_load_b128 v[92:95], v2, s[24:25]
  s_waitcnt vmcnt(0)
  v_add_f32 v88, v88, v92
  v_add_f32 v89, v89, v93
  v_add_f32 v90, v90, v94
  v_add_f32 v91, v91, v95
.Lstore:
  global_store_b128 v2, v[88:91], s[24:25]
  s_endpgm
