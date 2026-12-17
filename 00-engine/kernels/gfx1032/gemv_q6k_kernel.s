// kd: name=gemv_q6k karg=64 lds=0 vgprs=96
// doc: y[r] (+)= W[r] . x, W in repacked Q6_K (QL nibbles, QH top bits, SC i8, D f16).
// doc: kernarg +0 QL, +8 QH, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc,
// doc:         +48 SC, +56 D
// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx2 s[12:13], s[0:1], 0x20
  s_load_dword s39, s[0:1], 0x28
  s_load_dwordx4 s[40:43], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s14, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s15, s2, 5
  s_lshl_b32 s14, s14, 2
  s_add_u32 s14, s15, s14
  v_lshlrev_b32 v2, 7, v1
  v_lshlrev_b32 v3, 4, v1
  v_lshlrev_b32 v4, 3, v1
  v_lshlrev_b32 v5, 1, v1
  v_lshrrev_b32 v6, 3, v1
  v_lshlrev_b32 v6, 1, v6
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_mov_b32 s28, 0x30303030
  s_mov_b32 s29, 0xc2000000
  s_movk_i32 s32, 0x200
  s_movk_i32 s33, 0x100
  s_movk_i32 s34, 0x40
  s_movk_i32 s35, 0x8
  s_movk_i32 s36, 0x1000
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
  s_lshr_b32 s26, s13, 2
  s_mul_i32 s15, s14, s26
  s_add_u32 s44, s6, s15
  s_addc_u32 s45, s7, 0
  s_add_u32 s46, s44, s26
  s_addc_u32 s47, s45, 0
  s_add_u32 s48, s46, s26
  s_addc_u32 s49, s47, 0
  s_add_u32 s50, s48, s26
  s_addc_u32 s51, s49, 0
  s_lshr_b32 s26, s13, 4
  s_mul_i32 s15, s14, s26
  s_add_u32 s52, s40, s15
  s_addc_u32 s53, s41, 0
  s_add_u32 s54, s52, s26
  s_addc_u32 s55, s53, 0
  s_add_u32 s56, s54, s26
  s_addc_u32 s57, s55, 0
  s_add_u32 s58, s56, s26
  s_addc_u32 s59, s57, 0
  s_lshr_b32 s26, s13, 7
  s_mul_i32 s15, s14, s26
  s_add_u32 s60, s42, s15
  s_addc_u32 s61, s43, 0
  s_add_u32 s62, s60, s26
  s_addc_u32 s63, s61, 0
  s_add_u32 s64, s62, s26
  s_addc_u32 s65, s63, 0
  s_add_u32 s66, s64, s26
  s_addc_u32 s67, s65, 0
  s_lshl_b32 s26, s14, 2
  s_add_u32 s24, s10, s26
  s_addc_u32 s25, s11, 0
.Lloop:
  global_load_dwordx4 v[16:19], v2, s[8:9] offset:0
  global_load_dwordx4 v[20:23], v2, s[8:9] offset:16
  global_load_dwordx4 v[24:27], v2, s[8:9] offset:32
  global_load_dwordx4 v[28:31], v2, s[8:9] offset:48
  global_load_dwordx4 v[32:35], v2, s[8:9] offset:64
  global_load_dwordx4 v[36:39], v2, s[8:9] offset:80
  global_load_dwordx4 v[40:43], v2, s[8:9] offset:96
  global_load_dwordx4 v[44:47], v2, s[8:9] offset:112
  global_load_dwordx4 v[48:51], v3, s[16:17]
  global_load_dwordx2 v[52:53], v4, s[44:45]
  global_load_ushort v54, v5, s[52:53]
  global_load_ushort v55, v6, s[60:61]
  global_load_dwordx4 v[56:59], v3, s[18:19]
  global_load_dwordx2 v[60:61], v4, s[46:47]
  global_load_ushort v62, v5, s[54:55]
  global_load_ushort v63, v6, s[62:63]
  global_load_dwordx4 v[64:67], v3, s[20:21]
  global_load_dwordx2 v[68:69], v4, s[48:49]
  global_load_ushort v70, v5, s[56:57]
  global_load_ushort v71, v6, s[64:65]
  global_load_dwordx4 v[72:75], v3, s[22:23]
  global_load_dwordx2 v[76:77], v4, s[50:51]
  global_load_ushort v78, v5, s[58:59]
  global_load_ushort v79, v6, s[66:67]
  s_waitcnt vmcnt(16)
  v_add_f32 v80, v16, v17
  v_add_f32 v80, v18, v80
  v_add_f32 v80, v19, v80
  v_add_f32 v80, v20, v80
  v_add_f32 v80, v21, v80
  v_add_f32 v80, v22, v80
  v_add_f32 v80, v23, v80
  v_add_f32 v80, v24, v80
  v_add_f32 v80, v25, v80
  v_add_f32 v80, v26, v80
  v_add_f32 v80, v27, v80
  v_add_f32 v80, v28, v80
  v_add_f32 v80, v29, v80
  v_add_f32 v80, v30, v80
  v_add_f32 v80, v31, v80
  v_add_f32 v81, v32, v33
  v_add_f32 v81, v34, v81
  v_add_f32 v81, v35, v81
  v_add_f32 v81, v36, v81
  v_add_f32 v81, v37, v81
  v_add_f32 v81, v38, v81
  v_add_f32 v81, v39, v81
  v_add_f32 v81, v40, v81
  v_add_f32 v81, v41, v81
  v_add_f32 v81, v42, v81
  v_add_f32 v81, v43, v81
  v_add_f32 v81, v44, v81
  v_add_f32 v81, v45, v81
  v_add_f32 v81, v46, v81
  v_add_f32 v81, v47, v81
  s_waitcnt vmcnt(12)
  v_mov_b32 v82, 0
  v_mov_b32 v83, 0
  v_and_b32 v87, s27, v48
  v_lshlrev_b32 v86, 4, v52
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v16
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v17
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v18
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v19
  v_and_b32 v87, s27, v49
  v_lshlrev_b32 v86, 2, v52
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v20
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v21
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v22
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v23
  v_and_b32 v87, s27, v50
  v_and_or_b32 v85, v52, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v24
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v25
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v26
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v27
  v_and_b32 v87, s27, v51
  v_lshrrev_b32 v86, 2, v52
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v28
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v29
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v30
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v31
  v_lshrrev_b32 v87, 4, v48
  v_and_b32 v87, s27, v87
  v_lshlrev_b32 v86, 4, v53
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v32
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v33
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v34
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v35
  v_lshrrev_b32 v87, 4, v49
  v_and_b32 v87, s27, v87
  v_lshlrev_b32 v86, 2, v53
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v36
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v37
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v38
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v39
  v_lshrrev_b32 v87, 4, v50
  v_and_b32 v87, s27, v87
  v_and_or_b32 v85, v53, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v40
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v41
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v42
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v43
  v_lshrrev_b32 v87, 4, v51
  v_and_b32 v87, s27, v87
  v_lshrrev_b32 v86, 2, v53
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v44
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v45
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v46
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v47
  v_fmac_f32 v82, s29, v80
  v_fmac_f32 v83, s29, v81
  v_bfe_i32 v86, v54, 0, 8
  v_cvt_f32_i32 v86, v86
  v_mul_f32 v82, v86, v82
  v_bfe_i32 v86, v54, 8, 8
  v_cvt_f32_i32 v86, v86
  v_fmac_f32 v82, v86, v83
  v_cvt_f32_f16 v86, v55
  v_fmac_f32 v88, v86, v82
  s_waitcnt vmcnt(8)
  v_mov_b32 v82, 0
  v_mov_b32 v83, 0
  v_and_b32 v87, s27, v56
  v_lshlrev_b32 v86, 4, v60
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v16
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v17
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v18
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v19
  v_and_b32 v87, s27, v57
  v_lshlrev_b32 v86, 2, v60
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v20
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v21
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v22
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v23
  v_and_b32 v87, s27, v58
  v_and_or_b32 v85, v60, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v24
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v25
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v26
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v27
  v_and_b32 v87, s27, v59
  v_lshrrev_b32 v86, 2, v60
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v28
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v29
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v30
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v31
  v_lshrrev_b32 v87, 4, v56
  v_and_b32 v87, s27, v87
  v_lshlrev_b32 v86, 4, v61
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v32
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v33
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v34
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v35
  v_lshrrev_b32 v87, 4, v57
  v_and_b32 v87, s27, v87
  v_lshlrev_b32 v86, 2, v61
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v36
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v37
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v38
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v39
  v_lshrrev_b32 v87, 4, v58
  v_and_b32 v87, s27, v87
  v_and_or_b32 v85, v61, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v40
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v41
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v42
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v43
  v_lshrrev_b32 v87, 4, v59
  v_and_b32 v87, s27, v87
  v_lshrrev_b32 v86, 2, v61
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v44
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v45
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v46
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v47
  v_fmac_f32 v82, s29, v80
  v_fmac_f32 v83, s29, v81
  v_bfe_i32 v86, v62, 0, 8
  v_cvt_f32_i32 v86, v86
  v_mul_f32 v82, v86, v82
  v_bfe_i32 v86, v62, 8, 8
  v_cvt_f32_i32 v86, v86
  v_fmac_f32 v82, v86, v83
  v_cvt_f32_f16 v86, v63
  v_fmac_f32 v89, v86, v82
  s_waitcnt vmcnt(4)
  v_mov_b32 v82, 0
  v_mov_b32 v83, 0
  v_and_b32 v87, s27, v64
  v_lshlrev_b32 v86, 4, v68
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v16
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v17
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v18
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v19
  v_and_b32 v87, s27, v65
  v_lshlrev_b32 v86, 2, v68
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v20
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v21
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v22
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v23
  v_and_b32 v87, s27, v66
  v_and_or_b32 v85, v68, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v24
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v25
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v26
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v27
  v_and_b32 v87, s27, v67
  v_lshrrev_b32 v86, 2, v68
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v28
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v29
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v30
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v31
  v_lshrrev_b32 v87, 4, v64
  v_and_b32 v87, s27, v87
  v_lshlrev_b32 v86, 4, v69
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v32
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v33
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v34
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v35
  v_lshrrev_b32 v87, 4, v65
  v_and_b32 v87, s27, v87
  v_lshlrev_b32 v86, 2, v69
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v36
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v37
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v38
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v39
  v_lshrrev_b32 v87, 4, v66
  v_and_b32 v87, s27, v87
  v_and_or_b32 v85, v69, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v40
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v41
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v42
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v43
  v_lshrrev_b32 v87, 4, v67
  v_and_b32 v87, s27, v87
  v_lshrrev_b32 v86, 2, v69
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v44
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v45
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v46
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v47
  v_fmac_f32 v82, s29, v80
  v_fmac_f32 v83, s29, v81
  v_bfe_i32 v86, v70, 0, 8
  v_cvt_f32_i32 v86, v86
  v_mul_f32 v82, v86, v82
  v_bfe_i32 v86, v70, 8, 8
  v_cvt_f32_i32 v86, v86
  v_fmac_f32 v82, v86, v83
  v_cvt_f32_f16 v86, v71
  v_fmac_f32 v90, v86, v82
  s_waitcnt vmcnt(0)
  v_mov_b32 v82, 0
  v_mov_b32 v83, 0
  v_and_b32 v87, s27, v72
  v_lshlrev_b32 v86, 4, v76
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v16
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v17
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v18
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v19
  v_and_b32 v87, s27, v73
  v_lshlrev_b32 v86, 2, v76
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v20
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v21
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v22
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v23
  v_and_b32 v87, s27, v74
  v_and_or_b32 v85, v76, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v24
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v25
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v26
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v27
  v_and_b32 v87, s27, v75
  v_lshrrev_b32 v86, 2, v76
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v82, v84, v28
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v82, v84, v29
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v82, v84, v30
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v82, v84, v31
  v_lshrrev_b32 v87, 4, v72
  v_and_b32 v87, s27, v87
  v_lshlrev_b32 v86, 4, v77
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v32
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v33
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v34
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v35
  v_lshrrev_b32 v87, 4, v73
  v_and_b32 v87, s27, v87
  v_lshlrev_b32 v86, 2, v77
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v36
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v37
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v38
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v39
  v_lshrrev_b32 v87, 4, v74
  v_and_b32 v87, s27, v87
  v_and_or_b32 v85, v77, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v40
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v41
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v42
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v43
  v_lshrrev_b32 v87, 4, v75
  v_and_b32 v87, s27, v87
  v_lshrrev_b32 v86, 2, v77
  v_and_or_b32 v85, v86, s28, v87
  v_cvt_f32_ubyte0 v84, v85
  v_fmac_f32 v83, v84, v44
  v_cvt_f32_ubyte1 v84, v85
  v_fmac_f32 v83, v84, v45
  v_cvt_f32_ubyte2 v84, v85
  v_fmac_f32 v83, v84, v46
  v_cvt_f32_ubyte3 v84, v85
  v_fmac_f32 v83, v84, v47
  v_fmac_f32 v82, s29, v80
  v_fmac_f32 v83, s29, v81
  v_bfe_i32 v86, v78, 0, 8
  v_cvt_f32_i32 v86, v86
  v_mul_f32 v82, v86, v82
  v_bfe_i32 v86, v78, 8, 8
  v_cvt_f32_i32 v86, v86
  v_fmac_f32 v82, v86, v83
  v_cvt_f32_f16 v86, v79
  v_fmac_f32 v91, v86, v82
  v_add_nc_u32 v2, s36, v2
  v_add_nc_u32 v3, s32, v3
  v_add_nc_u32 v4, s33, v4
  v_add_nc_u32 v5, s34, v5
  v_add_nc_u32 v6, s35, v6
  s_sub_u32 s12, s12, 1
  s_cmp_lg_u32 s12, 0
  s_cbranch_scc1 .Lloop
  ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v92
  v_add_f32 v89, v89, v93
  v_add_f32 v90, v90, v94
  v_add_f32 v91, v91, v95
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
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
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
