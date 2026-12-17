// kd: name=gemv_q5k karg=64 lds=0 vgprs=104
// doc: y[r] (+)= W[r] . x, W in repacked Q5_K (Q nibbles, QH bit 4, S sc/m bytes, D f16 d|dmin).
// doc: kernarg +0 Q, +8 QH, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc,
// doc:         +48 S, +56 D
// doc: Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.
// doc: rows of the loop interleaved by tools/ilp_rows.py (bit-identical results; see the tool's docstring)
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[12:13], s[0:1], 0x20
  s_load_b32 s39, s[0:1], 0x28
  s_load_b128 s[40:43], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s14, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s15, s2, 5
  s_lshl_b32 s14, s14, 2
  s_add_u32 s14, s15, s14
  v_lshlrev_b32 v2, 7, v1
  v_lshlrev_b32 v3, 4, v1
  v_lshlrev_b32 v4, 2, v1
  v_lshlrev_b32 v5, 1, v1
  v_lshrrev_b32 v6, 3, v1
  v_lshlrev_b32 v6, 2, v6
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_mov_b32 s28, 0x10101010
  s_movk_i32 s32, 0x200
  s_movk_i32 s33, 0x80
  s_movk_i32 s34, 0x40
  s_movk_i32 s35, 0x10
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
  s_lshr_b32 s26, s13, 3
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
  s_lshr_b32 s26, s13, 6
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
  global_load_b128 v[16:19], v2, s[8:9] offset:0
  global_load_b128 v[20:23], v2, s[8:9] offset:16
  global_load_b128 v[24:27], v2, s[8:9] offset:32
  global_load_b128 v[28:31], v2, s[8:9] offset:48
  global_load_b128 v[32:35], v2, s[8:9] offset:64
  global_load_b128 v[36:39], v2, s[8:9] offset:80
  global_load_b128 v[40:43], v2, s[8:9] offset:96
  global_load_b128 v[44:47], v2, s[8:9] offset:112
  global_load_b128 v[48:51], v3, s[16:17]
  global_load_b32 v52, v4, s[44:45]
  global_load_u16 v53, v5, s[52:53]
  global_load_b32 v54, v6, s[60:61]
  global_load_b128 v[55:58], v3, s[18:19]
  global_load_b32 v59, v4, s[46:47]
  global_load_u16 v60, v5, s[54:55]
  global_load_b32 v61, v6, s[62:63]
  global_load_b128 v[62:65], v3, s[20:21]
  global_load_b32 v66, v4, s[48:49]
  global_load_u16 v67, v5, s[56:57]
  global_load_b32 v68, v6, s[64:65]
  global_load_b128 v[69:72], v3, s[22:23]
  global_load_b32 v73, v4, s[50:51]
  global_load_u16 v74, v5, s[58:59]
  global_load_b32 v75, v6, s[66:67]
  s_waitcnt vmcnt(0)
  v_add_f32 v84, v16, v17
  v_mov_b32 v85, 0
  v_mov_b32 v10, 0
  v_mov_b32 v79, 0
  v_mov_b32 v97, 0
  v_and_b32 v87, s27, v48
  v_and_b32 v12, s27, v55
  v_and_b32 v81, s27, v62
  v_and_b32 v99, s27, v69
  v_lshlrev_b32 v78, 4, v52
  v_lshlrev_b32 v9, 4, v59
  v_lshlrev_b32 v15, 4, v66
  v_lshlrev_b32 v96, 4, v73
  v_add_f32 v84, v18, v84
  v_and_or_b32 v87, v78, s28, v87
  v_and_or_b32 v12, v9, s28, v12
  v_and_or_b32 v81, v15, s28, v81
  v_and_or_b32 v99, v96, s28, v99
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v11, v12
  v_cvt_f32_ubyte0 v80, v81
  v_cvt_f32_ubyte0 v98, v99
  v_fmac_f32 v85, v86, v16
  v_fmac_f32 v10, v11, v16
  v_fmac_f32 v79, v80, v16
  v_fmac_f32 v97, v98, v16
  v_add_f32 v84, v19, v84
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v11, v12
  v_cvt_f32_ubyte1 v80, v81
  v_cvt_f32_ubyte1 v98, v99
  v_fmac_f32 v85, v86, v17
  v_fmac_f32 v10, v11, v17
  v_fmac_f32 v79, v80, v17
  v_fmac_f32 v97, v98, v17
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v11, v12
  v_cvt_f32_ubyte2 v80, v81
  v_cvt_f32_ubyte2 v98, v99
  v_add_f32 v84, v20, v84
  v_fmac_f32 v85, v86, v18
  v_fmac_f32 v10, v11, v18
  v_fmac_f32 v79, v80, v18
  v_fmac_f32 v97, v98, v18
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v11, v12
  v_cvt_f32_ubyte3 v80, v81
  v_cvt_f32_ubyte3 v98, v99
  v_fmac_f32 v85, v86, v19
  v_fmac_f32 v10, v11, v19
  v_fmac_f32 v79, v80, v19
  v_fmac_f32 v97, v98, v19
  v_add_f32 v84, v21, v84
  v_lshrrev_b32 v87, 4, v48
  v_lshrrev_b32 v12, 4, v55
  v_lshrrev_b32 v81, 4, v62
  v_lshrrev_b32 v99, 4, v69
  v_and_b32 v87, s27, v87
  v_and_b32 v12, s27, v12
  v_and_b32 v81, s27, v81
  v_and_b32 v99, s27, v99
  v_and_or_b32 v87, v52, s28, v87
  v_and_or_b32 v12, v59, s28, v12
  v_and_or_b32 v81, v66, s28, v81
  v_and_or_b32 v99, v73, s28, v99
  v_add_f32 v84, v22, v84
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v11, v12
  v_cvt_f32_ubyte0 v80, v81
  v_cvt_f32_ubyte0 v98, v99
  v_fmac_f32 v85, v86, v32
  v_fmac_f32 v10, v11, v32
  v_fmac_f32 v79, v80, v32
  v_fmac_f32 v97, v98, v32
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v11, v12
  v_cvt_f32_ubyte1 v80, v81
  v_cvt_f32_ubyte1 v98, v99
  v_add_f32 v84, v23, v84
  v_fmac_f32 v85, v86, v33
  v_fmac_f32 v10, v11, v33
  v_fmac_f32 v79, v80, v33
  v_fmac_f32 v97, v98, v33
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v11, v12
  v_cvt_f32_ubyte2 v80, v81
  v_cvt_f32_ubyte2 v98, v99
  v_fmac_f32 v85, v86, v34
  v_fmac_f32 v10, v11, v34
  v_fmac_f32 v79, v80, v34
  v_fmac_f32 v97, v98, v34
  v_add_f32 v84, v24, v84
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v11, v12
  v_cvt_f32_ubyte3 v80, v81
  v_cvt_f32_ubyte3 v98, v99
  v_fmac_f32 v85, v86, v35
  v_fmac_f32 v10, v11, v35
  v_fmac_f32 v79, v80, v35
  v_fmac_f32 v97, v98, v35
  v_and_b32 v87, s27, v49
  v_and_b32 v12, s27, v56
  v_and_b32 v81, s27, v63
  v_and_b32 v99, s27, v70
  v_add_f32 v84, v25, v84
  v_lshlrev_b32 v78, 3, v52
  v_lshlrev_b32 v9, 3, v59
  v_lshlrev_b32 v15, 3, v66
  v_lshlrev_b32 v96, 3, v73
  v_and_or_b32 v87, v78, s28, v87
  v_and_or_b32 v12, v9, s28, v12
  v_and_or_b32 v81, v15, s28, v81
  v_and_or_b32 v99, v96, s28, v99
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v11, v12
  v_cvt_f32_ubyte0 v80, v81
  v_cvt_f32_ubyte0 v98, v99
  v_add_f32 v84, v26, v84
  v_fmac_f32 v85, v86, v20
  v_fmac_f32 v10, v11, v20
  v_fmac_f32 v79, v80, v20
  v_fmac_f32 v97, v98, v20
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v11, v12
  v_cvt_f32_ubyte1 v80, v81
  v_cvt_f32_ubyte1 v98, v99
  v_fmac_f32 v85, v86, v21
  v_fmac_f32 v10, v11, v21
  v_fmac_f32 v79, v80, v21
  v_fmac_f32 v97, v98, v21
  v_add_f32 v84, v27, v84
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v11, v12
  v_cvt_f32_ubyte2 v80, v81
  v_cvt_f32_ubyte2 v98, v99
  v_fmac_f32 v85, v86, v22
  v_fmac_f32 v10, v11, v22
  v_fmac_f32 v79, v80, v22
  v_fmac_f32 v97, v98, v22
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v11, v12
  v_cvt_f32_ubyte3 v80, v81
  v_cvt_f32_ubyte3 v98, v99
  v_add_f32 v84, v28, v84
  v_fmac_f32 v85, v86, v23
  v_fmac_f32 v10, v11, v23
  v_fmac_f32 v79, v80, v23
  v_fmac_f32 v97, v98, v23
  v_lshrrev_b32 v87, 4, v49
  v_lshrrev_b32 v12, 4, v56
  v_lshrrev_b32 v81, 4, v63
  v_lshrrev_b32 v99, 4, v70
  v_and_b32 v87, s27, v87
  v_and_b32 v12, s27, v12
  v_and_b32 v81, s27, v81
  v_and_b32 v99, s27, v99
  v_add_f32 v84, v29, v84
  v_lshrrev_b32 v78, 1, v52
  v_lshrrev_b32 v9, 1, v59
  v_lshrrev_b32 v15, 1, v66
  v_lshrrev_b32 v96, 1, v73
  v_and_or_b32 v87, v78, s28, v87
  v_and_or_b32 v12, v9, s28, v12
  v_and_or_b32 v81, v15, s28, v81
  v_and_or_b32 v99, v96, s28, v99
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v11, v12
  v_cvt_f32_ubyte0 v80, v81
  v_cvt_f32_ubyte0 v98, v99
  v_add_f32 v84, v30, v84
  v_fmac_f32 v85, v86, v36
  v_fmac_f32 v10, v11, v36
  v_fmac_f32 v79, v80, v36
  v_fmac_f32 v97, v98, v36
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v11, v12
  v_cvt_f32_ubyte1 v80, v81
  v_cvt_f32_ubyte1 v98, v99
  v_fmac_f32 v85, v86, v37
  v_fmac_f32 v10, v11, v37
  v_fmac_f32 v79, v80, v37
  v_fmac_f32 v97, v98, v37
  v_add_f32 v84, v31, v84
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v11, v12
  v_cvt_f32_ubyte2 v80, v81
  v_cvt_f32_ubyte2 v98, v99
  v_fmac_f32 v85, v86, v38
  v_fmac_f32 v10, v11, v38
  v_fmac_f32 v79, v80, v38
  v_fmac_f32 v97, v98, v38
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v11, v12
  v_cvt_f32_ubyte3 v80, v81
  v_cvt_f32_ubyte3 v98, v99
  v_add_f32 v84, v32, v84
  v_fmac_f32 v85, v86, v39
  v_fmac_f32 v10, v11, v39
  v_fmac_f32 v79, v80, v39
  v_fmac_f32 v97, v98, v39
  v_and_b32 v87, s27, v50
  v_and_b32 v12, s27, v57
  v_and_b32 v81, s27, v64
  v_and_b32 v99, s27, v71
  v_lshlrev_b32 v78, 2, v52
  v_lshlrev_b32 v9, 2, v59
  v_lshlrev_b32 v15, 2, v66
  v_lshlrev_b32 v96, 2, v73
  v_add_f32 v84, v33, v84
  v_and_or_b32 v87, v78, s28, v87
  v_and_or_b32 v12, v9, s28, v12
  v_and_or_b32 v81, v15, s28, v81
  v_and_or_b32 v99, v96, s28, v99
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v11, v12
  v_cvt_f32_ubyte0 v80, v81
  v_cvt_f32_ubyte0 v98, v99
  v_fmac_f32 v85, v86, v24
  v_fmac_f32 v10, v11, v24
  v_fmac_f32 v79, v80, v24
  v_fmac_f32 v97, v98, v24
  v_add_f32 v84, v34, v84
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v11, v12
  v_cvt_f32_ubyte1 v80, v81
  v_cvt_f32_ubyte1 v98, v99
  v_fmac_f32 v85, v86, v25
  v_fmac_f32 v10, v11, v25
  v_fmac_f32 v79, v80, v25
  v_fmac_f32 v97, v98, v25
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v11, v12
  v_cvt_f32_ubyte2 v80, v81
  v_cvt_f32_ubyte2 v98, v99
  v_add_f32 v84, v35, v84
  v_fmac_f32 v85, v86, v26
  v_fmac_f32 v10, v11, v26
  v_fmac_f32 v79, v80, v26
  v_fmac_f32 v97, v98, v26
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v11, v12
  v_cvt_f32_ubyte3 v80, v81
  v_cvt_f32_ubyte3 v98, v99
  v_fmac_f32 v85, v86, v27
  v_fmac_f32 v10, v11, v27
  v_fmac_f32 v79, v80, v27
  v_fmac_f32 v97, v98, v27
  v_add_f32 v84, v36, v84
  v_lshrrev_b32 v87, 4, v50
  v_lshrrev_b32 v12, 4, v57
  v_lshrrev_b32 v81, 4, v64
  v_lshrrev_b32 v99, 4, v71
  v_and_b32 v87, s27, v87
  v_and_b32 v12, s27, v12
  v_and_b32 v81, s27, v81
  v_and_b32 v99, s27, v99
  v_lshrrev_b32 v78, 2, v52
  v_lshrrev_b32 v9, 2, v59
  v_lshrrev_b32 v15, 2, v66
  v_lshrrev_b32 v96, 2, v73
  v_add_f32 v84, v37, v84
  v_and_or_b32 v87, v78, s28, v87
  v_and_or_b32 v12, v9, s28, v12
  v_and_or_b32 v81, v15, s28, v81
  v_and_or_b32 v99, v96, s28, v99
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v11, v12
  v_cvt_f32_ubyte0 v80, v81
  v_cvt_f32_ubyte0 v98, v99
  v_fmac_f32 v85, v86, v40
  v_fmac_f32 v10, v11, v40
  v_fmac_f32 v79, v80, v40
  v_fmac_f32 v97, v98, v40
  v_add_f32 v84, v38, v84
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v11, v12
  v_cvt_f32_ubyte1 v80, v81
  v_cvt_f32_ubyte1 v98, v99
  v_fmac_f32 v85, v86, v41
  v_fmac_f32 v10, v11, v41
  v_fmac_f32 v79, v80, v41
  v_fmac_f32 v97, v98, v41
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v11, v12
  v_cvt_f32_ubyte2 v80, v81
  v_cvt_f32_ubyte2 v98, v99
  v_add_f32 v84, v39, v84
  v_fmac_f32 v85, v86, v42
  v_fmac_f32 v10, v11, v42
  v_fmac_f32 v79, v80, v42
  v_fmac_f32 v97, v98, v42
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v11, v12
  v_cvt_f32_ubyte3 v80, v81
  v_cvt_f32_ubyte3 v98, v99
  v_fmac_f32 v85, v86, v43
  v_fmac_f32 v10, v11, v43
  v_fmac_f32 v79, v80, v43
  v_fmac_f32 v97, v98, v43
  v_add_f32 v84, v40, v84
  v_and_b32 v87, s27, v51
  v_and_b32 v12, s27, v58
  v_and_b32 v81, s27, v65
  v_and_b32 v99, s27, v72
  v_lshlrev_b32 v78, 1, v52
  v_lshlrev_b32 v9, 1, v59
  v_lshlrev_b32 v15, 1, v66
  v_lshlrev_b32 v96, 1, v73
  v_and_or_b32 v87, v78, s28, v87
  v_and_or_b32 v12, v9, s28, v12
  v_and_or_b32 v81, v15, s28, v81
  v_and_or_b32 v99, v96, s28, v99
  v_add_f32 v84, v41, v84
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v11, v12
  v_cvt_f32_ubyte0 v80, v81
  v_cvt_f32_ubyte0 v98, v99
  v_fmac_f32 v85, v86, v28
  v_fmac_f32 v10, v11, v28
  v_fmac_f32 v79, v80, v28
  v_fmac_f32 v97, v98, v28
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v11, v12
  v_cvt_f32_ubyte1 v80, v81
  v_cvt_f32_ubyte1 v98, v99
  v_add_f32 v84, v42, v84
  v_fmac_f32 v85, v86, v29
  v_fmac_f32 v10, v11, v29
  v_fmac_f32 v79, v80, v29
  v_fmac_f32 v97, v98, v29
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v11, v12
  v_cvt_f32_ubyte2 v80, v81
  v_cvt_f32_ubyte2 v98, v99
  v_fmac_f32 v85, v86, v30
  v_fmac_f32 v10, v11, v30
  v_fmac_f32 v79, v80, v30
  v_fmac_f32 v97, v98, v30
  v_add_f32 v84, v43, v84
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v11, v12
  v_cvt_f32_ubyte3 v80, v81
  v_cvt_f32_ubyte3 v98, v99
  v_fmac_f32 v85, v86, v31
  v_fmac_f32 v10, v11, v31
  v_fmac_f32 v79, v80, v31
  v_fmac_f32 v97, v98, v31
  v_lshrrev_b32 v87, 4, v51
  v_lshrrev_b32 v12, 4, v58
  v_lshrrev_b32 v81, 4, v65
  v_lshrrev_b32 v99, 4, v72
  v_add_f32 v84, v44, v84
  v_and_b32 v87, s27, v87
  v_and_b32 v12, s27, v12
  v_and_b32 v81, s27, v81
  v_and_b32 v99, s27, v99
  v_lshrrev_b32 v78, 3, v52
  v_lshrrev_b32 v9, 3, v59
  v_lshrrev_b32 v15, 3, v66
  v_lshrrev_b32 v96, 3, v73
  v_and_or_b32 v87, v78, s28, v87
  v_and_or_b32 v12, v9, s28, v12
  v_and_or_b32 v81, v15, s28, v81
  v_and_or_b32 v99, v96, s28, v99
  v_add_f32 v84, v45, v84
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v11, v12
  v_cvt_f32_ubyte0 v80, v81
  v_cvt_f32_ubyte0 v98, v99
  v_fmac_f32 v85, v86, v44
  v_fmac_f32 v10, v11, v44
  v_fmac_f32 v79, v80, v44
  v_fmac_f32 v97, v98, v44
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v11, v12
  v_cvt_f32_ubyte1 v80, v81
  v_cvt_f32_ubyte1 v98, v99
  v_add_f32 v84, v46, v84
  v_fmac_f32 v85, v86, v45
  v_fmac_f32 v10, v11, v45
  v_fmac_f32 v79, v80, v45
  v_fmac_f32 v97, v98, v45
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v11, v12
  v_cvt_f32_ubyte2 v80, v81
  v_cvt_f32_ubyte2 v98, v99
  v_fmac_f32 v85, v86, v46
  v_fmac_f32 v10, v11, v46
  v_fmac_f32 v79, v80, v46
  v_fmac_f32 v97, v98, v46
  v_add_f32 v84, v47, v84
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v11, v12
  v_cvt_f32_ubyte3 v80, v81
  v_cvt_f32_ubyte3 v98, v99
  v_fmac_f32 v85, v86, v47
  v_fmac_f32 v10, v11, v47
  v_fmac_f32 v79, v80, v47
  v_fmac_f32 v97, v98, v47
  v_cvt_f32_f16 v76, v54
  v_cvt_f32_f16 v7, v61
  v_cvt_f32_f16 v13, v68
  v_cvt_f32_f16 v82, v75
  v_cvt_f32_ubyte0 v86, v53
  v_cvt_f32_ubyte0 v11, v60
  v_cvt_f32_ubyte0 v80, v67
  v_cvt_f32_ubyte0 v98, v74
  v_mul_f32 v76, v76, v86
  v_mul_f32 v7, v7, v11
  v_mul_f32 v13, v13, v80
  v_mul_f32 v82, v82, v98
  v_fmac_f32 v88, v76, v85
  v_fmac_f32 v89, v7, v10
  v_fmac_f32 v90, v13, v79
  v_fmac_f32 v91, v82, v97
  v_lshrrev_b32 v77, 16, v54
  v_lshrrev_b32 v8, 16, v61
  v_lshrrev_b32 v14, 16, v68
  v_lshrrev_b32 v83, 16, v75
  v_cvt_f32_f16 v77, v77
  v_cvt_f32_f16 v8, v8
  v_cvt_f32_f16 v14, v14
  v_cvt_f32_f16 v83, v83
  v_cvt_f32_ubyte1 v86, v53
  v_cvt_f32_ubyte1 v11, v60
  v_cvt_f32_ubyte1 v80, v67
  v_cvt_f32_ubyte1 v98, v74
  v_mul_f32 v77, v77, v86
  v_mul_f32 v8, v8, v11
  v_mul_f32 v14, v14, v80
  v_mul_f32 v83, v83, v98
  v_mul_f32 v77, v77, v84
  v_mul_f32 v8, v8, v84
  v_mul_f32 v14, v14, v84
  v_mul_f32 v83, v83, v84
  v_sub_f32 v88, v88, v77
  v_sub_f32 v89, v89, v8
  v_sub_f32 v90, v90, v14
  v_sub_f32 v91, v91, v83
  v_add_nc_u32 v2, s36, v2
  v_add_nc_u32 v3, s32, v3
  v_add_nc_u32 v4, s33, v4
  v_add_nc_u32 v5, s34, v5
  v_add_nc_u32 v6, s35, v6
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
