// kd: name=gemv_q4k karg=56 lds=0 vgprs=96
// doc: y[r] (+)= W[r] . x, W in repacked Q4_K (Q nibbles, S sc/m bytes, D f16 d|dmin).
// doc: kernarg +0 Q, +8 S, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc, +48 D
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
  global_load_u16 v56, v4, s[44:45]
  global_load_b32 v57, v5, s[52:53]
  global_load_b128 v[58:61], v3, s[18:19]
  global_load_u16 v62, v4, s[46:47]
  global_load_b32 v63, v5, s[54:55]
  global_load_b128 v[64:67], v3, s[20:21]
  global_load_u16 v68, v4, s[48:49]
  global_load_b32 v69, v5, s[56:57]
  global_load_b128 v[70:73], v3, s[22:23]
  global_load_u16 v74, v4, s[50:51]
  global_load_b32 v75, v5, s[58:59]
  s_waitcnt vmcnt(0)
  v_add_f32 v84, v16, v17
  v_mov_b32 v85, 0
  v_mov_b32 v8, 0
  v_mov_b32 v13, 0
  v_mov_b32 v50, 0
  v_and_b32 v87, s27, v52
  v_and_b32 v10, s27, v58
  v_and_b32 v15, s27, v64
  v_and_b32 v78, s27, v70
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v9, v10
  v_add_f32 v84, v18, v84
  v_cvt_f32_ubyte0 v14, v15
  v_cvt_f32_ubyte0 v51, v78
  v_fmac_f32 v85, v86, v16
  v_fmac_f32 v8, v9, v16
  v_fmac_f32 v13, v14, v16
  v_fmac_f32 v50, v51, v16
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v9, v10
  v_cvt_f32_ubyte1 v14, v15
  v_cvt_f32_ubyte1 v51, v78
  v_add_f32 v84, v19, v84
  v_fmac_f32 v85, v86, v17
  v_fmac_f32 v8, v9, v17
  v_fmac_f32 v13, v14, v17
  v_fmac_f32 v50, v51, v17
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v9, v10
  v_cvt_f32_ubyte2 v14, v15
  v_cvt_f32_ubyte2 v51, v78
  v_fmac_f32 v85, v86, v18
  v_fmac_f32 v8, v9, v18
  v_add_f32 v84, v20, v84
  v_fmac_f32 v13, v14, v18
  v_fmac_f32 v50, v51, v18
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v9, v10
  v_cvt_f32_ubyte3 v14, v15
  v_cvt_f32_ubyte3 v51, v78
  v_fmac_f32 v85, v86, v19
  v_fmac_f32 v8, v9, v19
  v_fmac_f32 v13, v14, v19
  v_fmac_f32 v50, v51, v19
  v_add_f32 v84, v21, v84
  v_lshrrev_b32 v87, 4, v52
  v_lshrrev_b32 v10, 4, v58
  v_lshrrev_b32 v15, 4, v64
  v_lshrrev_b32 v78, 4, v70
  v_and_b32 v87, s27, v87
  v_and_b32 v10, s27, v10
  v_and_b32 v15, s27, v15
  v_and_b32 v78, s27, v78
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v9, v10
  v_add_f32 v84, v22, v84
  v_cvt_f32_ubyte0 v14, v15
  v_cvt_f32_ubyte0 v51, v78
  v_fmac_f32 v85, v86, v32
  v_fmac_f32 v8, v9, v32
  v_fmac_f32 v13, v14, v32
  v_fmac_f32 v50, v51, v32
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v9, v10
  v_cvt_f32_ubyte1 v14, v15
  v_cvt_f32_ubyte1 v51, v78
  v_add_f32 v84, v23, v84
  v_fmac_f32 v85, v86, v33
  v_fmac_f32 v8, v9, v33
  v_fmac_f32 v13, v14, v33
  v_fmac_f32 v50, v51, v33
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v9, v10
  v_cvt_f32_ubyte2 v14, v15
  v_cvt_f32_ubyte2 v51, v78
  v_fmac_f32 v85, v86, v34
  v_fmac_f32 v8, v9, v34
  v_add_f32 v84, v24, v84
  v_fmac_f32 v13, v14, v34
  v_fmac_f32 v50, v51, v34
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v9, v10
  v_cvt_f32_ubyte3 v14, v15
  v_cvt_f32_ubyte3 v51, v78
  v_fmac_f32 v85, v86, v35
  v_fmac_f32 v8, v9, v35
  v_fmac_f32 v13, v14, v35
  v_fmac_f32 v50, v51, v35
  v_add_f32 v84, v25, v84
  v_and_b32 v87, s27, v53
  v_and_b32 v10, s27, v59
  v_and_b32 v15, s27, v65
  v_and_b32 v78, s27, v71
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v9, v10
  v_cvt_f32_ubyte0 v14, v15
  v_cvt_f32_ubyte0 v51, v78
  v_fmac_f32 v85, v86, v20
  v_fmac_f32 v8, v9, v20
  v_add_f32 v84, v26, v84
  v_fmac_f32 v13, v14, v20
  v_fmac_f32 v50, v51, v20
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v9, v10
  v_cvt_f32_ubyte1 v14, v15
  v_cvt_f32_ubyte1 v51, v78
  v_fmac_f32 v85, v86, v21
  v_fmac_f32 v8, v9, v21
  v_fmac_f32 v13, v14, v21
  v_fmac_f32 v50, v51, v21
  v_add_f32 v84, v27, v84
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v9, v10
  v_cvt_f32_ubyte2 v14, v15
  v_cvt_f32_ubyte2 v51, v78
  v_fmac_f32 v85, v86, v22
  v_fmac_f32 v8, v9, v22
  v_fmac_f32 v13, v14, v22
  v_fmac_f32 v50, v51, v22
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v9, v10
  v_add_f32 v84, v28, v84
  v_cvt_f32_ubyte3 v14, v15
  v_cvt_f32_ubyte3 v51, v78
  v_fmac_f32 v85, v86, v23
  v_fmac_f32 v8, v9, v23
  v_fmac_f32 v13, v14, v23
  v_fmac_f32 v50, v51, v23
  v_lshrrev_b32 v87, 4, v53
  v_lshrrev_b32 v10, 4, v59
  v_lshrrev_b32 v15, 4, v65
  v_lshrrev_b32 v78, 4, v71
  v_add_f32 v84, v29, v84
  v_and_b32 v87, s27, v87
  v_and_b32 v10, s27, v10
  v_and_b32 v15, s27, v15
  v_and_b32 v78, s27, v78
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v9, v10
  v_cvt_f32_ubyte0 v14, v15
  v_cvt_f32_ubyte0 v51, v78
  v_fmac_f32 v85, v86, v36
  v_fmac_f32 v8, v9, v36
  v_add_f32 v84, v30, v84
  v_fmac_f32 v13, v14, v36
  v_fmac_f32 v50, v51, v36
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v9, v10
  v_cvt_f32_ubyte1 v14, v15
  v_cvt_f32_ubyte1 v51, v78
  v_fmac_f32 v85, v86, v37
  v_fmac_f32 v8, v9, v37
  v_fmac_f32 v13, v14, v37
  v_fmac_f32 v50, v51, v37
  v_add_f32 v84, v31, v84
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v9, v10
  v_cvt_f32_ubyte2 v14, v15
  v_cvt_f32_ubyte2 v51, v78
  v_fmac_f32 v85, v86, v38
  v_fmac_f32 v8, v9, v38
  v_fmac_f32 v13, v14, v38
  v_fmac_f32 v50, v51, v38
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v9, v10
  v_add_f32 v84, v32, v84
  v_cvt_f32_ubyte3 v14, v15
  v_cvt_f32_ubyte3 v51, v78
  v_fmac_f32 v85, v86, v39
  v_fmac_f32 v8, v9, v39
  v_fmac_f32 v13, v14, v39
  v_fmac_f32 v50, v51, v39
  v_and_b32 v87, s27, v54
  v_and_b32 v10, s27, v60
  v_and_b32 v15, s27, v66
  v_and_b32 v78, s27, v72
  v_add_f32 v84, v33, v84
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v9, v10
  v_cvt_f32_ubyte0 v14, v15
  v_cvt_f32_ubyte0 v51, v78
  v_fmac_f32 v85, v86, v24
  v_fmac_f32 v8, v9, v24
  v_fmac_f32 v13, v14, v24
  v_fmac_f32 v50, v51, v24
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v9, v10
  v_add_f32 v84, v34, v84
  v_cvt_f32_ubyte1 v14, v15
  v_cvt_f32_ubyte1 v51, v78
  v_fmac_f32 v85, v86, v25
  v_fmac_f32 v8, v9, v25
  v_fmac_f32 v13, v14, v25
  v_fmac_f32 v50, v51, v25
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v9, v10
  v_cvt_f32_ubyte2 v14, v15
  v_cvt_f32_ubyte2 v51, v78
  v_add_f32 v84, v35, v84
  v_fmac_f32 v85, v86, v26
  v_fmac_f32 v8, v9, v26
  v_fmac_f32 v13, v14, v26
  v_fmac_f32 v50, v51, v26
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v9, v10
  v_cvt_f32_ubyte3 v14, v15
  v_cvt_f32_ubyte3 v51, v78
  v_fmac_f32 v85, v86, v27
  v_fmac_f32 v8, v9, v27
  v_add_f32 v84, v36, v84
  v_fmac_f32 v13, v14, v27
  v_fmac_f32 v50, v51, v27
  v_lshrrev_b32 v87, 4, v54
  v_lshrrev_b32 v10, 4, v60
  v_lshrrev_b32 v15, 4, v66
  v_lshrrev_b32 v78, 4, v72
  v_and_b32 v87, s27, v87
  v_and_b32 v10, s27, v10
  v_and_b32 v15, s27, v15
  v_and_b32 v78, s27, v78
  v_add_f32 v84, v37, v84
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v9, v10
  v_cvt_f32_ubyte0 v14, v15
  v_cvt_f32_ubyte0 v51, v78
  v_fmac_f32 v85, v86, v40
  v_fmac_f32 v8, v9, v40
  v_fmac_f32 v13, v14, v40
  v_fmac_f32 v50, v51, v40
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v9, v10
  v_add_f32 v84, v38, v84
  v_cvt_f32_ubyte1 v14, v15
  v_cvt_f32_ubyte1 v51, v78
  v_fmac_f32 v85, v86, v41
  v_fmac_f32 v8, v9, v41
  v_fmac_f32 v13, v14, v41
  v_fmac_f32 v50, v51, v41
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v9, v10
  v_cvt_f32_ubyte2 v14, v15
  v_cvt_f32_ubyte2 v51, v78
  v_add_f32 v84, v39, v84
  v_fmac_f32 v85, v86, v42
  v_fmac_f32 v8, v9, v42
  v_fmac_f32 v13, v14, v42
  v_fmac_f32 v50, v51, v42
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v9, v10
  v_cvt_f32_ubyte3 v14, v15
  v_cvt_f32_ubyte3 v51, v78
  v_fmac_f32 v85, v86, v43
  v_fmac_f32 v8, v9, v43
  v_add_f32 v84, v40, v84
  v_fmac_f32 v13, v14, v43
  v_fmac_f32 v50, v51, v43
  v_and_b32 v87, s27, v55
  v_and_b32 v10, s27, v61
  v_and_b32 v15, s27, v67
  v_and_b32 v78, s27, v73
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v9, v10
  v_cvt_f32_ubyte0 v14, v15
  v_cvt_f32_ubyte0 v51, v78
  v_add_f32 v84, v41, v84
  v_fmac_f32 v85, v86, v28
  v_fmac_f32 v8, v9, v28
  v_fmac_f32 v13, v14, v28
  v_fmac_f32 v50, v51, v28
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v9, v10
  v_cvt_f32_ubyte1 v14, v15
  v_cvt_f32_ubyte1 v51, v78
  v_fmac_f32 v85, v86, v29
  v_fmac_f32 v8, v9, v29
  v_add_f32 v84, v42, v84
  v_fmac_f32 v13, v14, v29
  v_fmac_f32 v50, v51, v29
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v9, v10
  v_cvt_f32_ubyte2 v14, v15
  v_cvt_f32_ubyte2 v51, v78
  v_fmac_f32 v85, v86, v30
  v_fmac_f32 v8, v9, v30
  v_fmac_f32 v13, v14, v30
  v_fmac_f32 v50, v51, v30
  v_add_f32 v84, v43, v84
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v9, v10
  v_cvt_f32_ubyte3 v14, v15
  v_cvt_f32_ubyte3 v51, v78
  v_fmac_f32 v85, v86, v31
  v_fmac_f32 v8, v9, v31
  v_fmac_f32 v13, v14, v31
  v_fmac_f32 v50, v51, v31
  v_lshrrev_b32 v87, 4, v55
  v_lshrrev_b32 v10, 4, v61
  v_add_f32 v84, v44, v84
  v_lshrrev_b32 v15, 4, v67
  v_lshrrev_b32 v78, 4, v73
  v_and_b32 v87, s27, v87
  v_and_b32 v10, s27, v10
  v_and_b32 v15, s27, v15
  v_and_b32 v78, s27, v78
  v_cvt_f32_ubyte0 v86, v87
  v_cvt_f32_ubyte0 v9, v10
  v_cvt_f32_ubyte0 v14, v15
  v_cvt_f32_ubyte0 v51, v78
  v_add_f32 v84, v45, v84
  v_fmac_f32 v85, v86, v44
  v_fmac_f32 v8, v9, v44
  v_fmac_f32 v13, v14, v44
  v_fmac_f32 v50, v51, v44
  v_cvt_f32_ubyte1 v86, v87
  v_cvt_f32_ubyte1 v9, v10
  v_cvt_f32_ubyte1 v14, v15
  v_cvt_f32_ubyte1 v51, v78
  v_fmac_f32 v85, v86, v45
  v_fmac_f32 v8, v9, v45
  v_add_f32 v84, v46, v84
  v_fmac_f32 v13, v14, v45
  v_fmac_f32 v50, v51, v45
  v_cvt_f32_ubyte2 v86, v87
  v_cvt_f32_ubyte2 v9, v10
  v_cvt_f32_ubyte2 v14, v15
  v_cvt_f32_ubyte2 v51, v78
  v_fmac_f32 v85, v86, v46
  v_fmac_f32 v8, v9, v46
  v_fmac_f32 v13, v14, v46
  v_fmac_f32 v50, v51, v46
  v_add_f32 v84, v47, v84
  v_cvt_f32_ubyte3 v86, v87
  v_cvt_f32_ubyte3 v9, v10
  v_cvt_f32_ubyte3 v14, v15
  v_cvt_f32_ubyte3 v51, v78
  v_fmac_f32 v85, v86, v47
  v_fmac_f32 v8, v9, v47
  v_fmac_f32 v13, v14, v47
  v_fmac_f32 v50, v51, v47
  v_cvt_f32_f16 v76, v57
  v_cvt_f32_f16 v6, v63
  v_cvt_f32_f16 v11, v69
  v_cvt_f32_f16 v48, v75
  v_cvt_f32_ubyte0 v86, v56
  v_cvt_f32_ubyte0 v9, v62
  v_cvt_f32_ubyte0 v14, v68
  v_cvt_f32_ubyte0 v51, v74
  v_mul_f32 v76, v76, v86
  v_mul_f32 v6, v6, v9
  v_mul_f32 v11, v11, v14
  v_mul_f32 v48, v48, v51
  v_fmac_f32 v88, v76, v85
  v_fmac_f32 v89, v6, v8
  v_fmac_f32 v90, v11, v13
  v_fmac_f32 v91, v48, v50
  v_lshrrev_b32 v77, 16, v57
  v_lshrrev_b32 v7, 16, v63
  v_lshrrev_b32 v12, 16, v69
  v_lshrrev_b32 v49, 16, v75
  v_cvt_f32_f16 v77, v77
  v_cvt_f32_f16 v7, v7
  v_cvt_f32_f16 v12, v12
  v_cvt_f32_f16 v49, v49
  v_cvt_f32_ubyte1 v86, v56
  v_cvt_f32_ubyte1 v9, v62
  v_cvt_f32_ubyte1 v14, v68
  v_cvt_f32_ubyte1 v51, v74
  v_mul_f32 v77, v77, v86
  v_mul_f32 v7, v7, v9
  v_mul_f32 v12, v12, v14
  v_mul_f32 v49, v49, v51
  v_mul_f32 v77, v77, v84
  v_mul_f32 v7, v7, v84
  v_mul_f32 v12, v12, v84
  v_mul_f32 v49, v49, v84
  v_sub_f32 v88, v88, v77
  v_sub_f32 v89, v89, v7
  v_sub_f32 v90, v90, v12
  v_sub_f32 v91, v91, v49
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
