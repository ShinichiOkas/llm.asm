// kd: name=gemv_q8 karg=48 lds=128 vgprs=96 rsrc2=RSRC2_KARG_TGIDX
// Reference for gemv_q8_kernel.inc; assembled by verify_isa.sh with llvm-mc.
// y[r] = (acc ? y[r] : 0) + sum_k W[r][k] * x[k], W in Q8_0-SoA (q bytes, then f16 scales); one wave = 4 rows
// over K / S, S = 1 << ksplit (+0x2c) waves of a group share 4 rows and add up in LDS (grid N * 8 * S).
// Constraints: ksplit <= 3 (S in {1,2,4,8}), pass 128 B LDS when ksplit > 0, and K / S must be a positive
// multiple of 1024; the K = 512 half-wave path (karg+0x20 == 0) requires ksplit = 0.
// acc (+0x28): 0 = overwrite, 1 = accumulate into y, >1 = fused SwiGLU (acc = N_out, W has 2*N_out rows: gate then up).
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx2 s[12:13], s[0:1], 0x20
  s_load_dword s39, s[0:1], 0x28
  s_load_dword s40, s[0:1], 0x2c
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s44, v1
  v_and_b32 v1, 31, v0
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s41, 1, s40
  s_sub_u32 s41, s41, 1
  s_and_b32 s41, s44, s41
  s_lshr_b32 s42, s44, s40
  s_sub_u32 s15, 5, s40
  s_lshl_b32 s15, s2, s15
  s_lshl_b32 s14, s42, 2
  s_add_u32 s14, s15, s14
  s_cmp_gt_u32 s39, 1
  s_cbranch_scc0 .Lnosg0
  s_lshr_b32 s14, s14, 1
.Lnosg0:
  s_lshr_b32 s12, s12, s40
  s_mul_i32 s43, s41, s12
  v_lshlrev_b32 v2, 5, v1
  v_lshlrev_b32 v3, 7, v1
  v_lshlrev_b32 v4, 1, v1
  s_lshl_b32 s45, s43, 10
  v_add_nc_u32 v2, s45, v2
  s_lshl_b32 s45, s43, 12
  v_add_nc_u32 v3, s45, v3
  s_lshl_b32 s45, s43, 6
  v_add_nc_u32 v4, s45, v4
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  s_mov_b32 s27, 0x80808080
  s_movk_i32 s28, 0x400
  s_movk_i32 s29, 0x1000
  s_movk_i32 s38, 0x40
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s15, s14, s13
  s_add_u32 s16, s4, s15
  s_addc_u32 s17, s5, 0
  s_add_u32 s18, s16, s13
  s_addc_u32 s19, s17, 0
  s_cmp_gt_u32 s39, 1
  s_cbranch_scc1 .Lqsg
  s_add_u32 s20, s18, s13
  s_addc_u32 s21, s19, 0
  s_branch .Lq2
.Lqsg:
  s_mul_i32 s15, s39, s13
  s_add_u32 s20, s16, s15
  s_addc_u32 s21, s17, 0
.Lq2:
  s_add_u32 s22, s20, s13
  s_addc_u32 s23, s21, 0
  s_lshr_b32 s26, s13, 4
  s_mul_i32 s15, s14, s26
  s_add_u32 s30, s6, s15
  s_addc_u32 s31, s7, 0
  s_add_u32 s32, s30, s26
  s_addc_u32 s33, s31, 0
  s_cmp_gt_u32 s39, 1
  s_cbranch_scc1 .Ldsg
  s_add_u32 s34, s32, s26
  s_addc_u32 s35, s33, 0
  s_branch .Ld2
.Ldsg:
  s_mul_i32 s15, s39, s26
  s_add_u32 s34, s30, s15
  s_addc_u32 s35, s31, 0
.Ld2:
  s_add_u32 s36, s34, s26
  s_addc_u32 s37, s35, 0
  s_lshl_b32 s26, s14, 2
  s_add_u32 s24, s10, s26
  s_addc_u32 s25, s11, 0
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc0 .Lloop
  s_mov_b32 s12, 1
  s_mov_b32 exec_lo, 0xffff
.Lloop:
  global_load_dwordx4 v[16:19], v3, s[8:9] offset:0
  global_load_dwordx4 v[20:23], v3, s[8:9] offset:16
  global_load_dwordx4 v[24:27], v3, s[8:9] offset:32
  global_load_dwordx4 v[28:31], v3, s[8:9] offset:48
  global_load_dwordx4 v[32:35], v3, s[8:9] offset:64
  global_load_dwordx4 v[36:39], v3, s[8:9] offset:80
  global_load_dwordx4 v[40:43], v3, s[8:9] offset:96
  global_load_dwordx4 v[44:47], v3, s[8:9] offset:112
  global_load_ushort v48, v4, s[30:31]
  global_load_dwordx4 v[52:55], v2, s[16:17]
  global_load_dwordx4 v[56:59], v2, s[16:17] offset:16
  global_load_ushort v49, v4, s[32:33]
  global_load_dwordx4 v[60:63], v2, s[18:19]
  global_load_dwordx4 v[64:67], v2, s[18:19] offset:16
  global_load_ushort v50, v4, s[34:35]
  global_load_dwordx4 v[68:71], v2, s[20:21]
  global_load_dwordx4 v[72:75], v2, s[20:21] offset:16
  global_load_ushort v51, v4, s[36:37]
  global_load_dwordx4 v[76:79], v2, s[22:23]
  global_load_dwordx4 v[80:83], v2, s[22:23] offset:16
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
  v_mul_f32 v84, 0xc3000000, v84
  v_mov_b32 v85, v84
  v_xor_b32 v52, s27, v52
  v_cvt_f32_ubyte0 v86, v52
  v_fmac_f32 v85, v86, v16
  v_cvt_f32_ubyte1 v86, v52
  v_fmac_f32 v85, v86, v17
  v_cvt_f32_ubyte2 v86, v52
  v_fmac_f32 v85, v86, v18
  v_cvt_f32_ubyte3 v86, v52
  v_fmac_f32 v85, v86, v19
  v_xor_b32 v53, s27, v53
  v_cvt_f32_ubyte0 v86, v53
  v_fmac_f32 v85, v86, v20
  v_cvt_f32_ubyte1 v86, v53
  v_fmac_f32 v85, v86, v21
  v_cvt_f32_ubyte2 v86, v53
  v_fmac_f32 v85, v86, v22
  v_cvt_f32_ubyte3 v86, v53
  v_fmac_f32 v85, v86, v23
  v_xor_b32 v54, s27, v54
  v_cvt_f32_ubyte0 v86, v54
  v_fmac_f32 v85, v86, v24
  v_cvt_f32_ubyte1 v86, v54
  v_fmac_f32 v85, v86, v25
  v_cvt_f32_ubyte2 v86, v54
  v_fmac_f32 v85, v86, v26
  v_cvt_f32_ubyte3 v86, v54
  v_fmac_f32 v85, v86, v27
  v_xor_b32 v55, s27, v55
  v_cvt_f32_ubyte0 v86, v55
  v_fmac_f32 v85, v86, v28
  v_cvt_f32_ubyte1 v86, v55
  v_fmac_f32 v85, v86, v29
  v_cvt_f32_ubyte2 v86, v55
  v_fmac_f32 v85, v86, v30
  v_cvt_f32_ubyte3 v86, v55
  v_fmac_f32 v85, v86, v31
  v_xor_b32 v56, s27, v56
  v_cvt_f32_ubyte0 v86, v56
  v_fmac_f32 v85, v86, v32
  v_cvt_f32_ubyte1 v86, v56
  v_fmac_f32 v85, v86, v33
  v_cvt_f32_ubyte2 v86, v56
  v_fmac_f32 v85, v86, v34
  v_cvt_f32_ubyte3 v86, v56
  v_fmac_f32 v85, v86, v35
  v_xor_b32 v57, s27, v57
  v_cvt_f32_ubyte0 v86, v57
  v_fmac_f32 v85, v86, v36
  v_cvt_f32_ubyte1 v86, v57
  v_fmac_f32 v85, v86, v37
  v_cvt_f32_ubyte2 v86, v57
  v_fmac_f32 v85, v86, v38
  v_cvt_f32_ubyte3 v86, v57
  v_fmac_f32 v85, v86, v39
  v_xor_b32 v58, s27, v58
  v_cvt_f32_ubyte0 v86, v58
  v_fmac_f32 v85, v86, v40
  v_cvt_f32_ubyte1 v86, v58
  v_fmac_f32 v85, v86, v41
  v_cvt_f32_ubyte2 v86, v58
  v_fmac_f32 v85, v86, v42
  v_cvt_f32_ubyte3 v86, v58
  v_fmac_f32 v85, v86, v43
  v_xor_b32 v59, s27, v59
  v_cvt_f32_ubyte0 v86, v59
  v_fmac_f32 v85, v86, v44
  v_cvt_f32_ubyte1 v86, v59
  v_fmac_f32 v85, v86, v45
  v_cvt_f32_ubyte2 v86, v59
  v_fmac_f32 v85, v86, v46
  v_cvt_f32_ubyte3 v86, v59
  v_fmac_f32 v85, v86, v47
  v_cvt_f32_f16 v87, v48
  v_fmac_f32 v88, v87, v85
  v_mov_b32 v85, v84
  v_xor_b32 v60, s27, v60
  v_cvt_f32_ubyte0 v86, v60
  v_fmac_f32 v85, v86, v16
  v_cvt_f32_ubyte1 v86, v60
  v_fmac_f32 v85, v86, v17
  v_cvt_f32_ubyte2 v86, v60
  v_fmac_f32 v85, v86, v18
  v_cvt_f32_ubyte3 v86, v60
  v_fmac_f32 v85, v86, v19
  v_xor_b32 v61, s27, v61
  v_cvt_f32_ubyte0 v86, v61
  v_fmac_f32 v85, v86, v20
  v_cvt_f32_ubyte1 v86, v61
  v_fmac_f32 v85, v86, v21
  v_cvt_f32_ubyte2 v86, v61
  v_fmac_f32 v85, v86, v22
  v_cvt_f32_ubyte3 v86, v61
  v_fmac_f32 v85, v86, v23
  v_xor_b32 v62, s27, v62
  v_cvt_f32_ubyte0 v86, v62
  v_fmac_f32 v85, v86, v24
  v_cvt_f32_ubyte1 v86, v62
  v_fmac_f32 v85, v86, v25
  v_cvt_f32_ubyte2 v86, v62
  v_fmac_f32 v85, v86, v26
  v_cvt_f32_ubyte3 v86, v62
  v_fmac_f32 v85, v86, v27
  v_xor_b32 v63, s27, v63
  v_cvt_f32_ubyte0 v86, v63
  v_fmac_f32 v85, v86, v28
  v_cvt_f32_ubyte1 v86, v63
  v_fmac_f32 v85, v86, v29
  v_cvt_f32_ubyte2 v86, v63
  v_fmac_f32 v85, v86, v30
  v_cvt_f32_ubyte3 v86, v63
  v_fmac_f32 v85, v86, v31
  v_xor_b32 v64, s27, v64
  v_cvt_f32_ubyte0 v86, v64
  v_fmac_f32 v85, v86, v32
  v_cvt_f32_ubyte1 v86, v64
  v_fmac_f32 v85, v86, v33
  v_cvt_f32_ubyte2 v86, v64
  v_fmac_f32 v85, v86, v34
  v_cvt_f32_ubyte3 v86, v64
  v_fmac_f32 v85, v86, v35
  v_xor_b32 v65, s27, v65
  v_cvt_f32_ubyte0 v86, v65
  v_fmac_f32 v85, v86, v36
  v_cvt_f32_ubyte1 v86, v65
  v_fmac_f32 v85, v86, v37
  v_cvt_f32_ubyte2 v86, v65
  v_fmac_f32 v85, v86, v38
  v_cvt_f32_ubyte3 v86, v65
  v_fmac_f32 v85, v86, v39
  v_xor_b32 v66, s27, v66
  v_cvt_f32_ubyte0 v86, v66
  v_fmac_f32 v85, v86, v40
  v_cvt_f32_ubyte1 v86, v66
  v_fmac_f32 v85, v86, v41
  v_cvt_f32_ubyte2 v86, v66
  v_fmac_f32 v85, v86, v42
  v_cvt_f32_ubyte3 v86, v66
  v_fmac_f32 v85, v86, v43
  v_xor_b32 v67, s27, v67
  v_cvt_f32_ubyte0 v86, v67
  v_fmac_f32 v85, v86, v44
  v_cvt_f32_ubyte1 v86, v67
  v_fmac_f32 v85, v86, v45
  v_cvt_f32_ubyte2 v86, v67
  v_fmac_f32 v85, v86, v46
  v_cvt_f32_ubyte3 v86, v67
  v_fmac_f32 v85, v86, v47
  v_cvt_f32_f16 v87, v49
  v_fmac_f32 v89, v87, v85
  v_mov_b32 v85, v84
  v_xor_b32 v68, s27, v68
  v_cvt_f32_ubyte0 v86, v68
  v_fmac_f32 v85, v86, v16
  v_cvt_f32_ubyte1 v86, v68
  v_fmac_f32 v85, v86, v17
  v_cvt_f32_ubyte2 v86, v68
  v_fmac_f32 v85, v86, v18
  v_cvt_f32_ubyte3 v86, v68
  v_fmac_f32 v85, v86, v19
  v_xor_b32 v69, s27, v69
  v_cvt_f32_ubyte0 v86, v69
  v_fmac_f32 v85, v86, v20
  v_cvt_f32_ubyte1 v86, v69
  v_fmac_f32 v85, v86, v21
  v_cvt_f32_ubyte2 v86, v69
  v_fmac_f32 v85, v86, v22
  v_cvt_f32_ubyte3 v86, v69
  v_fmac_f32 v85, v86, v23
  v_xor_b32 v70, s27, v70
  v_cvt_f32_ubyte0 v86, v70
  v_fmac_f32 v85, v86, v24
  v_cvt_f32_ubyte1 v86, v70
  v_fmac_f32 v85, v86, v25
  v_cvt_f32_ubyte2 v86, v70
  v_fmac_f32 v85, v86, v26
  v_cvt_f32_ubyte3 v86, v70
  v_fmac_f32 v85, v86, v27
  v_xor_b32 v71, s27, v71
  v_cvt_f32_ubyte0 v86, v71
  v_fmac_f32 v85, v86, v28
  v_cvt_f32_ubyte1 v86, v71
  v_fmac_f32 v85, v86, v29
  v_cvt_f32_ubyte2 v86, v71
  v_fmac_f32 v85, v86, v30
  v_cvt_f32_ubyte3 v86, v71
  v_fmac_f32 v85, v86, v31
  v_xor_b32 v72, s27, v72
  v_cvt_f32_ubyte0 v86, v72
  v_fmac_f32 v85, v86, v32
  v_cvt_f32_ubyte1 v86, v72
  v_fmac_f32 v85, v86, v33
  v_cvt_f32_ubyte2 v86, v72
  v_fmac_f32 v85, v86, v34
  v_cvt_f32_ubyte3 v86, v72
  v_fmac_f32 v85, v86, v35
  v_xor_b32 v73, s27, v73
  v_cvt_f32_ubyte0 v86, v73
  v_fmac_f32 v85, v86, v36
  v_cvt_f32_ubyte1 v86, v73
  v_fmac_f32 v85, v86, v37
  v_cvt_f32_ubyte2 v86, v73
  v_fmac_f32 v85, v86, v38
  v_cvt_f32_ubyte3 v86, v73
  v_fmac_f32 v85, v86, v39
  v_xor_b32 v74, s27, v74
  v_cvt_f32_ubyte0 v86, v74
  v_fmac_f32 v85, v86, v40
  v_cvt_f32_ubyte1 v86, v74
  v_fmac_f32 v85, v86, v41
  v_cvt_f32_ubyte2 v86, v74
  v_fmac_f32 v85, v86, v42
  v_cvt_f32_ubyte3 v86, v74
  v_fmac_f32 v85, v86, v43
  v_xor_b32 v75, s27, v75
  v_cvt_f32_ubyte0 v86, v75
  v_fmac_f32 v85, v86, v44
  v_cvt_f32_ubyte1 v86, v75
  v_fmac_f32 v85, v86, v45
  v_cvt_f32_ubyte2 v86, v75
  v_fmac_f32 v85, v86, v46
  v_cvt_f32_ubyte3 v86, v75
  v_fmac_f32 v85, v86, v47
  v_cvt_f32_f16 v87, v50
  v_fmac_f32 v90, v87, v85
  v_mov_b32 v85, v84
  v_xor_b32 v76, s27, v76
  v_cvt_f32_ubyte0 v86, v76
  v_fmac_f32 v85, v86, v16
  v_cvt_f32_ubyte1 v86, v76
  v_fmac_f32 v85, v86, v17
  v_cvt_f32_ubyte2 v86, v76
  v_fmac_f32 v85, v86, v18
  v_cvt_f32_ubyte3 v86, v76
  v_fmac_f32 v85, v86, v19
  v_xor_b32 v77, s27, v77
  v_cvt_f32_ubyte0 v86, v77
  v_fmac_f32 v85, v86, v20
  v_cvt_f32_ubyte1 v86, v77
  v_fmac_f32 v85, v86, v21
  v_cvt_f32_ubyte2 v86, v77
  v_fmac_f32 v85, v86, v22
  v_cvt_f32_ubyte3 v86, v77
  v_fmac_f32 v85, v86, v23
  v_xor_b32 v78, s27, v78
  v_cvt_f32_ubyte0 v86, v78
  v_fmac_f32 v85, v86, v24
  v_cvt_f32_ubyte1 v86, v78
  v_fmac_f32 v85, v86, v25
  v_cvt_f32_ubyte2 v86, v78
  v_fmac_f32 v85, v86, v26
  v_cvt_f32_ubyte3 v86, v78
  v_fmac_f32 v85, v86, v27
  v_xor_b32 v79, s27, v79
  v_cvt_f32_ubyte0 v86, v79
  v_fmac_f32 v85, v86, v28
  v_cvt_f32_ubyte1 v86, v79
  v_fmac_f32 v85, v86, v29
  v_cvt_f32_ubyte2 v86, v79
  v_fmac_f32 v85, v86, v30
  v_cvt_f32_ubyte3 v86, v79
  v_fmac_f32 v85, v86, v31
  v_xor_b32 v80, s27, v80
  v_cvt_f32_ubyte0 v86, v80
  v_fmac_f32 v85, v86, v32
  v_cvt_f32_ubyte1 v86, v80
  v_fmac_f32 v85, v86, v33
  v_cvt_f32_ubyte2 v86, v80
  v_fmac_f32 v85, v86, v34
  v_cvt_f32_ubyte3 v86, v80
  v_fmac_f32 v85, v86, v35
  v_xor_b32 v81, s27, v81
  v_cvt_f32_ubyte0 v86, v81
  v_fmac_f32 v85, v86, v36
  v_cvt_f32_ubyte1 v86, v81
  v_fmac_f32 v85, v86, v37
  v_cvt_f32_ubyte2 v86, v81
  v_fmac_f32 v85, v86, v38
  v_cvt_f32_ubyte3 v86, v81
  v_fmac_f32 v85, v86, v39
  v_xor_b32 v82, s27, v82
  v_cvt_f32_ubyte0 v86, v82
  v_fmac_f32 v85, v86, v40
  v_cvt_f32_ubyte1 v86, v82
  v_fmac_f32 v85, v86, v41
  v_cvt_f32_ubyte2 v86, v82
  v_fmac_f32 v85, v86, v42
  v_cvt_f32_ubyte3 v86, v82
  v_fmac_f32 v85, v86, v43
  v_xor_b32 v83, s27, v83
  v_cvt_f32_ubyte0 v86, v83
  v_fmac_f32 v85, v86, v44
  v_cvt_f32_ubyte1 v86, v83
  v_fmac_f32 v85, v86, v45
  v_cvt_f32_ubyte2 v86, v83
  v_fmac_f32 v85, v86, v46
  v_cvt_f32_ubyte3 v86, v83
  v_fmac_f32 v85, v86, v47
  v_cvt_f32_f16 v87, v51
  v_fmac_f32 v91, v87, v85
  v_add_nc_u32 v2, s28, v2
  v_add_nc_u32 v3, s29, v3
  v_add_nc_u32 v4, s38, v4
  s_sub_u32 s12, s12, 1
  s_cmp_lg_u32 s12, 0
  s_cbranch_scc1 .Lloop
  s_mov_b32 exec_lo, -1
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
  s_cmp_eq_u32 s40, 0
  s_cbranch_scc1 .Lone
  s_lshl_b32 s45, s44, 4
  v_mov_b32 v86, s45
  ds_write_b128 v86, v[88:91]
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_lg_u32 s41, 0
  s_cbranch_scc1 .Lend
  s_lshl_b32 s46, 1, s40
  s_sub_u32 s46, s46, 1
.Lred:
  v_add_nc_u32 v86, 16, v86
  ds_read_b128 v[92:95], v86
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v92
  v_add_f32 v89, v89, v93
  v_add_f32 v90, v90, v94
  v_add_f32 v91, v91, v95
  s_sub_u32 s46, s46, 1
  s_cmp_lg_u32 s46, 0
  s_cbranch_scc1 .Lred
.Lone:
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
  s_cmp_gt_u32 s39, 1
  s_cbranch_scc1 .Lswiglu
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
.Lswiglu:
  s_mov_b32 s26, 0xbfb8aa3b
  v_mul_f32 v92, s26, v88
  v_exp_f32 v92, v92
  v_add_f32 v92, 1.0, v92
  v_rcp_f32 v92, v92
  v_mul_f32 v88, v88, v92
  v_mul_f32 v88, v88, v90
  v_mul_f32 v93, s26, v89
  v_exp_f32 v93, v93
  v_add_f32 v93, 1.0, v93
  v_rcp_f32 v93, v93
  v_mul_f32 v89, v89, v93
  v_mul_f32 v89, v89, v91
  global_store_dwordx2 v2, v[88:89], s[24:25]
.Lend:
  s_endpgm
