// kd: name=attn karg=52 lds=0 vgprs=96 rsrc2=RSRC2_KARG_TGIDX
// Reference for attn_kernel.inc: one q head per 256-thread group; softmax(q K^T * scale) V over pos+1 rows
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dword s16, s[0:1], 0x30
  s_waitcnt lgkmcnt(0)
  s_load_dword s17, s[12:13], 0x8
  s_lshr_b32 s18, s2, s15
  s_lshl_b32 s19, s14, 9
  s_mul_i32 s18, s18, s19
  s_add_u32 s6, s6, s18
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s18
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s19, s2, 9
  s_add_u32 s4, s4, s19
  s_addc_u32 s5, s5, 0
  s_add_u32 s10, s10, s19
  s_addc_u32 s11, s11, 0
  v_lshlrev_b32 v1, 2, v0
  v_and_b32 v2, 0x1fc, v1
  global_load_dword v3, v2, s[4:5]
  s_waitcnt vmcnt(0)
  ds_write_b32 v2, v3 offset:64
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_waitcnt lgkmcnt(0)
  s_add_u32 s20, s17, 7
  s_and_b32 s20, s20, -8
  s_add_u32 s21, s20, 0xff
  s_lshr_b32 s21, s21, 8
  v_mov_b32 v4, 0xff800000
  v_mov_b32 v5, v0
.Lscore:
  v_cmp_gt_u32 vcc_lo, s20, v5
  s_and_saveexec_b32 s22, vcc_lo
  v_lshlrev_b32 v6, 9, v5
  v_mov_b32 v7, 0
  v_mov_b32 v8, 64
  s_mov_b32 s23, 4
.Lchunk:
  global_load_dwordx4 v[16:19], v6, s[6:7] offset:0
  global_load_dwordx4 v[20:23], v6, s[6:7] offset:16
  global_load_dwordx4 v[24:27], v6, s[6:7] offset:32
  global_load_dwordx4 v[28:31], v6, s[6:7] offset:48
  global_load_dwordx4 v[32:35], v6, s[6:7] offset:64
  global_load_dwordx4 v[36:39], v6, s[6:7] offset:80
  global_load_dwordx4 v[40:43], v6, s[6:7] offset:96
  global_load_dwordx4 v[44:47], v6, s[6:7] offset:112
  ds_read_b128 v[48:51], v8 offset:0
  ds_read_b128 v[52:55], v8 offset:16
  ds_read_b128 v[56:59], v8 offset:32
  ds_read_b128 v[60:63], v8 offset:48
  ds_read_b128 v[64:67], v8 offset:64
  ds_read_b128 v[68:71], v8 offset:80
  ds_read_b128 v[72:75], v8 offset:96
  ds_read_b128 v[76:79], v8 offset:112
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32 v7, v16, v48
  v_fmac_f32 v7, v17, v49
  v_fmac_f32 v7, v18, v50
  v_fmac_f32 v7, v19, v51
  v_fmac_f32 v7, v20, v52
  v_fmac_f32 v7, v21, v53
  v_fmac_f32 v7, v22, v54
  v_fmac_f32 v7, v23, v55
  v_fmac_f32 v7, v24, v56
  v_fmac_f32 v7, v25, v57
  v_fmac_f32 v7, v26, v58
  v_fmac_f32 v7, v27, v59
  v_fmac_f32 v7, v28, v60
  v_fmac_f32 v7, v29, v61
  v_fmac_f32 v7, v30, v62
  v_fmac_f32 v7, v31, v63
  v_fmac_f32 v7, v32, v64
  v_fmac_f32 v7, v33, v65
  v_fmac_f32 v7, v34, v66
  v_fmac_f32 v7, v35, v67
  v_fmac_f32 v7, v36, v68
  v_fmac_f32 v7, v37, v69
  v_fmac_f32 v7, v38, v70
  v_fmac_f32 v7, v39, v71
  v_fmac_f32 v7, v40, v72
  v_fmac_f32 v7, v41, v73
  v_fmac_f32 v7, v42, v74
  v_fmac_f32 v7, v43, v75
  v_fmac_f32 v7, v44, v76
  v_fmac_f32 v7, v45, v77
  v_fmac_f32 v7, v46, v78
  v_fmac_f32 v7, v47, v79
  v_add_nc_u32 v6, 0x80, v6
  v_add_nc_u32 v8, 0x80, v8
  s_sub_u32 s23, s23, 1
  s_cmp_lg_u32 s23, 0
  s_cbranch_scc1 .Lchunk
  v_mul_f32 v7, s16, v7
  v_cmp_gt_u32 vcc_lo, s17, v5
  v_cndmask_b32 v7, 0xff800000, v7, vcc_lo
  v_max_f32 v4, v4, v7
  v_lshlrev_b32 v9, 2, v5
  ds_write_b32 v9, v7 offset:576
  s_mov_b32 exec_lo, s22
  v_add_nc_u32 v5, 0x100, v5
  s_sub_u32 s21, s21, 1
  s_cmp_lg_u32 s21, 0
  s_cbranch_scc1 .Lscore
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v4, v4, v9
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v4, v4, v9
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v4, v4, v9
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v4, v4, v9
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v4, v4, v9
  v_lshrrev_b32 v10, 5, v0
  v_lshlrev_b32 v10, 2, v10
  ds_write_b32 v10, v4
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v11, 0
  ds_read_b128 v[12:15], v11
  ds_read_b128 v[16:19], v11 offset:16
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v13
  v_max_f32 v12, v14, v12
  v_max_f32 v12, v15, v12
  v_max_f32 v12, v16, v12
  v_max_f32 v12, v17, v12
  v_max_f32 v12, v18, v12
  v_max_f32 v12, v19, v12
  v_mov_b32 v4, 0
  v_mov_b32 v5, v0
  s_add_u32 s21, s20, 0xff
  s_lshr_b32 s21, s21, 8
.Lexp:
  v_cmp_gt_u32 vcc_lo, s20, v5
  s_and_saveexec_b32 s22, vcc_lo
  v_lshlrev_b32 v9, 2, v5
  ds_read_b32 v7, v9 offset:576
  s_waitcnt lgkmcnt(0)
  v_sub_f32 v7, v7, v12
  v_mul_f32 v7, 0x3fb8aa3b, v7
  v_exp_f32 v7, v7
  v_add_f32 v4, v4, v7
  ds_write_b32 v9, v7 offset:576
  s_mov_b32 exec_lo, s22
  v_add_nc_u32 v5, 0x100, v5
  s_sub_u32 s21, s21, 1
  s_cmp_lg_u32 s21, 0
  s_cbranch_scc1 .Lexp
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v9
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v9
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v9
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v9
  ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v9
  ds_write_b32 v10, v4 offset:32
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[12:15], v11 offset:32
  ds_read_b128 v[16:19], v11 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32 v12, v12, v13
  v_add_f32 v12, v14, v12
  v_add_f32 v12, v15, v12
  v_add_f32 v12, v16, v12
  v_add_f32 v12, v17, v12
  v_add_f32 v12, v18, v12
  v_add_f32 v12, v19, v12
  v_rcp_f32 v12, v12
  v_and_b32 v13, 0x1fc, v1
  v_lshrrev_b32 v14, 7, v0
  s_sub_u32 s24, s17, 1
  v_mov_b32 v4, 0
  s_lshr_b32 s21, s20, 3
  s_cmp_gt_u32 s21, 8
  s_cbranch_scc0 .Lpv
.Lpv32:
  v_lshlrev_b32 v20, 9, v14
  v_add_nc_u32 v20, v20, v13
  v_add_nc_u32 v20, 0x800, v20
  v_add_nc_u32 v21, 0x1000, v20
  v_add_nc_u32 v22, 0x1000, v21
  v_add_nc_u32 v23, 0x1000, v22
  v_add_nc_u32 v24, 0x1000, v23
  v_add_nc_u32 v25, 0x1000, v24
  v_add_nc_u32 v26, 0x1000, v25
  v_add_nc_u32 v27, 0x1000, v26
  v_lshlrev_b32 v28, 2, v14
  global_load_dword v32, v20, s[8:9] offset:-2048
  global_load_dword v33, v20, s[8:9] offset:-1024
  global_load_dword v34, v20, s[8:9] offset:0
  global_load_dword v35, v20, s[8:9] offset:1024
  global_load_dword v36, v21, s[8:9] offset:-2048
  global_load_dword v37, v21, s[8:9] offset:-1024
  global_load_dword v38, v21, s[8:9] offset:0
  global_load_dword v39, v21, s[8:9] offset:1024
  global_load_dword v40, v22, s[8:9] offset:-2048
  global_load_dword v41, v22, s[8:9] offset:-1024
  global_load_dword v42, v22, s[8:9] offset:0
  global_load_dword v43, v22, s[8:9] offset:1024
  global_load_dword v44, v23, s[8:9] offset:-2048
  global_load_dword v45, v23, s[8:9] offset:-1024
  global_load_dword v46, v23, s[8:9] offset:0
  global_load_dword v47, v23, s[8:9] offset:1024
  global_load_dword v48, v24, s[8:9] offset:-2048
  global_load_dword v49, v24, s[8:9] offset:-1024
  global_load_dword v50, v24, s[8:9] offset:0
  global_load_dword v51, v24, s[8:9] offset:1024
  global_load_dword v52, v25, s[8:9] offset:-2048
  global_load_dword v53, v25, s[8:9] offset:-1024
  global_load_dword v54, v25, s[8:9] offset:0
  global_load_dword v55, v25, s[8:9] offset:1024
  global_load_dword v56, v26, s[8:9] offset:-2048
  global_load_dword v57, v26, s[8:9] offset:-1024
  global_load_dword v58, v26, s[8:9] offset:0
  global_load_dword v59, v26, s[8:9] offset:1024
  global_load_dword v60, v27, s[8:9] offset:-2048
  global_load_dword v61, v27, s[8:9] offset:-1024
  global_load_dword v62, v27, s[8:9] offset:0
  global_load_dword v63, v27, s[8:9] offset:1024
  ds_read_b32 v64, v28 offset:576
  ds_read_b32 v65, v28 offset:584
  ds_read_b32 v66, v28 offset:592
  ds_read_b32 v67, v28 offset:600
  ds_read_b32 v68, v28 offset:608
  ds_read_b32 v69, v28 offset:616
  ds_read_b32 v70, v28 offset:624
  ds_read_b32 v71, v28 offset:632
  ds_read_b32 v72, v28 offset:640
  ds_read_b32 v73, v28 offset:648
  ds_read_b32 v74, v28 offset:656
  ds_read_b32 v75, v28 offset:664
  ds_read_b32 v76, v28 offset:672
  ds_read_b32 v77, v28 offset:680
  ds_read_b32 v78, v28 offset:688
  ds_read_b32 v79, v28 offset:696
  ds_read_b32 v80, v28 offset:704
  ds_read_b32 v81, v28 offset:712
  ds_read_b32 v82, v28 offset:720
  ds_read_b32 v83, v28 offset:728
  ds_read_b32 v84, v28 offset:736
  ds_read_b32 v85, v28 offset:744
  ds_read_b32 v86, v28 offset:752
  ds_read_b32 v87, v28 offset:760
  ds_read_b32 v88, v28 offset:768
  ds_read_b32 v89, v28 offset:776
  ds_read_b32 v90, v28 offset:784
  ds_read_b32 v91, v28 offset:792
  ds_read_b32 v92, v28 offset:800
  ds_read_b32 v93, v28 offset:808
  ds_read_b32 v94, v28 offset:816
  ds_read_b32 v95, v28 offset:824
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32 v4, v32, v64
  v_fmac_f32 v4, v33, v65
  v_fmac_f32 v4, v34, v66
  v_fmac_f32 v4, v35, v67
  v_fmac_f32 v4, v36, v68
  v_fmac_f32 v4, v37, v69
  v_fmac_f32 v4, v38, v70
  v_fmac_f32 v4, v39, v71
  v_fmac_f32 v4, v40, v72
  v_fmac_f32 v4, v41, v73
  v_fmac_f32 v4, v42, v74
  v_fmac_f32 v4, v43, v75
  v_fmac_f32 v4, v44, v76
  v_fmac_f32 v4, v45, v77
  v_fmac_f32 v4, v46, v78
  v_fmac_f32 v4, v47, v79
  v_fmac_f32 v4, v48, v80
  v_fmac_f32 v4, v49, v81
  v_fmac_f32 v4, v50, v82
  v_fmac_f32 v4, v51, v83
  v_fmac_f32 v4, v52, v84
  v_fmac_f32 v4, v53, v85
  v_fmac_f32 v4, v54, v86
  v_fmac_f32 v4, v55, v87
  v_fmac_f32 v4, v56, v88
  v_fmac_f32 v4, v57, v89
  v_fmac_f32 v4, v58, v90
  v_fmac_f32 v4, v59, v91
  v_fmac_f32 v4, v60, v92
  v_fmac_f32 v4, v61, v93
  v_fmac_f32 v4, v62, v94
  v_fmac_f32 v4, v63, v95
  v_add_nc_u32 v14, 64, v14
  s_sub_u32 s21, s21, 8
  s_cmp_gt_u32 s21, 8
  s_cbranch_scc1 .Lpv32
.Lpv:
  v_add_nc_u32 v20, 0, v14
  v_lshlrev_b32 v24, 2, v20
  v_min_u32 v20, s24, v20
  v_lshlrev_b32 v20, 9, v20
  v_add_nc_u32 v20, v20, v13
  v_add_nc_u32 v21, 2, v14
  v_lshlrev_b32 v25, 2, v21
  v_min_u32 v21, s24, v21
  v_lshlrev_b32 v21, 9, v21
  v_add_nc_u32 v21, v21, v13
  v_add_nc_u32 v22, 4, v14
  v_lshlrev_b32 v26, 2, v22
  v_min_u32 v22, s24, v22
  v_lshlrev_b32 v22, 9, v22
  v_add_nc_u32 v22, v22, v13
  v_add_nc_u32 v23, 6, v14
  v_lshlrev_b32 v27, 2, v23
  v_min_u32 v23, s24, v23
  v_lshlrev_b32 v23, 9, v23
  v_add_nc_u32 v23, v23, v13
  global_load_dword v28, v20, s[8:9]
  global_load_dword v29, v21, s[8:9]
  global_load_dword v30, v22, s[8:9]
  global_load_dword v31, v23, s[8:9]
  ds_read_b32 v32, v24 offset:576
  ds_read_b32 v33, v25 offset:576
  ds_read_b32 v34, v26 offset:576
  ds_read_b32 v35, v27 offset:576
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32 v4, v28, v32
  v_fmac_f32 v4, v29, v33
  v_fmac_f32 v4, v30, v34
  v_fmac_f32 v4, v31, v35
  v_add_nc_u32 v14, 8, v14
  s_sub_u32 s21, s21, 1
  s_cmp_lg_u32 s21, 0
  s_cbranch_scc1 .Lpv
  v_cmp_lt_u32 vcc_lo, 0x7f, v0
  s_and_saveexec_b32 s22, vcc_lo
  ds_write_b32 v13, v4 offset:64
  s_mov_b32 exec_lo, s22
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_gt_u32 vcc_lo, 0x80, v0
  s_and_saveexec_b32 s22, vcc_lo
  ds_read_b32 v15, v13 offset:64
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v15
  v_mul_f32 v4, v4, v12
  global_store_dword v13, v4, s[10:11]
  s_endpgm
