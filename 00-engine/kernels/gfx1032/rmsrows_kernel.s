// kd: name=rmsrows karg=64 lds=16 vgprs=44 rsrc2=RSRC2_KARG_TGIDX
// doc: RMSNorm of one row per 128-thread workgroup: out = x * rsqrt(mean(x^2) + eps) * w
// doc: (* sigmoid(z) when flags & 1). Row r = workgroup id; n % 128 == 0.
// doc: kernarg +0 x, +8 w, +16 out, +24 z, +32 u32 n, +36 f32 eps, +40 u32 x_stride,
// doc:         +44 u32 w_stride, +48 u32 out_stride, +52 u32 z_stride, +56 u32 flags (strides in floats)
// doc: flags & 2 (n = 2048, no gate): first x[r] += 2 sigmoid(s * c[r]) * a, stored back (the
// doc:         hyper-connection combine, as q4ew HCCOMB); then +24 a [n], +48 c [rows],
// doc:         +60 f32 s, and out_stride = x_stride
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx8 s[12:19], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_bitcmp1_b32 s18, 1
  s_cbranch_scc0 .Lnof2
  s_mov_b64 s[28:29], s[16:17]
  s_mov_b32 s16, s14
  s_mov_b32 s17, 0
.Lnof2:
  s_mul_i32 s20, s2, s14
  s_lshl_b32 s20, s20, 2
  s_add_u32 s4, s4, s20
  s_addc_u32 s5, s5, 0
  s_mul_i32 s20, s2, s15
  s_lshl_b32 s20, s20, 2
  s_add_u32 s6, s6, s20
  s_addc_u32 s7, s7, 0
  s_mul_i32 s20, s2, s16
  s_lshl_b32 s20, s20, 2
  s_add_u32 s8, s8, s20
  s_addc_u32 s9, s9, 0
  s_mul_i32 s20, s2, s17
  s_lshl_b32 s20, s20, 2
  s_add_u32 s10, s10, s20
  s_addc_u32 s11, s11, 0
  v_lshlrev_b32 v1, 2, v0
  v_mov_b32 v2, 0
  s_lshr_b32 s21, s12, 7
  s_mov_b32 s22, s21
  s_and_b32 s24, s21, 3
  s_bitcmp1_b32 s18, 1
  s_cbranch_scc1 .Lpre
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .Lsq
.Lsq4:
  global_load_dword v3, v1, s[4:5]
  global_load_dword v6, v1, s[4:5] offset:512
  global_load_dword v7, v1, s[4:5] offset:1024
  global_load_dword v8, v1, s[4:5] offset:1536
  s_waitcnt vmcnt(0)
  v_fmac_f32 v2, v3, v3
  v_fmac_f32 v2, v6, v6
  v_fmac_f32 v2, v7, v7
  v_fmac_f32 v2, v8, v8
  v_add_nc_u32 v1, 0x800, v1
  s_sub_u32 s22, s22, 4
  s_cmp_lg_u32 s22, 0
  s_cbranch_scc1 .Lsq4
  s_branch .Lsqdone
.Lsq:
  global_load_dword v3, v1, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32 v2, v3, v3
  v_add_nc_u32 v1, 0x200, v1
  s_sub_u32 s22, s22, 1
  s_cmp_lg_u32 s22, 0
  s_cbranch_scc1 .Lsq
.Lsqdone:
  ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v3
  v_lshrrev_b32 v4, 5, v0
  v_lshlrev_b32 v4, 2, v4
  ds_write_b32 v4, v2
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v4, 0
  ds_read_b128 v[5:8], v4
  v_cvt_f32_u32 v9, s12
  v_rcp_f32 v9, v9
  s_waitcnt lgkmcnt(0)
  v_add_f32 v5, v5, v6
  v_add_f32 v5, v7, v5
  v_add_f32 v5, v8, v5
  v_mul_f32 v5, v5, v9
  v_add_f32 v5, s13, v5
  v_rsq_f32 v5, v5
  v_lshlrev_b32 v1, 2, v0
  s_mov_b32 s22, s21
  s_mov_b32 s23, 0xbfb8aa3b
  s_bitcmp1_b32 s18, 1
  s_cbranch_scc1 .Lpost
  s_bitcmp1_b32 s18, 0
  s_cbranch_scc1 .Lout
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .Lout
.Lout4:
  global_load_dword v3, v1, s[4:5]
  global_load_dword v4, v1, s[4:5] offset:512
  global_load_dword v7, v1, s[4:5] offset:1024
  global_load_dword v8, v1, s[4:5] offset:1536
  global_load_dword v6, v1, s[6:7]
  global_load_dword v9, v1, s[6:7] offset:512
  global_load_dword v10, v1, s[6:7] offset:1024
  global_load_dword v11, v1, s[6:7] offset:1536
  s_waitcnt vmcnt(0)
  v_mul_f32 v3, v3, v5
  v_mul_f32 v3, v3, v6
  v_mul_f32 v4, v4, v5
  v_mul_f32 v4, v4, v9
  v_mul_f32 v7, v7, v5
  v_mul_f32 v7, v7, v10
  v_mul_f32 v8, v8, v5
  v_mul_f32 v8, v8, v11
  global_store_dword v1, v3, s[8:9]
  global_store_dword v1, v4, s[8:9] offset:512
  global_store_dword v1, v7, s[8:9] offset:1024
  global_store_dword v1, v8, s[8:9] offset:1536
  v_add_nc_u32 v1, 0x800, v1
  s_sub_u32 s22, s22, 4
  s_cmp_lg_u32 s22, 0
  s_cbranch_scc1 .Lout4
  s_endpgm
.Lout:
  global_load_dword v3, v1, s[4:5]
  global_load_dword v6, v1, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32 v3, v3, v5
  v_mul_f32 v3, v3, v6
  s_bitcmp1_b32 s18, 0
  s_cbranch_scc0 .Lnogate
  global_load_dword v7, v1, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32 v7, s23, v7
  v_exp_f32 v7, v7
  v_add_f32 v7, 1.0, v7
  v_rcp_f32 v7, v7
  v_mul_f32 v3, v3, v7
.Lnogate:
  global_store_dword v1, v3, s[8:9]
  v_add_nc_u32 v1, 0x200, v1
  s_sub_u32 s22, s22, 1
  s_cmp_lg_u32 s22, 0
  s_cbranch_scc1 .Lout
  s_endpgm
.Lpre:
  v_add_nc_u32 v6, 0x800, v1
  v_add_nc_u32 v7, 0x1000, v1
  v_add_nc_u32 v8, 0x1800, v1
  s_lshl_b32 s20, s2, 2
  s_add_u32 s28, s28, s20
  s_addc_u32 s29, s29, 0
  s_load_dword s27, s[28:29], 0x0
  global_load_dword v12, v1, s[4:5] offset:0
  global_load_dword v13, v1, s[4:5] offset:512
  global_load_dword v14, v1, s[4:5] offset:1024
  global_load_dword v15, v1, s[4:5] offset:1536
  global_load_dword v16, v6, s[4:5] offset:0
  global_load_dword v17, v6, s[4:5] offset:512
  global_load_dword v18, v6, s[4:5] offset:1024
  global_load_dword v19, v6, s[4:5] offset:1536
  global_load_dword v20, v7, s[4:5] offset:0
  global_load_dword v21, v7, s[4:5] offset:512
  global_load_dword v22, v7, s[4:5] offset:1024
  global_load_dword v23, v7, s[4:5] offset:1536
  global_load_dword v24, v8, s[4:5] offset:0
  global_load_dword v25, v8, s[4:5] offset:512
  global_load_dword v26, v8, s[4:5] offset:1024
  global_load_dword v27, v8, s[4:5] offset:1536
  global_load_dword v28, v1, s[10:11] offset:0
  global_load_dword v29, v1, s[10:11] offset:512
  global_load_dword v30, v1, s[10:11] offset:1024
  global_load_dword v31, v1, s[10:11] offset:1536
  global_load_dword v32, v6, s[10:11] offset:0
  global_load_dword v33, v6, s[10:11] offset:512
  global_load_dword v34, v6, s[10:11] offset:1024
  global_load_dword v35, v6, s[10:11] offset:1536
  global_load_dword v36, v7, s[10:11] offset:0
  global_load_dword v37, v7, s[10:11] offset:512
  global_load_dword v38, v7, s[10:11] offset:1024
  global_load_dword v39, v7, s[10:11] offset:1536
  global_load_dword v40, v8, s[10:11] offset:0
  global_load_dword v41, v8, s[10:11] offset:512
  global_load_dword v42, v8, s[10:11] offset:1024
  global_load_dword v43, v8, s[10:11] offset:1536
  s_mov_b32 s23, 0xbfb8aa3b
  s_waitcnt lgkmcnt(0)
  v_mul_f32 v9, s27, s19
  v_mul_f32 v9, s23, v9
  v_exp_f32 v9, v9
  v_add_f32 v9, 1.0, v9
  v_rcp_f32 v9, v9
  v_add_f32 v9, v9, v9
  s_waitcnt vmcnt(0)
  v_fmac_f32 v12, v9, v28
  global_store_dword v1, v12, s[4:5] offset:0
  v_fmac_f32 v13, v9, v29
  global_store_dword v1, v13, s[4:5] offset:512
  v_fmac_f32 v14, v9, v30
  global_store_dword v1, v14, s[4:5] offset:1024
  v_fmac_f32 v15, v9, v31
  global_store_dword v1, v15, s[4:5] offset:1536
  v_fmac_f32 v16, v9, v32
  global_store_dword v6, v16, s[4:5] offset:0
  v_fmac_f32 v17, v9, v33
  global_store_dword v6, v17, s[4:5] offset:512
  v_fmac_f32 v18, v9, v34
  global_store_dword v6, v18, s[4:5] offset:1024
  v_fmac_f32 v19, v9, v35
  global_store_dword v6, v19, s[4:5] offset:1536
  v_fmac_f32 v20, v9, v36
  global_store_dword v7, v20, s[4:5] offset:0
  v_fmac_f32 v21, v9, v37
  global_store_dword v7, v21, s[4:5] offset:512
  v_fmac_f32 v22, v9, v38
  global_store_dword v7, v22, s[4:5] offset:1024
  v_fmac_f32 v23, v9, v39
  global_store_dword v7, v23, s[4:5] offset:1536
  v_fmac_f32 v24, v9, v40
  global_store_dword v8, v24, s[4:5] offset:0
  v_fmac_f32 v25, v9, v41
  global_store_dword v8, v25, s[4:5] offset:512
  v_fmac_f32 v26, v9, v42
  global_store_dword v8, v26, s[4:5] offset:1024
  v_fmac_f32 v27, v9, v43
  global_store_dword v8, v27, s[4:5] offset:1536
  global_load_dword v28, v1, s[6:7] offset:0
  global_load_dword v29, v1, s[6:7] offset:512
  global_load_dword v30, v1, s[6:7] offset:1024
  global_load_dword v31, v1, s[6:7] offset:1536
  global_load_dword v32, v6, s[6:7] offset:0
  global_load_dword v33, v6, s[6:7] offset:512
  global_load_dword v34, v6, s[6:7] offset:1024
  global_load_dword v35, v6, s[6:7] offset:1536
  global_load_dword v36, v7, s[6:7] offset:0
  global_load_dword v37, v7, s[6:7] offset:512
  global_load_dword v38, v7, s[6:7] offset:1024
  global_load_dword v39, v7, s[6:7] offset:1536
  global_load_dword v40, v8, s[6:7] offset:0
  global_load_dword v41, v8, s[6:7] offset:512
  global_load_dword v42, v8, s[6:7] offset:1024
  global_load_dword v43, v8, s[6:7] offset:1536
  v_fmac_f32 v2, v12, v12
  v_fmac_f32 v2, v13, v13
  v_fmac_f32 v2, v14, v14
  v_fmac_f32 v2, v15, v15
  v_fmac_f32 v2, v16, v16
  v_fmac_f32 v2, v17, v17
  v_fmac_f32 v2, v18, v18
  v_fmac_f32 v2, v19, v19
  v_fmac_f32 v2, v20, v20
  v_fmac_f32 v2, v21, v21
  v_fmac_f32 v2, v22, v22
  v_fmac_f32 v2, v23, v23
  v_fmac_f32 v2, v24, v24
  v_fmac_f32 v2, v25, v25
  v_fmac_f32 v2, v26, v26
  v_fmac_f32 v2, v27, v27
  s_branch .Lsqdone
.Lpost:
  v_add_nc_u32 v6, 0x800, v1
  v_add_nc_u32 v7, 0x1000, v1
  v_add_nc_u32 v8, 0x1800, v1
  s_waitcnt vmcnt(0)
  v_mul_f32 v12, v12, v5
  v_mul_f32 v12, v12, v28
  global_store_dword v1, v12, s[8:9] offset:0
  v_mul_f32 v13, v13, v5
  v_mul_f32 v13, v13, v29
  global_store_dword v1, v13, s[8:9] offset:512
  v_mul_f32 v14, v14, v5
  v_mul_f32 v14, v14, v30
  global_store_dword v1, v14, s[8:9] offset:1024
  v_mul_f32 v15, v15, v5
  v_mul_f32 v15, v15, v31
  global_store_dword v1, v15, s[8:9] offset:1536
  v_mul_f32 v16, v16, v5
  v_mul_f32 v16, v16, v32
  global_store_dword v6, v16, s[8:9] offset:0
  v_mul_f32 v17, v17, v5
  v_mul_f32 v17, v17, v33
  global_store_dword v6, v17, s[8:9] offset:512
  v_mul_f32 v18, v18, v5
  v_mul_f32 v18, v18, v34
  global_store_dword v6, v18, s[8:9] offset:1024
  v_mul_f32 v19, v19, v5
  v_mul_f32 v19, v19, v35
  global_store_dword v6, v19, s[8:9] offset:1536
  v_mul_f32 v20, v20, v5
  v_mul_f32 v20, v20, v36
  global_store_dword v7, v20, s[8:9] offset:0
  v_mul_f32 v21, v21, v5
  v_mul_f32 v21, v21, v37
  global_store_dword v7, v21, s[8:9] offset:512
  v_mul_f32 v22, v22, v5
  v_mul_f32 v22, v22, v38
  global_store_dword v7, v22, s[8:9] offset:1024
  v_mul_f32 v23, v23, v5
  v_mul_f32 v23, v23, v39
  global_store_dword v7, v23, s[8:9] offset:1536
  v_mul_f32 v24, v24, v5
  v_mul_f32 v24, v24, v40
  global_store_dword v8, v24, s[8:9] offset:0
  v_mul_f32 v25, v25, v5
  v_mul_f32 v25, v25, v41
  global_store_dword v8, v25, s[8:9] offset:512
  v_mul_f32 v26, v26, v5
  v_mul_f32 v26, v26, v42
  global_store_dword v8, v26, s[8:9] offset:1024
  v_mul_f32 v27, v27, v5
  v_mul_f32 v27, v27, v43
  global_store_dword v8, v27, s[8:9] offset:1536
  s_endpgm
