// kd: name=gemv_f16 karg=36 lds=0 vgprs=36 rsrc2=RSRC2_KARG_TGIDX
// doc: y[r] (+)= W[r] . x with f16 row-major W [N][K]; one wave per row, 8 rows per
// doc: 256-thread workgroup (grid ceil(N/8)*256). K % 128 == 0, any N.
// doc: kernarg +0 W, +8 x, +16 y, +24 u32 N, +28 u32 K, +32 u32 acc
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_load_dwordx2 s[10:11], s[0:1], 0x18
  s_load_dword s12, s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s13, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s14, s2, 3
  s_add_u32 s13, s14, s13
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s13, s10
  s_cbranch_scc1 .Lend
  s_mul_i32 s14, s13, s11
  s_lshl_b32 s14, s14, 1
  s_add_u32 s4, s4, s14
  s_addc_u32 s5, s5, 0
  v_lshlrev_b32 v2, 3, v1
  v_lshlrev_b32 v3, 4, v1
  v_mov_b32 v4, 0
  s_lshr_b32 s15, s11, 7
  s_movk_i32 s16, 256
  s_movk_i32 s17, 1024
  s_movk_i32 s18, 2048
  s_cmp_lt_u32 s15, 4
  s_cbranch_scc1 .Ltail
.Lloop4:
  global_load_dwordx2 v[8:9], v2, s[4:5] offset:0
  global_load_dwordx2 v[10:11], v2, s[4:5] offset:256
  global_load_dwordx2 v[12:13], v2, s[4:5] offset:512
  global_load_dwordx2 v[14:15], v2, s[4:5] offset:768
  global_load_dwordx4 v[16:19], v3, s[6:7] offset:0
  global_load_dwordx4 v[20:23], v3, s[6:7] offset:512
  global_load_dwordx4 v[24:27], v3, s[6:7] offset:1024
  global_load_dwordx4 v[28:31], v3, s[6:7] offset:1536
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16 v32, v8
  v_lshrrev_b32 v8, 16, v8
  v_cvt_f32_f16 v33, v8
  v_cvt_f32_f16 v34, v9
  v_lshrrev_b32 v9, 16, v9
  v_cvt_f32_f16 v35, v9
  v_fmac_f32 v4, v32, v16
  v_fmac_f32 v4, v33, v17
  v_fmac_f32 v4, v34, v18
  v_fmac_f32 v4, v35, v19
  v_cvt_f32_f16 v32, v10
  v_lshrrev_b32 v10, 16, v10
  v_cvt_f32_f16 v33, v10
  v_cvt_f32_f16 v34, v11
  v_lshrrev_b32 v11, 16, v11
  v_cvt_f32_f16 v35, v11
  v_fmac_f32 v4, v32, v20
  v_fmac_f32 v4, v33, v21
  v_fmac_f32 v4, v34, v22
  v_fmac_f32 v4, v35, v23
  v_cvt_f32_f16 v32, v12
  v_lshrrev_b32 v12, 16, v12
  v_cvt_f32_f16 v33, v12
  v_cvt_f32_f16 v34, v13
  v_lshrrev_b32 v13, 16, v13
  v_cvt_f32_f16 v35, v13
  v_fmac_f32 v4, v32, v24
  v_fmac_f32 v4, v33, v25
  v_fmac_f32 v4, v34, v26
  v_fmac_f32 v4, v35, v27
  v_cvt_f32_f16 v32, v14
  v_lshrrev_b32 v14, 16, v14
  v_cvt_f32_f16 v33, v14
  v_cvt_f32_f16 v34, v15
  v_lshrrev_b32 v15, 16, v15
  v_cvt_f32_f16 v35, v15
  v_fmac_f32 v4, v32, v28
  v_fmac_f32 v4, v33, v29
  v_fmac_f32 v4, v34, v30
  v_fmac_f32 v4, v35, v31
  v_add_nc_u32 v2, s17, v2
  v_add_nc_u32 v3, s18, v3
  s_sub_u32 s15, s15, 4
  s_cmp_ge_u32 s15, 4
  s_cbranch_scc1 .Lloop4
.Ltail:
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc1 .Lred
.Lloop:
  global_load_dwordx2 v[12:13], v2, s[4:5]
  global_load_dwordx4 v[16:19], v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16 v8, v12
  v_lshrrev_b32 v12, 16, v12
  v_cvt_f32_f16 v9, v12
  v_cvt_f32_f16 v10, v13
  v_lshrrev_b32 v13, 16, v13
  v_cvt_f32_f16 v11, v13
  v_fmac_f32 v4, v8, v16
  v_fmac_f32 v4, v9, v17
  v_fmac_f32 v4, v10, v18
  v_fmac_f32 v4, v11, v19
  v_add_nc_u32 v2, s16, v2
  v_add_nc_u32 v3, 0x200, v3
  s_sub_u32 s15, s15, 1
  s_cmp_lg_u32 s15, 0
  s_cbranch_scc1 .Lloop
.Lred:
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  s_mov_b32 exec_lo, 1
  s_lshl_b32 s14, s13, 2
  v_mov_b32 v2, s14
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Lstore
  global_load_dword v5, v2, s[8:9]
  s_waitcnt vmcnt(0)
  v_add_f32 v4, v4, v5
.Lstore:
  global_store_dword v2, v4, s[8:9]
.Lend:
  s_endpgm
