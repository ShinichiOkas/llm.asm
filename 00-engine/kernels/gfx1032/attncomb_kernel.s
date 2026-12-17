// kd: name=attncomb karg=32 lds=0 vgprs=48 rsrc2=RSRC2_KARG_TGIDX
// doc: see attn256s_kernel.s (tools/gen_attn.py)
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  v_lshlrev_b32 v1, 2, v0
  v_and_b32 v2, 31, v0
  s_waitcnt lgkmcnt(0)
  s_load_dword s19, s[10:11], 0x0
  s_mul_i32 s20, s2, 17680
  s_add_u32 s4, s4, s20
  s_addc_u32 s5, s5, 0
  s_lshl_b32 s21, s2, 10
  s_add_u32 s6, s6, s21
  s_addc_u32 s7, s7, 0
  s_lshl_b32 s21, s2, 11
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
  v_add_nc_u32 v5, 0x400, v1
  global_load_dword v40, v5, s[8:9]
  s_waitcnt lgkmcnt(0)
  s_add_u32 s19, s19, 127
  s_lshr_b32 s19, s19, 7
  v_mov_b32 v10, 0xf149f2ca
  v_mov_b32 v11, 0
  v_cmp_gt_u32 vcc_lo, s19, v2
  s_and_saveexec_b32 s24, vcc_lo
  v_mul_u32_u24 v3, 1040, v2
  global_load_dwordx2 v[10:11], v3, s[4:5] offset:1024
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s24
  v_mov_b32 v12, v10
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v7
  v_sub_f32 v13, v10, v12
  v_mul_f32 v13, 0x3fb8aa3b, v13
  v_exp_f32 v13, v13
  v_mul_f32 v14, v13, v11
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v14, v14, v7
  v_mov_b32 v3, v1
  s_cmp_le_u32 s19, 0
  s_cbranch_scc1 .Lw
  global_load_dword v20, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 1
  s_cbranch_scc1 .Lw
  global_load_dword v21, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 2
  s_cbranch_scc1 .Lw
  global_load_dword v22, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 3
  s_cbranch_scc1 .Lw
  global_load_dword v23, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 4
  s_cbranch_scc1 .Lw
  global_load_dword v24, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 5
  s_cbranch_scc1 .Lw
  global_load_dword v25, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 6
  s_cbranch_scc1 .Lw
  global_load_dword v26, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 7
  s_cbranch_scc1 .Lw
  global_load_dword v27, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 8
  s_cbranch_scc1 .Lw
  global_load_dword v28, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 9
  s_cbranch_scc1 .Lw
  global_load_dword v29, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 10
  s_cbranch_scc1 .Lw
  global_load_dword v30, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 11
  s_cbranch_scc1 .Lw
  global_load_dword v31, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 12
  s_cbranch_scc1 .Lw
  global_load_dword v32, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 13
  s_cbranch_scc1 .Lw
  global_load_dword v33, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 14
  s_cbranch_scc1 .Lw
  global_load_dword v34, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 15
  s_cbranch_scc1 .Lw
  global_load_dword v35, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
  s_cmp_le_u32 s19, 16
  s_cbranch_scc1 .Lw
  global_load_dword v36, v3, s[4:5]
  v_add_nc_u32 v3, 1040, v3
.Lw:
  s_waitcnt vmcnt(0)
  v_mov_b32 v6, 0
  s_cmp_le_u32 s19, 0
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 0
  v_fmac_f32 v6, s30, v20
  s_cmp_le_u32 s19, 1
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 1
  v_fmac_f32 v6, s30, v21
  s_cmp_le_u32 s19, 2
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 2
  v_fmac_f32 v6, s30, v22
  s_cmp_le_u32 s19, 3
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 3
  v_fmac_f32 v6, s30, v23
  s_cmp_le_u32 s19, 4
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 4
  v_fmac_f32 v6, s30, v24
  s_cmp_le_u32 s19, 5
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 5
  v_fmac_f32 v6, s30, v25
  s_cmp_le_u32 s19, 6
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 6
  v_fmac_f32 v6, s30, v26
  s_cmp_le_u32 s19, 7
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 7
  v_fmac_f32 v6, s30, v27
  s_cmp_le_u32 s19, 8
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 8
  v_fmac_f32 v6, s30, v28
  s_cmp_le_u32 s19, 9
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 9
  v_fmac_f32 v6, s30, v29
  s_cmp_le_u32 s19, 10
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 10
  v_fmac_f32 v6, s30, v30
  s_cmp_le_u32 s19, 11
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 11
  v_fmac_f32 v6, s30, v31
  s_cmp_le_u32 s19, 12
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 12
  v_fmac_f32 v6, s30, v32
  s_cmp_le_u32 s19, 13
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 13
  v_fmac_f32 v6, s30, v33
  s_cmp_le_u32 s19, 14
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 14
  v_fmac_f32 v6, s30, v34
  s_cmp_le_u32 s19, 15
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 15
  v_fmac_f32 v6, s30, v35
  s_cmp_le_u32 s19, 16
  s_cbranch_scc1 .Ld
  v_readlane_b32 s30, v13, 16
  v_fmac_f32 v6, s30, v36
.Ld:
  v_rcp_f32 v14, v14
  v_mul_f32 v6, v6, v14
  v_mul_f32 v40, 0xbfb8aa3b, v40
  v_exp_f32 v40, v40
  v_add_f32 v40, 1.0, v40
  v_rcp_f32 v40, v40
  v_mul_f32 v6, v6, v40
  global_store_dword v1, v6, s[6:7]
  s_endpgm
