// kd: name=rmsnorm karg=32 lds=32 vgprs=16 rsrc2=RSRC2_KARG_TGIDX
// Reference for rmsnorm_kernel.inc: out = x * rsqrt(mean(x^2) + eps) * w; one 256-thread group
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  v_lshlrev_b32 v1, 2, v0
  v_mov_b32 v2, 0
  s_movk_i32 s13, 0x400
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s12, s10, 8
.Lsq:
  global_load_dword v3, v1, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32 v2, v3, v3
  v_add_nc_u32 v1, s13, v1
  s_sub_u32 s12, s12, 1
  s_cmp_lg_u32 s12, 0
  s_cbranch_scc1 .Lsq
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
  ds_read_b128 v[9:12], v4 offset:16
  v_cvt_f32_u32 v13, s10
  v_rcp_f32 v13, v13
  s_waitcnt lgkmcnt(0)
  v_add_f32 v5, v5, v6
  v_add_f32 v5, v7, v5
  v_add_f32 v5, v8, v5
  v_add_f32 v5, v9, v5
  v_add_f32 v5, v10, v5
  v_add_f32 v5, v11, v5
  v_add_f32 v5, v12, v5
  v_mul_f32 v5, v5, v13
  v_add_f32 v5, s11, v5
  v_rsq_f32 v5, v5
  v_lshlrev_b32 v1, 2, v0
  s_lshr_b32 s12, s10, 8
.Lout:
  global_load_dword v3, v1, s[4:5]
  global_load_dword v14, v1, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32 v3, v3, v5
  v_mul_f32 v3, v3, v14
  global_store_dword v1, v3, s[8:9]
  v_add_nc_u32 v1, s13, v1
  s_sub_u32 s12, s12, 1
  s_cmp_lg_u32 s12, 0
  s_cbranch_scc1 .Lout
  s_endpgm
