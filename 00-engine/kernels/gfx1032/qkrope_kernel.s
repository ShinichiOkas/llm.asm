// kd: name=qkrope karg=64 lds=528 vgprs=16 rsrc2=RSRC2_KARG_TGIDX
// Reference for qkrope_kernel.inc: per-head RMSNorm + NeoX RoPE on q/k, k and v rows to the KV cache
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx8 s[12:19], s[0:1], 0x20
  v_lshlrev_b32 v1, 2, v0
  s_lshl_b32 s21, s2, 9
  s_waitcnt lgkmcnt(0)
  s_load_dword s20, s[10:11], 0x4
  s_add_u32 s22, s4, s21
  s_addc_u32 s23, s5, 0
  global_load_dword v2, v1, s[22:23]
  s_lshl_b32 s25, s19, 9
  s_add_u32 s26, s16, s17
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s24, s20, 9
  s_cmp_lt_u32 s2, s26
  s_cbranch_scc1 .Lnorm
  s_sub_u32 s27, s2, s26
  s_mul_i32 s27, s27, s25
  s_add_u32 s27, s27, s24
  s_add_u32 s28, s14, s27
  s_addc_u32 s29, s15, 0
  s_waitcnt vmcnt(0)
  global_store_dword v1, v2, s[28:29]
  s_endpgm
.Lnorm:
  s_cmp_lt_u32 s2, s16
  s_cselect_b64 s[28:29], s[6:7], s[8:9]
  global_load_dword v3, v1, s[28:29]
  v_and_b32 v4, 63, v0
  v_lshlrev_b32 v4, 2, v4
  global_load_dword v5, v4, s[10:11] offset:64
  global_load_dword v6, v4, s[10:11] offset:320
  s_waitcnt vmcnt(0)
  v_mul_f32 v7, v2, v2
  ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v7, v7, v8
  v_lshrrev_b32 v8, 5, v0
  v_lshlrev_b32 v8, 2, v8
  ds_write_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v9, 0
  ds_read_b128 v[10:13], v9
  s_waitcnt lgkmcnt(0)
  v_add_f32 v10, v10, v11
  v_add_f32 v10, v12, v10
  v_add_f32 v10, v13, v10
  v_mul_f32 v10, 0x3c000000, v10
  v_add_f32 v10, s18, v10
  v_rsq_f32 v10, v10
  v_mul_f32 v2, v2, v10
  v_mul_f32 v2, v2, v3
  ds_write_b32 v1, v2 offset:16
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_xor_b32 v11, 0x100, v1
  ds_read_b32 v12, v11 offset:16
  v_lshrrev_b32 v13, 6, v0
  v_xor_b32 v13, 1, v13
  v_lshlrev_b32 v13, 31, v13
  v_xor_b32 v6, v13, v6
  s_waitcnt lgkmcnt(0)
  v_mul_f32 v2, v2, v5
  v_fmac_f32 v2, v12, v6
  s_cmp_lt_u32 s2, s16
  s_cbranch_scc0 .Lk
  global_store_dword v1, v2, s[22:23]
  s_endpgm
.Lk:
  s_sub_u32 s27, s2, s16
  s_mul_i32 s27, s27, s25
  s_add_u32 s27, s27, s24
  s_add_u32 s28, s12, s27
  s_addc_u32 s29, s13, 0
  global_store_dword v1, v2, s[28:29]
  s_endpgm
