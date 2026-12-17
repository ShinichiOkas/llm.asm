// kd: name=plegate karg=32 lds=32 vgprs=24 rsrc2=RSRC2_KARG_TGIDX
// doc: Qwen4 PLE gate, one 256-thread group per hyper-connection stream s (grid 4 * 256):
// doc: sc = (key[s] . query[s]) / sqrt(2048); g = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6)));
// doc: gated[s*2048 + i] = val[i] * g. n_embd = 2048.
// doc: kernarg +0 key (normed) [4][2048], +8 query (normed) [4][2048], +16 val [2048], +24 gated out
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  v_lshlrev_b32 v1, 2, v0
  s_lshl_b32 s12, s2, 13
  s_waitcnt lgkmcnt(0)
  s_add_u32 s4, s4, s12
  s_addc_u32 s5, s5, 0
  s_add_u32 s6, s6, s12
  s_addc_u32 s7, s7, 0
  s_add_u32 s10, s10, s12
  s_addc_u32 s11, s11, 0
  v_mov_b32 v2, 0
  v_mov_b32 v3, v1
  s_mov_b32 s13, 8
.Ldot:
  global_load_dword v4, v3, s[4:5]
  global_load_dword v5, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_fmac_f32 v2, v4, v5
  v_add_nc_u32 v3, 0x400, v3
  s_sub_u32 s13, s13, 1
  s_cmp_lg_u32 s13, 0
  s_cbranch_scc1 .Ldot
  ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v2, v2, v4
  v_lshrrev_b32 v4, 5, v0
  v_lshlrev_b32 v4, 2, v4
  ds_write_b32 v4, v2
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v4, 0
  ds_read_b128 v[8:11], v4
  ds_read_b128 v[12:15], v4 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32 v8, v8, v9
  v_add_f32 v8, v10, v8
  v_add_f32 v8, v11, v8
  v_add_f32 v8, v12, v8
  v_add_f32 v8, v13, v8
  v_add_f32 v8, v14, v8
  v_add_f32 v8, v15, v8
  v_mul_f32 v8, 0x3cb504f3, v8
  v_and_b32 v9, 0x7fffffff, v8
  v_max_f32 v9, 0x358637bd, v9
  v_sqrt_f32 v9, v9
  v_xor_b32 v10, 0x80000000, v9
  v_cmp_gt_f32 vcc_lo, 0, v8
  v_cndmask_b32 v9, v9, v10, vcc_lo
  v_cmp_eq_f32 vcc_lo, 0, v8
  v_cndmask_b32 v9, v9, 0, vcc_lo
  v_mul_f32 v9, 0xbfb8aa3b, v9
  v_exp_f32 v9, v9
  v_add_f32 v9, 1.0, v9
  v_rcp_f32 v9, v9
  v_mov_b32 v3, v1
  s_mov_b32 s13, 8
.Lout:
  global_load_dword v4, v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_mul_f32 v4, v4, v9
  global_store_dword v3, v4, s[10:11]
  v_add_nc_u32 v3, 0x400, v3
  s_sub_u32 s13, s13, 1
  s_cmp_lg_u32 s13, 0
  s_cbranch_scc1 .Lout
  s_endpgm
