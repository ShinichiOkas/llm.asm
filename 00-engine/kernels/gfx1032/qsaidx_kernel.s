// kd: name=qsaidx karg=64 lds=1024 vgprs=16 rsrc2=RSRC2_KARG_TGIDX
// doc: Qwen4 QSA indexer input (5 groups of 128 threads). Groups 0..3: query head h:
// doc: RMSNorm (q_norm) and RoPE on dims 0..63 at pos -> q out [4][128]. Group 4: the raw
// doc: key goes to the raw cache at pos; when pos % 4 == 3 the block of cells pos-3..pos is
// doc: pooled: mean of the 4 raw keys, RMSNorm (k_norm), RoPE at pos - 3 -> pooled[pos / 4].
// doc: kernarg +0 qk in (q [4][128] | k [128] at +2048), +8 q_norm, +16 k_norm,
// doc:         +24 P (u32 pos at +4, cos/sin at +64/+192, of pos - 3 at +320/+448),
// doc:         +32 raw key ring [4][128] (cell pos at pos % 4), +40 pooled keys [max_seq / 4][128] f16,
// doc:         +48 q out [4][128], +56 f32 eps
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx8 s[12:19], s[0:1], 0x20
  v_lshlrev_b32 v1, 2, v0
  s_waitcnt lgkmcnt(0)
  s_load_dword s20, s[10:11], 0x4
  s_cmp_lt_u32 s2, 4
  s_cbranch_scc0 .Lk
  s_lshl_b32 s21, s2, 9
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  global_load_dword v2, v1, s[4:5]
  s_mov_b32 s24, s6
  s_mov_b32 s25, s7
  s_movk_i32 s26, 0x40
  s_add_u32 s28, s16, s21
  s_addc_u32 s29, s17, 0
  s_branch .Lnorm
.Lk:
  s_add_u32 s4, s4, 0x800
  s_addc_u32 s5, s5, 0
  global_load_dword v2, v1, s[4:5]
  s_waitcnt lgkmcnt(0)
  s_and_b32 s21, s20, 3
  s_lshl_b32 s21, s21, 9
  s_add_u32 s22, s12, s21
  s_addc_u32 s23, s13, 0
  s_waitcnt vmcnt(0)
  global_store_dword v1, v2, s[22:23]
  s_and_b32 s21, s20, 3
  s_cmp_eq_u32 s21, 3
  s_cbranch_scc0 .Lend
  s_sub_u32 s22, s22, 0x600
  s_subb_u32 s23, s23, 0
  global_load_dword v3, v1, s[22:23]
  global_load_dword v4, v1, s[22:23] offset:512
  global_load_dword v5, v1, s[22:23] offset:1024
  s_waitcnt vmcnt(0)
  v_add_f32 v3, v3, v4
  v_add_f32 v3, v3, v5
  v_add_f32 v2, v3, v2
  v_mul_f32 v2, 0.25, v2
  s_mov_b32 s24, s8
  s_mov_b32 s25, s9
  s_movk_i32 s26, 0x140
  s_lshr_b32 s21, s20, 2
  s_lshl_b32 s21, s21, 8
  s_add_u32 s28, s14, s21
  s_addc_u32 s29, s15, 0
.Lnorm:
  global_load_dword v3, v1, s[24:25]
  s_waitcnt vmcnt(0)
  v_mul_f32 v4, v2, v2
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
  v_lshrrev_b32 v6, 5, v0
  v_lshlrev_b32 v6, 2, v6
  ds_write_b32 v6, v4
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v6, 0
  ds_read_b128 v[8:11], v6
  s_waitcnt lgkmcnt(0)
  v_add_f32 v8, v8, v9
  v_add_f32 v8, v8, v10
  v_add_f32 v8, v8, v11
  v_mul_f32 v8, 0x3c000000, v8
  v_add_f32 v8, s18, v8
  v_rsq_f32 v8, v8
  v_mul_f32 v2, v2, v8
  v_mul_f32 v2, v2, v3
  ds_write_b32 v1, v2 offset:64
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_gt_u32 vcc_lo, 64, v0
  s_and_saveexec_b32 s30, vcc_lo
  v_xor_b32 v4, 0x80, v1
  ds_read_b32 v4, v4 offset:64
  v_and_b32 v5, 0x7c, v1
  v_add_nc_u32 v5, s26, v5
  global_load_dword v6, v5, s[10:11]
  global_load_dword v7, v5, s[10:11] offset:128
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_xor_b32 v8, 0x80000000, v7
  v_cmp_gt_u32 vcc_lo, 32, v0
  v_cndmask_b32 v7, v7, v8, vcc_lo
  v_mul_f32 v2, v2, v6
  v_fmac_f32 v2, v4, v7
  s_mov_b32 exec_lo, s30
  s_cmp_lt_u32 s2, 4
  s_cbranch_scc0 .Lstore_kp
  global_store_dword v1, v2, s[28:29]
  s_endpgm
.Lstore_kp:
  v_cvt_f16_f32 v2, v2
  v_lshrrev_b32 v1, 1, v1
  global_store_short v1, v2, s[28:29]
.Lend:
  s_endpgm
