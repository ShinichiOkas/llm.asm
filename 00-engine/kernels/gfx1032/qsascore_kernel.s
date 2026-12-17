// kd: name=qsascore karg=40 lds=0 vgprs=36 rsrc2=RSRC2_KARG_TGIDX
// doc: Qwen4 QSA indexer scores, persistent 112-WG grid (896 waves), f16 pooled keys:
// doc: score[b] = sum_h max(q_h . pooled[b], 0) for b < nv = (pos + 1) / 4.
// doc: Does nothing while nv <= ntop (every block is attended).
// doc: grid 112 * 256. kernarg +0 q [4][128] f32, +8 pooled keys [][128] f16, +16 P,
// doc:         +24 scores f32 [max_seq / 4], +32 u32 ntop (blocks kept)
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dword s12, s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s13, v1
  v_and_b32 v2, 31, v0
  v_lshlrev_b32 v3, 4, v2
  v_lshlrev_b32 v24, 3, v2
  s_waitcnt lgkmcnt(0)
  s_load_dword s14, s[8:9], 0x4
  s_lshl_b32 s15, s2, 3
  s_add_u32 s15, s15, s13
  s_waitcnt lgkmcnt(0)
  s_add_u32 s14, s14, 1
  s_lshr_b32 s14, s14, 2
  s_cmp_le_u32 s14, s12
  s_cbranch_scc1 .Lend
  s_cmp_ge_u32 s15, s14
  s_cbranch_scc1 .Lend
  global_load_dwordx4 v[8:11], v3, s[4:5]
  global_load_dwordx4 v[12:15], v3, s[4:5] offset:512
  global_load_dwordx4 v[16:19], v3, s[4:5] offset:1024
  global_load_dwordx4 v[20:23], v3, s[4:5] offset:1536
  s_waitcnt vmcnt(0)
.Lblk:
  s_lshl_b32 s16, s15, 8
  s_add_u32 s20, s6, s16
  s_addc_u32 s21, s7, 0
  global_load_dwordx2 v[4:5], v24, s[20:21]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32 v7, 16, v5
  v_cvt_f32_f16 v6, v5
  v_cvt_f32_f16 v7, v7
  v_lshrrev_b32 v5, 16, v4
  v_cvt_f32_f16 v4, v4
  v_cvt_f32_f16 v5, v5
  v_mul_f32 v25, v8, v4
  v_fmac_f32 v25, v9, v5
  v_fmac_f32 v25, v10, v6
  v_fmac_f32 v25, v11, v7
  v_mul_f32 v26, v12, v4
  v_fmac_f32 v26, v13, v5
  v_fmac_f32 v26, v14, v6
  v_fmac_f32 v26, v15, v7
  v_mul_f32 v27, v16, v4
  v_fmac_f32 v27, v17, v5
  v_fmac_f32 v27, v18, v6
  v_fmac_f32 v27, v19, v7
  v_mul_f32 v28, v20, v4
  v_fmac_f32 v28, v21, v5
  v_fmac_f32 v28, v22, v6
  v_fmac_f32 v28, v23, v7
  ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v25, v25, v29
  v_add_f32 v26, v26, v30
  v_add_f32 v27, v27, v31
  v_add_f32 v28, v28, v32
  ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v25, v25, v29
  v_add_f32 v26, v26, v30
  v_add_f32 v27, v27, v31
  v_add_f32 v28, v28, v32
  ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v25, v25, v29
  v_add_f32 v26, v26, v30
  v_add_f32 v27, v27, v31
  v_add_f32 v28, v28, v32
  ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v25, v25, v29
  v_add_f32 v26, v26, v30
  v_add_f32 v27, v27, v31
  v_add_f32 v28, v28, v32
  ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v25, v25, v29
  v_add_f32 v26, v26, v30
  v_add_f32 v27, v27, v31
  v_add_f32 v28, v28, v32
  v_max_f32 v25, 0, v25
  v_max_f32 v26, 0, v26
  v_max_f32 v27, 0, v27
  v_max_f32 v28, 0, v28
  v_add_f32 v25, v25, v26
  v_add_f32 v27, v27, v28
  v_add_f32 v25, v25, v27
  v_cmp_eq_u32 vcc_lo, 0, v2
  s_and_saveexec_b32 s17, vcc_lo
  s_lshl_b32 s16, s15, 2
  v_mov_b32 v29, s16
  global_store_dword v29, v25, s[10:11]
  s_mov_b32 exec_lo, s17
  s_add_u32 s15, s15, 896
  s_cmp_lt_u32 s15, s14
  s_cbranch_scc1 .Lblk
.Lend:
  s_endpgm
