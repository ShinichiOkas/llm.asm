// kd: name=attn256 karg=64 lds=9536 vgprs=40 rsrc2=RSRC2_KARG_TGIDX
// doc: Qwen4 QSA attention for one decode token: one q head (head_dim 256) per 256-thread
// doc: group, kv head = h / 8, softmax(q K^T * scale) V over the cells of the list (count
// doc: <= 2051 at +0, cell indices follow: qsasel), then * sigmoid(gate), gate = qg[h*512 + 256 + t].
// doc: kernarg +0 q [16][256], +8 K cache, +16 V cache ([kvh][max_seq][256]), +24 out [16][256],
// doc:         +32 P, +40 u32 max_seq, +44 f32 scale, +48 qg, +56 cell list
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dwordx4 s[16:19], s[0:1], 0x30
  v_lshlrev_b32 v1, 2, v0
  v_lshrrev_b32 v2, 5, v0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s28, s18
  s_mov_b32 s29, s19
  v_readfirstlane_b32 s18, v2
  v_and_b32 v2, 31, v0
  s_load_dword s19, s[28:29], 0x0
  s_lshr_b32 s20, s2, 3
  s_mul_i32 s20, s20, s14
  s_lshl_b32 s20, s20, 10
  s_add_u32 s6, s6, s20
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s20
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s21, s2, 10
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  global_load_dword v3, v1, s[4:5]
  s_waitcnt vmcnt(0)
  ds_write_b32 v1, v3
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_lshlrev_b32 v4, 5, v2
  ds_read_b128 v[20:23], v4
  ds_read_b128 v[24:27], v4 offset:16
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s22, s18
.Lscore:
  s_cmp_ge_u32 s22, s19
  s_cbranch_scc1 .Lscored
  s_lshl_b32 s23, s22, 2
  s_add_u32 s23, s23, 4
  s_load_dword s23, s[28:29], s23
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s23, s23, 10
  v_add_nc_u32 v5, s23, v4
  global_load_dwordx4 v[8:11], v5, s[6:7]
  global_load_dwordx4 v[12:15], v5, s[6:7] offset:16
  s_waitcnt vmcnt(0)
  v_mul_f32 v6, v8, v20
  v_fmac_f32 v6, v9, v21
  v_fmac_f32 v6, v10, v22
  v_fmac_f32 v6, v11, v23
  v_fmac_f32 v6, v12, v24
  v_fmac_f32 v6, v13, v25
  v_fmac_f32 v6, v14, v26
  v_fmac_f32 v6, v15, v27
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  v_mul_f32 v6, s15, v6
  s_lshl_b32 s23, s22, 2
  v_mov_b32 v7, s23
  ds_write_b32 v7, v6 offset:1024
  s_add_u32 s22, s22, 8
  s_branch .Lscore
.Lscored:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v6, 0xff800000
  v_mov_b32 v5, v0
.Lmax:
  v_cmp_gt_u32 vcc_lo, s19, v5
  s_and_saveexec_b32 s24, vcc_lo
  v_lshlrev_b32 v7, 2, v5
  ds_read_b32 v8, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v8
  s_mov_b32 exec_lo, s24
  v_add_nc_u32 v5, 0x100, v5
  v_cmp_gt_u32 vcc_lo, s19, v5
  s_cbranch_vccnz .Lmax
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  v_lshlrev_b32 v9, 2, v2
  v_lshlrev_b32 v10, 2, v0
  v_lshrrev_b32 v10, 7, v10
  v_lshlrev_b32 v10, 2, v10
  ds_write_b32 v10, v6 offset:9472
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v11, 0
  ds_read_b128 v[12:15], v11 offset:9472
  ds_read_b128 v[16:19], v11 offset:9488
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v13
  v_max_f32 v12, v14, v12
  v_max_f32 v12, v15, v12
  v_max_f32 v12, v16, v12
  v_max_f32 v12, v17, v12
  v_max_f32 v12, v18, v12
  v_max_f32 v12, v19, v12
  s_barrier
  v_mov_b32 v6, 0
  v_mov_b32 v5, v0
.Lexp:
  v_cmp_gt_u32 vcc_lo, s19, v5
  s_and_saveexec_b32 s24, vcc_lo
  v_lshlrev_b32 v7, 2, v5
  ds_read_b32 v8, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  v_sub_f32 v8, v8, v12
  v_mul_f32 v8, 0x3fb8aa3b, v8
  v_exp_f32 v8, v8
  v_add_f32 v6, v6, v8
  ds_write_b32 v7, v8 offset:1024
  s_mov_b32 exec_lo, s24
  v_add_nc_u32 v5, 0x100, v5
  v_cmp_gt_u32 vcc_lo, s19, v5
  s_cbranch_vccnz .Lexp
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_write_b32 v10, v6 offset:9504
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[12:15], v11 offset:9504
  ds_read_b128 v[16:19], v11 offset:9520
  s_waitcnt lgkmcnt(0)
  v_add_f32 v12, v12, v13
  v_add_f32 v12, v14, v12
  v_add_f32 v12, v15, v12
  v_add_f32 v12, v16, v12
  v_add_f32 v12, v17, v12
  v_add_f32 v12, v18, v12
  v_add_f32 v12, v19, v12
  v_rcp_f32 v12, v12
  v_mov_b32 v6, 0
  v_mov_b32 v5, v1
  s_mov_b32 s22, 0
  s_movk_i32 s23, 0x400
.Lpv:
  s_lshl_b32 s25, s22, 2
  s_add_u32 s26, s25, 4
  s_load_dword s26, s[28:29], s26
  v_mov_b32 v7, s25
  ds_read_b32 v8, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s26, s26, 10
  v_add_nc_u32 v5, s26, v1
  global_load_dword v13, v5, s[8:9]
  s_waitcnt vmcnt(0)
  v_fmac_f32 v6, v8, v13
  s_add_u32 s22, s22, 1
  s_cmp_lt_u32 s22, s19
  s_cbranch_scc1 .Lpv
  v_mul_f32 v6, v6, v12
  s_lshl_b32 s25, s2, 11
  s_add_u32 s16, s16, s25
  s_addc_u32 s17, s17, 0
  v_add_nc_u32 v5, 0x400, v1
  global_load_dword v13, v5, s[16:17]
  s_waitcnt vmcnt(0)
  v_mul_f32 v13, 0xbfb8aa3b, v13
  v_exp_f32 v13, v13
  v_add_f32 v13, 1.0, v13
  v_rcp_f32 v13, v13
  v_mul_f32 v6, v6, v13
  global_store_dword v1, v6, s[10:11]
  s_endpgm
