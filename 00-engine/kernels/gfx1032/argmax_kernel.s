// kd: name=argmax karg=40 lds=64 vgprs=28 rsrc2=RSRC2_KARG_TGIDX
// Reference for argmax_kernel.inc: per-group (value, index) max with lowest-index ties
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx2 s[12:13], s[0:1], 0x20
  s_lshl_b32 s14, s2, 8
  v_add_nc_u32 v1, s14, v0
  v_mov_b32 v2, 0xff800000
  v_mov_b32 v3, 0
  s_waitcnt lgkmcnt(0)
  s_cmp_lg_u64 s[6:7], 0
  s_cselect_b32 s16, 1, 0
.Lscan:
  v_cmp_gt_u32 vcc_lo, s12, v1
  s_and_saveexec_b32 s17, vcc_lo
  v_lshlrev_b32 v5, 2, v1
  global_load_dword v6, v5, s[4:5]
  v_mov_b32 v7, v1
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc1 .Lnoidx
  global_load_dword v7, v5, s[6:7]
.Lnoidx:
  s_waitcnt vmcnt(0)
  v_cmp_gt_f32 vcc_lo, v6, v2
  v_cndmask_b32 v2, v2, v6, vcc_lo
  v_cndmask_b32 v3, v3, v7, vcc_lo
  s_mov_b32 exec_lo, s17
  v_add_nc_u32 v1, s13, v1
  v_cmp_gt_u32 vcc_lo, s12, v1
  s_cbranch_vccnz .Lscan
  ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32 vcc_lo, v8, v2
  v_cmp_lt_u32_e64 s18, v9, v3
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v8, v2
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v2, v2, v8, vcc_lo
  v_cndmask_b32 v3, v3, v9, vcc_lo
  ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32 vcc_lo, v8, v2
  v_cmp_lt_u32_e64 s18, v9, v3
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v8, v2
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v2, v2, v8, vcc_lo
  v_cndmask_b32 v3, v3, v9, vcc_lo
  ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32 vcc_lo, v8, v2
  v_cmp_lt_u32_e64 s18, v9, v3
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v8, v2
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v2, v2, v8, vcc_lo
  v_cndmask_b32 v3, v3, v9, vcc_lo
  ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32 vcc_lo, v8, v2
  v_cmp_lt_u32_e64 s18, v9, v3
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v8, v2
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v2, v2, v8, vcc_lo
  v_cndmask_b32 v3, v3, v9, vcc_lo
  ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32 vcc_lo, v8, v2
  v_cmp_lt_u32_e64 s18, v9, v3
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v8, v2
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v2, v2, v8, vcc_lo
  v_cndmask_b32 v3, v3, v9, vcc_lo
  v_lshrrev_b32 v10, 5, v0
  v_lshlrev_b32 v10, 3, v10
  ds_write_b64 v10, v[2:3]
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v11, 0
  ds_read_b128 v[12:15], v11
  ds_read_b128 v[16:19], v11 offset:16
  ds_read_b128 v[20:23], v11 offset:32
  ds_read_b128 v[24:27], v11 offset:48
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32 vcc_lo, v14, v12
  v_cmp_lt_u32_e64 s18, v15, v13
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v14, v12
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v12, v12, v14, vcc_lo
  v_cndmask_b32 v13, v13, v15, vcc_lo
  v_cmp_eq_f32 vcc_lo, v16, v12
  v_cmp_lt_u32_e64 s18, v17, v13
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v16, v12
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v12, v12, v16, vcc_lo
  v_cndmask_b32 v13, v13, v17, vcc_lo
  v_cmp_eq_f32 vcc_lo, v18, v12
  v_cmp_lt_u32_e64 s18, v19, v13
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v18, v12
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v12, v12, v18, vcc_lo
  v_cndmask_b32 v13, v13, v19, vcc_lo
  v_cmp_eq_f32 vcc_lo, v20, v12
  v_cmp_lt_u32_e64 s18, v21, v13
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v20, v12
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v12, v12, v20, vcc_lo
  v_cndmask_b32 v13, v13, v21, vcc_lo
  v_cmp_eq_f32 vcc_lo, v22, v12
  v_cmp_lt_u32_e64 s18, v23, v13
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v22, v12
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v12, v12, v22, vcc_lo
  v_cndmask_b32 v13, v13, v23, vcc_lo
  v_cmp_eq_f32 vcc_lo, v24, v12
  v_cmp_lt_u32_e64 s18, v25, v13
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v24, v12
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v12, v12, v24, vcc_lo
  v_cndmask_b32 v13, v13, v25, vcc_lo
  v_cmp_eq_f32 vcc_lo, v26, v12
  v_cmp_lt_u32_e64 s18, v27, v13
  s_and_b32 s18, vcc_lo, s18
  v_cmp_gt_f32 vcc_lo, v26, v12
  s_or_b32 vcc_lo, vcc_lo, s18
  v_cndmask_b32 v12, v12, v26, vcc_lo
  v_cndmask_b32 v13, v13, v27, vcc_lo
  s_mov_b32 exec_lo, 1
  s_lshl_b32 s19, s2, 2
  v_mov_b32 v1, s19
  global_store_dword v1, v12, s[8:9]
  global_store_dword v1, v13, s[10:11]
  s_endpgm
