// kd: name=moe_router_topk karg=40 lds=0 vgprs=48 rsrc2=RSRC2_KARG_TGIDX
// doc: Fused MoE router GEMV (f16 257x2048) + coalesced dwordx4 A_X -> m_hx copy +
// doc: top-8 selection + shared gate sigmoid in a single 65x128 dispatch (4 waves/WG).
// doc: - Workgroups 0..3 (128 threads each) copy A_X[0..2047] -> host hx[0..2047] via
// doc:   dwordx4 before the GEMV loop so PCIe writes overlap GEMV compute.
// doc: - All 65 workgroups (active rows r = wg*4 + wave < 257) compute rl[r] = W[r].x
// doc:   (4 iters x 512 cols, double-buffered f16 W loads with pipelined vmcnt) and
// doc:   store to rl[r] (glc).
// doc: - Lock-free atomic counter at rl + 1028; the 65th (last) workgroup resets it
// doc:   and runs fast 1-swizzle v_max_f32 top-8 softmax + sigmoid(rl[256]) on wave 0.
// doc:
// doc: kernarg: +0 W (f16[257][2048]), +8 x (f32[2048]), +16 rl (f32[257] | u32 ctr),
// doc:          +24 ids (A_IDS; A_WTS = ids + 256), +32 hx (x | ids@+8192 | wts@+8448)
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx2 s[12:13], s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s14, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s15, s2, 2
  s_add_u32 s14, s15, s14
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s2, 4
  s_cbranch_scc1 .Lnocopy
  s_lshl_b32 s15, s2, 11
  v_lshlrev_b32 v40, 4, v0
  v_add_nc_u32 v40, s15, v40
  global_load_dwordx4 v[41:44], v40, s[6:7]
  s_waitcnt vmcnt(0)
  global_store_dwordx4 v40, v[41:44], s[12:13]
.Lnocopy:
  s_cmp_ge_u32 s14, 257
  s_cbranch_scc1 .Lwg_sync
  s_lshl_b32 s15, s14, 12
  s_add_u32 s16, s4, s15
  s_addc_u32 s17, s5, 0
  v_lshlrev_b32 v2, 3, v1
  v_lshlrev_b32 v3, 4, v1
  v_mov_b32 v4, 0
  global_load_dwordx2 v[8:9], v2, s[16:17] offset:0
  global_load_dwordx2 v[10:11], v2, s[16:17] offset:256
  global_load_dwordx2 v[12:13], v2, s[16:17] offset:512
  global_load_dwordx2 v[14:15], v2, s[16:17] offset:768
  global_load_dwordx4 v[24:27], v3, s[6:7] offset:0
  global_load_dwordx4 v[28:31], v3, s[6:7] offset:512
  global_load_dwordx4 v[32:35], v3, s[6:7] offset:1024
  global_load_dwordx4 v[36:39], v3, s[6:7] offset:1536
  v_add_nc_u32 v2, 1024, v2
  global_load_dwordx2 v[16:17], v2, s[16:17] offset:0
  global_load_dwordx2 v[18:19], v2, s[16:17] offset:256
  global_load_dwordx2 v[20:21], v2, s[16:17] offset:512
  global_load_dwordx2 v[22:23], v2, s[16:17] offset:768
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16 v40, v8
  v_lshrrev_b32 v41, 16, v8
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v9
  v_lshrrev_b32 v43, 16, v9
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v24
  v_fmac_f32 v4, v41, v25
  v_fmac_f32 v4, v42, v26
  v_fmac_f32 v4, v43, v27
  v_cvt_f32_f16 v40, v10
  v_lshrrev_b32 v41, 16, v10
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v11
  v_lshrrev_b32 v43, 16, v11
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v28
  v_fmac_f32 v4, v41, v29
  v_fmac_f32 v4, v42, v30
  v_fmac_f32 v4, v43, v31
  v_cvt_f32_f16 v40, v12
  v_lshrrev_b32 v41, 16, v12
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v13
  v_lshrrev_b32 v43, 16, v13
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v32
  v_fmac_f32 v4, v41, v33
  v_fmac_f32 v4, v42, v34
  v_fmac_f32 v4, v43, v35
  v_cvt_f32_f16 v40, v14
  v_lshrrev_b32 v41, 16, v14
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v15
  v_lshrrev_b32 v43, 16, v15
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v36
  v_fmac_f32 v4, v41, v37
  v_fmac_f32 v4, v42, v38
  v_fmac_f32 v4, v43, v39
  v_add_nc_u32 v3, 2048, v3
  global_load_dwordx4 v[24:27], v3, s[6:7] offset:0
  global_load_dwordx4 v[28:31], v3, s[6:7] offset:512
  global_load_dwordx4 v[32:35], v3, s[6:7] offset:1024
  global_load_dwordx4 v[36:39], v3, s[6:7] offset:1536
  v_add_nc_u32 v2, 1024, v2
  global_load_dwordx2 v[8:9], v2, s[16:17] offset:0
  global_load_dwordx2 v[10:11], v2, s[16:17] offset:256
  global_load_dwordx2 v[12:13], v2, s[16:17] offset:512
  global_load_dwordx2 v[14:15], v2, s[16:17] offset:768
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16 v40, v16
  v_lshrrev_b32 v41, 16, v16
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v17
  v_lshrrev_b32 v43, 16, v17
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v24
  v_fmac_f32 v4, v41, v25
  v_fmac_f32 v4, v42, v26
  v_fmac_f32 v4, v43, v27
  v_cvt_f32_f16 v40, v18
  v_lshrrev_b32 v41, 16, v18
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v19
  v_lshrrev_b32 v43, 16, v19
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v28
  v_fmac_f32 v4, v41, v29
  v_fmac_f32 v4, v42, v30
  v_fmac_f32 v4, v43, v31
  v_cvt_f32_f16 v40, v20
  v_lshrrev_b32 v41, 16, v20
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v21
  v_lshrrev_b32 v43, 16, v21
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v32
  v_fmac_f32 v4, v41, v33
  v_fmac_f32 v4, v42, v34
  v_fmac_f32 v4, v43, v35
  v_cvt_f32_f16 v40, v22
  v_lshrrev_b32 v41, 16, v22
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v23
  v_lshrrev_b32 v43, 16, v23
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v36
  v_fmac_f32 v4, v41, v37
  v_fmac_f32 v4, v42, v38
  v_fmac_f32 v4, v43, v39
  v_add_nc_u32 v3, 2048, v3
  global_load_dwordx4 v[24:27], v3, s[6:7] offset:0
  global_load_dwordx4 v[28:31], v3, s[6:7] offset:512
  global_load_dwordx4 v[32:35], v3, s[6:7] offset:1024
  global_load_dwordx4 v[36:39], v3, s[6:7] offset:1536
  v_add_nc_u32 v2, 1024, v2
  global_load_dwordx2 v[16:17], v2, s[16:17] offset:0
  global_load_dwordx2 v[18:19], v2, s[16:17] offset:256
  global_load_dwordx2 v[20:21], v2, s[16:17] offset:512
  global_load_dwordx2 v[22:23], v2, s[16:17] offset:768
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16 v40, v8
  v_lshrrev_b32 v41, 16, v8
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v9
  v_lshrrev_b32 v43, 16, v9
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v24
  v_fmac_f32 v4, v41, v25
  v_fmac_f32 v4, v42, v26
  v_fmac_f32 v4, v43, v27
  v_cvt_f32_f16 v40, v10
  v_lshrrev_b32 v41, 16, v10
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v11
  v_lshrrev_b32 v43, 16, v11
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v28
  v_fmac_f32 v4, v41, v29
  v_fmac_f32 v4, v42, v30
  v_fmac_f32 v4, v43, v31
  v_cvt_f32_f16 v40, v12
  v_lshrrev_b32 v41, 16, v12
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v13
  v_lshrrev_b32 v43, 16, v13
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v32
  v_fmac_f32 v4, v41, v33
  v_fmac_f32 v4, v42, v34
  v_fmac_f32 v4, v43, v35
  v_cvt_f32_f16 v40, v14
  v_lshrrev_b32 v41, 16, v14
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v15
  v_lshrrev_b32 v43, 16, v15
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v36
  v_fmac_f32 v4, v41, v37
  v_fmac_f32 v4, v42, v38
  v_fmac_f32 v4, v43, v39
  v_add_nc_u32 v3, 2048, v3
  global_load_dwordx4 v[24:27], v3, s[6:7] offset:0
  global_load_dwordx4 v[28:31], v3, s[6:7] offset:512
  global_load_dwordx4 v[32:35], v3, s[6:7] offset:1024
  global_load_dwordx4 v[36:39], v3, s[6:7] offset:1536
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16 v40, v16
  v_lshrrev_b32 v41, 16, v16
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v17
  v_lshrrev_b32 v43, 16, v17
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v24
  v_fmac_f32 v4, v41, v25
  v_fmac_f32 v4, v42, v26
  v_fmac_f32 v4, v43, v27
  v_cvt_f32_f16 v40, v18
  v_lshrrev_b32 v41, 16, v18
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v19
  v_lshrrev_b32 v43, 16, v19
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v28
  v_fmac_f32 v4, v41, v29
  v_fmac_f32 v4, v42, v30
  v_fmac_f32 v4, v43, v31
  v_cvt_f32_f16 v40, v20
  v_lshrrev_b32 v41, 16, v20
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v21
  v_lshrrev_b32 v43, 16, v21
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v32
  v_fmac_f32 v4, v41, v33
  v_fmac_f32 v4, v42, v34
  v_fmac_f32 v4, v43, v35
  v_cvt_f32_f16 v40, v22
  v_lshrrev_b32 v41, 16, v22
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v23
  v_lshrrev_b32 v43, 16, v23
  v_cvt_f32_f16 v43, v43
  v_fmac_f32 v4, v40, v36
  v_fmac_f32 v4, v41, v37
  v_fmac_f32 v4, v42, v38
  v_fmac_f32 v4, v43, v39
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
  s_mov_b32 s20, exec_lo
  s_mov_b32 exec_lo, 1
  s_lshl_b32 s15, s14, 2
  v_mov_b32 v2, s15
  global_store_dword v2, v4, s[8:9] glc
  s_mov_b32 exec_lo, s20
.Lwg_sync:
  s_waitcnt_vscnt null, 0x0
  s_barrier
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lexit
  v_mov_b32 v2, 1028
  v_mov_b32 v3, 1
  global_atomic_add v5, v2, v3, s[8:9] glc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s21, v5
  s_cmp_eq_u32 s21, 64
  s_cbranch_scc0 .Lexit
  v_mov_b32 v3, 0
  global_store_dword v2, v3, s[8:9] glc
  s_mov_b32 exec_lo, s20
  v_lshlrev_b32 v1, 2, v0
  s_mov_b32 s33, 0xff800000
  v_mov_b32 v40, 0
  global_load_dword v41, v40, s[8:9] offset:1024 glc
  global_load_dword v3, v1, s[8:9] offset:0 glc
  global_load_dword v4, v1, s[8:9] offset:128 glc
  global_load_dword v5, v1, s[8:9] offset:256 glc
  global_load_dword v6, v1, s[8:9] offset:384 glc
  global_load_dword v7, v1, s[8:9] offset:512 glc
  global_load_dword v8, v1, s[8:9] offset:640 glc
  global_load_dword v9, v1, s[8:9] offset:768 glc
  global_load_dword v10, v1, s[8:9] offset:896 glc
  v_add_nc_u32 v11, 0, v0
  v_add_nc_u32 v12, 32, v0
  v_add_nc_u32 v13, 64, v0
  v_add_nc_u32 v14, 96, v0
  v_add_nc_u32 v15, 128, v0
  v_add_nc_u32 v16, 160, v0
  v_add_nc_u32 v17, 192, v0
  v_add_nc_u32 v18, 224, v0
  s_waitcnt vmcnt(0)
  v_mov_b32 v19, v3
  v_mov_b32 v20, v11
  v_cmp_gt_f32 vcc_lo, v4, v19
  v_cndmask_b32 v19, v19, v4, vcc_lo
  v_cndmask_b32 v20, v20, v12, vcc_lo
  v_cmp_gt_f32 vcc_lo, v5, v19
  v_cndmask_b32 v19, v19, v5, vcc_lo
  v_cndmask_b32 v20, v20, v13, vcc_lo
  v_cmp_gt_f32 vcc_lo, v6, v19
  v_cndmask_b32 v19, v19, v6, vcc_lo
  v_cndmask_b32 v20, v20, v14, vcc_lo
  v_cmp_gt_f32 vcc_lo, v7, v19
  v_cndmask_b32 v19, v19, v7, vcc_lo
  v_cndmask_b32 v20, v20, v15, vcc_lo
  v_cmp_gt_f32 vcc_lo, v8, v19
  v_cndmask_b32 v19, v19, v8, vcc_lo
  v_cndmask_b32 v20, v20, v16, vcc_lo
  v_cmp_gt_f32 vcc_lo, v9, v19
  v_cndmask_b32 v19, v19, v9, vcc_lo
  v_cndmask_b32 v20, v20, v17, vcc_lo
  v_cmp_gt_f32 vcc_lo, v10, v19
  v_cndmask_b32 v19, v19, v10, vcc_lo
  v_cndmask_b32 v20, v20, v18, vcc_lo
  v_mov_b32 v22, v19
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  v_cmp_eq_f32 s30, v22, v19
  s_bcnt1_i32_b32 s31, s30
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltie0
  s_and_saveexec_b32 s32, s30
  v_readfirstlane_b32 s31, v20
  s_mov_b32 exec_lo, s32
  v_mov_b32 v20, s31
  s_branch .Lgot0
.Ltie0:
  v_cndmask_b32 v20, -1, v20, s30
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
.Lgot0:
  v_mov_b32 v23, v19
  v_mov_b32 v31, v20
  v_cmp_eq_u32 vcc_lo, v20, v11
  v_cndmask_b32 v3, v3, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v12
  v_cndmask_b32 v4, v4, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v13
  v_cndmask_b32 v5, v5, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v14
  v_cndmask_b32 v6, v6, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v15
  v_cndmask_b32 v7, v7, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v16
  v_cndmask_b32 v8, v8, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v17
  v_cndmask_b32 v9, v9, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v18
  v_cndmask_b32 v10, v10, s33, vcc_lo
  v_mov_b32 v19, v3
  v_mov_b32 v20, v11
  v_cmp_gt_f32 vcc_lo, v4, v19
  v_cndmask_b32 v19, v19, v4, vcc_lo
  v_cndmask_b32 v20, v20, v12, vcc_lo
  v_cmp_gt_f32 vcc_lo, v5, v19
  v_cndmask_b32 v19, v19, v5, vcc_lo
  v_cndmask_b32 v20, v20, v13, vcc_lo
  v_cmp_gt_f32 vcc_lo, v6, v19
  v_cndmask_b32 v19, v19, v6, vcc_lo
  v_cndmask_b32 v20, v20, v14, vcc_lo
  v_cmp_gt_f32 vcc_lo, v7, v19
  v_cndmask_b32 v19, v19, v7, vcc_lo
  v_cndmask_b32 v20, v20, v15, vcc_lo
  v_cmp_gt_f32 vcc_lo, v8, v19
  v_cndmask_b32 v19, v19, v8, vcc_lo
  v_cndmask_b32 v20, v20, v16, vcc_lo
  v_cmp_gt_f32 vcc_lo, v9, v19
  v_cndmask_b32 v19, v19, v9, vcc_lo
  v_cndmask_b32 v20, v20, v17, vcc_lo
  v_cmp_gt_f32 vcc_lo, v10, v19
  v_cndmask_b32 v19, v19, v10, vcc_lo
  v_cndmask_b32 v20, v20, v18, vcc_lo
  v_mov_b32 v22, v19
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  v_cmp_eq_f32 s30, v22, v19
  s_bcnt1_i32_b32 s31, s30
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltie1
  s_and_saveexec_b32 s32, s30
  v_readfirstlane_b32 s31, v20
  s_mov_b32 exec_lo, s32
  v_mov_b32 v20, s31
  s_branch .Lgot1
.Ltie1:
  v_cndmask_b32 v20, -1, v20, s30
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
.Lgot1:
  v_mov_b32 v24, v19
  v_mov_b32 v32, v20
  v_cmp_eq_u32 vcc_lo, v20, v11
  v_cndmask_b32 v3, v3, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v12
  v_cndmask_b32 v4, v4, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v13
  v_cndmask_b32 v5, v5, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v14
  v_cndmask_b32 v6, v6, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v15
  v_cndmask_b32 v7, v7, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v16
  v_cndmask_b32 v8, v8, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v17
  v_cndmask_b32 v9, v9, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v18
  v_cndmask_b32 v10, v10, s33, vcc_lo
  v_mov_b32 v19, v3
  v_mov_b32 v20, v11
  v_cmp_gt_f32 vcc_lo, v4, v19
  v_cndmask_b32 v19, v19, v4, vcc_lo
  v_cndmask_b32 v20, v20, v12, vcc_lo
  v_cmp_gt_f32 vcc_lo, v5, v19
  v_cndmask_b32 v19, v19, v5, vcc_lo
  v_cndmask_b32 v20, v20, v13, vcc_lo
  v_cmp_gt_f32 vcc_lo, v6, v19
  v_cndmask_b32 v19, v19, v6, vcc_lo
  v_cndmask_b32 v20, v20, v14, vcc_lo
  v_cmp_gt_f32 vcc_lo, v7, v19
  v_cndmask_b32 v19, v19, v7, vcc_lo
  v_cndmask_b32 v20, v20, v15, vcc_lo
  v_cmp_gt_f32 vcc_lo, v8, v19
  v_cndmask_b32 v19, v19, v8, vcc_lo
  v_cndmask_b32 v20, v20, v16, vcc_lo
  v_cmp_gt_f32 vcc_lo, v9, v19
  v_cndmask_b32 v19, v19, v9, vcc_lo
  v_cndmask_b32 v20, v20, v17, vcc_lo
  v_cmp_gt_f32 vcc_lo, v10, v19
  v_cndmask_b32 v19, v19, v10, vcc_lo
  v_cndmask_b32 v20, v20, v18, vcc_lo
  v_mov_b32 v22, v19
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  v_cmp_eq_f32 s30, v22, v19
  s_bcnt1_i32_b32 s31, s30
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltie2
  s_and_saveexec_b32 s32, s30
  v_readfirstlane_b32 s31, v20
  s_mov_b32 exec_lo, s32
  v_mov_b32 v20, s31
  s_branch .Lgot2
.Ltie2:
  v_cndmask_b32 v20, -1, v20, s30
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
.Lgot2:
  v_mov_b32 v25, v19
  v_mov_b32 v33, v20
  v_cmp_eq_u32 vcc_lo, v20, v11
  v_cndmask_b32 v3, v3, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v12
  v_cndmask_b32 v4, v4, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v13
  v_cndmask_b32 v5, v5, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v14
  v_cndmask_b32 v6, v6, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v15
  v_cndmask_b32 v7, v7, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v16
  v_cndmask_b32 v8, v8, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v17
  v_cndmask_b32 v9, v9, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v18
  v_cndmask_b32 v10, v10, s33, vcc_lo
  v_mov_b32 v19, v3
  v_mov_b32 v20, v11
  v_cmp_gt_f32 vcc_lo, v4, v19
  v_cndmask_b32 v19, v19, v4, vcc_lo
  v_cndmask_b32 v20, v20, v12, vcc_lo
  v_cmp_gt_f32 vcc_lo, v5, v19
  v_cndmask_b32 v19, v19, v5, vcc_lo
  v_cndmask_b32 v20, v20, v13, vcc_lo
  v_cmp_gt_f32 vcc_lo, v6, v19
  v_cndmask_b32 v19, v19, v6, vcc_lo
  v_cndmask_b32 v20, v20, v14, vcc_lo
  v_cmp_gt_f32 vcc_lo, v7, v19
  v_cndmask_b32 v19, v19, v7, vcc_lo
  v_cndmask_b32 v20, v20, v15, vcc_lo
  v_cmp_gt_f32 vcc_lo, v8, v19
  v_cndmask_b32 v19, v19, v8, vcc_lo
  v_cndmask_b32 v20, v20, v16, vcc_lo
  v_cmp_gt_f32 vcc_lo, v9, v19
  v_cndmask_b32 v19, v19, v9, vcc_lo
  v_cndmask_b32 v20, v20, v17, vcc_lo
  v_cmp_gt_f32 vcc_lo, v10, v19
  v_cndmask_b32 v19, v19, v10, vcc_lo
  v_cndmask_b32 v20, v20, v18, vcc_lo
  v_mov_b32 v22, v19
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  v_cmp_eq_f32 s30, v22, v19
  s_bcnt1_i32_b32 s31, s30
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltie3
  s_and_saveexec_b32 s32, s30
  v_readfirstlane_b32 s31, v20
  s_mov_b32 exec_lo, s32
  v_mov_b32 v20, s31
  s_branch .Lgot3
.Ltie3:
  v_cndmask_b32 v20, -1, v20, s30
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
.Lgot3:
  v_mov_b32 v26, v19
  v_mov_b32 v34, v20
  v_cmp_eq_u32 vcc_lo, v20, v11
  v_cndmask_b32 v3, v3, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v12
  v_cndmask_b32 v4, v4, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v13
  v_cndmask_b32 v5, v5, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v14
  v_cndmask_b32 v6, v6, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v15
  v_cndmask_b32 v7, v7, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v16
  v_cndmask_b32 v8, v8, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v17
  v_cndmask_b32 v9, v9, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v18
  v_cndmask_b32 v10, v10, s33, vcc_lo
  v_mov_b32 v19, v3
  v_mov_b32 v20, v11
  v_cmp_gt_f32 vcc_lo, v4, v19
  v_cndmask_b32 v19, v19, v4, vcc_lo
  v_cndmask_b32 v20, v20, v12, vcc_lo
  v_cmp_gt_f32 vcc_lo, v5, v19
  v_cndmask_b32 v19, v19, v5, vcc_lo
  v_cndmask_b32 v20, v20, v13, vcc_lo
  v_cmp_gt_f32 vcc_lo, v6, v19
  v_cndmask_b32 v19, v19, v6, vcc_lo
  v_cndmask_b32 v20, v20, v14, vcc_lo
  v_cmp_gt_f32 vcc_lo, v7, v19
  v_cndmask_b32 v19, v19, v7, vcc_lo
  v_cndmask_b32 v20, v20, v15, vcc_lo
  v_cmp_gt_f32 vcc_lo, v8, v19
  v_cndmask_b32 v19, v19, v8, vcc_lo
  v_cndmask_b32 v20, v20, v16, vcc_lo
  v_cmp_gt_f32 vcc_lo, v9, v19
  v_cndmask_b32 v19, v19, v9, vcc_lo
  v_cndmask_b32 v20, v20, v17, vcc_lo
  v_cmp_gt_f32 vcc_lo, v10, v19
  v_cndmask_b32 v19, v19, v10, vcc_lo
  v_cndmask_b32 v20, v20, v18, vcc_lo
  v_mov_b32 v22, v19
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  v_cmp_eq_f32 s30, v22, v19
  s_bcnt1_i32_b32 s31, s30
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltie4
  s_and_saveexec_b32 s32, s30
  v_readfirstlane_b32 s31, v20
  s_mov_b32 exec_lo, s32
  v_mov_b32 v20, s31
  s_branch .Lgot4
.Ltie4:
  v_cndmask_b32 v20, -1, v20, s30
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
.Lgot4:
  v_mov_b32 v27, v19
  v_mov_b32 v35, v20
  v_cmp_eq_u32 vcc_lo, v20, v11
  v_cndmask_b32 v3, v3, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v12
  v_cndmask_b32 v4, v4, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v13
  v_cndmask_b32 v5, v5, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v14
  v_cndmask_b32 v6, v6, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v15
  v_cndmask_b32 v7, v7, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v16
  v_cndmask_b32 v8, v8, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v17
  v_cndmask_b32 v9, v9, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v18
  v_cndmask_b32 v10, v10, s33, vcc_lo
  v_mov_b32 v19, v3
  v_mov_b32 v20, v11
  v_cmp_gt_f32 vcc_lo, v4, v19
  v_cndmask_b32 v19, v19, v4, vcc_lo
  v_cndmask_b32 v20, v20, v12, vcc_lo
  v_cmp_gt_f32 vcc_lo, v5, v19
  v_cndmask_b32 v19, v19, v5, vcc_lo
  v_cndmask_b32 v20, v20, v13, vcc_lo
  v_cmp_gt_f32 vcc_lo, v6, v19
  v_cndmask_b32 v19, v19, v6, vcc_lo
  v_cndmask_b32 v20, v20, v14, vcc_lo
  v_cmp_gt_f32 vcc_lo, v7, v19
  v_cndmask_b32 v19, v19, v7, vcc_lo
  v_cndmask_b32 v20, v20, v15, vcc_lo
  v_cmp_gt_f32 vcc_lo, v8, v19
  v_cndmask_b32 v19, v19, v8, vcc_lo
  v_cndmask_b32 v20, v20, v16, vcc_lo
  v_cmp_gt_f32 vcc_lo, v9, v19
  v_cndmask_b32 v19, v19, v9, vcc_lo
  v_cndmask_b32 v20, v20, v17, vcc_lo
  v_cmp_gt_f32 vcc_lo, v10, v19
  v_cndmask_b32 v19, v19, v10, vcc_lo
  v_cndmask_b32 v20, v20, v18, vcc_lo
  v_mov_b32 v22, v19
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  v_cmp_eq_f32 s30, v22, v19
  s_bcnt1_i32_b32 s31, s30
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltie5
  s_and_saveexec_b32 s32, s30
  v_readfirstlane_b32 s31, v20
  s_mov_b32 exec_lo, s32
  v_mov_b32 v20, s31
  s_branch .Lgot5
.Ltie5:
  v_cndmask_b32 v20, -1, v20, s30
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
.Lgot5:
  v_mov_b32 v28, v19
  v_mov_b32 v36, v20
  v_cmp_eq_u32 vcc_lo, v20, v11
  v_cndmask_b32 v3, v3, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v12
  v_cndmask_b32 v4, v4, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v13
  v_cndmask_b32 v5, v5, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v14
  v_cndmask_b32 v6, v6, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v15
  v_cndmask_b32 v7, v7, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v16
  v_cndmask_b32 v8, v8, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v17
  v_cndmask_b32 v9, v9, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v18
  v_cndmask_b32 v10, v10, s33, vcc_lo
  v_mov_b32 v19, v3
  v_mov_b32 v20, v11
  v_cmp_gt_f32 vcc_lo, v4, v19
  v_cndmask_b32 v19, v19, v4, vcc_lo
  v_cndmask_b32 v20, v20, v12, vcc_lo
  v_cmp_gt_f32 vcc_lo, v5, v19
  v_cndmask_b32 v19, v19, v5, vcc_lo
  v_cndmask_b32 v20, v20, v13, vcc_lo
  v_cmp_gt_f32 vcc_lo, v6, v19
  v_cndmask_b32 v19, v19, v6, vcc_lo
  v_cndmask_b32 v20, v20, v14, vcc_lo
  v_cmp_gt_f32 vcc_lo, v7, v19
  v_cndmask_b32 v19, v19, v7, vcc_lo
  v_cndmask_b32 v20, v20, v15, vcc_lo
  v_cmp_gt_f32 vcc_lo, v8, v19
  v_cndmask_b32 v19, v19, v8, vcc_lo
  v_cndmask_b32 v20, v20, v16, vcc_lo
  v_cmp_gt_f32 vcc_lo, v9, v19
  v_cndmask_b32 v19, v19, v9, vcc_lo
  v_cndmask_b32 v20, v20, v17, vcc_lo
  v_cmp_gt_f32 vcc_lo, v10, v19
  v_cndmask_b32 v19, v19, v10, vcc_lo
  v_cndmask_b32 v20, v20, v18, vcc_lo
  v_mov_b32 v22, v19
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  v_cmp_eq_f32 s30, v22, v19
  s_bcnt1_i32_b32 s31, s30
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltie6
  s_and_saveexec_b32 s32, s30
  v_readfirstlane_b32 s31, v20
  s_mov_b32 exec_lo, s32
  v_mov_b32 v20, s31
  s_branch .Lgot6
.Ltie6:
  v_cndmask_b32 v20, -1, v20, s30
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
.Lgot6:
  v_mov_b32 v29, v19
  v_mov_b32 v37, v20
  v_cmp_eq_u32 vcc_lo, v20, v11
  v_cndmask_b32 v3, v3, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v12
  v_cndmask_b32 v4, v4, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v13
  v_cndmask_b32 v5, v5, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v14
  v_cndmask_b32 v6, v6, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v15
  v_cndmask_b32 v7, v7, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v16
  v_cndmask_b32 v8, v8, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v17
  v_cndmask_b32 v9, v9, s33, vcc_lo
  v_cmp_eq_u32 vcc_lo, v20, v18
  v_cndmask_b32 v10, v10, s33, vcc_lo
  v_mov_b32 v19, v3
  v_mov_b32 v20, v11
  v_cmp_gt_f32 vcc_lo, v4, v19
  v_cndmask_b32 v19, v19, v4, vcc_lo
  v_cndmask_b32 v20, v20, v12, vcc_lo
  v_cmp_gt_f32 vcc_lo, v5, v19
  v_cndmask_b32 v19, v19, v5, vcc_lo
  v_cndmask_b32 v20, v20, v13, vcc_lo
  v_cmp_gt_f32 vcc_lo, v6, v19
  v_cndmask_b32 v19, v19, v6, vcc_lo
  v_cndmask_b32 v20, v20, v14, vcc_lo
  v_cmp_gt_f32 vcc_lo, v7, v19
  v_cndmask_b32 v19, v19, v7, vcc_lo
  v_cndmask_b32 v20, v20, v15, vcc_lo
  v_cmp_gt_f32 vcc_lo, v8, v19
  v_cndmask_b32 v19, v19, v8, vcc_lo
  v_cndmask_b32 v20, v20, v16, vcc_lo
  v_cmp_gt_f32 vcc_lo, v9, v19
  v_cndmask_b32 v19, v19, v9, vcc_lo
  v_cndmask_b32 v20, v20, v17, vcc_lo
  v_cmp_gt_f32 vcc_lo, v10, v19
  v_cndmask_b32 v19, v19, v10, vcc_lo
  v_cndmask_b32 v20, v20, v18, vcc_lo
  v_mov_b32 v22, v19
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v19, v19, v21
  v_cmp_eq_f32 s30, v22, v19
  s_bcnt1_i32_b32 s31, s30
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltie7
  s_and_saveexec_b32 s32, s30
  v_readfirstlane_b32 s31, v20
  s_mov_b32 exec_lo, s32
  v_mov_b32 v20, s31
  s_branch .Lgot7
.Ltie7:
  v_cndmask_b32 v20, -1, v20, s30
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_min_u32 v20, v20, v21
.Lgot7:
  v_mov_b32 v30, v19
  v_mov_b32 v38, v20
  s_mov_b32 exec_lo, 1
  v_mov_b32 v10, 0
  v_mov_b32 v13, v23
  v_sub_f32 v23, v23, v13
  v_mul_f32 v23, 0x3fb8aa3b, v23
  v_exp_f32 v23, v23
  v_add_f32 v10, v10, v23
  v_sub_f32 v24, v24, v13
  v_mul_f32 v24, 0x3fb8aa3b, v24
  v_exp_f32 v24, v24
  v_add_f32 v10, v10, v24
  v_sub_f32 v25, v25, v13
  v_mul_f32 v25, 0x3fb8aa3b, v25
  v_exp_f32 v25, v25
  v_add_f32 v10, v10, v25
  v_sub_f32 v26, v26, v13
  v_mul_f32 v26, 0x3fb8aa3b, v26
  v_exp_f32 v26, v26
  v_add_f32 v10, v10, v26
  v_sub_f32 v27, v27, v13
  v_mul_f32 v27, 0x3fb8aa3b, v27
  v_exp_f32 v27, v27
  v_add_f32 v10, v10, v27
  v_sub_f32 v28, v28, v13
  v_mul_f32 v28, 0x3fb8aa3b, v28
  v_exp_f32 v28, v28
  v_add_f32 v10, v10, v28
  v_sub_f32 v29, v29, v13
  v_mul_f32 v29, 0x3fb8aa3b, v29
  v_exp_f32 v29, v29
  v_add_f32 v10, v10, v29
  v_sub_f32 v30, v30, v13
  v_mul_f32 v30, 0x3fb8aa3b, v30
  v_exp_f32 v30, v30
  v_add_f32 v10, v10, v30
  v_rcp_f32 v10, v10
  v_mul_f32 v23, v23, v10
  v_mul_f32 v24, v24, v10
  v_mul_f32 v25, v25, v10
  v_mul_f32 v26, v26, v10
  v_mul_f32 v27, v27, v10
  v_mul_f32 v28, v28, v10
  v_mul_f32 v29, v29, v10
  v_mul_f32 v30, v30, v10
  s_add_u32 s14, s10, 256
  s_addc_u32 s15, s11, 0
  s_add_u32 s16, s12, 8192
  s_addc_u32 s17, s13, 0
  s_add_u32 s18, s12, 8448
  s_addc_u32 s19, s13, 0
  v_mul_f32 v41, 0xbfb8aa3b, v41
  v_exp_f32 v41, v41
  v_add_f32 v41, 1.0, v41
  v_rcp_f32 v41, v41
  global_store_dwordx4 v40, v[31:34], s[10:11]
  global_store_dwordx4 v40, v[35:38], s[10:11] offset:16
  global_store_dwordx4 v40, v[23:26], s[14:15]
  global_store_dwordx4 v40, v[27:30], s[14:15] offset:16
  global_store_dword v40, v41, s[14:15] offset:32
  global_store_dwordx4 v40, v[31:34], s[16:17]
  global_store_dwordx4 v40, v[35:38], s[16:17] offset:16
  global_store_dwordx4 v40, v[23:26], s[18:19]
  global_store_dwordx4 v40, v[27:30], s[18:19] offset:16
  global_store_dword v40, v41, s[18:19] offset:32
.Lexit:
  s_endpgm
