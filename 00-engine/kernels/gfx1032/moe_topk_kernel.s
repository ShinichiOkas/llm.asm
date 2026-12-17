// kd: name=moe_topk karg=40 lds=0 vgprs=40 rsrc2=RSRC2_KARG_TGIDX
// doc: One wave (32 work-items, no LDS, no barriers). Lane l holds experts l + 32 j.
// doc: logits[0..255] are the router outputs, logits[256] the shared-expert gate.
// doc: Picks the 8 largest logits (ties: lower expert id, as a stable sort does),
// doc: weights w_k = exp(l_k - l_max) / sum over the 8 picks (softmax over all
// doc: experts renormalized to the picks), wts[8] = sigmoid(logits[256]).
// doc: kernarg: +0 logits f32[257], +8 ids u32[8] out, +16 wts f32[9] out,
// doc: +24 ids, +32 wts: second copies (host memory, for the CPU experts)
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_load_dwordx4 s[12:15], s[0:1], 0x18
  v_lshlrev_b32 v1, 2, v0
  s_mov_b32 s33, 0xff800000
  s_waitcnt lgkmcnt(0)
  global_load_dword v3, v1, s[4:5] offset:0
  global_load_dword v4, v1, s[4:5] offset:128
  global_load_dword v5, v1, s[4:5] offset:256
  global_load_dword v6, v1, s[4:5] offset:384
  global_load_dword v7, v1, s[4:5] offset:512
  global_load_dword v8, v1, s[4:5] offset:640
  global_load_dword v9, v1, s[4:5] offset:768
  global_load_dword v10, v1, s[4:5] offset:896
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
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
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
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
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
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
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
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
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
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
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
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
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
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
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
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32 s30, v21, v19
  v_cmp_eq_f32 s31, v21, v19
  v_cmp_lt_u32 s32, v22, v20
  s_and_b32 s31, s31, s32
  s_or_b32 vcc_lo, s30, s31
  v_cndmask_b32 v19, v19, v21, vcc_lo
  v_cndmask_b32 v20, v20, v22, vcc_lo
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
  v_mov_b32 v11, 0
  global_load_dword v12, v11, s[4:5] offset:1024
  s_waitcnt vmcnt(0)
  v_mul_f32 v12, 0xbfb8aa3b, v12
  v_exp_f32 v12, v12
  v_add_f32 v12, 1.0, v12
  v_rcp_f32 v12, v12
  global_store_dwordx4 v11, v[31:34], s[6:7]
  global_store_dwordx4 v11, v[35:38], s[6:7] offset:16
  global_store_dwordx4 v11, v[23:26], s[8:9]
  global_store_dwordx4 v11, v[27:30], s[8:9] offset:16
  global_store_dword v11, v12, s[8:9] offset:32
  global_store_dwordx4 v11, v[31:34], s[12:13]
  global_store_dwordx4 v11, v[35:38], s[12:13] offset:16
  global_store_dwordx4 v11, v[23:26], s[14:15]
  global_store_dwordx4 v11, v[27:30], s[14:15] offset:16
  global_store_dword v11, v12, s[14:15] offset:32
  s_endpgm
