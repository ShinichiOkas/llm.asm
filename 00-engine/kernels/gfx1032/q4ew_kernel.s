// kd: name=q4ew karg=64 lds=0 vgprs=24 rsrc2=RSRC2_KARG_TGIDX
// doc: Qwen4 element-wise ops, one work-item per element i < n, workgroup 256.
// doc: kernarg +0 a, +8 b, +16 c, +24 out, +32 u32 n, +36 u32 mode, +40 f32 s, +48 d, +56 u32* pos
// doc: mode 0 SILU    out[i] = silu(s * a[i])
// doc: mode 1 HCMIX   out[i] = s * sum_t a[t*n+i] * sigmoid(b[t*n+i]), t < 4
// doc: mode 2 HCCOMB  out[t*n+i] += 2 * sigmoid(s * c[t]) * a[i], t < 4
// doc: mode 3 SWIGLU8 out[i] = silu(a[(i>>9)*1024 + (i&511)]) * a[(i>>9)*1024 + 512 + (i&511)]
// doc: mode 4 MOECOMB out[i] = sum_k c[k] * a[k*n+i] + c[8] * b[i] (+ d[i] if d), k < 8
// doc: mode 5 BCAST4  out[t*n+i] = a[i], t < 4
// doc: mode 6 GDNCONV x = a[i], st = b[3][n], w = c[i][4]: out[i] = silu(w.(st0,st1,st2,x)); st shifts
// doc: mode 7 PLECONV x = a[i], ring b[9][n], w = c[i][4], gated = d: taps at pos-9, -6, -3, 0;
// doc:                ring[pos%9] = x; out[i] += d[i] + silu(conv)
// doc: mode 8 ZERO    out[i] = 0
// doc: mode 9 ADDSG   out[i] = a[i] + c[8] * b[i]   (CPU routed experts + gated shared expert)
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dwordx4 s[16:19], s[0:1], 0x30
  s_lshl_b32 s20, s2, 8
  v_add_nc_u32 v1, s20, v0
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32 vcc_lo, s12, v1
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Lend
  v_lshlrev_b32 v2, 2, v1
  s_lshl_b32 s22, s12, 2
  s_mov_b32 s23, 0xbfb8aa3b
  s_cmp_eq_u32 s13, 0
  s_cbranch_scc1 .Lsilu
  s_cmp_eq_u32 s13, 1
  s_cbranch_scc1 .Lhcmix
  s_cmp_eq_u32 s13, 2
  s_cbranch_scc1 .Lhccomb
  s_cmp_eq_u32 s13, 3
  s_cbranch_scc1 .Lswiglu
  s_cmp_eq_u32 s13, 4
  s_cbranch_scc1 .Lmoecomb
  s_cmp_eq_u32 s13, 5
  s_cbranch_scc1 .Lbcast
  s_cmp_eq_u32 s13, 6
  s_cbranch_scc1 .Lgdnconv
  s_cmp_eq_u32 s13, 7
  s_cbranch_scc1 .Lpleconv
  s_cmp_eq_u32 s13, 8
  s_cbranch_scc1 .Lzero
  s_cmp_eq_u32 s13, 9
  s_cbranch_scc1 .Laddsg
  s_branch .Lend
.Laddsg:
  s_load_dword s32, s[8:9], 0x20
  global_load_dword v3, v2, s[6:7]
  global_load_dword v4, v2, s[4:5]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32 v4, s32, v3
  global_store_dword v2, v4, s[10:11]
  s_branch .Lend
.Lzero:
  v_mov_b32 v3, 0
  global_store_dword v2, v3, s[10:11]
  s_branch .Lend
.Lsilu:
  global_load_dword v3, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32 v3, s14, v3
  v_mul_f32 v4, s23, v3
  v_exp_f32 v4, v4
  v_add_f32 v4, 1.0, v4
  v_rcp_f32 v4, v4
  v_mul_f32 v3, v3, v4
  global_store_dword v2, v3, s[10:11]
  s_branch .Lend
.Lhcmix:
  v_add_nc_u32 v6, s22, v2
  v_add_nc_u32 v7, s22, v6
  v_add_nc_u32 v8, s22, v7
  global_load_dword v10, v2, s[4:5]
  global_load_dword v11, v6, s[4:5]
  global_load_dword v12, v7, s[4:5]
  global_load_dword v13, v8, s[4:5]
  global_load_dword v14, v2, s[6:7]
  global_load_dword v15, v6, s[6:7]
  global_load_dword v16, v7, s[6:7]
  global_load_dword v17, v8, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32 v14, s23, v14
  v_exp_f32 v14, v14
  v_add_f32 v14, 1.0, v14
  v_rcp_f32 v14, v14
  v_mul_f32 v15, s23, v15
  v_exp_f32 v15, v15
  v_add_f32 v15, 1.0, v15
  v_rcp_f32 v15, v15
  v_mul_f32 v16, s23, v16
  v_exp_f32 v16, v16
  v_add_f32 v16, 1.0, v16
  v_rcp_f32 v16, v16
  v_mul_f32 v17, s23, v17
  v_exp_f32 v17, v17
  v_add_f32 v17, 1.0, v17
  v_rcp_f32 v17, v17
  v_mul_f32 v5, v10, v14
  v_fmac_f32 v5, v11, v15
  v_fmac_f32 v5, v12, v16
  v_fmac_f32 v5, v13, v17
  v_mul_f32 v5, s14, v5
  global_store_dword v2, v5, s[10:11]
  s_branch .Lend
.Lhccomb:
  global_load_dword v3, v2, s[4:5]
  v_add_nc_u32 v6, s22, v2
  v_add_nc_u32 v7, s22, v6
  v_add_nc_u32 v8, s22, v7
  global_load_dword v10, v2, s[10:11]
  global_load_dword v11, v6, s[10:11]
  global_load_dword v12, v7, s[10:11]
  global_load_dword v13, v8, s[10:11]
  s_load_dwordx4 s[24:27], s[8:9], 0x0
  s_waitcnt lgkmcnt(0)
  v_mul_f32 v14, s24, s14
  v_mul_f32 v14, s23, v14
  v_exp_f32 v14, v14
  v_add_f32 v14, 1.0, v14
  v_rcp_f32 v14, v14
  v_add_f32 v14, v14, v14
  v_mul_f32 v15, s25, s14
  v_mul_f32 v15, s23, v15
  v_exp_f32 v15, v15
  v_add_f32 v15, 1.0, v15
  v_rcp_f32 v15, v15
  v_add_f32 v15, v15, v15
  v_mul_f32 v16, s26, s14
  v_mul_f32 v16, s23, v16
  v_exp_f32 v16, v16
  v_add_f32 v16, 1.0, v16
  v_rcp_f32 v16, v16
  v_add_f32 v16, v16, v16
  v_mul_f32 v17, s27, s14
  v_mul_f32 v17, s23, v17
  v_exp_f32 v17, v17
  v_add_f32 v17, 1.0, v17
  v_rcp_f32 v17, v17
  v_add_f32 v17, v17, v17
  s_waitcnt vmcnt(0)
  v_fmac_f32 v10, v14, v3
  global_store_dword v2, v10, s[10:11]
  v_fmac_f32 v11, v15, v3
  global_store_dword v6, v11, s[10:11]
  v_fmac_f32 v12, v16, v3
  global_store_dword v7, v12, s[10:11]
  v_fmac_f32 v13, v17, v3
  global_store_dword v8, v13, s[10:11]
  s_branch .Lend
.Lswiglu:
  v_lshrrev_b32 v3, 9, v1
  v_and_b32 v4, 0x1ff, v1
  v_lshlrev_b32 v3, 10, v3
  v_add_nc_u32 v3, v3, v4
  v_lshlrev_b32 v3, 2, v3
  global_load_dword v4, v3, s[4:5]
  v_add_nc_u32 v7, 0x800, v3
  global_load_dword v5, v7, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32 v6, s23, v4
  v_exp_f32 v6, v6
  v_add_f32 v6, 1.0, v6
  v_rcp_f32 v6, v6
  v_mul_f32 v4, v4, v6
  v_mul_f32 v4, v4, v5
  global_store_dword v2, v4, s[10:11]
  s_branch .Lend
.Lmoecomb:
  s_load_dwordx8 s[24:31], s[8:9], 0x0
  s_load_dword s32, s[8:9], 0x20
  v_mov_b32 v15, 0
  s_cmp_eq_u64 s[16:17], 0
  s_cbranch_scc1 .Lmc_load8
  s_add_u32 s34, s16, 0x2000
  s_addc_u32 s35, s17, 0
  v_mov_b32 v16, 0
  global_load_dword v15, v16, s[34:35] glc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s33, v15
  s_cmp_eq_u32 s33, 0
  s_cbranch_scc1 .Lmc_zero_d
  global_load_dword v15, v2, s[16:17] glc
  s_branch .Lmc_load8
.Lmc_zero_d:
  v_mov_b32 v15, 0
.Lmc_load8:
  global_load_dword v3, v2, s[6:7]
  v_mov_b32 v6, v2
  global_load_dword v7, v6, s[4:5]
  v_add_nc_u32 v6, s22, v6
  global_load_dword v8, v6, s[4:5]
  v_add_nc_u32 v6, s22, v6
  global_load_dword v9, v6, s[4:5]
  v_add_nc_u32 v6, s22, v6
  global_load_dword v10, v6, s[4:5]
  v_add_nc_u32 v6, s22, v6
  global_load_dword v11, v6, s[4:5]
  v_add_nc_u32 v6, s22, v6
  global_load_dword v12, v6, s[4:5]
  v_add_nc_u32 v6, s22, v6
  global_load_dword v13, v6, s[4:5]
  v_add_nc_u32 v6, s22, v6
  global_load_dword v14, v6, s[4:5]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32 v5, s32, v3
  v_fmac_f32 v5, s24, v7
  v_fmac_f32 v5, s25, v8
  v_fmac_f32 v5, s26, v9
  v_fmac_f32 v5, s27, v10
  v_fmac_f32 v5, s28, v11
  v_fmac_f32 v5, s29, v12
  v_fmac_f32 v5, s30, v13
  v_fmac_f32 v5, s31, v14
  v_add_f32 v5, v5, v15
  global_store_dword v2, v5, s[10:11]
  s_branch .Lend
.Lbcast:
  global_load_dword v3, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32 v6, v2
  global_store_dword v6, v3, s[10:11]
  v_add_nc_u32 v6, s22, v6
  global_store_dword v6, v3, s[10:11]
  v_add_nc_u32 v6, s22, v6
  global_store_dword v6, v3, s[10:11]
  v_add_nc_u32 v6, s22, v6
  global_store_dword v6, v3, s[10:11]
  s_branch .Lend
.Lgdnconv:
  v_lshlrev_b32 v7, 4, v1
  global_load_dwordx4 v[8:11], v7, s[8:9]
  global_load_dword v3, v2, s[4:5]
  v_add_nc_u32 v12, s22, v2
  v_add_nc_u32 v13, s22, v12
  global_load_dword v4, v2, s[6:7]
  global_load_dword v5, v12, s[6:7]
  global_load_dword v6, v13, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32 v14, v8, v4
  v_fmac_f32 v14, v9, v5
  v_fmac_f32 v14, v10, v6
  v_fmac_f32 v14, v11, v3
  global_store_dword v2, v5, s[6:7]
  global_store_dword v12, v6, s[6:7]
  global_store_dword v13, v3, s[6:7]
  v_mul_f32 v15, s23, v14
  v_exp_f32 v15, v15
  v_add_f32 v15, 1.0, v15
  v_rcp_f32 v15, v15
  v_mul_f32 v14, v14, v15
  global_store_dword v2, v14, s[10:11]
  s_branch .Lend
.Lpleconv:
  s_load_dword s24, s[18:19], 0x0
  v_lshlrev_b32 v7, 4, v1
  global_load_dwordx4 v[8:11], v7, s[8:9]
  global_load_dword v3, v2, s[4:5]
  global_load_dword v12, v2, s[16:17]
  global_load_dword v13, v2, s[10:11]
  s_waitcnt lgkmcnt(0)
  s_mul_hi_u32 s25, s24, 0x38e38e39
  s_lshr_b32 s25, s25, 1
  s_mul_i32 s25, s25, 9
  s_sub_u32 s25, s24, s25
  s_add_u32 s26, s25, 3
  s_cmp_ge_u32 s26, 9
  s_cselect_b32 s27, 9, 0
  s_sub_u32 s26, s26, s27
  s_add_u32 s27, s25, 6
  s_cmp_ge_u32 s27, 9
  s_cselect_b32 s28, 9, 0
  s_sub_u32 s27, s27, s28
  s_mul_i32 s25, s25, s22
  s_mul_i32 s26, s26, s22
  s_mul_i32 s27, s27, s22
  v_add_nc_u32 v14, s25, v2
  v_add_nc_u32 v15, s26, v2
  v_add_nc_u32 v16, s27, v2
  global_load_dword v4, v14, s[6:7]
  global_load_dword v5, v15, s[6:7]
  global_load_dword v6, v16, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32 v17, v8, v4
  v_fmac_f32 v17, v9, v5
  v_fmac_f32 v17, v10, v6
  v_fmac_f32 v17, v11, v3
  global_store_dword v14, v3, s[6:7]
  v_mul_f32 v18, s23, v17
  v_exp_f32 v18, v18
  v_add_f32 v18, 1.0, v18
  v_rcp_f32 v18, v18
  v_mul_f32 v17, v17, v18
  v_add_f32 v13, v13, v12
  v_add_f32 v13, v13, v17
  global_store_dword v2, v13, s[10:11]
.Lend:
  s_endpgm
