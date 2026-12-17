// kd: name=prefetch karg=64 lds=4 vgprs=24 rsrc2=RSRC2_KARG_TGIDX
// doc: signal-aware persistent prefetch into L2 / Infinity Cache (112 WGs x 256 threads).
// doc: Checks CPU->GPU barrier signal (*sig_ptr) before each 16 KB chunk: exits immediately
// doc: when CPU is already done (hit layers or fast 1-miss layers), runs full IC warmup
// doc: only while CPU is busy computing missed experts.
// doc: kernarg +0..+24 ptr0..ptr3, +32 g0|(g1<<16), +36 g2|(gtot<<16), +40 sig_ptr,
// doc:         +48 n0, +52 n1, +56 n2, +60 n3
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dwordx4 s[16:19], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_lshlrev_b32 v1, 11, v1
  v_and_b32 v2, 31, v0
  v_lshl_or_b32 v1, v2, 4, v1
  v_mov_b32 v3, 0
  s_mov_b32 s22, exec_lo
  s_mov_b32 s28, s2
  s_waitcnt lgkmcnt(0)
  s_and_b32 s24, s12, 0xffff
  s_lshr_b32 s25, s12, 16
  s_and_b32 s26, s13, 0xffff
  s_lshr_b32 s27, s13, 16
.Lloop:
  s_cmp_lt_u32 s28, s27
  s_cbranch_scc0 .Lend
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsksig
  global_load_dword v4, v3, s[14:15] glc
  s_waitcnt vmcnt(0)
  ds_write_b32 v3, v4
.Lsksig:
  s_mov_b32 exec_lo, s23
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b32 v4, v3
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_readfirstlane_b32 s23, v4
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lend
  s_mov_b64 s[20:21], s[4:5]
  s_mov_b32 s29, s28
  s_mov_b32 s30, s16
  s_cmp_lt_u32 s28, s24
  s_cbranch_scc1 .Lgo
  s_mov_b64 s[20:21], s[6:7]
  s_sub_u32 s29, s28, s24
  s_mov_b32 s30, s17
  s_cmp_lt_u32 s28, s25
  s_cbranch_scc1 .Lgo
  s_mov_b64 s[20:21], s[8:9]
  s_sub_u32 s29, s28, s25
  s_mov_b32 s30, s18
  s_cmp_lt_u32 s28, s26
  s_cbranch_scc1 .Lgo
  s_mov_b64 s[20:21], s[10:11]
  s_sub_u32 s29, s28, s26
  s_mov_b32 s30, s19
.Lgo:
  s_lshl_b32 s29, s29, 14
  v_add_nc_u32 v20, s29, v1
  v_add_nc_u32 v2, 0, v20
  v_cmp_gt_u32 vcc_lo, s30, v2
  s_and_b32 exec_lo, s22, vcc_lo
  global_load_dwordx4 v[4:7], v2, s[20:21]
  v_add_nc_u32 v2, 512, v20
  v_cmp_gt_u32 vcc_lo, s30, v2
  s_and_b32 exec_lo, s22, vcc_lo
  global_load_dwordx4 v[8:11], v2, s[20:21]
  v_add_nc_u32 v2, 1024, v20
  v_cmp_gt_u32 vcc_lo, s30, v2
  s_and_b32 exec_lo, s22, vcc_lo
  global_load_dwordx4 v[12:15], v2, s[20:21]
  v_add_nc_u32 v2, 1536, v20
  v_cmp_gt_u32 vcc_lo, s30, v2
  s_and_b32 exec_lo, s22, vcc_lo
  global_load_dwordx4 v[16:19], v2, s[20:21]
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s22
  s_add_u32 s28, s28, 112
  s_branch .Lloop
.Lend:
  s_endpgm
