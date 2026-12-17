// kd: name=tstamp karg=16 lds=0 vgprs=8 rsrc2=RSRC2_KARG_TGIDX
// doc: Profiling: one work-item stores the 100 MHz GPU clock (s_memrealtime) to buf[idx].
// doc: kernarg +0 buf u64[], +8 u32 idx
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_load_dword s6, s[0:1], 0x8
  s_memrealtime s[8:9]
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s6, s6, 3
  v_mov_b32 v1, s6
  v_mov_b32 v2, s8
  v_mov_b32 v3, s9
  global_store_dwordx2 v1, v[2:3], s[4:5]
  s_endpgm
