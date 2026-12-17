// kd: name=swiglu karg=20 lds=0 vgprs=8 rsrc2=RSRC2_KARG_TGIDX
// Reference for swiglu_kernel.inc: out[i] = silu(g[i]) * u[i], g = gu[i], u = gu[n + i]
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_load_dword s8, s[0:1], 0x10
  s_lshl_b32 s9, s2, 8
  v_add_nc_u32 v1, s9, v0
  v_lshlrev_b32 v1, 2, v1
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s10, s8, 2
  v_add_nc_u32 v2, s10, v1
  global_load_dword v3, v1, s[4:5]
  global_load_dword v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32 v5, 0xbfb8aa3b, v3
  v_exp_f32 v5, v5
  v_add_f32 v5, 1.0, v5
  v_rcp_f32 v5, v5
  v_mul_f32 v3, v3, v4
  v_mul_f32 v3, v3, v5
  global_store_dword v1, v3, s[6:7]
  s_endpgm
