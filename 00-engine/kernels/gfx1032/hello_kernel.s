// kd: name=hello karg=16 lds=0 vgprs=3 rsrc2=RSRC2_KARG_TGIDX
// Reference for hello_kernel.inc; assembled by verify_isa.sh with llvm-mc.
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_load_dword s6, s[0:1], 0x8
  s_lshl_b32 s7, s2, 8
  v_add_nc_u32 v0, s7, v0
  v_mul_u32_u24 v1, 3, v0
  v_lshlrev_b32 v2, 2, v0
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v1, s6, v1
  global_store_dword v2, v1, s[4:5]
  s_endpgm
