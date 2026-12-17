// kd: name=copy karg=16 lds=0 vgprs=4 rsrc2=RSRC2_KARG_TGIDX
// Reference for copy_kernel.inc; assembled by verify_isa.sh with llvm-mc.
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_lshl_b32 s8, s2, 8
  v_add_nc_u32 v0, s8, v0
  v_lshlrev_b32 v2, 2, v0
  s_waitcnt lgkmcnt(0)
  global_load_dword v3, v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_dword v2, v3, s[6:7]
  s_endpgm
