// kd: name=bw karg=32 lds=0 vgprs=40 rsrc2=RSRC2_KARG_TGIDX
// Reference for bw_kernel.inc; 8 b128 loads per iteration for higher MLP on gfx1100.
  s_load_b256 s[4:11], s[0:1], 0x0
  s_lshl_b32 s10, s2, 8
  v_add_nc_u32 v0, s10, v0
  v_lshlrev_b32 v2, 4, v0
  v_mov_b32 v1, 0
s_waitcnt lgkmcnt(0)
.Lloop:
  global_load_b128 v[8:11], v2, s[4:5]
  v_add_nc_u32 v3, s9, v2
  global_load_b128 v[12:15], v3, s[4:5]
  v_add_nc_u32 v2, s9, v3
  global_load_b128 v[16:19], v2, s[4:5]
  v_add_nc_u32 v3, s9, v2
  global_load_b128 v[20:23], v3, s[4:5]
  v_add_nc_u32 v2, s9, v3
  global_load_b128 v[24:27], v2, s[4:5]
  v_add_nc_u32 v3, s9, v2
  global_load_b128 v[28:31], v3, s[4:5]
  v_add_nc_u32 v2, s9, v3
  global_load_b128 v[32:35], v2, s[4:5]
  v_add_nc_u32 v3, s9, v2
  global_load_b128 v[36:39], v3, s[4:5]
  v_add_nc_u32 v2, s9, v3
s_waitcnt vmcnt(0)
  v_xor_b32 v1, v8, v1
  v_xor_b32 v1, v12, v1
  v_xor_b32 v1, v16, v1
  v_xor_b32 v1, v20, v1
  v_xor_b32 v1, v24, v1
  v_xor_b32 v1, v28, v1
  v_xor_b32 v1, v32, v1
  v_xor_b32 v1, v36, v1
  s_sub_u32 s8, s8, 1
  s_cmp_lg_u32 s8, 0
  s_cbranch_scc1 .Lloop
  v_lshlrev_b32 v2, 2, v0
  global_store_b32 v2, v1, s[6:7]
  s_endpgm
