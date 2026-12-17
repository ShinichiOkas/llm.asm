// kd: name=qsasel karg=32 lds=9344 vgprs=200 rsrc2=RSRC2_KARG_TGIDX
// doc: One group of 256 threads. n = pos + 1, nv = n / 4 complete blocks. nv <= ntop: list =
// doc: 0..pos. Otherwise the ntop blocks with the highest scores (ties at the threshold taken in
// doc: block order), in block order, 4 cells each, then the n % 4 cells of the incomplete block.
// doc: list[0] = count, cells follow. Scores are >= 0, so their bits order as u32.
// doc: Each thread keeps s25 = ceil(nv / 1024) * 4 <= 128 contiguous blocks in v64..v(63+s25),
// doc: read once. The threshold T (the ntop-th largest) comes from a 4-pass 8-bit radix select
// doc: with wave-private LDS histograms and a uniform-bucket fast path; scans use lockstep
// doc: intra-wave LDS + 1-barrier wave-total prefix sum; emit writes dwordx4 per kept block.
// doc: kernarg +0 scores f32 [>= 32768], +8 P (u32 pos at +4), +16 list u32, +24 u32 ntop
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_load_dword s10, s[0:1], 0x18
  v_lshlrev_b32 v5, 2, v0
  v_mov_b32 v9, 0
  s_waitcnt lgkmcnt(0)
  s_load_dword s11, s[6:7], 0x4
  s_waitcnt lgkmcnt(0)
  s_add_u32 s11, s11, 1
  s_lshr_b32 s12, s11, 2
  s_cmp_gt_u32 s12, s10
  s_cbranch_scc1 .Lsel
  s_mov_b32 s16, 0
.Ldense:
  v_add_nc_u32 v3, s16, v0
  v_cmp_gt_u32 vcc_lo, s11, v3
  s_and_saveexec_b32 s15, vcc_lo
  v_lshlrev_b32 v4, 2, v3
  global_store_dword v4, v3, s[8:9] offset:4
  s_mov_b32 exec_lo, s15
  s_add_u32 s16, s16, 0x100
  s_cmp_lt_u32 s16, s11
  s_cbranch_scc1 .Ldense
  s_mov_b32 s18, s11
  s_branch .Lcount
.Lsel:
  s_add_u32 s25, s12, 1023
  s_lshr_b32 s25, s25, 10
  s_lshl_b32 s25, s25, 2
  v_mul_u32_u24 v17, s25, v0
  v_lshlrev_b32 v6, 2, v17
  global_load_dwordx4 v[64:67], v6, s[4:5] offset:0
  s_cmp_le_u32 s25, 4
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[68:71], v6, s[4:5] offset:16
  s_cmp_le_u32 s25, 8
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[72:75], v6, s[4:5] offset:32
  s_cmp_le_u32 s25, 12
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[76:79], v6, s[4:5] offset:48
  s_cmp_le_u32 s25, 16
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[80:83], v6, s[4:5] offset:64
  s_cmp_le_u32 s25, 20
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[84:87], v6, s[4:5] offset:80
  s_cmp_le_u32 s25, 24
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[88:91], v6, s[4:5] offset:96
  s_cmp_le_u32 s25, 28
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[92:95], v6, s[4:5] offset:112
  s_cmp_le_u32 s25, 32
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[96:99], v6, s[4:5] offset:128
  s_cmp_le_u32 s25, 36
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[100:103], v6, s[4:5] offset:144
  s_cmp_le_u32 s25, 40
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[104:107], v6, s[4:5] offset:160
  s_cmp_le_u32 s25, 44
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[108:111], v6, s[4:5] offset:176
  s_cmp_le_u32 s25, 48
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[112:115], v6, s[4:5] offset:192
  s_cmp_le_u32 s25, 52
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[116:119], v6, s[4:5] offset:208
  s_cmp_le_u32 s25, 56
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[120:123], v6, s[4:5] offset:224
  s_cmp_le_u32 s25, 60
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[124:127], v6, s[4:5] offset:240
  s_cmp_le_u32 s25, 64
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[128:131], v6, s[4:5] offset:256
  s_cmp_le_u32 s25, 68
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[132:135], v6, s[4:5] offset:272
  s_cmp_le_u32 s25, 72
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[136:139], v6, s[4:5] offset:288
  s_cmp_le_u32 s25, 76
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[140:143], v6, s[4:5] offset:304
  s_cmp_le_u32 s25, 80
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[144:147], v6, s[4:5] offset:320
  s_cmp_le_u32 s25, 84
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[148:151], v6, s[4:5] offset:336
  s_cmp_le_u32 s25, 88
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[152:155], v6, s[4:5] offset:352
  s_cmp_le_u32 s25, 92
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[156:159], v6, s[4:5] offset:368
  s_cmp_le_u32 s25, 96
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[160:163], v6, s[4:5] offset:384
  s_cmp_le_u32 s25, 100
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[164:167], v6, s[4:5] offset:400
  s_cmp_le_u32 s25, 104
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[168:171], v6, s[4:5] offset:416
  s_cmp_le_u32 s25, 108
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[172:175], v6, s[4:5] offset:432
  s_cmp_le_u32 s25, 112
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[176:179], v6, s[4:5] offset:448
  s_cmp_le_u32 s25, 116
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[180:183], v6, s[4:5] offset:464
  s_cmp_le_u32 s25, 120
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[184:187], v6, s[4:5] offset:480
  s_cmp_le_u32 s25, 124
  s_cbranch_scc1 .Lloaded
  global_load_dwordx4 v[188:191], v6, s[4:5] offset:496
.Lloaded:
  v_sub_nc_u32 v10, s12, v17
  v_med3_i32 v10, v10, 0, s25
  v_mov_b32 v11, 1
  v_and_b32 v19, 31, v0
  v_lshrrev_b32 v24, 5, v0
  v_readfirstlane_b32 s27, v24
  s_lshl_b32 s26, s27, 10
  v_lshlrev_b32 v24, 2, v24
  v_lshlrev_b32 v33, 4, v0
  v_mov_b32 v20, 0
  v_mov_b32 v21, 0
  v_mov_b32 v22, 0
  v_mov_b32 v23, 0
  s_mov_b32 s20, 0
  s_mov_b32 s21, 0
  s_mov_b32 s22, s10
  s_waitcnt vmcnt(0)
  ds_write_b128 v33, v[20:23] offset:0
  ds_write_b128 v33, v[20:23] offset:4096
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s40, 0
.Lh0:
  v_cmp_lt_u32 vcc_lo, s40, v10
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .Lh0_end
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_and_b32 v2, s21, v1
  v_cmp_eq_u32 s50, s20, v2
  s_and_b32 s50, s50, vcc_lo
  s_and_saveexec_b32 s51, s50
  s_cbranch_execz .Lh0_sk
  v_bfe_u32 v2, v1, 24, 8
  v_readfirstlane_b32 s52, v2
  v_cmp_eq_u32 s53, s52, v2
  s_cmp_eq_u32 s53, exec_lo
  s_cbranch_scc0 .Lh0_gen
  s_bcnt1_i32_b32 s54, exec_lo
  s_lshl_b32 s52, s52, 2
  s_add_u32 s52, s52, s26
  v_mov_b32 v2, s52
  v_mov_b32 v3, s54
  s_sub_u32 s55, 0, exec_lo
  s_and_b32 exec_lo, exec_lo, s55
  ds_add_u32 v2, v3 offset:0
  s_branch .Lh0_sk
.Lh0_gen:
  v_lshlrev_b32 v2, 2, v2
  v_add_nc_u32 v2, s26, v2
  ds_add_u32 v2, v11 offset:0
.Lh0_sk:
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmp_lt_u32 s40, s25
  s_cbranch_scc1 .Lh0
.Lh0_end:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v6, 0x3fc, v5
  ds_read_b32 v25, v6 offset:0
  ds_read_b32 v26, v6 offset:1024
  ds_read_b32 v27, v6 offset:2048
  ds_read_b32 v28, v6 offset:3072
  ds_read_b32 v29, v6 offset:4096
  ds_read_b32 v30, v6 offset:5120
  ds_read_b32 v31, v6 offset:6144
  ds_read_b32 v32, v6 offset:7168
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v12, v25, v26
  v_add_nc_u32 v27, v27, v28
  v_add_nc_u32 v29, v29, v30
  v_add_nc_u32 v31, v31, v32
  v_add_nc_u32 v12, v12, v27
  v_add_nc_u32 v29, v29, v31
  v_add_nc_u32 v12, v12, v29
  v_mov_b32 v8, v12
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 1, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 2, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 4, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 8, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 16, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32 vcc_lo, 31, v19
  s_and_saveexec_b32 s51, vcc_lo
  ds_write_b32 v24, v8 offset:9216
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[25:28], v9 offset:9216
  ds_read_b128 v[29:32], v9 offset:9232
  s_waitcnt lgkmcnt(0)
  v_sub_nc_u32 v13, v8, v12
  s_cmp_gt_u32 s27, 0
  s_cbranch_scc0 .Lsc_r0
  v_add_nc_u32 v13, v13, v25
  s_cmp_gt_u32 s27, 1
  s_cbranch_scc0 .Lsc_r0
  v_add_nc_u32 v13, v13, v26
  s_cmp_gt_u32 s27, 2
  s_cbranch_scc0 .Lsc_r0
  v_add_nc_u32 v13, v13, v27
  s_cmp_gt_u32 s27, 3
  s_cbranch_scc0 .Lsc_r0
  v_add_nc_u32 v13, v13, v28
  s_cmp_gt_u32 s27, 4
  s_cbranch_scc0 .Lsc_r0
  v_add_nc_u32 v13, v13, v29
  s_cmp_gt_u32 s27, 5
  s_cbranch_scc0 .Lsc_r0
  v_add_nc_u32 v13, v13, v30
  s_cmp_gt_u32 s27, 6
  s_cbranch_scc0 .Lsc_r0
  v_add_nc_u32 v13, v13, v31
.Lsc_r0:
  s_barrier
  v_add_nc_u32 v14, v13, v12
  v_cmp_le_u32 s50, s22, v14
  v_cmp_gt_u32 s52, s22, v13
  s_and_b32 s50, s50, s52
  s_and_saveexec_b32 s51, s50
  v_sub_nc_u32 v15, 0xff, v0
  v_sub_nc_u32 v16, s22, v13
  ds_write_b32 v9, v15 offset:9248
  ds_write_b32 v9, v16 offset:9252
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b64 v[15:16], v9 offset:9248
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s23, v15
  v_readfirstlane_b32 s22, v16
  s_lshl_b32 s23, s23, 24
  s_or_b32 s20, s20, s23
  s_or_b32 s21, s21, 0xff000000
  s_barrier
  ds_write_b128 v33, v[20:23] offset:0
  ds_write_b128 v33, v[20:23] offset:4096
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s40, 0
.Lh1:
  v_cmp_lt_u32 vcc_lo, s40, v10
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .Lh1_end
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_and_b32 v2, s21, v1
  v_cmp_eq_u32 s50, s20, v2
  s_and_b32 s50, s50, vcc_lo
  s_and_saveexec_b32 s51, s50
  s_cbranch_execz .Lh1_sk
  v_bfe_u32 v2, v1, 16, 8
  v_readfirstlane_b32 s52, v2
  v_cmp_eq_u32 s53, s52, v2
  s_cmp_eq_u32 s53, exec_lo
  s_cbranch_scc0 .Lh1_gen
  s_bcnt1_i32_b32 s54, exec_lo
  s_lshl_b32 s52, s52, 2
  s_add_u32 s52, s52, s26
  v_mov_b32 v2, s52
  v_mov_b32 v3, s54
  s_sub_u32 s55, 0, exec_lo
  s_and_b32 exec_lo, exec_lo, s55
  ds_add_u32 v2, v3 offset:0
  s_branch .Lh1_sk
.Lh1_gen:
  v_lshlrev_b32 v2, 2, v2
  v_add_nc_u32 v2, s26, v2
  ds_add_u32 v2, v11 offset:0
.Lh1_sk:
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmp_lt_u32 s40, s25
  s_cbranch_scc1 .Lh1
.Lh1_end:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v6, 0x3fc, v5
  ds_read_b32 v25, v6 offset:0
  ds_read_b32 v26, v6 offset:1024
  ds_read_b32 v27, v6 offset:2048
  ds_read_b32 v28, v6 offset:3072
  ds_read_b32 v29, v6 offset:4096
  ds_read_b32 v30, v6 offset:5120
  ds_read_b32 v31, v6 offset:6144
  ds_read_b32 v32, v6 offset:7168
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v12, v25, v26
  v_add_nc_u32 v27, v27, v28
  v_add_nc_u32 v29, v29, v30
  v_add_nc_u32 v31, v31, v32
  v_add_nc_u32 v12, v12, v27
  v_add_nc_u32 v29, v29, v31
  v_add_nc_u32 v12, v12, v29
  v_mov_b32 v8, v12
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 1, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 2, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 4, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 8, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 16, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32 vcc_lo, 31, v19
  s_and_saveexec_b32 s51, vcc_lo
  ds_write_b32 v24, v8 offset:9216
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[25:28], v9 offset:9216
  ds_read_b128 v[29:32], v9 offset:9232
  s_waitcnt lgkmcnt(0)
  v_sub_nc_u32 v13, v8, v12
  s_cmp_gt_u32 s27, 0
  s_cbranch_scc0 .Lsc_r1
  v_add_nc_u32 v13, v13, v25
  s_cmp_gt_u32 s27, 1
  s_cbranch_scc0 .Lsc_r1
  v_add_nc_u32 v13, v13, v26
  s_cmp_gt_u32 s27, 2
  s_cbranch_scc0 .Lsc_r1
  v_add_nc_u32 v13, v13, v27
  s_cmp_gt_u32 s27, 3
  s_cbranch_scc0 .Lsc_r1
  v_add_nc_u32 v13, v13, v28
  s_cmp_gt_u32 s27, 4
  s_cbranch_scc0 .Lsc_r1
  v_add_nc_u32 v13, v13, v29
  s_cmp_gt_u32 s27, 5
  s_cbranch_scc0 .Lsc_r1
  v_add_nc_u32 v13, v13, v30
  s_cmp_gt_u32 s27, 6
  s_cbranch_scc0 .Lsc_r1
  v_add_nc_u32 v13, v13, v31
.Lsc_r1:
  s_barrier
  v_add_nc_u32 v14, v13, v12
  v_cmp_le_u32 s50, s22, v14
  v_cmp_gt_u32 s52, s22, v13
  s_and_b32 s50, s50, s52
  s_and_saveexec_b32 s51, s50
  v_sub_nc_u32 v15, 0xff, v0
  v_sub_nc_u32 v16, s22, v13
  ds_write_b32 v9, v15 offset:9248
  ds_write_b32 v9, v16 offset:9252
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b64 v[15:16], v9 offset:9248
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s23, v15
  v_readfirstlane_b32 s22, v16
  s_lshl_b32 s23, s23, 16
  s_or_b32 s20, s20, s23
  s_or_b32 s21, s21, 0xff0000
  s_barrier
  ds_write_b128 v33, v[20:23] offset:0
  ds_write_b128 v33, v[20:23] offset:4096
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s40, 0
.Lh2:
  v_cmp_lt_u32 vcc_lo, s40, v10
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .Lh2_end
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_and_b32 v2, s21, v1
  v_cmp_eq_u32 s50, s20, v2
  s_and_b32 s50, s50, vcc_lo
  s_and_saveexec_b32 s51, s50
  s_cbranch_execz .Lh2_sk
  v_bfe_u32 v2, v1, 8, 8
  v_readfirstlane_b32 s52, v2
  v_cmp_eq_u32 s53, s52, v2
  s_cmp_eq_u32 s53, exec_lo
  s_cbranch_scc0 .Lh2_gen
  s_bcnt1_i32_b32 s54, exec_lo
  s_lshl_b32 s52, s52, 2
  s_add_u32 s52, s52, s26
  v_mov_b32 v2, s52
  v_mov_b32 v3, s54
  s_sub_u32 s55, 0, exec_lo
  s_and_b32 exec_lo, exec_lo, s55
  ds_add_u32 v2, v3 offset:0
  s_branch .Lh2_sk
.Lh2_gen:
  v_lshlrev_b32 v2, 2, v2
  v_add_nc_u32 v2, s26, v2
  ds_add_u32 v2, v11 offset:0
.Lh2_sk:
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmp_lt_u32 s40, s25
  s_cbranch_scc1 .Lh2
.Lh2_end:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v6, 0x3fc, v5
  ds_read_b32 v25, v6 offset:0
  ds_read_b32 v26, v6 offset:1024
  ds_read_b32 v27, v6 offset:2048
  ds_read_b32 v28, v6 offset:3072
  ds_read_b32 v29, v6 offset:4096
  ds_read_b32 v30, v6 offset:5120
  ds_read_b32 v31, v6 offset:6144
  ds_read_b32 v32, v6 offset:7168
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v12, v25, v26
  v_add_nc_u32 v27, v27, v28
  v_add_nc_u32 v29, v29, v30
  v_add_nc_u32 v31, v31, v32
  v_add_nc_u32 v12, v12, v27
  v_add_nc_u32 v29, v29, v31
  v_add_nc_u32 v12, v12, v29
  v_mov_b32 v8, v12
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 1, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 2, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 4, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 8, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 16, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32 vcc_lo, 31, v19
  s_and_saveexec_b32 s51, vcc_lo
  ds_write_b32 v24, v8 offset:9216
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[25:28], v9 offset:9216
  ds_read_b128 v[29:32], v9 offset:9232
  s_waitcnt lgkmcnt(0)
  v_sub_nc_u32 v13, v8, v12
  s_cmp_gt_u32 s27, 0
  s_cbranch_scc0 .Lsc_r2
  v_add_nc_u32 v13, v13, v25
  s_cmp_gt_u32 s27, 1
  s_cbranch_scc0 .Lsc_r2
  v_add_nc_u32 v13, v13, v26
  s_cmp_gt_u32 s27, 2
  s_cbranch_scc0 .Lsc_r2
  v_add_nc_u32 v13, v13, v27
  s_cmp_gt_u32 s27, 3
  s_cbranch_scc0 .Lsc_r2
  v_add_nc_u32 v13, v13, v28
  s_cmp_gt_u32 s27, 4
  s_cbranch_scc0 .Lsc_r2
  v_add_nc_u32 v13, v13, v29
  s_cmp_gt_u32 s27, 5
  s_cbranch_scc0 .Lsc_r2
  v_add_nc_u32 v13, v13, v30
  s_cmp_gt_u32 s27, 6
  s_cbranch_scc0 .Lsc_r2
  v_add_nc_u32 v13, v13, v31
.Lsc_r2:
  s_barrier
  v_add_nc_u32 v14, v13, v12
  v_cmp_le_u32 s50, s22, v14
  v_cmp_gt_u32 s52, s22, v13
  s_and_b32 s50, s50, s52
  s_and_saveexec_b32 s51, s50
  v_sub_nc_u32 v15, 0xff, v0
  v_sub_nc_u32 v16, s22, v13
  ds_write_b32 v9, v15 offset:9248
  ds_write_b32 v9, v16 offset:9252
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b64 v[15:16], v9 offset:9248
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s23, v15
  v_readfirstlane_b32 s22, v16
  s_lshl_b32 s23, s23, 8
  s_or_b32 s20, s20, s23
  s_or_b32 s21, s21, 0xff00
  s_barrier
  ds_write_b128 v33, v[20:23] offset:0
  ds_write_b128 v33, v[20:23] offset:4096
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s40, 0
.Lh3:
  v_cmp_lt_u32 vcc_lo, s40, v10
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .Lh3_end
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_and_b32 v2, s21, v1
  v_cmp_eq_u32 s50, s20, v2
  s_and_b32 s50, s50, vcc_lo
  s_and_saveexec_b32 s51, s50
  s_cbranch_execz .Lh3_sk
  v_bfe_u32 v2, v1, 0, 8
  v_readfirstlane_b32 s52, v2
  v_cmp_eq_u32 s53, s52, v2
  s_cmp_eq_u32 s53, exec_lo
  s_cbranch_scc0 .Lh3_gen
  s_bcnt1_i32_b32 s54, exec_lo
  s_lshl_b32 s52, s52, 2
  s_add_u32 s52, s52, s26
  v_mov_b32 v2, s52
  v_mov_b32 v3, s54
  s_sub_u32 s55, 0, exec_lo
  s_and_b32 exec_lo, exec_lo, s55
  ds_add_u32 v2, v3 offset:0
  s_branch .Lh3_sk
.Lh3_gen:
  v_lshlrev_b32 v2, 2, v2
  v_add_nc_u32 v2, s26, v2
  ds_add_u32 v2, v11 offset:0
.Lh3_sk:
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmp_lt_u32 s40, s25
  s_cbranch_scc1 .Lh3
.Lh3_end:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v6, 0x3fc, v5
  ds_read_b32 v25, v6 offset:0
  ds_read_b32 v26, v6 offset:1024
  ds_read_b32 v27, v6 offset:2048
  ds_read_b32 v28, v6 offset:3072
  ds_read_b32 v29, v6 offset:4096
  ds_read_b32 v30, v6 offset:5120
  ds_read_b32 v31, v6 offset:6144
  ds_read_b32 v32, v6 offset:7168
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v12, v25, v26
  v_add_nc_u32 v27, v27, v28
  v_add_nc_u32 v29, v29, v30
  v_add_nc_u32 v31, v31, v32
  v_add_nc_u32 v12, v12, v27
  v_add_nc_u32 v29, v29, v31
  v_add_nc_u32 v12, v12, v29
  v_mov_b32 v8, v12
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 1, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 2, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 4, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 8, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 16, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32 vcc_lo, 31, v19
  s_and_saveexec_b32 s51, vcc_lo
  ds_write_b32 v24, v8 offset:9216
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[25:28], v9 offset:9216
  ds_read_b128 v[29:32], v9 offset:9232
  s_waitcnt lgkmcnt(0)
  v_sub_nc_u32 v13, v8, v12
  s_cmp_gt_u32 s27, 0
  s_cbranch_scc0 .Lsc_r3
  v_add_nc_u32 v13, v13, v25
  s_cmp_gt_u32 s27, 1
  s_cbranch_scc0 .Lsc_r3
  v_add_nc_u32 v13, v13, v26
  s_cmp_gt_u32 s27, 2
  s_cbranch_scc0 .Lsc_r3
  v_add_nc_u32 v13, v13, v27
  s_cmp_gt_u32 s27, 3
  s_cbranch_scc0 .Lsc_r3
  v_add_nc_u32 v13, v13, v28
  s_cmp_gt_u32 s27, 4
  s_cbranch_scc0 .Lsc_r3
  v_add_nc_u32 v13, v13, v29
  s_cmp_gt_u32 s27, 5
  s_cbranch_scc0 .Lsc_r3
  v_add_nc_u32 v13, v13, v30
  s_cmp_gt_u32 s27, 6
  s_cbranch_scc0 .Lsc_r3
  v_add_nc_u32 v13, v13, v31
.Lsc_r3:
  s_barrier
  v_add_nc_u32 v14, v13, v12
  v_cmp_le_u32 s50, s22, v14
  v_cmp_gt_u32 s52, s22, v13
  s_and_b32 s50, s50, s52
  s_and_saveexec_b32 s51, s50
  v_sub_nc_u32 v15, 0xff, v0
  v_sub_nc_u32 v16, s22, v13
  ds_write_b32 v9, v15 offset:9248
  ds_write_b32 v9, v16 offset:9252
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b64 v[15:16], v9 offset:9248
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s23, v15
  v_readfirstlane_b32 s22, v16
  s_lshl_b32 s23, s23, 0
  s_or_b32 s20, s20, s23
  s_or_b32 s21, s21, 0xff
  s_barrier
  v_mov_b32 v12, 0
  v_mov_b32 v13, 0
  s_mov_b32 s40, 0
.Lcnt:
  v_cmp_lt_u32 vcc_lo, s40, v10
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .Lcnt_end
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_cmp_lt_u32 s50, s20, v1
  s_and_b32 s50, s50, vcc_lo
  v_cndmask_b32_e64 v2, 0, 1, s50
  v_add_nc_u32 v12, v12, v2
  v_cmp_eq_u32 s50, s20, v1
  s_and_b32 s50, s50, vcc_lo
  v_cndmask_b32_e64 v2, 0, 1, s50
  v_add_nc_u32 v13, v13, v2
  s_add_u32 s40, s40, 1
  s_cmp_lt_u32 s40, s25
  s_cbranch_scc1 .Lcnt
.Lcnt_end:
  v_mov_b32 v8, v13
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 1, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 2, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 4, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 8, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 16, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32 vcc_lo, 31, v19
  s_and_saveexec_b32 s51, vcc_lo
  ds_write_b32 v24, v8 offset:9216
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[25:28], v9 offset:9216
  ds_read_b128 v[29:32], v9 offset:9232
  s_waitcnt lgkmcnt(0)
  v_sub_nc_u32 v14, v8, v13
  s_cmp_gt_u32 s27, 0
  s_cbranch_scc0 .Lsc_q
  v_add_nc_u32 v14, v14, v25
  s_cmp_gt_u32 s27, 1
  s_cbranch_scc0 .Lsc_q
  v_add_nc_u32 v14, v14, v26
  s_cmp_gt_u32 s27, 2
  s_cbranch_scc0 .Lsc_q
  v_add_nc_u32 v14, v14, v27
  s_cmp_gt_u32 s27, 3
  s_cbranch_scc0 .Lsc_q
  v_add_nc_u32 v14, v14, v28
  s_cmp_gt_u32 s27, 4
  s_cbranch_scc0 .Lsc_q
  v_add_nc_u32 v14, v14, v29
  s_cmp_gt_u32 s27, 5
  s_cbranch_scc0 .Lsc_q
  v_add_nc_u32 v14, v14, v30
  s_cmp_gt_u32 s27, 6
  s_cbranch_scc0 .Lsc_q
  v_add_nc_u32 v14, v14, v31
.Lsc_q:
  s_barrier
  v_sub_nc_u32 v14, s22, v14
  v_max_i32 v14, 0, v14
  v_min_u32 v14, v14, v13
  v_add_nc_u32 v18, v12, v14
  v_mov_b32 v8, v18
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 1, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 2, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 4, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 8, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, 16, v19
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:8192
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:8192
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32 vcc_lo, 31, v19
  s_and_saveexec_b32 s51, vcc_lo
  ds_write_b32 v24, v8 offset:9216
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[25:28], v9 offset:9216
  ds_read_b128 v[29:32], v9 offset:9232
  s_waitcnt lgkmcnt(0)
  v_sub_nc_u32 v15, v8, v18
  s_cmp_gt_u32 s27, 0
  s_cbranch_scc0 .Lsc_o
  v_add_nc_u32 v15, v15, v25
  s_cmp_gt_u32 s27, 1
  s_cbranch_scc0 .Lsc_o
  v_add_nc_u32 v15, v15, v26
  s_cmp_gt_u32 s27, 2
  s_cbranch_scc0 .Lsc_o
  v_add_nc_u32 v15, v15, v27
  s_cmp_gt_u32 s27, 3
  s_cbranch_scc0 .Lsc_o
  v_add_nc_u32 v15, v15, v28
  s_cmp_gt_u32 s27, 4
  s_cbranch_scc0 .Lsc_o
  v_add_nc_u32 v15, v15, v29
  s_cmp_gt_u32 s27, 5
  s_cbranch_scc0 .Lsc_o
  v_add_nc_u32 v15, v15, v30
  s_cmp_gt_u32 s27, 6
  s_cbranch_scc0 .Lsc_o
  v_add_nc_u32 v15, v15, v31
.Lsc_o:
  s_barrier
  v_mov_b32 v16, 0
  s_mov_b32 s40, 0
.Lemit:
  v_cmp_lt_u32 vcc_lo, s40, v10
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .Lemit_end
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_cmp_lt_u32 s50, s20, v1
  s_and_b32 s50, s50, vcc_lo
  v_cmp_eq_u32 s52, s20, v1
  v_cmp_lt_u32 s53, v16, v14
  s_and_b32 s52, s52, s53
  s_and_b32 s52, s52, vcc_lo
  s_or_b32 s54, s50, s52
  s_and_saveexec_b32 s51, s54
  s_cbranch_execz .Lemit_sk
  v_add_nc_u32 v2, s40, v17
  v_lshlrev_b32 v25, 2, v2
  v_add_nc_u32 v26, 1, v25
  v_add_nc_u32 v27, 2, v25
  v_add_nc_u32 v28, 3, v25
  v_lshlrev_b32 v4, 4, v15
  global_store_dwordx4 v4, v[25:28], s[8:9] offset:4
  v_add_nc_u32 v15, 1, v15
  s_mov_b32 exec_lo, s52
  v_add_nc_u32 v16, 1, v16
.Lemit_sk:
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmp_lt_u32 s40, s25
  s_cbranch_scc1 .Lemit
.Lemit_end:
  s_and_b32 s19, s11, 3
  s_lshl_b32 s18, s10, 2
  s_lshl_b32 s14, s12, 2
  v_cmp_gt_u32 vcc_lo, s19, v0
  s_and_saveexec_b32 s15, vcc_lo
  v_add_nc_u32 v3, s14, v0
  v_add_nc_u32 v4, s18, v0
  v_lshlrev_b32 v4, 2, v4
  global_store_dword v4, v3, s[8:9] offset:4
  s_mov_b32 exec_lo, s15
  s_add_u32 s18, s18, s19
.Lcount:
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s15, vcc_lo
  v_mov_b32 v3, s18
  global_store_dword v9, v3, s[8:9]
  s_mov_b32 exec_lo, s15
  s_endpgm
