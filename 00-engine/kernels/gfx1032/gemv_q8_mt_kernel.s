// kd: name=gemv_q8_mt karg=48 lds=0 vgprs=208 rsrc2=RSRC2_KARG_TGIDX
// doc:   tools/gen_gemv_mt.py q8  > gemv_q8_mt_kernel.s
// doc:   tools/gen_gemv_mt.py q5k > gemv_q5k_mt_kernel.s
// doc:
// doc: y_t[r] = sum_k W[r][k] x_t[k] for up to 4 tokens t per launch, so every weight
// doc: byte is read once for 4 tokens. One wave = 4 rows, 8 waves per 256-thread
// doc: workgroup, grid N * 8 work-items (N % 4 == 0; the last workgroup may be
// doc: partial). Each lane owns one 32-value sub-block per iteration (1024 columns
// doc: per iteration, K % 1024 == 0) and keeps that sub-block of all 4 tokens' x in
// doc: registers; a weight value is decoded once and multiplied into 4 sums.
// doc:
// doc: kernarg: +0 W0, +8 W1, +16 x, +24 y, +32 u32 K, +36 u32 ntok (1..4),
// doc:          +40 u32 x stride, +44 u32 y stride (bytes), +48 W2, +56 W3
// doc:   q8:  W0 = Q8_0-SoA q bytes [N][K], W1 = f16 scales [N][K / 32]
// doc:   q5k: W0 = Q, W1 = QH, W2 = S, W3 = D (repacked Q5_K, see gen_gemv_k.py)
// doc: Tokens t >= ntok read token ntok - 1 and store nothing.
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s16, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s17, s2, 5
  s_lshl_b32 s16, s16, 2
  s_add_u32 s16, s17, s16
  v_lshlrev_b32 v2, 7, v1
  v_lshlrev_b32 v3, 5, v1
  v_lshlrev_b32 v4, 1, v1
  v_mov_b32 v180, 0
  v_mov_b32 v181, 0
  v_mov_b32 v182, 0
  v_mov_b32 v183, 0
  v_mov_b32 v184, 0
  v_mov_b32 v185, 0
  v_mov_b32 v186, 0
  v_mov_b32 v187, 0
  v_mov_b32 v188, 0
  v_mov_b32 v189, 0
  v_mov_b32 v190, 0
  v_mov_b32 v191, 0
  v_mov_b32 v192, 0
  v_mov_b32 v193, 0
  v_mov_b32 v194, 0
  v_mov_b32 v195, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_mov_b32 s29, 0x80808080
  s_mov_b32 s30, 0xc3000000
  s_movk_i32 s20, 0x1000
  s_movk_i32 s21, 0x400
  s_movk_i32 s22, 0x40
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s18, s12, 10
  s_sub_u32 s19, s13, 1
  s_min_u32 s17, s19, 0
  s_mul_i32 s17, s17, s14
  s_add_u32 s48, s8, s17
  s_addc_u32 s49, s9, 0
  s_mul_i32 s17, s15, 0
  s_add_u32 s56, s10, s17
  s_addc_u32 s57, s11, 0
  s_min_u32 s17, s19, 1
  s_mul_i32 s17, s17, s14
  s_add_u32 s50, s8, s17
  s_addc_u32 s51, s9, 0
  s_mul_i32 s17, s15, 1
  s_add_u32 s58, s10, s17
  s_addc_u32 s59, s11, 0
  s_min_u32 s17, s19, 2
  s_mul_i32 s17, s17, s14
  s_add_u32 s52, s8, s17
  s_addc_u32 s53, s9, 0
  s_mul_i32 s17, s15, 2
  s_add_u32 s60, s10, s17
  s_addc_u32 s61, s11, 0
  s_min_u32 s17, s19, 3
  s_mul_i32 s17, s17, s14
  s_add_u32 s54, s8, s17
  s_addc_u32 s55, s9, 0
  s_mul_i32 s17, s15, 3
  s_add_u32 s62, s10, s17
  s_addc_u32 s63, s11, 0
  s_mov_b32 s26, s12
  s_mul_i32 s17, s16, s26
  s_add_u32 s64, s4, s17
  s_addc_u32 s65, s5, 0
  s_add_u32 s66, s64, s26
  s_addc_u32 s67, s65, 0
  s_add_u32 s68, s66, s26
  s_addc_u32 s69, s67, 0
  s_add_u32 s70, s68, s26
  s_addc_u32 s71, s69, 0
  s_lshr_b32 s26, s12, 4
  s_mul_i32 s17, s16, s26
  s_add_u32 s72, s6, s17
  s_addc_u32 s73, s7, 0
  s_add_u32 s74, s72, s26
  s_addc_u32 s75, s73, 0
  s_add_u32 s76, s74, s26
  s_addc_u32 s77, s75, 0
  s_add_u32 s78, s76, s26
  s_addc_u32 s79, s77, 0
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc0 .Lloop
  s_mov_b32 s18, 1
  s_mov_b32 exec_lo, 0xffff
.Lloop:
  global_load_dwordx4 v[16:19], v2, s[48:49] offset:0
  global_load_dwordx4 v[20:23], v2, s[48:49] offset:16
  global_load_dwordx4 v[24:27], v2, s[48:49] offset:32
  global_load_dwordx4 v[28:31], v2, s[48:49] offset:48
  global_load_dwordx4 v[32:35], v2, s[48:49] offset:64
  global_load_dwordx4 v[36:39], v2, s[48:49] offset:80
  global_load_dwordx4 v[40:43], v2, s[48:49] offset:96
  global_load_dwordx4 v[44:47], v2, s[48:49] offset:112
  global_load_dwordx4 v[48:51], v2, s[50:51] offset:0
  global_load_dwordx4 v[52:55], v2, s[50:51] offset:16
  global_load_dwordx4 v[56:59], v2, s[50:51] offset:32
  global_load_dwordx4 v[60:63], v2, s[50:51] offset:48
  global_load_dwordx4 v[64:67], v2, s[50:51] offset:64
  global_load_dwordx4 v[68:71], v2, s[50:51] offset:80
  global_load_dwordx4 v[72:75], v2, s[50:51] offset:96
  global_load_dwordx4 v[76:79], v2, s[50:51] offset:112
  global_load_dwordx4 v[80:83], v2, s[52:53] offset:0
  global_load_dwordx4 v[84:87], v2, s[52:53] offset:16
  global_load_dwordx4 v[88:91], v2, s[52:53] offset:32
  global_load_dwordx4 v[92:95], v2, s[52:53] offset:48
  global_load_dwordx4 v[96:99], v2, s[52:53] offset:64
  global_load_dwordx4 v[100:103], v2, s[52:53] offset:80
  global_load_dwordx4 v[104:107], v2, s[52:53] offset:96
  global_load_dwordx4 v[108:111], v2, s[52:53] offset:112
  global_load_dwordx4 v[112:115], v2, s[54:55] offset:0
  global_load_dwordx4 v[116:119], v2, s[54:55] offset:16
  global_load_dwordx4 v[120:123], v2, s[54:55] offset:32
  global_load_dwordx4 v[124:127], v2, s[54:55] offset:48
  global_load_dwordx4 v[128:131], v2, s[54:55] offset:64
  global_load_dwordx4 v[132:135], v2, s[54:55] offset:80
  global_load_dwordx4 v[136:139], v2, s[54:55] offset:96
  global_load_dwordx4 v[140:143], v2, s[54:55] offset:112
  global_load_dwordx4 v[144:147], v3, s[64:65]
  global_load_dwordx4 v[148:151], v3, s[64:65] offset:16
  global_load_ushort v152, v4, s[72:73]
  global_load_dwordx4 v[153:156], v3, s[66:67]
  global_load_dwordx4 v[157:160], v3, s[66:67] offset:16
  global_load_ushort v161, v4, s[74:75]
  global_load_dwordx4 v[162:165], v3, s[68:69]
  global_load_dwordx4 v[166:169], v3, s[68:69] offset:16
  global_load_ushort v170, v4, s[76:77]
  global_load_dwordx4 v[171:174], v3, s[70:71]
  global_load_dwordx4 v[175:178], v3, s[70:71] offset:16
  global_load_ushort v179, v4, s[78:79]
  s_waitcnt vmcnt(0)
  v_add_f32 v200, v16, v17
  v_add_f32 v200, v18, v200
  v_add_f32 v200, v19, v200
  v_add_f32 v200, v20, v200
  v_add_f32 v200, v21, v200
  v_add_f32 v200, v22, v200
  v_add_f32 v200, v23, v200
  v_add_f32 v200, v24, v200
  v_add_f32 v200, v25, v200
  v_add_f32 v200, v26, v200
  v_add_f32 v200, v27, v200
  v_add_f32 v200, v28, v200
  v_add_f32 v200, v29, v200
  v_add_f32 v200, v30, v200
  v_add_f32 v200, v31, v200
  v_add_f32 v200, v32, v200
  v_add_f32 v200, v33, v200
  v_add_f32 v200, v34, v200
  v_add_f32 v200, v35, v200
  v_add_f32 v200, v36, v200
  v_add_f32 v200, v37, v200
  v_add_f32 v200, v38, v200
  v_add_f32 v200, v39, v200
  v_add_f32 v200, v40, v200
  v_add_f32 v200, v41, v200
  v_add_f32 v200, v42, v200
  v_add_f32 v200, v43, v200
  v_add_f32 v200, v44, v200
  v_add_f32 v200, v45, v200
  v_add_f32 v200, v46, v200
  v_add_f32 v200, v47, v200
  v_add_f32 v201, v48, v49
  v_add_f32 v201, v50, v201
  v_add_f32 v201, v51, v201
  v_add_f32 v201, v52, v201
  v_add_f32 v201, v53, v201
  v_add_f32 v201, v54, v201
  v_add_f32 v201, v55, v201
  v_add_f32 v201, v56, v201
  v_add_f32 v201, v57, v201
  v_add_f32 v201, v58, v201
  v_add_f32 v201, v59, v201
  v_add_f32 v201, v60, v201
  v_add_f32 v201, v61, v201
  v_add_f32 v201, v62, v201
  v_add_f32 v201, v63, v201
  v_add_f32 v201, v64, v201
  v_add_f32 v201, v65, v201
  v_add_f32 v201, v66, v201
  v_add_f32 v201, v67, v201
  v_add_f32 v201, v68, v201
  v_add_f32 v201, v69, v201
  v_add_f32 v201, v70, v201
  v_add_f32 v201, v71, v201
  v_add_f32 v201, v72, v201
  v_add_f32 v201, v73, v201
  v_add_f32 v201, v74, v201
  v_add_f32 v201, v75, v201
  v_add_f32 v201, v76, v201
  v_add_f32 v201, v77, v201
  v_add_f32 v201, v78, v201
  v_add_f32 v201, v79, v201
  v_add_f32 v202, v80, v81
  v_add_f32 v202, v82, v202
  v_add_f32 v202, v83, v202
  v_add_f32 v202, v84, v202
  v_add_f32 v202, v85, v202
  v_add_f32 v202, v86, v202
  v_add_f32 v202, v87, v202
  v_add_f32 v202, v88, v202
  v_add_f32 v202, v89, v202
  v_add_f32 v202, v90, v202
  v_add_f32 v202, v91, v202
  v_add_f32 v202, v92, v202
  v_add_f32 v202, v93, v202
  v_add_f32 v202, v94, v202
  v_add_f32 v202, v95, v202
  v_add_f32 v202, v96, v202
  v_add_f32 v202, v97, v202
  v_add_f32 v202, v98, v202
  v_add_f32 v202, v99, v202
  v_add_f32 v202, v100, v202
  v_add_f32 v202, v101, v202
  v_add_f32 v202, v102, v202
  v_add_f32 v202, v103, v202
  v_add_f32 v202, v104, v202
  v_add_f32 v202, v105, v202
  v_add_f32 v202, v106, v202
  v_add_f32 v202, v107, v202
  v_add_f32 v202, v108, v202
  v_add_f32 v202, v109, v202
  v_add_f32 v202, v110, v202
  v_add_f32 v202, v111, v202
  v_add_f32 v203, v112, v113
  v_add_f32 v203, v114, v203
  v_add_f32 v203, v115, v203
  v_add_f32 v203, v116, v203
  v_add_f32 v203, v117, v203
  v_add_f32 v203, v118, v203
  v_add_f32 v203, v119, v203
  v_add_f32 v203, v120, v203
  v_add_f32 v203, v121, v203
  v_add_f32 v203, v122, v203
  v_add_f32 v203, v123, v203
  v_add_f32 v203, v124, v203
  v_add_f32 v203, v125, v203
  v_add_f32 v203, v126, v203
  v_add_f32 v203, v127, v203
  v_add_f32 v203, v128, v203
  v_add_f32 v203, v129, v203
  v_add_f32 v203, v130, v203
  v_add_f32 v203, v131, v203
  v_add_f32 v203, v132, v203
  v_add_f32 v203, v133, v203
  v_add_f32 v203, v134, v203
  v_add_f32 v203, v135, v203
  v_add_f32 v203, v136, v203
  v_add_f32 v203, v137, v203
  v_add_f32 v203, v138, v203
  v_add_f32 v203, v139, v203
  v_add_f32 v203, v140, v203
  v_add_f32 v203, v141, v203
  v_add_f32 v203, v142, v203
  v_add_f32 v203, v143, v203
  v_mov_b32 v196, 0
  v_mov_b32 v197, 0
  v_mov_b32 v198, 0
  v_mov_b32 v199, 0
  v_xor_b32 v205, s29, v144
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v16
  v_fmac_f32 v197, v204, v48
  v_fmac_f32 v198, v204, v80
  v_fmac_f32 v199, v204, v112
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v17
  v_fmac_f32 v197, v204, v49
  v_fmac_f32 v198, v204, v81
  v_fmac_f32 v199, v204, v113
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v18
  v_fmac_f32 v197, v204, v50
  v_fmac_f32 v198, v204, v82
  v_fmac_f32 v199, v204, v114
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v19
  v_fmac_f32 v197, v204, v51
  v_fmac_f32 v198, v204, v83
  v_fmac_f32 v199, v204, v115
  v_xor_b32 v205, s29, v145
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v20
  v_fmac_f32 v197, v204, v52
  v_fmac_f32 v198, v204, v84
  v_fmac_f32 v199, v204, v116
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v21
  v_fmac_f32 v197, v204, v53
  v_fmac_f32 v198, v204, v85
  v_fmac_f32 v199, v204, v117
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v22
  v_fmac_f32 v197, v204, v54
  v_fmac_f32 v198, v204, v86
  v_fmac_f32 v199, v204, v118
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v23
  v_fmac_f32 v197, v204, v55
  v_fmac_f32 v198, v204, v87
  v_fmac_f32 v199, v204, v119
  v_xor_b32 v205, s29, v146
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v24
  v_fmac_f32 v197, v204, v56
  v_fmac_f32 v198, v204, v88
  v_fmac_f32 v199, v204, v120
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v25
  v_fmac_f32 v197, v204, v57
  v_fmac_f32 v198, v204, v89
  v_fmac_f32 v199, v204, v121
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v26
  v_fmac_f32 v197, v204, v58
  v_fmac_f32 v198, v204, v90
  v_fmac_f32 v199, v204, v122
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v27
  v_fmac_f32 v197, v204, v59
  v_fmac_f32 v198, v204, v91
  v_fmac_f32 v199, v204, v123
  v_xor_b32 v205, s29, v147
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v28
  v_fmac_f32 v197, v204, v60
  v_fmac_f32 v198, v204, v92
  v_fmac_f32 v199, v204, v124
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v29
  v_fmac_f32 v197, v204, v61
  v_fmac_f32 v198, v204, v93
  v_fmac_f32 v199, v204, v125
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v30
  v_fmac_f32 v197, v204, v62
  v_fmac_f32 v198, v204, v94
  v_fmac_f32 v199, v204, v126
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v31
  v_fmac_f32 v197, v204, v63
  v_fmac_f32 v198, v204, v95
  v_fmac_f32 v199, v204, v127
  v_xor_b32 v205, s29, v148
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v32
  v_fmac_f32 v197, v204, v64
  v_fmac_f32 v198, v204, v96
  v_fmac_f32 v199, v204, v128
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v33
  v_fmac_f32 v197, v204, v65
  v_fmac_f32 v198, v204, v97
  v_fmac_f32 v199, v204, v129
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v34
  v_fmac_f32 v197, v204, v66
  v_fmac_f32 v198, v204, v98
  v_fmac_f32 v199, v204, v130
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v35
  v_fmac_f32 v197, v204, v67
  v_fmac_f32 v198, v204, v99
  v_fmac_f32 v199, v204, v131
  v_xor_b32 v205, s29, v149
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v36
  v_fmac_f32 v197, v204, v68
  v_fmac_f32 v198, v204, v100
  v_fmac_f32 v199, v204, v132
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v37
  v_fmac_f32 v197, v204, v69
  v_fmac_f32 v198, v204, v101
  v_fmac_f32 v199, v204, v133
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v38
  v_fmac_f32 v197, v204, v70
  v_fmac_f32 v198, v204, v102
  v_fmac_f32 v199, v204, v134
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v39
  v_fmac_f32 v197, v204, v71
  v_fmac_f32 v198, v204, v103
  v_fmac_f32 v199, v204, v135
  v_xor_b32 v205, s29, v150
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v40
  v_fmac_f32 v197, v204, v72
  v_fmac_f32 v198, v204, v104
  v_fmac_f32 v199, v204, v136
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v41
  v_fmac_f32 v197, v204, v73
  v_fmac_f32 v198, v204, v105
  v_fmac_f32 v199, v204, v137
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v42
  v_fmac_f32 v197, v204, v74
  v_fmac_f32 v198, v204, v106
  v_fmac_f32 v199, v204, v138
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v43
  v_fmac_f32 v197, v204, v75
  v_fmac_f32 v198, v204, v107
  v_fmac_f32 v199, v204, v139
  v_xor_b32 v205, s29, v151
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v44
  v_fmac_f32 v197, v204, v76
  v_fmac_f32 v198, v204, v108
  v_fmac_f32 v199, v204, v140
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v45
  v_fmac_f32 v197, v204, v77
  v_fmac_f32 v198, v204, v109
  v_fmac_f32 v199, v204, v141
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v46
  v_fmac_f32 v197, v204, v78
  v_fmac_f32 v198, v204, v110
  v_fmac_f32 v199, v204, v142
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v47
  v_fmac_f32 v197, v204, v79
  v_fmac_f32 v198, v204, v111
  v_fmac_f32 v199, v204, v143
  v_fmac_f32 v196, s30, v200
  v_fmac_f32 v197, s30, v201
  v_fmac_f32 v198, s30, v202
  v_fmac_f32 v199, s30, v203
  v_cvt_f32_f16 v206, v152
  v_fmac_f32 v180, v206, v196
  v_fmac_f32 v181, v206, v197
  v_fmac_f32 v182, v206, v198
  v_fmac_f32 v183, v206, v199
  v_mov_b32 v196, 0
  v_mov_b32 v197, 0
  v_mov_b32 v198, 0
  v_mov_b32 v199, 0
  v_xor_b32 v205, s29, v153
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v16
  v_fmac_f32 v197, v204, v48
  v_fmac_f32 v198, v204, v80
  v_fmac_f32 v199, v204, v112
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v17
  v_fmac_f32 v197, v204, v49
  v_fmac_f32 v198, v204, v81
  v_fmac_f32 v199, v204, v113
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v18
  v_fmac_f32 v197, v204, v50
  v_fmac_f32 v198, v204, v82
  v_fmac_f32 v199, v204, v114
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v19
  v_fmac_f32 v197, v204, v51
  v_fmac_f32 v198, v204, v83
  v_fmac_f32 v199, v204, v115
  v_xor_b32 v205, s29, v154
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v20
  v_fmac_f32 v197, v204, v52
  v_fmac_f32 v198, v204, v84
  v_fmac_f32 v199, v204, v116
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v21
  v_fmac_f32 v197, v204, v53
  v_fmac_f32 v198, v204, v85
  v_fmac_f32 v199, v204, v117
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v22
  v_fmac_f32 v197, v204, v54
  v_fmac_f32 v198, v204, v86
  v_fmac_f32 v199, v204, v118
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v23
  v_fmac_f32 v197, v204, v55
  v_fmac_f32 v198, v204, v87
  v_fmac_f32 v199, v204, v119
  v_xor_b32 v205, s29, v155
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v24
  v_fmac_f32 v197, v204, v56
  v_fmac_f32 v198, v204, v88
  v_fmac_f32 v199, v204, v120
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v25
  v_fmac_f32 v197, v204, v57
  v_fmac_f32 v198, v204, v89
  v_fmac_f32 v199, v204, v121
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v26
  v_fmac_f32 v197, v204, v58
  v_fmac_f32 v198, v204, v90
  v_fmac_f32 v199, v204, v122
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v27
  v_fmac_f32 v197, v204, v59
  v_fmac_f32 v198, v204, v91
  v_fmac_f32 v199, v204, v123
  v_xor_b32 v205, s29, v156
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v28
  v_fmac_f32 v197, v204, v60
  v_fmac_f32 v198, v204, v92
  v_fmac_f32 v199, v204, v124
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v29
  v_fmac_f32 v197, v204, v61
  v_fmac_f32 v198, v204, v93
  v_fmac_f32 v199, v204, v125
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v30
  v_fmac_f32 v197, v204, v62
  v_fmac_f32 v198, v204, v94
  v_fmac_f32 v199, v204, v126
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v31
  v_fmac_f32 v197, v204, v63
  v_fmac_f32 v198, v204, v95
  v_fmac_f32 v199, v204, v127
  v_xor_b32 v205, s29, v157
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v32
  v_fmac_f32 v197, v204, v64
  v_fmac_f32 v198, v204, v96
  v_fmac_f32 v199, v204, v128
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v33
  v_fmac_f32 v197, v204, v65
  v_fmac_f32 v198, v204, v97
  v_fmac_f32 v199, v204, v129
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v34
  v_fmac_f32 v197, v204, v66
  v_fmac_f32 v198, v204, v98
  v_fmac_f32 v199, v204, v130
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v35
  v_fmac_f32 v197, v204, v67
  v_fmac_f32 v198, v204, v99
  v_fmac_f32 v199, v204, v131
  v_xor_b32 v205, s29, v158
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v36
  v_fmac_f32 v197, v204, v68
  v_fmac_f32 v198, v204, v100
  v_fmac_f32 v199, v204, v132
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v37
  v_fmac_f32 v197, v204, v69
  v_fmac_f32 v198, v204, v101
  v_fmac_f32 v199, v204, v133
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v38
  v_fmac_f32 v197, v204, v70
  v_fmac_f32 v198, v204, v102
  v_fmac_f32 v199, v204, v134
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v39
  v_fmac_f32 v197, v204, v71
  v_fmac_f32 v198, v204, v103
  v_fmac_f32 v199, v204, v135
  v_xor_b32 v205, s29, v159
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v40
  v_fmac_f32 v197, v204, v72
  v_fmac_f32 v198, v204, v104
  v_fmac_f32 v199, v204, v136
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v41
  v_fmac_f32 v197, v204, v73
  v_fmac_f32 v198, v204, v105
  v_fmac_f32 v199, v204, v137
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v42
  v_fmac_f32 v197, v204, v74
  v_fmac_f32 v198, v204, v106
  v_fmac_f32 v199, v204, v138
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v43
  v_fmac_f32 v197, v204, v75
  v_fmac_f32 v198, v204, v107
  v_fmac_f32 v199, v204, v139
  v_xor_b32 v205, s29, v160
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v44
  v_fmac_f32 v197, v204, v76
  v_fmac_f32 v198, v204, v108
  v_fmac_f32 v199, v204, v140
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v45
  v_fmac_f32 v197, v204, v77
  v_fmac_f32 v198, v204, v109
  v_fmac_f32 v199, v204, v141
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v46
  v_fmac_f32 v197, v204, v78
  v_fmac_f32 v198, v204, v110
  v_fmac_f32 v199, v204, v142
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v47
  v_fmac_f32 v197, v204, v79
  v_fmac_f32 v198, v204, v111
  v_fmac_f32 v199, v204, v143
  v_fmac_f32 v196, s30, v200
  v_fmac_f32 v197, s30, v201
  v_fmac_f32 v198, s30, v202
  v_fmac_f32 v199, s30, v203
  v_cvt_f32_f16 v206, v161
  v_fmac_f32 v184, v206, v196
  v_fmac_f32 v185, v206, v197
  v_fmac_f32 v186, v206, v198
  v_fmac_f32 v187, v206, v199
  v_mov_b32 v196, 0
  v_mov_b32 v197, 0
  v_mov_b32 v198, 0
  v_mov_b32 v199, 0
  v_xor_b32 v205, s29, v162
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v16
  v_fmac_f32 v197, v204, v48
  v_fmac_f32 v198, v204, v80
  v_fmac_f32 v199, v204, v112
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v17
  v_fmac_f32 v197, v204, v49
  v_fmac_f32 v198, v204, v81
  v_fmac_f32 v199, v204, v113
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v18
  v_fmac_f32 v197, v204, v50
  v_fmac_f32 v198, v204, v82
  v_fmac_f32 v199, v204, v114
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v19
  v_fmac_f32 v197, v204, v51
  v_fmac_f32 v198, v204, v83
  v_fmac_f32 v199, v204, v115
  v_xor_b32 v205, s29, v163
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v20
  v_fmac_f32 v197, v204, v52
  v_fmac_f32 v198, v204, v84
  v_fmac_f32 v199, v204, v116
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v21
  v_fmac_f32 v197, v204, v53
  v_fmac_f32 v198, v204, v85
  v_fmac_f32 v199, v204, v117
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v22
  v_fmac_f32 v197, v204, v54
  v_fmac_f32 v198, v204, v86
  v_fmac_f32 v199, v204, v118
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v23
  v_fmac_f32 v197, v204, v55
  v_fmac_f32 v198, v204, v87
  v_fmac_f32 v199, v204, v119
  v_xor_b32 v205, s29, v164
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v24
  v_fmac_f32 v197, v204, v56
  v_fmac_f32 v198, v204, v88
  v_fmac_f32 v199, v204, v120
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v25
  v_fmac_f32 v197, v204, v57
  v_fmac_f32 v198, v204, v89
  v_fmac_f32 v199, v204, v121
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v26
  v_fmac_f32 v197, v204, v58
  v_fmac_f32 v198, v204, v90
  v_fmac_f32 v199, v204, v122
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v27
  v_fmac_f32 v197, v204, v59
  v_fmac_f32 v198, v204, v91
  v_fmac_f32 v199, v204, v123
  v_xor_b32 v205, s29, v165
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v28
  v_fmac_f32 v197, v204, v60
  v_fmac_f32 v198, v204, v92
  v_fmac_f32 v199, v204, v124
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v29
  v_fmac_f32 v197, v204, v61
  v_fmac_f32 v198, v204, v93
  v_fmac_f32 v199, v204, v125
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v30
  v_fmac_f32 v197, v204, v62
  v_fmac_f32 v198, v204, v94
  v_fmac_f32 v199, v204, v126
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v31
  v_fmac_f32 v197, v204, v63
  v_fmac_f32 v198, v204, v95
  v_fmac_f32 v199, v204, v127
  v_xor_b32 v205, s29, v166
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v32
  v_fmac_f32 v197, v204, v64
  v_fmac_f32 v198, v204, v96
  v_fmac_f32 v199, v204, v128
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v33
  v_fmac_f32 v197, v204, v65
  v_fmac_f32 v198, v204, v97
  v_fmac_f32 v199, v204, v129
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v34
  v_fmac_f32 v197, v204, v66
  v_fmac_f32 v198, v204, v98
  v_fmac_f32 v199, v204, v130
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v35
  v_fmac_f32 v197, v204, v67
  v_fmac_f32 v198, v204, v99
  v_fmac_f32 v199, v204, v131
  v_xor_b32 v205, s29, v167
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v36
  v_fmac_f32 v197, v204, v68
  v_fmac_f32 v198, v204, v100
  v_fmac_f32 v199, v204, v132
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v37
  v_fmac_f32 v197, v204, v69
  v_fmac_f32 v198, v204, v101
  v_fmac_f32 v199, v204, v133
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v38
  v_fmac_f32 v197, v204, v70
  v_fmac_f32 v198, v204, v102
  v_fmac_f32 v199, v204, v134
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v39
  v_fmac_f32 v197, v204, v71
  v_fmac_f32 v198, v204, v103
  v_fmac_f32 v199, v204, v135
  v_xor_b32 v205, s29, v168
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v40
  v_fmac_f32 v197, v204, v72
  v_fmac_f32 v198, v204, v104
  v_fmac_f32 v199, v204, v136
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v41
  v_fmac_f32 v197, v204, v73
  v_fmac_f32 v198, v204, v105
  v_fmac_f32 v199, v204, v137
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v42
  v_fmac_f32 v197, v204, v74
  v_fmac_f32 v198, v204, v106
  v_fmac_f32 v199, v204, v138
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v43
  v_fmac_f32 v197, v204, v75
  v_fmac_f32 v198, v204, v107
  v_fmac_f32 v199, v204, v139
  v_xor_b32 v205, s29, v169
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v44
  v_fmac_f32 v197, v204, v76
  v_fmac_f32 v198, v204, v108
  v_fmac_f32 v199, v204, v140
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v45
  v_fmac_f32 v197, v204, v77
  v_fmac_f32 v198, v204, v109
  v_fmac_f32 v199, v204, v141
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v46
  v_fmac_f32 v197, v204, v78
  v_fmac_f32 v198, v204, v110
  v_fmac_f32 v199, v204, v142
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v47
  v_fmac_f32 v197, v204, v79
  v_fmac_f32 v198, v204, v111
  v_fmac_f32 v199, v204, v143
  v_fmac_f32 v196, s30, v200
  v_fmac_f32 v197, s30, v201
  v_fmac_f32 v198, s30, v202
  v_fmac_f32 v199, s30, v203
  v_cvt_f32_f16 v206, v170
  v_fmac_f32 v188, v206, v196
  v_fmac_f32 v189, v206, v197
  v_fmac_f32 v190, v206, v198
  v_fmac_f32 v191, v206, v199
  v_mov_b32 v196, 0
  v_mov_b32 v197, 0
  v_mov_b32 v198, 0
  v_mov_b32 v199, 0
  v_xor_b32 v205, s29, v171
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v16
  v_fmac_f32 v197, v204, v48
  v_fmac_f32 v198, v204, v80
  v_fmac_f32 v199, v204, v112
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v17
  v_fmac_f32 v197, v204, v49
  v_fmac_f32 v198, v204, v81
  v_fmac_f32 v199, v204, v113
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v18
  v_fmac_f32 v197, v204, v50
  v_fmac_f32 v198, v204, v82
  v_fmac_f32 v199, v204, v114
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v19
  v_fmac_f32 v197, v204, v51
  v_fmac_f32 v198, v204, v83
  v_fmac_f32 v199, v204, v115
  v_xor_b32 v205, s29, v172
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v20
  v_fmac_f32 v197, v204, v52
  v_fmac_f32 v198, v204, v84
  v_fmac_f32 v199, v204, v116
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v21
  v_fmac_f32 v197, v204, v53
  v_fmac_f32 v198, v204, v85
  v_fmac_f32 v199, v204, v117
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v22
  v_fmac_f32 v197, v204, v54
  v_fmac_f32 v198, v204, v86
  v_fmac_f32 v199, v204, v118
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v23
  v_fmac_f32 v197, v204, v55
  v_fmac_f32 v198, v204, v87
  v_fmac_f32 v199, v204, v119
  v_xor_b32 v205, s29, v173
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v24
  v_fmac_f32 v197, v204, v56
  v_fmac_f32 v198, v204, v88
  v_fmac_f32 v199, v204, v120
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v25
  v_fmac_f32 v197, v204, v57
  v_fmac_f32 v198, v204, v89
  v_fmac_f32 v199, v204, v121
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v26
  v_fmac_f32 v197, v204, v58
  v_fmac_f32 v198, v204, v90
  v_fmac_f32 v199, v204, v122
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v27
  v_fmac_f32 v197, v204, v59
  v_fmac_f32 v198, v204, v91
  v_fmac_f32 v199, v204, v123
  v_xor_b32 v205, s29, v174
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v28
  v_fmac_f32 v197, v204, v60
  v_fmac_f32 v198, v204, v92
  v_fmac_f32 v199, v204, v124
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v29
  v_fmac_f32 v197, v204, v61
  v_fmac_f32 v198, v204, v93
  v_fmac_f32 v199, v204, v125
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v30
  v_fmac_f32 v197, v204, v62
  v_fmac_f32 v198, v204, v94
  v_fmac_f32 v199, v204, v126
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v31
  v_fmac_f32 v197, v204, v63
  v_fmac_f32 v198, v204, v95
  v_fmac_f32 v199, v204, v127
  v_xor_b32 v205, s29, v175
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v32
  v_fmac_f32 v197, v204, v64
  v_fmac_f32 v198, v204, v96
  v_fmac_f32 v199, v204, v128
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v33
  v_fmac_f32 v197, v204, v65
  v_fmac_f32 v198, v204, v97
  v_fmac_f32 v199, v204, v129
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v34
  v_fmac_f32 v197, v204, v66
  v_fmac_f32 v198, v204, v98
  v_fmac_f32 v199, v204, v130
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v35
  v_fmac_f32 v197, v204, v67
  v_fmac_f32 v198, v204, v99
  v_fmac_f32 v199, v204, v131
  v_xor_b32 v205, s29, v176
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v36
  v_fmac_f32 v197, v204, v68
  v_fmac_f32 v198, v204, v100
  v_fmac_f32 v199, v204, v132
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v37
  v_fmac_f32 v197, v204, v69
  v_fmac_f32 v198, v204, v101
  v_fmac_f32 v199, v204, v133
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v38
  v_fmac_f32 v197, v204, v70
  v_fmac_f32 v198, v204, v102
  v_fmac_f32 v199, v204, v134
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v39
  v_fmac_f32 v197, v204, v71
  v_fmac_f32 v198, v204, v103
  v_fmac_f32 v199, v204, v135
  v_xor_b32 v205, s29, v177
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v40
  v_fmac_f32 v197, v204, v72
  v_fmac_f32 v198, v204, v104
  v_fmac_f32 v199, v204, v136
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v41
  v_fmac_f32 v197, v204, v73
  v_fmac_f32 v198, v204, v105
  v_fmac_f32 v199, v204, v137
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v42
  v_fmac_f32 v197, v204, v74
  v_fmac_f32 v198, v204, v106
  v_fmac_f32 v199, v204, v138
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v43
  v_fmac_f32 v197, v204, v75
  v_fmac_f32 v198, v204, v107
  v_fmac_f32 v199, v204, v139
  v_xor_b32 v205, s29, v178
  v_cvt_f32_ubyte0 v204, v205
  v_fmac_f32 v196, v204, v44
  v_fmac_f32 v197, v204, v76
  v_fmac_f32 v198, v204, v108
  v_fmac_f32 v199, v204, v140
  v_cvt_f32_ubyte1 v204, v205
  v_fmac_f32 v196, v204, v45
  v_fmac_f32 v197, v204, v77
  v_fmac_f32 v198, v204, v109
  v_fmac_f32 v199, v204, v141
  v_cvt_f32_ubyte2 v204, v205
  v_fmac_f32 v196, v204, v46
  v_fmac_f32 v197, v204, v78
  v_fmac_f32 v198, v204, v110
  v_fmac_f32 v199, v204, v142
  v_cvt_f32_ubyte3 v204, v205
  v_fmac_f32 v196, v204, v47
  v_fmac_f32 v197, v204, v79
  v_fmac_f32 v198, v204, v111
  v_fmac_f32 v199, v204, v143
  v_fmac_f32 v196, s30, v200
  v_fmac_f32 v197, s30, v201
  v_fmac_f32 v198, s30, v202
  v_fmac_f32 v199, s30, v203
  v_cvt_f32_f16 v206, v179
  v_fmac_f32 v192, v206, v196
  v_fmac_f32 v193, v206, v197
  v_fmac_f32 v194, v206, v198
  v_fmac_f32 v195, v206, v199
  v_add_nc_u32 v2, s20, v2
  v_add_nc_u32 v3, s21, v3
  v_add_nc_u32 v4, s22, v4
  s_sub_u32 s18, s18, 1
  s_cmp_lg_u32 s18, 0
  s_cbranch_scc1 .Lloop
  s_mov_b32 exec_lo, -1
  ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v180, v180, v16
  v_add_f32 v181, v181, v17
  v_add_f32 v182, v182, v18
  v_add_f32 v183, v183, v19
  v_add_f32 v184, v184, v20
  v_add_f32 v185, v185, v21
  v_add_f32 v186, v186, v22
  v_add_f32 v187, v187, v23
  v_add_f32 v188, v188, v24
  v_add_f32 v189, v189, v25
  v_add_f32 v190, v190, v26
  v_add_f32 v191, v191, v27
  v_add_f32 v192, v192, v28
  v_add_f32 v193, v193, v29
  v_add_f32 v194, v194, v30
  v_add_f32 v195, v195, v31
  ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v180, v180, v16
  v_add_f32 v181, v181, v17
  v_add_f32 v182, v182, v18
  v_add_f32 v183, v183, v19
  v_add_f32 v184, v184, v20
  v_add_f32 v185, v185, v21
  v_add_f32 v186, v186, v22
  v_add_f32 v187, v187, v23
  v_add_f32 v188, v188, v24
  v_add_f32 v189, v189, v25
  v_add_f32 v190, v190, v26
  v_add_f32 v191, v191, v27
  v_add_f32 v192, v192, v28
  v_add_f32 v193, v193, v29
  v_add_f32 v194, v194, v30
  v_add_f32 v195, v195, v31
  ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v180, v180, v16
  v_add_f32 v181, v181, v17
  v_add_f32 v182, v182, v18
  v_add_f32 v183, v183, v19
  v_add_f32 v184, v184, v20
  v_add_f32 v185, v185, v21
  v_add_f32 v186, v186, v22
  v_add_f32 v187, v187, v23
  v_add_f32 v188, v188, v24
  v_add_f32 v189, v189, v25
  v_add_f32 v190, v190, v26
  v_add_f32 v191, v191, v27
  v_add_f32 v192, v192, v28
  v_add_f32 v193, v193, v29
  v_add_f32 v194, v194, v30
  v_add_f32 v195, v195, v31
  ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v180, v180, v16
  v_add_f32 v181, v181, v17
  v_add_f32 v182, v182, v18
  v_add_f32 v183, v183, v19
  v_add_f32 v184, v184, v20
  v_add_f32 v185, v185, v21
  v_add_f32 v186, v186, v22
  v_add_f32 v187, v187, v23
  v_add_f32 v188, v188, v24
  v_add_f32 v189, v189, v25
  v_add_f32 v190, v190, v26
  v_add_f32 v191, v191, v27
  v_add_f32 v192, v192, v28
  v_add_f32 v193, v193, v29
  v_add_f32 v194, v194, v30
  v_add_f32 v195, v195, v31
  ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v180, v180, v16
  v_add_f32 v181, v181, v17
  v_add_f32 v182, v182, v18
  v_add_f32 v183, v183, v19
  v_add_f32 v184, v184, v20
  v_add_f32 v185, v185, v21
  v_add_f32 v186, v186, v22
  v_add_f32 v187, v187, v23
  v_add_f32 v188, v188, v24
  v_add_f32 v189, v189, v25
  v_add_f32 v190, v190, v26
  v_add_f32 v191, v191, v27
  v_add_f32 v192, v192, v28
  v_add_f32 v193, v193, v29
  v_add_f32 v194, v194, v30
  v_add_f32 v195, v195, v31
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
  s_lshl_b32 s17, s16, 2
  s_cmp_le_u32 s13, 0
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v180
  v_mov_b32 v33, v184
  v_mov_b32 v34, v188
  v_mov_b32 v35, v192
  s_add_u32 s24, s56, s17
  s_addc_u32 s25, s57, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s13, 1
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v181
  v_mov_b32 v33, v185
  v_mov_b32 v34, v189
  v_mov_b32 v35, v193
  s_add_u32 s24, s58, s17
  s_addc_u32 s25, s59, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s13, 2
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v182
  v_mov_b32 v33, v186
  v_mov_b32 v34, v190
  v_mov_b32 v35, v194
  s_add_u32 s24, s60, s17
  s_addc_u32 s25, s61, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s13, 3
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v183
  v_mov_b32 v33, v187
  v_mov_b32 v34, v191
  v_mov_b32 v35, v195
  s_add_u32 s24, s62, s17
  s_addc_u32 s25, s63, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
.Ldone:
  s_endpgm
