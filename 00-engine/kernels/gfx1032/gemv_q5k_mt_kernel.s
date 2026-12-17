// kd: name=gemv_q5k_mt karg=64 lds=0 vgprs=208 rsrc2=RSRC2_KARG_TGIDX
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
  s_load_dwordx4 s[40:43], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s16, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s17, s2, 5
  s_lshl_b32 s16, s16, 2
  s_add_u32 s16, s17, s16
  v_lshlrev_b32 v2, 7, v1
  v_lshlrev_b32 v3, 4, v1
  v_lshlrev_b32 v4, 2, v1
  v_lshlrev_b32 v5, 1, v1
  v_lshrrev_b32 v6, 3, v1
  v_lshlrev_b32 v6, 2, v6
  v_mov_b32 v172, 0
  v_mov_b32 v173, 0
  v_mov_b32 v174, 0
  v_mov_b32 v175, 0
  v_mov_b32 v176, 0
  v_mov_b32 v177, 0
  v_mov_b32 v178, 0
  v_mov_b32 v179, 0
  v_mov_b32 v180, 0
  v_mov_b32 v181, 0
  v_mov_b32 v182, 0
  v_mov_b32 v183, 0
  v_mov_b32 v184, 0
  v_mov_b32 v185, 0
  v_mov_b32 v186, 0
  v_mov_b32 v187, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_mov_b32 s29, 0x10101010
  s_movk_i32 s20, 0x1000
  s_movk_i32 s21, 0x200
  s_movk_i32 s22, 0x80
  s_movk_i32 s23, 0x40
  s_movk_i32 s24, 0x10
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
  s_lshr_b32 s26, s12, 1
  s_mul_i32 s17, s16, s26
  s_add_u32 s64, s4, s17
  s_addc_u32 s65, s5, 0
  s_add_u32 s66, s64, s26
  s_addc_u32 s67, s65, 0
  s_add_u32 s68, s66, s26
  s_addc_u32 s69, s67, 0
  s_add_u32 s70, s68, s26
  s_addc_u32 s71, s69, 0
  s_lshr_b32 s26, s12, 3
  s_mul_i32 s17, s16, s26
  s_add_u32 s72, s6, s17
  s_addc_u32 s73, s7, 0
  s_add_u32 s74, s72, s26
  s_addc_u32 s75, s73, 0
  s_add_u32 s76, s74, s26
  s_addc_u32 s77, s75, 0
  s_add_u32 s78, s76, s26
  s_addc_u32 s79, s77, 0
  s_lshr_b32 s26, s12, 4
  s_mul_i32 s17, s16, s26
  s_add_u32 s80, s40, s17
  s_addc_u32 s81, s41, 0
  s_add_u32 s82, s80, s26
  s_addc_u32 s83, s81, 0
  s_add_u32 s84, s82, s26
  s_addc_u32 s85, s83, 0
  s_add_u32 s86, s84, s26
  s_addc_u32 s87, s85, 0
  s_lshr_b32 s26, s12, 6
  s_mul_i32 s17, s16, s26
  s_add_u32 s88, s42, s17
  s_addc_u32 s89, s43, 0
  s_add_u32 s90, s88, s26
  s_addc_u32 s91, s89, 0
  s_add_u32 s92, s90, s26
  s_addc_u32 s93, s91, 0
  s_add_u32 s94, s92, s26
  s_addc_u32 s95, s93, 0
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
  global_load_dword v148, v4, s[72:73]
  global_load_ushort v149, v5, s[80:81]
  global_load_dword v150, v6, s[88:89]
  global_load_dwordx4 v[151:154], v3, s[66:67]
  global_load_dword v155, v4, s[74:75]
  global_load_ushort v156, v5, s[82:83]
  global_load_dword v157, v6, s[90:91]
  global_load_dwordx4 v[158:161], v3, s[68:69]
  global_load_dword v162, v4, s[76:77]
  global_load_ushort v163, v5, s[84:85]
  global_load_dword v164, v6, s[92:93]
  global_load_dwordx4 v[165:168], v3, s[70:71]
  global_load_dword v169, v4, s[78:79]
  global_load_ushort v170, v5, s[86:87]
  global_load_dword v171, v6, s[94:95]
  s_waitcnt vmcnt(0)
  v_add_f32 v192, v16, v17
  v_add_f32 v192, v18, v192
  v_add_f32 v192, v19, v192
  v_add_f32 v192, v20, v192
  v_add_f32 v192, v21, v192
  v_add_f32 v192, v22, v192
  v_add_f32 v192, v23, v192
  v_add_f32 v192, v24, v192
  v_add_f32 v192, v25, v192
  v_add_f32 v192, v26, v192
  v_add_f32 v192, v27, v192
  v_add_f32 v192, v28, v192
  v_add_f32 v192, v29, v192
  v_add_f32 v192, v30, v192
  v_add_f32 v192, v31, v192
  v_add_f32 v192, v32, v192
  v_add_f32 v192, v33, v192
  v_add_f32 v192, v34, v192
  v_add_f32 v192, v35, v192
  v_add_f32 v192, v36, v192
  v_add_f32 v192, v37, v192
  v_add_f32 v192, v38, v192
  v_add_f32 v192, v39, v192
  v_add_f32 v192, v40, v192
  v_add_f32 v192, v41, v192
  v_add_f32 v192, v42, v192
  v_add_f32 v192, v43, v192
  v_add_f32 v192, v44, v192
  v_add_f32 v192, v45, v192
  v_add_f32 v192, v46, v192
  v_add_f32 v192, v47, v192
  v_add_f32 v193, v48, v49
  v_add_f32 v193, v50, v193
  v_add_f32 v193, v51, v193
  v_add_f32 v193, v52, v193
  v_add_f32 v193, v53, v193
  v_add_f32 v193, v54, v193
  v_add_f32 v193, v55, v193
  v_add_f32 v193, v56, v193
  v_add_f32 v193, v57, v193
  v_add_f32 v193, v58, v193
  v_add_f32 v193, v59, v193
  v_add_f32 v193, v60, v193
  v_add_f32 v193, v61, v193
  v_add_f32 v193, v62, v193
  v_add_f32 v193, v63, v193
  v_add_f32 v193, v64, v193
  v_add_f32 v193, v65, v193
  v_add_f32 v193, v66, v193
  v_add_f32 v193, v67, v193
  v_add_f32 v193, v68, v193
  v_add_f32 v193, v69, v193
  v_add_f32 v193, v70, v193
  v_add_f32 v193, v71, v193
  v_add_f32 v193, v72, v193
  v_add_f32 v193, v73, v193
  v_add_f32 v193, v74, v193
  v_add_f32 v193, v75, v193
  v_add_f32 v193, v76, v193
  v_add_f32 v193, v77, v193
  v_add_f32 v193, v78, v193
  v_add_f32 v193, v79, v193
  v_add_f32 v194, v80, v81
  v_add_f32 v194, v82, v194
  v_add_f32 v194, v83, v194
  v_add_f32 v194, v84, v194
  v_add_f32 v194, v85, v194
  v_add_f32 v194, v86, v194
  v_add_f32 v194, v87, v194
  v_add_f32 v194, v88, v194
  v_add_f32 v194, v89, v194
  v_add_f32 v194, v90, v194
  v_add_f32 v194, v91, v194
  v_add_f32 v194, v92, v194
  v_add_f32 v194, v93, v194
  v_add_f32 v194, v94, v194
  v_add_f32 v194, v95, v194
  v_add_f32 v194, v96, v194
  v_add_f32 v194, v97, v194
  v_add_f32 v194, v98, v194
  v_add_f32 v194, v99, v194
  v_add_f32 v194, v100, v194
  v_add_f32 v194, v101, v194
  v_add_f32 v194, v102, v194
  v_add_f32 v194, v103, v194
  v_add_f32 v194, v104, v194
  v_add_f32 v194, v105, v194
  v_add_f32 v194, v106, v194
  v_add_f32 v194, v107, v194
  v_add_f32 v194, v108, v194
  v_add_f32 v194, v109, v194
  v_add_f32 v194, v110, v194
  v_add_f32 v194, v111, v194
  v_add_f32 v195, v112, v113
  v_add_f32 v195, v114, v195
  v_add_f32 v195, v115, v195
  v_add_f32 v195, v116, v195
  v_add_f32 v195, v117, v195
  v_add_f32 v195, v118, v195
  v_add_f32 v195, v119, v195
  v_add_f32 v195, v120, v195
  v_add_f32 v195, v121, v195
  v_add_f32 v195, v122, v195
  v_add_f32 v195, v123, v195
  v_add_f32 v195, v124, v195
  v_add_f32 v195, v125, v195
  v_add_f32 v195, v126, v195
  v_add_f32 v195, v127, v195
  v_add_f32 v195, v128, v195
  v_add_f32 v195, v129, v195
  v_add_f32 v195, v130, v195
  v_add_f32 v195, v131, v195
  v_add_f32 v195, v132, v195
  v_add_f32 v195, v133, v195
  v_add_f32 v195, v134, v195
  v_add_f32 v195, v135, v195
  v_add_f32 v195, v136, v195
  v_add_f32 v195, v137, v195
  v_add_f32 v195, v138, v195
  v_add_f32 v195, v139, v195
  v_add_f32 v195, v140, v195
  v_add_f32 v195, v141, v195
  v_add_f32 v195, v142, v195
  v_add_f32 v195, v143, v195
  v_mov_b32 v188, 0
  v_mov_b32 v189, 0
  v_mov_b32 v190, 0
  v_mov_b32 v191, 0
  v_and_b32 v197, s27, v144
  v_lshlrev_b32 v198, 4, v148
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v16
  v_fmac_f32 v189, v196, v48
  v_fmac_f32 v190, v196, v80
  v_fmac_f32 v191, v196, v112
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v17
  v_fmac_f32 v189, v196, v49
  v_fmac_f32 v190, v196, v81
  v_fmac_f32 v191, v196, v113
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v18
  v_fmac_f32 v189, v196, v50
  v_fmac_f32 v190, v196, v82
  v_fmac_f32 v191, v196, v114
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v19
  v_fmac_f32 v189, v196, v51
  v_fmac_f32 v190, v196, v83
  v_fmac_f32 v191, v196, v115
  v_lshrrev_b32 v197, 4, v144
  v_and_b32 v197, s27, v197
  v_and_or_b32 v197, v148, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v32
  v_fmac_f32 v189, v196, v64
  v_fmac_f32 v190, v196, v96
  v_fmac_f32 v191, v196, v128
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v33
  v_fmac_f32 v189, v196, v65
  v_fmac_f32 v190, v196, v97
  v_fmac_f32 v191, v196, v129
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v34
  v_fmac_f32 v189, v196, v66
  v_fmac_f32 v190, v196, v98
  v_fmac_f32 v191, v196, v130
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v35
  v_fmac_f32 v189, v196, v67
  v_fmac_f32 v190, v196, v99
  v_fmac_f32 v191, v196, v131
  v_and_b32 v197, s27, v145
  v_lshlrev_b32 v198, 3, v148
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v20
  v_fmac_f32 v189, v196, v52
  v_fmac_f32 v190, v196, v84
  v_fmac_f32 v191, v196, v116
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v21
  v_fmac_f32 v189, v196, v53
  v_fmac_f32 v190, v196, v85
  v_fmac_f32 v191, v196, v117
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v22
  v_fmac_f32 v189, v196, v54
  v_fmac_f32 v190, v196, v86
  v_fmac_f32 v191, v196, v118
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v23
  v_fmac_f32 v189, v196, v55
  v_fmac_f32 v190, v196, v87
  v_fmac_f32 v191, v196, v119
  v_lshrrev_b32 v197, 4, v145
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 1, v148
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v36
  v_fmac_f32 v189, v196, v68
  v_fmac_f32 v190, v196, v100
  v_fmac_f32 v191, v196, v132
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v37
  v_fmac_f32 v189, v196, v69
  v_fmac_f32 v190, v196, v101
  v_fmac_f32 v191, v196, v133
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v38
  v_fmac_f32 v189, v196, v70
  v_fmac_f32 v190, v196, v102
  v_fmac_f32 v191, v196, v134
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v39
  v_fmac_f32 v189, v196, v71
  v_fmac_f32 v190, v196, v103
  v_fmac_f32 v191, v196, v135
  v_and_b32 v197, s27, v146
  v_lshlrev_b32 v198, 2, v148
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v24
  v_fmac_f32 v189, v196, v56
  v_fmac_f32 v190, v196, v88
  v_fmac_f32 v191, v196, v120
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v25
  v_fmac_f32 v189, v196, v57
  v_fmac_f32 v190, v196, v89
  v_fmac_f32 v191, v196, v121
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v26
  v_fmac_f32 v189, v196, v58
  v_fmac_f32 v190, v196, v90
  v_fmac_f32 v191, v196, v122
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v27
  v_fmac_f32 v189, v196, v59
  v_fmac_f32 v190, v196, v91
  v_fmac_f32 v191, v196, v123
  v_lshrrev_b32 v197, 4, v146
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 2, v148
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v40
  v_fmac_f32 v189, v196, v72
  v_fmac_f32 v190, v196, v104
  v_fmac_f32 v191, v196, v136
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v41
  v_fmac_f32 v189, v196, v73
  v_fmac_f32 v190, v196, v105
  v_fmac_f32 v191, v196, v137
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v42
  v_fmac_f32 v189, v196, v74
  v_fmac_f32 v190, v196, v106
  v_fmac_f32 v191, v196, v138
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v43
  v_fmac_f32 v189, v196, v75
  v_fmac_f32 v190, v196, v107
  v_fmac_f32 v191, v196, v139
  v_and_b32 v197, s27, v147
  v_lshlrev_b32 v198, 1, v148
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v28
  v_fmac_f32 v189, v196, v60
  v_fmac_f32 v190, v196, v92
  v_fmac_f32 v191, v196, v124
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v29
  v_fmac_f32 v189, v196, v61
  v_fmac_f32 v190, v196, v93
  v_fmac_f32 v191, v196, v125
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v30
  v_fmac_f32 v189, v196, v62
  v_fmac_f32 v190, v196, v94
  v_fmac_f32 v191, v196, v126
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v31
  v_fmac_f32 v189, v196, v63
  v_fmac_f32 v190, v196, v95
  v_fmac_f32 v191, v196, v127
  v_lshrrev_b32 v197, 4, v147
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 3, v148
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v44
  v_fmac_f32 v189, v196, v76
  v_fmac_f32 v190, v196, v108
  v_fmac_f32 v191, v196, v140
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v45
  v_fmac_f32 v189, v196, v77
  v_fmac_f32 v190, v196, v109
  v_fmac_f32 v191, v196, v141
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v46
  v_fmac_f32 v189, v196, v78
  v_fmac_f32 v190, v196, v110
  v_fmac_f32 v191, v196, v142
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v47
  v_fmac_f32 v189, v196, v79
  v_fmac_f32 v190, v196, v111
  v_fmac_f32 v191, v196, v143
  v_cvt_f32_f16 v199, v150
  v_cvt_f32_ubyte0 v196, v149
  v_mul_f32 v199, v199, v196
  v_lshrrev_b32 v200, 16, v150
  v_cvt_f32_f16 v200, v200
  v_cvt_f32_ubyte1 v196, v149
  v_mul_f32 v200, v200, v196
  v_fmac_f32 v172, v199, v188
  v_mul_f32 v196, v200, v192
  v_sub_f32 v172, v172, v196
  v_fmac_f32 v173, v199, v189
  v_mul_f32 v196, v200, v193
  v_sub_f32 v173, v173, v196
  v_fmac_f32 v174, v199, v190
  v_mul_f32 v196, v200, v194
  v_sub_f32 v174, v174, v196
  v_fmac_f32 v175, v199, v191
  v_mul_f32 v196, v200, v195
  v_sub_f32 v175, v175, v196
  v_mov_b32 v188, 0
  v_mov_b32 v189, 0
  v_mov_b32 v190, 0
  v_mov_b32 v191, 0
  v_and_b32 v197, s27, v151
  v_lshlrev_b32 v198, 4, v155
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v16
  v_fmac_f32 v189, v196, v48
  v_fmac_f32 v190, v196, v80
  v_fmac_f32 v191, v196, v112
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v17
  v_fmac_f32 v189, v196, v49
  v_fmac_f32 v190, v196, v81
  v_fmac_f32 v191, v196, v113
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v18
  v_fmac_f32 v189, v196, v50
  v_fmac_f32 v190, v196, v82
  v_fmac_f32 v191, v196, v114
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v19
  v_fmac_f32 v189, v196, v51
  v_fmac_f32 v190, v196, v83
  v_fmac_f32 v191, v196, v115
  v_lshrrev_b32 v197, 4, v151
  v_and_b32 v197, s27, v197
  v_and_or_b32 v197, v155, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v32
  v_fmac_f32 v189, v196, v64
  v_fmac_f32 v190, v196, v96
  v_fmac_f32 v191, v196, v128
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v33
  v_fmac_f32 v189, v196, v65
  v_fmac_f32 v190, v196, v97
  v_fmac_f32 v191, v196, v129
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v34
  v_fmac_f32 v189, v196, v66
  v_fmac_f32 v190, v196, v98
  v_fmac_f32 v191, v196, v130
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v35
  v_fmac_f32 v189, v196, v67
  v_fmac_f32 v190, v196, v99
  v_fmac_f32 v191, v196, v131
  v_and_b32 v197, s27, v152
  v_lshlrev_b32 v198, 3, v155
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v20
  v_fmac_f32 v189, v196, v52
  v_fmac_f32 v190, v196, v84
  v_fmac_f32 v191, v196, v116
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v21
  v_fmac_f32 v189, v196, v53
  v_fmac_f32 v190, v196, v85
  v_fmac_f32 v191, v196, v117
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v22
  v_fmac_f32 v189, v196, v54
  v_fmac_f32 v190, v196, v86
  v_fmac_f32 v191, v196, v118
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v23
  v_fmac_f32 v189, v196, v55
  v_fmac_f32 v190, v196, v87
  v_fmac_f32 v191, v196, v119
  v_lshrrev_b32 v197, 4, v152
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 1, v155
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v36
  v_fmac_f32 v189, v196, v68
  v_fmac_f32 v190, v196, v100
  v_fmac_f32 v191, v196, v132
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v37
  v_fmac_f32 v189, v196, v69
  v_fmac_f32 v190, v196, v101
  v_fmac_f32 v191, v196, v133
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v38
  v_fmac_f32 v189, v196, v70
  v_fmac_f32 v190, v196, v102
  v_fmac_f32 v191, v196, v134
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v39
  v_fmac_f32 v189, v196, v71
  v_fmac_f32 v190, v196, v103
  v_fmac_f32 v191, v196, v135
  v_and_b32 v197, s27, v153
  v_lshlrev_b32 v198, 2, v155
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v24
  v_fmac_f32 v189, v196, v56
  v_fmac_f32 v190, v196, v88
  v_fmac_f32 v191, v196, v120
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v25
  v_fmac_f32 v189, v196, v57
  v_fmac_f32 v190, v196, v89
  v_fmac_f32 v191, v196, v121
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v26
  v_fmac_f32 v189, v196, v58
  v_fmac_f32 v190, v196, v90
  v_fmac_f32 v191, v196, v122
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v27
  v_fmac_f32 v189, v196, v59
  v_fmac_f32 v190, v196, v91
  v_fmac_f32 v191, v196, v123
  v_lshrrev_b32 v197, 4, v153
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 2, v155
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v40
  v_fmac_f32 v189, v196, v72
  v_fmac_f32 v190, v196, v104
  v_fmac_f32 v191, v196, v136
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v41
  v_fmac_f32 v189, v196, v73
  v_fmac_f32 v190, v196, v105
  v_fmac_f32 v191, v196, v137
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v42
  v_fmac_f32 v189, v196, v74
  v_fmac_f32 v190, v196, v106
  v_fmac_f32 v191, v196, v138
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v43
  v_fmac_f32 v189, v196, v75
  v_fmac_f32 v190, v196, v107
  v_fmac_f32 v191, v196, v139
  v_and_b32 v197, s27, v154
  v_lshlrev_b32 v198, 1, v155
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v28
  v_fmac_f32 v189, v196, v60
  v_fmac_f32 v190, v196, v92
  v_fmac_f32 v191, v196, v124
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v29
  v_fmac_f32 v189, v196, v61
  v_fmac_f32 v190, v196, v93
  v_fmac_f32 v191, v196, v125
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v30
  v_fmac_f32 v189, v196, v62
  v_fmac_f32 v190, v196, v94
  v_fmac_f32 v191, v196, v126
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v31
  v_fmac_f32 v189, v196, v63
  v_fmac_f32 v190, v196, v95
  v_fmac_f32 v191, v196, v127
  v_lshrrev_b32 v197, 4, v154
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 3, v155
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v44
  v_fmac_f32 v189, v196, v76
  v_fmac_f32 v190, v196, v108
  v_fmac_f32 v191, v196, v140
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v45
  v_fmac_f32 v189, v196, v77
  v_fmac_f32 v190, v196, v109
  v_fmac_f32 v191, v196, v141
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v46
  v_fmac_f32 v189, v196, v78
  v_fmac_f32 v190, v196, v110
  v_fmac_f32 v191, v196, v142
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v47
  v_fmac_f32 v189, v196, v79
  v_fmac_f32 v190, v196, v111
  v_fmac_f32 v191, v196, v143
  v_cvt_f32_f16 v199, v157
  v_cvt_f32_ubyte0 v196, v156
  v_mul_f32 v199, v199, v196
  v_lshrrev_b32 v200, 16, v157
  v_cvt_f32_f16 v200, v200
  v_cvt_f32_ubyte1 v196, v156
  v_mul_f32 v200, v200, v196
  v_fmac_f32 v176, v199, v188
  v_mul_f32 v196, v200, v192
  v_sub_f32 v176, v176, v196
  v_fmac_f32 v177, v199, v189
  v_mul_f32 v196, v200, v193
  v_sub_f32 v177, v177, v196
  v_fmac_f32 v178, v199, v190
  v_mul_f32 v196, v200, v194
  v_sub_f32 v178, v178, v196
  v_fmac_f32 v179, v199, v191
  v_mul_f32 v196, v200, v195
  v_sub_f32 v179, v179, v196
  v_mov_b32 v188, 0
  v_mov_b32 v189, 0
  v_mov_b32 v190, 0
  v_mov_b32 v191, 0
  v_and_b32 v197, s27, v158
  v_lshlrev_b32 v198, 4, v162
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v16
  v_fmac_f32 v189, v196, v48
  v_fmac_f32 v190, v196, v80
  v_fmac_f32 v191, v196, v112
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v17
  v_fmac_f32 v189, v196, v49
  v_fmac_f32 v190, v196, v81
  v_fmac_f32 v191, v196, v113
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v18
  v_fmac_f32 v189, v196, v50
  v_fmac_f32 v190, v196, v82
  v_fmac_f32 v191, v196, v114
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v19
  v_fmac_f32 v189, v196, v51
  v_fmac_f32 v190, v196, v83
  v_fmac_f32 v191, v196, v115
  v_lshrrev_b32 v197, 4, v158
  v_and_b32 v197, s27, v197
  v_and_or_b32 v197, v162, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v32
  v_fmac_f32 v189, v196, v64
  v_fmac_f32 v190, v196, v96
  v_fmac_f32 v191, v196, v128
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v33
  v_fmac_f32 v189, v196, v65
  v_fmac_f32 v190, v196, v97
  v_fmac_f32 v191, v196, v129
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v34
  v_fmac_f32 v189, v196, v66
  v_fmac_f32 v190, v196, v98
  v_fmac_f32 v191, v196, v130
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v35
  v_fmac_f32 v189, v196, v67
  v_fmac_f32 v190, v196, v99
  v_fmac_f32 v191, v196, v131
  v_and_b32 v197, s27, v159
  v_lshlrev_b32 v198, 3, v162
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v20
  v_fmac_f32 v189, v196, v52
  v_fmac_f32 v190, v196, v84
  v_fmac_f32 v191, v196, v116
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v21
  v_fmac_f32 v189, v196, v53
  v_fmac_f32 v190, v196, v85
  v_fmac_f32 v191, v196, v117
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v22
  v_fmac_f32 v189, v196, v54
  v_fmac_f32 v190, v196, v86
  v_fmac_f32 v191, v196, v118
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v23
  v_fmac_f32 v189, v196, v55
  v_fmac_f32 v190, v196, v87
  v_fmac_f32 v191, v196, v119
  v_lshrrev_b32 v197, 4, v159
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 1, v162
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v36
  v_fmac_f32 v189, v196, v68
  v_fmac_f32 v190, v196, v100
  v_fmac_f32 v191, v196, v132
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v37
  v_fmac_f32 v189, v196, v69
  v_fmac_f32 v190, v196, v101
  v_fmac_f32 v191, v196, v133
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v38
  v_fmac_f32 v189, v196, v70
  v_fmac_f32 v190, v196, v102
  v_fmac_f32 v191, v196, v134
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v39
  v_fmac_f32 v189, v196, v71
  v_fmac_f32 v190, v196, v103
  v_fmac_f32 v191, v196, v135
  v_and_b32 v197, s27, v160
  v_lshlrev_b32 v198, 2, v162
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v24
  v_fmac_f32 v189, v196, v56
  v_fmac_f32 v190, v196, v88
  v_fmac_f32 v191, v196, v120
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v25
  v_fmac_f32 v189, v196, v57
  v_fmac_f32 v190, v196, v89
  v_fmac_f32 v191, v196, v121
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v26
  v_fmac_f32 v189, v196, v58
  v_fmac_f32 v190, v196, v90
  v_fmac_f32 v191, v196, v122
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v27
  v_fmac_f32 v189, v196, v59
  v_fmac_f32 v190, v196, v91
  v_fmac_f32 v191, v196, v123
  v_lshrrev_b32 v197, 4, v160
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 2, v162
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v40
  v_fmac_f32 v189, v196, v72
  v_fmac_f32 v190, v196, v104
  v_fmac_f32 v191, v196, v136
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v41
  v_fmac_f32 v189, v196, v73
  v_fmac_f32 v190, v196, v105
  v_fmac_f32 v191, v196, v137
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v42
  v_fmac_f32 v189, v196, v74
  v_fmac_f32 v190, v196, v106
  v_fmac_f32 v191, v196, v138
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v43
  v_fmac_f32 v189, v196, v75
  v_fmac_f32 v190, v196, v107
  v_fmac_f32 v191, v196, v139
  v_and_b32 v197, s27, v161
  v_lshlrev_b32 v198, 1, v162
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v28
  v_fmac_f32 v189, v196, v60
  v_fmac_f32 v190, v196, v92
  v_fmac_f32 v191, v196, v124
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v29
  v_fmac_f32 v189, v196, v61
  v_fmac_f32 v190, v196, v93
  v_fmac_f32 v191, v196, v125
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v30
  v_fmac_f32 v189, v196, v62
  v_fmac_f32 v190, v196, v94
  v_fmac_f32 v191, v196, v126
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v31
  v_fmac_f32 v189, v196, v63
  v_fmac_f32 v190, v196, v95
  v_fmac_f32 v191, v196, v127
  v_lshrrev_b32 v197, 4, v161
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 3, v162
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v44
  v_fmac_f32 v189, v196, v76
  v_fmac_f32 v190, v196, v108
  v_fmac_f32 v191, v196, v140
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v45
  v_fmac_f32 v189, v196, v77
  v_fmac_f32 v190, v196, v109
  v_fmac_f32 v191, v196, v141
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v46
  v_fmac_f32 v189, v196, v78
  v_fmac_f32 v190, v196, v110
  v_fmac_f32 v191, v196, v142
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v47
  v_fmac_f32 v189, v196, v79
  v_fmac_f32 v190, v196, v111
  v_fmac_f32 v191, v196, v143
  v_cvt_f32_f16 v199, v164
  v_cvt_f32_ubyte0 v196, v163
  v_mul_f32 v199, v199, v196
  v_lshrrev_b32 v200, 16, v164
  v_cvt_f32_f16 v200, v200
  v_cvt_f32_ubyte1 v196, v163
  v_mul_f32 v200, v200, v196
  v_fmac_f32 v180, v199, v188
  v_mul_f32 v196, v200, v192
  v_sub_f32 v180, v180, v196
  v_fmac_f32 v181, v199, v189
  v_mul_f32 v196, v200, v193
  v_sub_f32 v181, v181, v196
  v_fmac_f32 v182, v199, v190
  v_mul_f32 v196, v200, v194
  v_sub_f32 v182, v182, v196
  v_fmac_f32 v183, v199, v191
  v_mul_f32 v196, v200, v195
  v_sub_f32 v183, v183, v196
  v_mov_b32 v188, 0
  v_mov_b32 v189, 0
  v_mov_b32 v190, 0
  v_mov_b32 v191, 0
  v_and_b32 v197, s27, v165
  v_lshlrev_b32 v198, 4, v169
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v16
  v_fmac_f32 v189, v196, v48
  v_fmac_f32 v190, v196, v80
  v_fmac_f32 v191, v196, v112
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v17
  v_fmac_f32 v189, v196, v49
  v_fmac_f32 v190, v196, v81
  v_fmac_f32 v191, v196, v113
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v18
  v_fmac_f32 v189, v196, v50
  v_fmac_f32 v190, v196, v82
  v_fmac_f32 v191, v196, v114
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v19
  v_fmac_f32 v189, v196, v51
  v_fmac_f32 v190, v196, v83
  v_fmac_f32 v191, v196, v115
  v_lshrrev_b32 v197, 4, v165
  v_and_b32 v197, s27, v197
  v_and_or_b32 v197, v169, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v32
  v_fmac_f32 v189, v196, v64
  v_fmac_f32 v190, v196, v96
  v_fmac_f32 v191, v196, v128
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v33
  v_fmac_f32 v189, v196, v65
  v_fmac_f32 v190, v196, v97
  v_fmac_f32 v191, v196, v129
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v34
  v_fmac_f32 v189, v196, v66
  v_fmac_f32 v190, v196, v98
  v_fmac_f32 v191, v196, v130
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v35
  v_fmac_f32 v189, v196, v67
  v_fmac_f32 v190, v196, v99
  v_fmac_f32 v191, v196, v131
  v_and_b32 v197, s27, v166
  v_lshlrev_b32 v198, 3, v169
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v20
  v_fmac_f32 v189, v196, v52
  v_fmac_f32 v190, v196, v84
  v_fmac_f32 v191, v196, v116
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v21
  v_fmac_f32 v189, v196, v53
  v_fmac_f32 v190, v196, v85
  v_fmac_f32 v191, v196, v117
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v22
  v_fmac_f32 v189, v196, v54
  v_fmac_f32 v190, v196, v86
  v_fmac_f32 v191, v196, v118
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v23
  v_fmac_f32 v189, v196, v55
  v_fmac_f32 v190, v196, v87
  v_fmac_f32 v191, v196, v119
  v_lshrrev_b32 v197, 4, v166
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 1, v169
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v36
  v_fmac_f32 v189, v196, v68
  v_fmac_f32 v190, v196, v100
  v_fmac_f32 v191, v196, v132
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v37
  v_fmac_f32 v189, v196, v69
  v_fmac_f32 v190, v196, v101
  v_fmac_f32 v191, v196, v133
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v38
  v_fmac_f32 v189, v196, v70
  v_fmac_f32 v190, v196, v102
  v_fmac_f32 v191, v196, v134
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v39
  v_fmac_f32 v189, v196, v71
  v_fmac_f32 v190, v196, v103
  v_fmac_f32 v191, v196, v135
  v_and_b32 v197, s27, v167
  v_lshlrev_b32 v198, 2, v169
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v24
  v_fmac_f32 v189, v196, v56
  v_fmac_f32 v190, v196, v88
  v_fmac_f32 v191, v196, v120
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v25
  v_fmac_f32 v189, v196, v57
  v_fmac_f32 v190, v196, v89
  v_fmac_f32 v191, v196, v121
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v26
  v_fmac_f32 v189, v196, v58
  v_fmac_f32 v190, v196, v90
  v_fmac_f32 v191, v196, v122
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v27
  v_fmac_f32 v189, v196, v59
  v_fmac_f32 v190, v196, v91
  v_fmac_f32 v191, v196, v123
  v_lshrrev_b32 v197, 4, v167
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 2, v169
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v40
  v_fmac_f32 v189, v196, v72
  v_fmac_f32 v190, v196, v104
  v_fmac_f32 v191, v196, v136
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v41
  v_fmac_f32 v189, v196, v73
  v_fmac_f32 v190, v196, v105
  v_fmac_f32 v191, v196, v137
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v42
  v_fmac_f32 v189, v196, v74
  v_fmac_f32 v190, v196, v106
  v_fmac_f32 v191, v196, v138
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v43
  v_fmac_f32 v189, v196, v75
  v_fmac_f32 v190, v196, v107
  v_fmac_f32 v191, v196, v139
  v_and_b32 v197, s27, v168
  v_lshlrev_b32 v198, 1, v169
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v28
  v_fmac_f32 v189, v196, v60
  v_fmac_f32 v190, v196, v92
  v_fmac_f32 v191, v196, v124
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v29
  v_fmac_f32 v189, v196, v61
  v_fmac_f32 v190, v196, v93
  v_fmac_f32 v191, v196, v125
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v30
  v_fmac_f32 v189, v196, v62
  v_fmac_f32 v190, v196, v94
  v_fmac_f32 v191, v196, v126
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v31
  v_fmac_f32 v189, v196, v63
  v_fmac_f32 v190, v196, v95
  v_fmac_f32 v191, v196, v127
  v_lshrrev_b32 v197, 4, v168
  v_and_b32 v197, s27, v197
  v_lshrrev_b32 v198, 3, v169
  v_and_or_b32 v197, v198, s29, v197
  v_cvt_f32_ubyte0 v196, v197
  v_fmac_f32 v188, v196, v44
  v_fmac_f32 v189, v196, v76
  v_fmac_f32 v190, v196, v108
  v_fmac_f32 v191, v196, v140
  v_cvt_f32_ubyte1 v196, v197
  v_fmac_f32 v188, v196, v45
  v_fmac_f32 v189, v196, v77
  v_fmac_f32 v190, v196, v109
  v_fmac_f32 v191, v196, v141
  v_cvt_f32_ubyte2 v196, v197
  v_fmac_f32 v188, v196, v46
  v_fmac_f32 v189, v196, v78
  v_fmac_f32 v190, v196, v110
  v_fmac_f32 v191, v196, v142
  v_cvt_f32_ubyte3 v196, v197
  v_fmac_f32 v188, v196, v47
  v_fmac_f32 v189, v196, v79
  v_fmac_f32 v190, v196, v111
  v_fmac_f32 v191, v196, v143
  v_cvt_f32_f16 v199, v171
  v_cvt_f32_ubyte0 v196, v170
  v_mul_f32 v199, v199, v196
  v_lshrrev_b32 v200, 16, v171
  v_cvt_f32_f16 v200, v200
  v_cvt_f32_ubyte1 v196, v170
  v_mul_f32 v200, v200, v196
  v_fmac_f32 v184, v199, v188
  v_mul_f32 v196, v200, v192
  v_sub_f32 v184, v184, v196
  v_fmac_f32 v185, v199, v189
  v_mul_f32 v196, v200, v193
  v_sub_f32 v185, v185, v196
  v_fmac_f32 v186, v199, v190
  v_mul_f32 v196, v200, v194
  v_sub_f32 v186, v186, v196
  v_fmac_f32 v187, v199, v191
  v_mul_f32 v196, v200, v195
  v_sub_f32 v187, v187, v196
  v_add_nc_u32 v2, s20, v2
  v_add_nc_u32 v3, s21, v3
  v_add_nc_u32 v4, s22, v4
  v_add_nc_u32 v5, s23, v5
  v_add_nc_u32 v6, s24, v6
  s_sub_u32 s18, s18, 1
  s_cmp_lg_u32 s18, 0
  s_cbranch_scc1 .Lloop
  ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v172, v172, v16
  v_add_f32 v173, v173, v17
  v_add_f32 v174, v174, v18
  v_add_f32 v175, v175, v19
  v_add_f32 v176, v176, v20
  v_add_f32 v177, v177, v21
  v_add_f32 v178, v178, v22
  v_add_f32 v179, v179, v23
  v_add_f32 v180, v180, v24
  v_add_f32 v181, v181, v25
  v_add_f32 v182, v182, v26
  v_add_f32 v183, v183, v27
  v_add_f32 v184, v184, v28
  v_add_f32 v185, v185, v29
  v_add_f32 v186, v186, v30
  v_add_f32 v187, v187, v31
  ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v172, v172, v16
  v_add_f32 v173, v173, v17
  v_add_f32 v174, v174, v18
  v_add_f32 v175, v175, v19
  v_add_f32 v176, v176, v20
  v_add_f32 v177, v177, v21
  v_add_f32 v178, v178, v22
  v_add_f32 v179, v179, v23
  v_add_f32 v180, v180, v24
  v_add_f32 v181, v181, v25
  v_add_f32 v182, v182, v26
  v_add_f32 v183, v183, v27
  v_add_f32 v184, v184, v28
  v_add_f32 v185, v185, v29
  v_add_f32 v186, v186, v30
  v_add_f32 v187, v187, v31
  ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v172, v172, v16
  v_add_f32 v173, v173, v17
  v_add_f32 v174, v174, v18
  v_add_f32 v175, v175, v19
  v_add_f32 v176, v176, v20
  v_add_f32 v177, v177, v21
  v_add_f32 v178, v178, v22
  v_add_f32 v179, v179, v23
  v_add_f32 v180, v180, v24
  v_add_f32 v181, v181, v25
  v_add_f32 v182, v182, v26
  v_add_f32 v183, v183, v27
  v_add_f32 v184, v184, v28
  v_add_f32 v185, v185, v29
  v_add_f32 v186, v186, v30
  v_add_f32 v187, v187, v31
  ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v172, v172, v16
  v_add_f32 v173, v173, v17
  v_add_f32 v174, v174, v18
  v_add_f32 v175, v175, v19
  v_add_f32 v176, v176, v20
  v_add_f32 v177, v177, v21
  v_add_f32 v178, v178, v22
  v_add_f32 v179, v179, v23
  v_add_f32 v180, v180, v24
  v_add_f32 v181, v181, v25
  v_add_f32 v182, v182, v26
  v_add_f32 v183, v183, v27
  v_add_f32 v184, v184, v28
  v_add_f32 v185, v185, v29
  v_add_f32 v186, v186, v30
  v_add_f32 v187, v187, v31
  ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v172, v172, v16
  v_add_f32 v173, v173, v17
  v_add_f32 v174, v174, v18
  v_add_f32 v175, v175, v19
  v_add_f32 v176, v176, v20
  v_add_f32 v177, v177, v21
  v_add_f32 v178, v178, v22
  v_add_f32 v179, v179, v23
  v_add_f32 v180, v180, v24
  v_add_f32 v181, v181, v25
  v_add_f32 v182, v182, v26
  v_add_f32 v183, v183, v27
  v_add_f32 v184, v184, v28
  v_add_f32 v185, v185, v29
  v_add_f32 v186, v186, v30
  v_add_f32 v187, v187, v31
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
  s_lshl_b32 s17, s16, 2
  s_cmp_le_u32 s13, 0
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v172
  v_mov_b32 v33, v176
  v_mov_b32 v34, v180
  v_mov_b32 v35, v184
  s_add_u32 s24, s56, s17
  s_addc_u32 s25, s57, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s13, 1
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v173
  v_mov_b32 v33, v177
  v_mov_b32 v34, v181
  v_mov_b32 v35, v185
  s_add_u32 s24, s58, s17
  s_addc_u32 s25, s59, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s13, 2
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v174
  v_mov_b32 v33, v178
  v_mov_b32 v34, v182
  v_mov_b32 v35, v186
  s_add_u32 s24, s60, s17
  s_addc_u32 s25, s61, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s13, 3
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v175
  v_mov_b32 v33, v179
  v_mov_b32 v34, v183
  v_mov_b32 v35, v187
  s_add_u32 s24, s62, s17
  s_addc_u32 s25, s63, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
.Ldone:
  s_endpgm
