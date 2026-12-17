; gemv_q8_mt_kernel.inc - RDNA2 (gfx1032).
;     tools/gen_gemv_mt.py q8  > gemv_q8_mt_kernel.s
;     tools/gen_gemv_mt.py q5k > gemv_q5k_mt_kernel.s
;   // doc: y_t[r] = sum_k W[r][k] x_t[k] for up to 4 tokens t per launch, so every weight
;   byte is read once for 4 tokens. One wave = 4 rows, 8 waves per 256-thread
;   workgroup, grid N * 8 work-items (N % 4 == 0; the last workgroup may be
;   partial). Each lane owns one 32-value sub-block per iteration (1024 columns
;   per iteration, K % 1024 == 0) and keeps that sub-block of all 4 tokens' x in
;   registers; a weight value is decoded once and multiplied into 4 sums.
;   // doc: kernarg: +0 W0, +8 W1, +16 x, +24 y, +32 u32 K, +36 u32 ntok (1..4),
;            +40 u32 x stride, +44 u32 y stride (bytes), +48 W2, +56 W3
;     q8:  W0 = Q8_0-SoA q bytes [N][K], W1 = f16 scales [N][K / 32]
;     q5k: W0 = Q, W1 = QH, W2 = S, W3 = D (repacked Q5_K, see gen_gemv_k.py)
;   Tokens t >= ntok read token ntok - 1 and store nothing.
; Generated from gemv_q8_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_q8_mt_kd, amd_gemv_q8_mt_code, 48, 0, RSRC1_GFX10(208), RSRC2_KARG_TGIDX
amd_gemv_q8_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 16, V(1)               ; v_readfirstlane_b32 s16, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(5)                    ; s_lshl_b32 s17, s2, 5
    S_SOP2      SOP2_LSHL_B32, 16, 16, IK(2)                   ; s_lshl_b32 s16, s16, 2
    S_SOP2      SOP2_ADD_U32, 16, 17, 16                       ; s_add_u32 s16, s17, s16
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(7), 1                  ; v_lshlrev_b32_e32 v2, 7, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(5), 1                  ; v_lshlrev_b32_e32 v3, 5, v1
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(1), 1                  ; v_lshlrev_b32_e32 v4, 1, v1
    V_VOP1      VOP1_MOV_B32, 180, IK(0)                       ; v_mov_b32_e32 v180, 0
    V_VOP1      VOP1_MOV_B32, 181, IK(0)                       ; v_mov_b32_e32 v181, 0
    V_VOP1      VOP1_MOV_B32, 182, IK(0)                       ; v_mov_b32_e32 v182, 0
    V_VOP1      VOP1_MOV_B32, 183, IK(0)                       ; v_mov_b32_e32 v183, 0
    V_VOP1      VOP1_MOV_B32, 184, IK(0)                       ; v_mov_b32_e32 v184, 0
    V_VOP1      VOP1_MOV_B32, 185, IK(0)                       ; v_mov_b32_e32 v185, 0
    V_VOP1      VOP1_MOV_B32, 186, IK(0)                       ; v_mov_b32_e32 v186, 0
    V_VOP1      VOP1_MOV_B32, 187, IK(0)                       ; v_mov_b32_e32 v187, 0
    V_VOP1      VOP1_MOV_B32, 188, IK(0)                       ; v_mov_b32_e32 v188, 0
    V_VOP1      VOP1_MOV_B32, 189, IK(0)                       ; v_mov_b32_e32 v189, 0
    V_VOP1      VOP1_MOV_B32, 190, IK(0)                       ; v_mov_b32_e32 v190, 0
    V_VOP1      VOP1_MOV_B32, 191, IK(0)                       ; v_mov_b32_e32 v191, 0
    V_VOP1      VOP1_MOV_B32, 192, IK(0)                       ; v_mov_b32_e32 v192, 0
    V_VOP1      VOP1_MOV_B32, 193, IK(0)                       ; v_mov_b32_e32 v193, 0
    V_VOP1      VOP1_MOV_B32, 194, IK(0)                       ; v_mov_b32_e32 v194, 0
    V_VOP1      VOP1_MOV_B32, 195, IK(0)                       ; v_mov_b32_e32 v195, 0
    S_SOP1      SOP1_MOV_B32, 27, LIT                          ; s_mov_b32 s27, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOP1      SOP1_MOV_B32, 29, LIT                          ; s_mov_b32 s29, 0x80808080
    dd          0x80808080
    S_SOP1      SOP1_MOV_B32, 30, LIT                          ; s_mov_b32 s30, 0xc3000000
    dd          0xC3000000
    S_SOPK      SOPK_MOVK_I32, 20, 0x1000                      ; s_movk_i32 s20, 0x1000
    S_SOPK      SOPK_MOVK_I32, 21, 0x400                       ; s_movk_i32 s21, 0x400
    S_SOPK      SOPK_MOVK_I32, 22, 0x40                        ; s_movk_i32 s22, 0x40
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHR_B32, 18, 12, IK(10)                  ; s_lshr_b32 s18, s12, 10
    S_SOP2      SOP2_SUB_U32, 19, 13, IK(1)                    ; s_sub_u32 s19, s13, 1
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(0)                    ; s_min_u32 s17, s19, 0
    S_SOP2      SOP2_MUL_I32, 17, 17, 14                       ; s_mul_i32 s17, s17, s14
    S_SOP2      SOP2_ADD_U32, 48, 8, 17                        ; s_add_u32 s48, s8, s17
    S_SOP2      SOP2_ADDC_U32, 49, 9, IK(0)                    ; s_addc_u32 s49, s9, 0
    S_SOP2      SOP2_MUL_I32, 17, 15, IK(0)                    ; s_mul_i32 s17, s15, 0
    S_SOP2      SOP2_ADD_U32, 56, 10, 17                       ; s_add_u32 s56, s10, s17
    S_SOP2      SOP2_ADDC_U32, 57, 11, IK(0)                   ; s_addc_u32 s57, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(1)                    ; s_min_u32 s17, s19, 1
    S_SOP2      SOP2_MUL_I32, 17, 17, 14                       ; s_mul_i32 s17, s17, s14
    S_SOP2      SOP2_ADD_U32, 50, 8, 17                        ; s_add_u32 s50, s8, s17
    S_SOP2      SOP2_ADDC_U32, 51, 9, IK(0)                    ; s_addc_u32 s51, s9, 0
    S_SOP2      SOP2_MUL_I32, 17, 15, IK(1)                    ; s_mul_i32 s17, s15, 1
    S_SOP2      SOP2_ADD_U32, 58, 10, 17                       ; s_add_u32 s58, s10, s17
    S_SOP2      SOP2_ADDC_U32, 59, 11, IK(0)                   ; s_addc_u32 s59, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(2)                    ; s_min_u32 s17, s19, 2
    S_SOP2      SOP2_MUL_I32, 17, 17, 14                       ; s_mul_i32 s17, s17, s14
    S_SOP2      SOP2_ADD_U32, 52, 8, 17                        ; s_add_u32 s52, s8, s17
    S_SOP2      SOP2_ADDC_U32, 53, 9, IK(0)                    ; s_addc_u32 s53, s9, 0
    S_SOP2      SOP2_MUL_I32, 17, 15, IK(2)                    ; s_mul_i32 s17, s15, 2
    S_SOP2      SOP2_ADD_U32, 60, 10, 17                       ; s_add_u32 s60, s10, s17
    S_SOP2      SOP2_ADDC_U32, 61, 11, IK(0)                   ; s_addc_u32 s61, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(3)                    ; s_min_u32 s17, s19, 3
    S_SOP2      SOP2_MUL_I32, 17, 17, 14                       ; s_mul_i32 s17, s17, s14
    S_SOP2      SOP2_ADD_U32, 54, 8, 17                        ; s_add_u32 s54, s8, s17
    S_SOP2      SOP2_ADDC_U32, 55, 9, IK(0)                    ; s_addc_u32 s55, s9, 0
    S_SOP2      SOP2_MUL_I32, 17, 15, IK(3)                    ; s_mul_i32 s17, s15, 3
    S_SOP2      SOP2_ADD_U32, 62, 10, 17                       ; s_add_u32 s62, s10, s17
    S_SOP2      SOP2_ADDC_U32, 63, 11, IK(0)                   ; s_addc_u32 s63, s11, 0
    S_SOP1      SOP1_MOV_B32, 26, 12                           ; s_mov_b32 s26, s12
    S_SOP2      SOP2_MUL_I32, 17, 16, 26                       ; s_mul_i32 s17, s16, s26
    S_SOP2      SOP2_ADD_U32, 64, 4, 17                        ; s_add_u32 s64, s4, s17
    S_SOP2      SOP2_ADDC_U32, 65, 5, IK(0)                    ; s_addc_u32 s65, s5, 0
    S_SOP2      SOP2_ADD_U32, 66, 64, 26                       ; s_add_u32 s66, s64, s26
    S_SOP2      SOP2_ADDC_U32, 67, 65, IK(0)                   ; s_addc_u32 s67, s65, 0
    S_SOP2      SOP2_ADD_U32, 68, 66, 26                       ; s_add_u32 s68, s66, s26
    S_SOP2      SOP2_ADDC_U32, 69, 67, IK(0)                   ; s_addc_u32 s69, s67, 0
    S_SOP2      SOP2_ADD_U32, 70, 68, 26                       ; s_add_u32 s70, s68, s26
    S_SOP2      SOP2_ADDC_U32, 71, 69, IK(0)                   ; s_addc_u32 s71, s69, 0
    S_SOP2      SOP2_LSHR_B32, 26, 12, IK(4)                   ; s_lshr_b32 s26, s12, 4
    S_SOP2      SOP2_MUL_I32, 17, 16, 26                       ; s_mul_i32 s17, s16, s26
    S_SOP2      SOP2_ADD_U32, 72, 6, 17                        ; s_add_u32 s72, s6, s17
    S_SOP2      SOP2_ADDC_U32, 73, 7, IK(0)                    ; s_addc_u32 s73, s7, 0
    S_SOP2      SOP2_ADD_U32, 74, 72, 26                       ; s_add_u32 s74, s72, s26
    S_SOP2      SOP2_ADDC_U32, 75, 73, IK(0)                   ; s_addc_u32 s75, s73, 0
    S_SOP2      SOP2_ADD_U32, 76, 74, 26                       ; s_add_u32 s76, s74, s26
    S_SOP2      SOP2_ADDC_U32, 77, 75, IK(0)                   ; s_addc_u32 s77, s75, 0
    S_SOP2      SOP2_ADD_U32, 78, 76, 26                       ; s_add_u32 s78, s76, s26
    S_SOP2      SOP2_ADDC_U32, 79, 77, IK(0)                   ; s_addc_u32 s79, s77, 0
    S_SOPC      SOPC_CMP_EQ_U32, 18, IK(0)                     ; s_cmp_eq_u32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .loop                       ; s_cbranch_scc0 .Lloop
    S_SOP1      SOP1_MOV_B32, 18, IK(1)                        ; s_mov_b32 s18, 1
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, LIT                   ; s_mov_b32 exec_lo, 0xffff
    dd          0x0000FFFF
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 48, 0              ; global_load_dwordx4 v[16:19], v2, s[48:49]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 2, 48, 16             ; global_load_dwordx4 v[20:23], v2, s[48:49] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 48, 32             ; global_load_dwordx4 v[24:27], v2, s[48:49] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 2, 48, 48             ; global_load_dwordx4 v[28:31], v2, s[48:49] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 48, 64             ; global_load_dwordx4 v[32:35], v2, s[48:49] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 2, 48, 80             ; global_load_dwordx4 v[36:39], v2, s[48:49] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 2, 48, 96             ; global_load_dwordx4 v[40:43], v2, s[48:49] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 2, 48, 112            ; global_load_dwordx4 v[44:47], v2, s[48:49] offset:112
    G_LOADX     GLOBAL_LOAD_DWORDX4, 48, 2, 50, 0              ; global_load_dwordx4 v[48:51], v2, s[50:51]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 52, 2, 50, 16             ; global_load_dwordx4 v[52:55], v2, s[50:51] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 56, 2, 50, 32             ; global_load_dwordx4 v[56:59], v2, s[50:51] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 60, 2, 50, 48             ; global_load_dwordx4 v[60:63], v2, s[50:51] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 2, 50, 64             ; global_load_dwordx4 v[64:67], v2, s[50:51] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 68, 2, 50, 80             ; global_load_dwordx4 v[68:71], v2, s[50:51] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 72, 2, 50, 96             ; global_load_dwordx4 v[72:75], v2, s[50:51] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 76, 2, 50, 112            ; global_load_dwordx4 v[76:79], v2, s[50:51] offset:112
    G_LOADX     GLOBAL_LOAD_DWORDX4, 80, 2, 52, 0              ; global_load_dwordx4 v[80:83], v2, s[52:53]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 84, 2, 52, 16             ; global_load_dwordx4 v[84:87], v2, s[52:53] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 88, 2, 52, 32             ; global_load_dwordx4 v[88:91], v2, s[52:53] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 92, 2, 52, 48             ; global_load_dwordx4 v[92:95], v2, s[52:53] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 96, 2, 52, 64             ; global_load_dwordx4 v[96:99], v2, s[52:53] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 100, 2, 52, 80            ; global_load_dwordx4 v[100:103], v2, s[52:53] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 104, 2, 52, 96            ; global_load_dwordx4 v[104:107], v2, s[52:53] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 108, 2, 52, 112           ; global_load_dwordx4 v[108:111], v2, s[52:53] offset:112
    G_LOADX     GLOBAL_LOAD_DWORDX4, 112, 2, 54, 0             ; global_load_dwordx4 v[112:115], v2, s[54:55]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 116, 2, 54, 16            ; global_load_dwordx4 v[116:119], v2, s[54:55] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 120, 2, 54, 32            ; global_load_dwordx4 v[120:123], v2, s[54:55] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 124, 2, 54, 48            ; global_load_dwordx4 v[124:127], v2, s[54:55] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 128, 2, 54, 64            ; global_load_dwordx4 v[128:131], v2, s[54:55] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 132, 2, 54, 80            ; global_load_dwordx4 v[132:135], v2, s[54:55] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 136, 2, 54, 96            ; global_load_dwordx4 v[136:139], v2, s[54:55] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 140, 2, 54, 112           ; global_load_dwordx4 v[140:143], v2, s[54:55] offset:112
    G_LOADX     GLOBAL_LOAD_DWORDX4, 144, 3, 64, 0             ; global_load_dwordx4 v[144:147], v3, s[64:65]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 148, 3, 64, 16            ; global_load_dwordx4 v[148:151], v3, s[64:65] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 152, 4, 72, 0              ; global_load_ushort v152, v4, s[72:73]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 153, 3, 66, 0             ; global_load_dwordx4 v[153:156], v3, s[66:67]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 157, 3, 66, 16            ; global_load_dwordx4 v[157:160], v3, s[66:67] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 161, 4, 74, 0              ; global_load_ushort v161, v4, s[74:75]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 162, 3, 68, 0             ; global_load_dwordx4 v[162:165], v3, s[68:69]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 166, 3, 68, 16            ; global_load_dwordx4 v[166:169], v3, s[68:69] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 170, 4, 76, 0              ; global_load_ushort v170, v4, s[76:77]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 171, 3, 70, 0             ; global_load_dwordx4 v[171:174], v3, s[70:71]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 175, 3, 70, 16            ; global_load_dwordx4 v[175:178], v3, s[70:71] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 179, 4, 78, 0              ; global_load_ushort v179, v4, s[78:79]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_ADD_F32, 200, V(16), 17                   ; v_add_f32_e32 v200, v16, v17
    V_VOP2      VOP2_ADD_F32, 200, V(18), 200                  ; v_add_f32_e32 v200, v18, v200
    V_VOP2      VOP2_ADD_F32, 200, V(19), 200                  ; v_add_f32_e32 v200, v19, v200
    V_VOP2      VOP2_ADD_F32, 200, V(20), 200                  ; v_add_f32_e32 v200, v20, v200
    V_VOP2      VOP2_ADD_F32, 200, V(21), 200                  ; v_add_f32_e32 v200, v21, v200
    V_VOP2      VOP2_ADD_F32, 200, V(22), 200                  ; v_add_f32_e32 v200, v22, v200
    V_VOP2      VOP2_ADD_F32, 200, V(23), 200                  ; v_add_f32_e32 v200, v23, v200
    V_VOP2      VOP2_ADD_F32, 200, V(24), 200                  ; v_add_f32_e32 v200, v24, v200
    V_VOP2      VOP2_ADD_F32, 200, V(25), 200                  ; v_add_f32_e32 v200, v25, v200
    V_VOP2      VOP2_ADD_F32, 200, V(26), 200                  ; v_add_f32_e32 v200, v26, v200
    V_VOP2      VOP2_ADD_F32, 200, V(27), 200                  ; v_add_f32_e32 v200, v27, v200
    V_VOP2      VOP2_ADD_F32, 200, V(28), 200                  ; v_add_f32_e32 v200, v28, v200
    V_VOP2      VOP2_ADD_F32, 200, V(29), 200                  ; v_add_f32_e32 v200, v29, v200
    V_VOP2      VOP2_ADD_F32, 200, V(30), 200                  ; v_add_f32_e32 v200, v30, v200
    V_VOP2      VOP2_ADD_F32, 200, V(31), 200                  ; v_add_f32_e32 v200, v31, v200
    V_VOP2      VOP2_ADD_F32, 200, V(32), 200                  ; v_add_f32_e32 v200, v32, v200
    V_VOP2      VOP2_ADD_F32, 200, V(33), 200                  ; v_add_f32_e32 v200, v33, v200
    V_VOP2      VOP2_ADD_F32, 200, V(34), 200                  ; v_add_f32_e32 v200, v34, v200
    V_VOP2      VOP2_ADD_F32, 200, V(35), 200                  ; v_add_f32_e32 v200, v35, v200
    V_VOP2      VOP2_ADD_F32, 200, V(36), 200                  ; v_add_f32_e32 v200, v36, v200
    V_VOP2      VOP2_ADD_F32, 200, V(37), 200                  ; v_add_f32_e32 v200, v37, v200
    V_VOP2      VOP2_ADD_F32, 200, V(38), 200                  ; v_add_f32_e32 v200, v38, v200
    V_VOP2      VOP2_ADD_F32, 200, V(39), 200                  ; v_add_f32_e32 v200, v39, v200
    V_VOP2      VOP2_ADD_F32, 200, V(40), 200                  ; v_add_f32_e32 v200, v40, v200
    V_VOP2      VOP2_ADD_F32, 200, V(41), 200                  ; v_add_f32_e32 v200, v41, v200
    V_VOP2      VOP2_ADD_F32, 200, V(42), 200                  ; v_add_f32_e32 v200, v42, v200
    V_VOP2      VOP2_ADD_F32, 200, V(43), 200                  ; v_add_f32_e32 v200, v43, v200
    V_VOP2      VOP2_ADD_F32, 200, V(44), 200                  ; v_add_f32_e32 v200, v44, v200
    V_VOP2      VOP2_ADD_F32, 200, V(45), 200                  ; v_add_f32_e32 v200, v45, v200
    V_VOP2      VOP2_ADD_F32, 200, V(46), 200                  ; v_add_f32_e32 v200, v46, v200
    V_VOP2      VOP2_ADD_F32, 200, V(47), 200                  ; v_add_f32_e32 v200, v47, v200
    V_VOP2      VOP2_ADD_F32, 201, V(48), 49                   ; v_add_f32_e32 v201, v48, v49
    V_VOP2      VOP2_ADD_F32, 201, V(50), 201                  ; v_add_f32_e32 v201, v50, v201
    V_VOP2      VOP2_ADD_F32, 201, V(51), 201                  ; v_add_f32_e32 v201, v51, v201
    V_VOP2      VOP2_ADD_F32, 201, V(52), 201                  ; v_add_f32_e32 v201, v52, v201
    V_VOP2      VOP2_ADD_F32, 201, V(53), 201                  ; v_add_f32_e32 v201, v53, v201
    V_VOP2      VOP2_ADD_F32, 201, V(54), 201                  ; v_add_f32_e32 v201, v54, v201
    V_VOP2      VOP2_ADD_F32, 201, V(55), 201                  ; v_add_f32_e32 v201, v55, v201
    V_VOP2      VOP2_ADD_F32, 201, V(56), 201                  ; v_add_f32_e32 v201, v56, v201
    V_VOP2      VOP2_ADD_F32, 201, V(57), 201                  ; v_add_f32_e32 v201, v57, v201
    V_VOP2      VOP2_ADD_F32, 201, V(58), 201                  ; v_add_f32_e32 v201, v58, v201
    V_VOP2      VOP2_ADD_F32, 201, V(59), 201                  ; v_add_f32_e32 v201, v59, v201
    V_VOP2      VOP2_ADD_F32, 201, V(60), 201                  ; v_add_f32_e32 v201, v60, v201
    V_VOP2      VOP2_ADD_F32, 201, V(61), 201                  ; v_add_f32_e32 v201, v61, v201
    V_VOP2      VOP2_ADD_F32, 201, V(62), 201                  ; v_add_f32_e32 v201, v62, v201
    V_VOP2      VOP2_ADD_F32, 201, V(63), 201                  ; v_add_f32_e32 v201, v63, v201
    V_VOP2      VOP2_ADD_F32, 201, V(64), 201                  ; v_add_f32_e32 v201, v64, v201
    V_VOP2      VOP2_ADD_F32, 201, V(65), 201                  ; v_add_f32_e32 v201, v65, v201
    V_VOP2      VOP2_ADD_F32, 201, V(66), 201                  ; v_add_f32_e32 v201, v66, v201
    V_VOP2      VOP2_ADD_F32, 201, V(67), 201                  ; v_add_f32_e32 v201, v67, v201
    V_VOP2      VOP2_ADD_F32, 201, V(68), 201                  ; v_add_f32_e32 v201, v68, v201
    V_VOP2      VOP2_ADD_F32, 201, V(69), 201                  ; v_add_f32_e32 v201, v69, v201
    V_VOP2      VOP2_ADD_F32, 201, V(70), 201                  ; v_add_f32_e32 v201, v70, v201
    V_VOP2      VOP2_ADD_F32, 201, V(71), 201                  ; v_add_f32_e32 v201, v71, v201
    V_VOP2      VOP2_ADD_F32, 201, V(72), 201                  ; v_add_f32_e32 v201, v72, v201
    V_VOP2      VOP2_ADD_F32, 201, V(73), 201                  ; v_add_f32_e32 v201, v73, v201
    V_VOP2      VOP2_ADD_F32, 201, V(74), 201                  ; v_add_f32_e32 v201, v74, v201
    V_VOP2      VOP2_ADD_F32, 201, V(75), 201                  ; v_add_f32_e32 v201, v75, v201
    V_VOP2      VOP2_ADD_F32, 201, V(76), 201                  ; v_add_f32_e32 v201, v76, v201
    V_VOP2      VOP2_ADD_F32, 201, V(77), 201                  ; v_add_f32_e32 v201, v77, v201
    V_VOP2      VOP2_ADD_F32, 201, V(78), 201                  ; v_add_f32_e32 v201, v78, v201
    V_VOP2      VOP2_ADD_F32, 201, V(79), 201                  ; v_add_f32_e32 v201, v79, v201
    V_VOP2      VOP2_ADD_F32, 202, V(80), 81                   ; v_add_f32_e32 v202, v80, v81
    V_VOP2      VOP2_ADD_F32, 202, V(82), 202                  ; v_add_f32_e32 v202, v82, v202
    V_VOP2      VOP2_ADD_F32, 202, V(83), 202                  ; v_add_f32_e32 v202, v83, v202
    V_VOP2      VOP2_ADD_F32, 202, V(84), 202                  ; v_add_f32_e32 v202, v84, v202
    V_VOP2      VOP2_ADD_F32, 202, V(85), 202                  ; v_add_f32_e32 v202, v85, v202
    V_VOP2      VOP2_ADD_F32, 202, V(86), 202                  ; v_add_f32_e32 v202, v86, v202
    V_VOP2      VOP2_ADD_F32, 202, V(87), 202                  ; v_add_f32_e32 v202, v87, v202
    V_VOP2      VOP2_ADD_F32, 202, V(88), 202                  ; v_add_f32_e32 v202, v88, v202
    V_VOP2      VOP2_ADD_F32, 202, V(89), 202                  ; v_add_f32_e32 v202, v89, v202
    V_VOP2      VOP2_ADD_F32, 202, V(90), 202                  ; v_add_f32_e32 v202, v90, v202
    V_VOP2      VOP2_ADD_F32, 202, V(91), 202                  ; v_add_f32_e32 v202, v91, v202
    V_VOP2      VOP2_ADD_F32, 202, V(92), 202                  ; v_add_f32_e32 v202, v92, v202
    V_VOP2      VOP2_ADD_F32, 202, V(93), 202                  ; v_add_f32_e32 v202, v93, v202
    V_VOP2      VOP2_ADD_F32, 202, V(94), 202                  ; v_add_f32_e32 v202, v94, v202
    V_VOP2      VOP2_ADD_F32, 202, V(95), 202                  ; v_add_f32_e32 v202, v95, v202
    V_VOP2      VOP2_ADD_F32, 202, V(96), 202                  ; v_add_f32_e32 v202, v96, v202
    V_VOP2      VOP2_ADD_F32, 202, V(97), 202                  ; v_add_f32_e32 v202, v97, v202
    V_VOP2      VOP2_ADD_F32, 202, V(98), 202                  ; v_add_f32_e32 v202, v98, v202
    V_VOP2      VOP2_ADD_F32, 202, V(99), 202                  ; v_add_f32_e32 v202, v99, v202
    V_VOP2      VOP2_ADD_F32, 202, V(100), 202                 ; v_add_f32_e32 v202, v100, v202
    V_VOP2      VOP2_ADD_F32, 202, V(101), 202                 ; v_add_f32_e32 v202, v101, v202
    V_VOP2      VOP2_ADD_F32, 202, V(102), 202                 ; v_add_f32_e32 v202, v102, v202
    V_VOP2      VOP2_ADD_F32, 202, V(103), 202                 ; v_add_f32_e32 v202, v103, v202
    V_VOP2      VOP2_ADD_F32, 202, V(104), 202                 ; v_add_f32_e32 v202, v104, v202
    V_VOP2      VOP2_ADD_F32, 202, V(105), 202                 ; v_add_f32_e32 v202, v105, v202
    V_VOP2      VOP2_ADD_F32, 202, V(106), 202                 ; v_add_f32_e32 v202, v106, v202
    V_VOP2      VOP2_ADD_F32, 202, V(107), 202                 ; v_add_f32_e32 v202, v107, v202
    V_VOP2      VOP2_ADD_F32, 202, V(108), 202                 ; v_add_f32_e32 v202, v108, v202
    V_VOP2      VOP2_ADD_F32, 202, V(109), 202                 ; v_add_f32_e32 v202, v109, v202
    V_VOP2      VOP2_ADD_F32, 202, V(110), 202                 ; v_add_f32_e32 v202, v110, v202
    V_VOP2      VOP2_ADD_F32, 202, V(111), 202                 ; v_add_f32_e32 v202, v111, v202
    V_VOP2      VOP2_ADD_F32, 203, V(112), 113                 ; v_add_f32_e32 v203, v112, v113
    V_VOP2      VOP2_ADD_F32, 203, V(114), 203                 ; v_add_f32_e32 v203, v114, v203
    V_VOP2      VOP2_ADD_F32, 203, V(115), 203                 ; v_add_f32_e32 v203, v115, v203
    V_VOP2      VOP2_ADD_F32, 203, V(116), 203                 ; v_add_f32_e32 v203, v116, v203
    V_VOP2      VOP2_ADD_F32, 203, V(117), 203                 ; v_add_f32_e32 v203, v117, v203
    V_VOP2      VOP2_ADD_F32, 203, V(118), 203                 ; v_add_f32_e32 v203, v118, v203
    V_VOP2      VOP2_ADD_F32, 203, V(119), 203                 ; v_add_f32_e32 v203, v119, v203
    V_VOP2      VOP2_ADD_F32, 203, V(120), 203                 ; v_add_f32_e32 v203, v120, v203
    V_VOP2      VOP2_ADD_F32, 203, V(121), 203                 ; v_add_f32_e32 v203, v121, v203
    V_VOP2      VOP2_ADD_F32, 203, V(122), 203                 ; v_add_f32_e32 v203, v122, v203
    V_VOP2      VOP2_ADD_F32, 203, V(123), 203                 ; v_add_f32_e32 v203, v123, v203
    V_VOP2      VOP2_ADD_F32, 203, V(124), 203                 ; v_add_f32_e32 v203, v124, v203
    V_VOP2      VOP2_ADD_F32, 203, V(125), 203                 ; v_add_f32_e32 v203, v125, v203
    V_VOP2      VOP2_ADD_F32, 203, V(126), 203                 ; v_add_f32_e32 v203, v126, v203
    V_VOP2      VOP2_ADD_F32, 203, V(127), 203                 ; v_add_f32_e32 v203, v127, v203
    V_VOP2      VOP2_ADD_F32, 203, V(128), 203                 ; v_add_f32_e32 v203, v128, v203
    V_VOP2      VOP2_ADD_F32, 203, V(129), 203                 ; v_add_f32_e32 v203, v129, v203
    V_VOP2      VOP2_ADD_F32, 203, V(130), 203                 ; v_add_f32_e32 v203, v130, v203
    V_VOP2      VOP2_ADD_F32, 203, V(131), 203                 ; v_add_f32_e32 v203, v131, v203
    V_VOP2      VOP2_ADD_F32, 203, V(132), 203                 ; v_add_f32_e32 v203, v132, v203
    V_VOP2      VOP2_ADD_F32, 203, V(133), 203                 ; v_add_f32_e32 v203, v133, v203
    V_VOP2      VOP2_ADD_F32, 203, V(134), 203                 ; v_add_f32_e32 v203, v134, v203
    V_VOP2      VOP2_ADD_F32, 203, V(135), 203                 ; v_add_f32_e32 v203, v135, v203
    V_VOP2      VOP2_ADD_F32, 203, V(136), 203                 ; v_add_f32_e32 v203, v136, v203
    V_VOP2      VOP2_ADD_F32, 203, V(137), 203                 ; v_add_f32_e32 v203, v137, v203
    V_VOP2      VOP2_ADD_F32, 203, V(138), 203                 ; v_add_f32_e32 v203, v138, v203
    V_VOP2      VOP2_ADD_F32, 203, V(139), 203                 ; v_add_f32_e32 v203, v139, v203
    V_VOP2      VOP2_ADD_F32, 203, V(140), 203                 ; v_add_f32_e32 v203, v140, v203
    V_VOP2      VOP2_ADD_F32, 203, V(141), 203                 ; v_add_f32_e32 v203, v141, v203
    V_VOP2      VOP2_ADD_F32, 203, V(142), 203                 ; v_add_f32_e32 v203, v142, v203
    V_VOP2      VOP2_ADD_F32, 203, V(143), 203                 ; v_add_f32_e32 v203, v143, v203
    V_VOP1      VOP1_MOV_B32, 196, IK(0)                       ; v_mov_b32_e32 v196, 0
    V_VOP1      VOP1_MOV_B32, 197, IK(0)                       ; v_mov_b32_e32 v197, 0
    V_VOP1      VOP1_MOV_B32, 198, IK(0)                       ; v_mov_b32_e32 v198, 0
    V_VOP1      VOP1_MOV_B32, 199, IK(0)                       ; v_mov_b32_e32 v199, 0
    V_VOP2      VOP2_XOR_B32, 205, 29, 144                     ; v_xor_b32_e32 v205, s29, v144
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 16                 ; v_fmac_f32_e32 v196, v204, v16
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 48                 ; v_fmac_f32_e32 v197, v204, v48
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 80                 ; v_fmac_f32_e32 v198, v204, v80
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 112                ; v_fmac_f32_e32 v199, v204, v112
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 17                 ; v_fmac_f32_e32 v196, v204, v17
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 49                 ; v_fmac_f32_e32 v197, v204, v49
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 81                 ; v_fmac_f32_e32 v198, v204, v81
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 113                ; v_fmac_f32_e32 v199, v204, v113
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 18                 ; v_fmac_f32_e32 v196, v204, v18
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 50                 ; v_fmac_f32_e32 v197, v204, v50
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 82                 ; v_fmac_f32_e32 v198, v204, v82
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 114                ; v_fmac_f32_e32 v199, v204, v114
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 19                 ; v_fmac_f32_e32 v196, v204, v19
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 51                 ; v_fmac_f32_e32 v197, v204, v51
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 83                 ; v_fmac_f32_e32 v198, v204, v83
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 115                ; v_fmac_f32_e32 v199, v204, v115
    V_VOP2      VOP2_XOR_B32, 205, 29, 145                     ; v_xor_b32_e32 v205, s29, v145
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 20                 ; v_fmac_f32_e32 v196, v204, v20
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 52                 ; v_fmac_f32_e32 v197, v204, v52
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 84                 ; v_fmac_f32_e32 v198, v204, v84
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 116                ; v_fmac_f32_e32 v199, v204, v116
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 21                 ; v_fmac_f32_e32 v196, v204, v21
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 53                 ; v_fmac_f32_e32 v197, v204, v53
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 85                 ; v_fmac_f32_e32 v198, v204, v85
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 117                ; v_fmac_f32_e32 v199, v204, v117
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 22                 ; v_fmac_f32_e32 v196, v204, v22
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 54                 ; v_fmac_f32_e32 v197, v204, v54
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 86                 ; v_fmac_f32_e32 v198, v204, v86
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 118                ; v_fmac_f32_e32 v199, v204, v118
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 23                 ; v_fmac_f32_e32 v196, v204, v23
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 55                 ; v_fmac_f32_e32 v197, v204, v55
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 87                 ; v_fmac_f32_e32 v198, v204, v87
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 119                ; v_fmac_f32_e32 v199, v204, v119
    V_VOP2      VOP2_XOR_B32, 205, 29, 146                     ; v_xor_b32_e32 v205, s29, v146
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 24                 ; v_fmac_f32_e32 v196, v204, v24
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 56                 ; v_fmac_f32_e32 v197, v204, v56
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 88                 ; v_fmac_f32_e32 v198, v204, v88
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 120                ; v_fmac_f32_e32 v199, v204, v120
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 25                 ; v_fmac_f32_e32 v196, v204, v25
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 57                 ; v_fmac_f32_e32 v197, v204, v57
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 89                 ; v_fmac_f32_e32 v198, v204, v89
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 121                ; v_fmac_f32_e32 v199, v204, v121
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 26                 ; v_fmac_f32_e32 v196, v204, v26
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 58                 ; v_fmac_f32_e32 v197, v204, v58
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 90                 ; v_fmac_f32_e32 v198, v204, v90
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 122                ; v_fmac_f32_e32 v199, v204, v122
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 27                 ; v_fmac_f32_e32 v196, v204, v27
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 59                 ; v_fmac_f32_e32 v197, v204, v59
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 91                 ; v_fmac_f32_e32 v198, v204, v91
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 123                ; v_fmac_f32_e32 v199, v204, v123
    V_VOP2      VOP2_XOR_B32, 205, 29, 147                     ; v_xor_b32_e32 v205, s29, v147
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 28                 ; v_fmac_f32_e32 v196, v204, v28
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 60                 ; v_fmac_f32_e32 v197, v204, v60
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 92                 ; v_fmac_f32_e32 v198, v204, v92
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 124                ; v_fmac_f32_e32 v199, v204, v124
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 29                 ; v_fmac_f32_e32 v196, v204, v29
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 61                 ; v_fmac_f32_e32 v197, v204, v61
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 93                 ; v_fmac_f32_e32 v198, v204, v93
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 125                ; v_fmac_f32_e32 v199, v204, v125
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 30                 ; v_fmac_f32_e32 v196, v204, v30
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 62                 ; v_fmac_f32_e32 v197, v204, v62
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 94                 ; v_fmac_f32_e32 v198, v204, v94
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 126                ; v_fmac_f32_e32 v199, v204, v126
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 31                 ; v_fmac_f32_e32 v196, v204, v31
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 63                 ; v_fmac_f32_e32 v197, v204, v63
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 95                 ; v_fmac_f32_e32 v198, v204, v95
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 127                ; v_fmac_f32_e32 v199, v204, v127
    V_VOP2      VOP2_XOR_B32, 205, 29, 148                     ; v_xor_b32_e32 v205, s29, v148
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 32                 ; v_fmac_f32_e32 v196, v204, v32
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 64                 ; v_fmac_f32_e32 v197, v204, v64
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 96                 ; v_fmac_f32_e32 v198, v204, v96
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 128                ; v_fmac_f32_e32 v199, v204, v128
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 33                 ; v_fmac_f32_e32 v196, v204, v33
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 65                 ; v_fmac_f32_e32 v197, v204, v65
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 97                 ; v_fmac_f32_e32 v198, v204, v97
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 129                ; v_fmac_f32_e32 v199, v204, v129
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 34                 ; v_fmac_f32_e32 v196, v204, v34
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 66                 ; v_fmac_f32_e32 v197, v204, v66
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 98                 ; v_fmac_f32_e32 v198, v204, v98
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 130                ; v_fmac_f32_e32 v199, v204, v130
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 35                 ; v_fmac_f32_e32 v196, v204, v35
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 67                 ; v_fmac_f32_e32 v197, v204, v67
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 99                 ; v_fmac_f32_e32 v198, v204, v99
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 131                ; v_fmac_f32_e32 v199, v204, v131
    V_VOP2      VOP2_XOR_B32, 205, 29, 149                     ; v_xor_b32_e32 v205, s29, v149
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 36                 ; v_fmac_f32_e32 v196, v204, v36
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 68                 ; v_fmac_f32_e32 v197, v204, v68
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 100                ; v_fmac_f32_e32 v198, v204, v100
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 132                ; v_fmac_f32_e32 v199, v204, v132
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 37                 ; v_fmac_f32_e32 v196, v204, v37
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 69                 ; v_fmac_f32_e32 v197, v204, v69
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 101                ; v_fmac_f32_e32 v198, v204, v101
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 133                ; v_fmac_f32_e32 v199, v204, v133
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 38                 ; v_fmac_f32_e32 v196, v204, v38
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 70                 ; v_fmac_f32_e32 v197, v204, v70
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 102                ; v_fmac_f32_e32 v198, v204, v102
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 134                ; v_fmac_f32_e32 v199, v204, v134
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 39                 ; v_fmac_f32_e32 v196, v204, v39
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 71                 ; v_fmac_f32_e32 v197, v204, v71
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 103                ; v_fmac_f32_e32 v198, v204, v103
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 135                ; v_fmac_f32_e32 v199, v204, v135
    V_VOP2      VOP2_XOR_B32, 205, 29, 150                     ; v_xor_b32_e32 v205, s29, v150
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 40                 ; v_fmac_f32_e32 v196, v204, v40
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 72                 ; v_fmac_f32_e32 v197, v204, v72
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 104                ; v_fmac_f32_e32 v198, v204, v104
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 136                ; v_fmac_f32_e32 v199, v204, v136
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 41                 ; v_fmac_f32_e32 v196, v204, v41
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 73                 ; v_fmac_f32_e32 v197, v204, v73
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 105                ; v_fmac_f32_e32 v198, v204, v105
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 137                ; v_fmac_f32_e32 v199, v204, v137
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 42                 ; v_fmac_f32_e32 v196, v204, v42
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 74                 ; v_fmac_f32_e32 v197, v204, v74
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 106                ; v_fmac_f32_e32 v198, v204, v106
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 138                ; v_fmac_f32_e32 v199, v204, v138
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 43                 ; v_fmac_f32_e32 v196, v204, v43
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 75                 ; v_fmac_f32_e32 v197, v204, v75
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 107                ; v_fmac_f32_e32 v198, v204, v107
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 139                ; v_fmac_f32_e32 v199, v204, v139
    V_VOP2      VOP2_XOR_B32, 205, 29, 151                     ; v_xor_b32_e32 v205, s29, v151
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 44                 ; v_fmac_f32_e32 v196, v204, v44
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 76                 ; v_fmac_f32_e32 v197, v204, v76
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 108                ; v_fmac_f32_e32 v198, v204, v108
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 140                ; v_fmac_f32_e32 v199, v204, v140
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 45                 ; v_fmac_f32_e32 v196, v204, v45
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 77                 ; v_fmac_f32_e32 v197, v204, v77
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 109                ; v_fmac_f32_e32 v198, v204, v109
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 141                ; v_fmac_f32_e32 v199, v204, v141
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 46                 ; v_fmac_f32_e32 v196, v204, v46
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 78                 ; v_fmac_f32_e32 v197, v204, v78
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 110                ; v_fmac_f32_e32 v198, v204, v110
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 142                ; v_fmac_f32_e32 v199, v204, v142
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 47                 ; v_fmac_f32_e32 v196, v204, v47
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 79                 ; v_fmac_f32_e32 v197, v204, v79
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 111                ; v_fmac_f32_e32 v198, v204, v111
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 143                ; v_fmac_f32_e32 v199, v204, v143
    V_VOP2      VOP2_FMAC_F32, 196, 30, 200                    ; v_fmac_f32_e32 v196, s30, v200
    V_VOP2      VOP2_FMAC_F32, 197, 30, 201                    ; v_fmac_f32_e32 v197, s30, v201
    V_VOP2      VOP2_FMAC_F32, 198, 30, 202                    ; v_fmac_f32_e32 v198, s30, v202
    V_VOP2      VOP2_FMAC_F32, 199, 30, 203                    ; v_fmac_f32_e32 v199, s30, v203
    V_VOP1      VOP1_CVT_F32_F16, 206, V(152)                  ; v_cvt_f32_f16_e32 v206, v152
    V_VOP2      VOP2_FMAC_F32, 180, V(206), 196                ; v_fmac_f32_e32 v180, v206, v196
    V_VOP2      VOP2_FMAC_F32, 181, V(206), 197                ; v_fmac_f32_e32 v181, v206, v197
    V_VOP2      VOP2_FMAC_F32, 182, V(206), 198                ; v_fmac_f32_e32 v182, v206, v198
    V_VOP2      VOP2_FMAC_F32, 183, V(206), 199                ; v_fmac_f32_e32 v183, v206, v199
    V_VOP1      VOP1_MOV_B32, 196, IK(0)                       ; v_mov_b32_e32 v196, 0
    V_VOP1      VOP1_MOV_B32, 197, IK(0)                       ; v_mov_b32_e32 v197, 0
    V_VOP1      VOP1_MOV_B32, 198, IK(0)                       ; v_mov_b32_e32 v198, 0
    V_VOP1      VOP1_MOV_B32, 199, IK(0)                       ; v_mov_b32_e32 v199, 0
    V_VOP2      VOP2_XOR_B32, 205, 29, 153                     ; v_xor_b32_e32 v205, s29, v153
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 16                 ; v_fmac_f32_e32 v196, v204, v16
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 48                 ; v_fmac_f32_e32 v197, v204, v48
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 80                 ; v_fmac_f32_e32 v198, v204, v80
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 112                ; v_fmac_f32_e32 v199, v204, v112
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 17                 ; v_fmac_f32_e32 v196, v204, v17
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 49                 ; v_fmac_f32_e32 v197, v204, v49
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 81                 ; v_fmac_f32_e32 v198, v204, v81
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 113                ; v_fmac_f32_e32 v199, v204, v113
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 18                 ; v_fmac_f32_e32 v196, v204, v18
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 50                 ; v_fmac_f32_e32 v197, v204, v50
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 82                 ; v_fmac_f32_e32 v198, v204, v82
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 114                ; v_fmac_f32_e32 v199, v204, v114
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 19                 ; v_fmac_f32_e32 v196, v204, v19
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 51                 ; v_fmac_f32_e32 v197, v204, v51
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 83                 ; v_fmac_f32_e32 v198, v204, v83
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 115                ; v_fmac_f32_e32 v199, v204, v115
    V_VOP2      VOP2_XOR_B32, 205, 29, 154                     ; v_xor_b32_e32 v205, s29, v154
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 20                 ; v_fmac_f32_e32 v196, v204, v20
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 52                 ; v_fmac_f32_e32 v197, v204, v52
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 84                 ; v_fmac_f32_e32 v198, v204, v84
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 116                ; v_fmac_f32_e32 v199, v204, v116
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 21                 ; v_fmac_f32_e32 v196, v204, v21
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 53                 ; v_fmac_f32_e32 v197, v204, v53
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 85                 ; v_fmac_f32_e32 v198, v204, v85
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 117                ; v_fmac_f32_e32 v199, v204, v117
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 22                 ; v_fmac_f32_e32 v196, v204, v22
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 54                 ; v_fmac_f32_e32 v197, v204, v54
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 86                 ; v_fmac_f32_e32 v198, v204, v86
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 118                ; v_fmac_f32_e32 v199, v204, v118
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 23                 ; v_fmac_f32_e32 v196, v204, v23
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 55                 ; v_fmac_f32_e32 v197, v204, v55
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 87                 ; v_fmac_f32_e32 v198, v204, v87
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 119                ; v_fmac_f32_e32 v199, v204, v119
    V_VOP2      VOP2_XOR_B32, 205, 29, 155                     ; v_xor_b32_e32 v205, s29, v155
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 24                 ; v_fmac_f32_e32 v196, v204, v24
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 56                 ; v_fmac_f32_e32 v197, v204, v56
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 88                 ; v_fmac_f32_e32 v198, v204, v88
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 120                ; v_fmac_f32_e32 v199, v204, v120
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 25                 ; v_fmac_f32_e32 v196, v204, v25
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 57                 ; v_fmac_f32_e32 v197, v204, v57
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 89                 ; v_fmac_f32_e32 v198, v204, v89
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 121                ; v_fmac_f32_e32 v199, v204, v121
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 26                 ; v_fmac_f32_e32 v196, v204, v26
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 58                 ; v_fmac_f32_e32 v197, v204, v58
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 90                 ; v_fmac_f32_e32 v198, v204, v90
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 122                ; v_fmac_f32_e32 v199, v204, v122
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 27                 ; v_fmac_f32_e32 v196, v204, v27
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 59                 ; v_fmac_f32_e32 v197, v204, v59
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 91                 ; v_fmac_f32_e32 v198, v204, v91
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 123                ; v_fmac_f32_e32 v199, v204, v123
    V_VOP2      VOP2_XOR_B32, 205, 29, 156                     ; v_xor_b32_e32 v205, s29, v156
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 28                 ; v_fmac_f32_e32 v196, v204, v28
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 60                 ; v_fmac_f32_e32 v197, v204, v60
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 92                 ; v_fmac_f32_e32 v198, v204, v92
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 124                ; v_fmac_f32_e32 v199, v204, v124
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 29                 ; v_fmac_f32_e32 v196, v204, v29
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 61                 ; v_fmac_f32_e32 v197, v204, v61
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 93                 ; v_fmac_f32_e32 v198, v204, v93
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 125                ; v_fmac_f32_e32 v199, v204, v125
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 30                 ; v_fmac_f32_e32 v196, v204, v30
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 62                 ; v_fmac_f32_e32 v197, v204, v62
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 94                 ; v_fmac_f32_e32 v198, v204, v94
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 126                ; v_fmac_f32_e32 v199, v204, v126
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 31                 ; v_fmac_f32_e32 v196, v204, v31
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 63                 ; v_fmac_f32_e32 v197, v204, v63
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 95                 ; v_fmac_f32_e32 v198, v204, v95
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 127                ; v_fmac_f32_e32 v199, v204, v127
    V_VOP2      VOP2_XOR_B32, 205, 29, 157                     ; v_xor_b32_e32 v205, s29, v157
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 32                 ; v_fmac_f32_e32 v196, v204, v32
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 64                 ; v_fmac_f32_e32 v197, v204, v64
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 96                 ; v_fmac_f32_e32 v198, v204, v96
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 128                ; v_fmac_f32_e32 v199, v204, v128
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 33                 ; v_fmac_f32_e32 v196, v204, v33
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 65                 ; v_fmac_f32_e32 v197, v204, v65
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 97                 ; v_fmac_f32_e32 v198, v204, v97
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 129                ; v_fmac_f32_e32 v199, v204, v129
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 34                 ; v_fmac_f32_e32 v196, v204, v34
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 66                 ; v_fmac_f32_e32 v197, v204, v66
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 98                 ; v_fmac_f32_e32 v198, v204, v98
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 130                ; v_fmac_f32_e32 v199, v204, v130
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 35                 ; v_fmac_f32_e32 v196, v204, v35
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 67                 ; v_fmac_f32_e32 v197, v204, v67
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 99                 ; v_fmac_f32_e32 v198, v204, v99
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 131                ; v_fmac_f32_e32 v199, v204, v131
    V_VOP2      VOP2_XOR_B32, 205, 29, 158                     ; v_xor_b32_e32 v205, s29, v158
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 36                 ; v_fmac_f32_e32 v196, v204, v36
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 68                 ; v_fmac_f32_e32 v197, v204, v68
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 100                ; v_fmac_f32_e32 v198, v204, v100
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 132                ; v_fmac_f32_e32 v199, v204, v132
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 37                 ; v_fmac_f32_e32 v196, v204, v37
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 69                 ; v_fmac_f32_e32 v197, v204, v69
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 101                ; v_fmac_f32_e32 v198, v204, v101
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 133                ; v_fmac_f32_e32 v199, v204, v133
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 38                 ; v_fmac_f32_e32 v196, v204, v38
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 70                 ; v_fmac_f32_e32 v197, v204, v70
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 102                ; v_fmac_f32_e32 v198, v204, v102
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 134                ; v_fmac_f32_e32 v199, v204, v134
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 39                 ; v_fmac_f32_e32 v196, v204, v39
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 71                 ; v_fmac_f32_e32 v197, v204, v71
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 103                ; v_fmac_f32_e32 v198, v204, v103
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 135                ; v_fmac_f32_e32 v199, v204, v135
    V_VOP2      VOP2_XOR_B32, 205, 29, 159                     ; v_xor_b32_e32 v205, s29, v159
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 40                 ; v_fmac_f32_e32 v196, v204, v40
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 72                 ; v_fmac_f32_e32 v197, v204, v72
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 104                ; v_fmac_f32_e32 v198, v204, v104
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 136                ; v_fmac_f32_e32 v199, v204, v136
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 41                 ; v_fmac_f32_e32 v196, v204, v41
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 73                 ; v_fmac_f32_e32 v197, v204, v73
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 105                ; v_fmac_f32_e32 v198, v204, v105
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 137                ; v_fmac_f32_e32 v199, v204, v137
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 42                 ; v_fmac_f32_e32 v196, v204, v42
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 74                 ; v_fmac_f32_e32 v197, v204, v74
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 106                ; v_fmac_f32_e32 v198, v204, v106
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 138                ; v_fmac_f32_e32 v199, v204, v138
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 43                 ; v_fmac_f32_e32 v196, v204, v43
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 75                 ; v_fmac_f32_e32 v197, v204, v75
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 107                ; v_fmac_f32_e32 v198, v204, v107
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 139                ; v_fmac_f32_e32 v199, v204, v139
    V_VOP2      VOP2_XOR_B32, 205, 29, 160                     ; v_xor_b32_e32 v205, s29, v160
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 44                 ; v_fmac_f32_e32 v196, v204, v44
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 76                 ; v_fmac_f32_e32 v197, v204, v76
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 108                ; v_fmac_f32_e32 v198, v204, v108
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 140                ; v_fmac_f32_e32 v199, v204, v140
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 45                 ; v_fmac_f32_e32 v196, v204, v45
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 77                 ; v_fmac_f32_e32 v197, v204, v77
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 109                ; v_fmac_f32_e32 v198, v204, v109
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 141                ; v_fmac_f32_e32 v199, v204, v141
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 46                 ; v_fmac_f32_e32 v196, v204, v46
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 78                 ; v_fmac_f32_e32 v197, v204, v78
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 110                ; v_fmac_f32_e32 v198, v204, v110
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 142                ; v_fmac_f32_e32 v199, v204, v142
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 47                 ; v_fmac_f32_e32 v196, v204, v47
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 79                 ; v_fmac_f32_e32 v197, v204, v79
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 111                ; v_fmac_f32_e32 v198, v204, v111
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 143                ; v_fmac_f32_e32 v199, v204, v143
    V_VOP2      VOP2_FMAC_F32, 196, 30, 200                    ; v_fmac_f32_e32 v196, s30, v200
    V_VOP2      VOP2_FMAC_F32, 197, 30, 201                    ; v_fmac_f32_e32 v197, s30, v201
    V_VOP2      VOP2_FMAC_F32, 198, 30, 202                    ; v_fmac_f32_e32 v198, s30, v202
    V_VOP2      VOP2_FMAC_F32, 199, 30, 203                    ; v_fmac_f32_e32 v199, s30, v203
    V_VOP1      VOP1_CVT_F32_F16, 206, V(161)                  ; v_cvt_f32_f16_e32 v206, v161
    V_VOP2      VOP2_FMAC_F32, 184, V(206), 196                ; v_fmac_f32_e32 v184, v206, v196
    V_VOP2      VOP2_FMAC_F32, 185, V(206), 197                ; v_fmac_f32_e32 v185, v206, v197
    V_VOP2      VOP2_FMAC_F32, 186, V(206), 198                ; v_fmac_f32_e32 v186, v206, v198
    V_VOP2      VOP2_FMAC_F32, 187, V(206), 199                ; v_fmac_f32_e32 v187, v206, v199
    V_VOP1      VOP1_MOV_B32, 196, IK(0)                       ; v_mov_b32_e32 v196, 0
    V_VOP1      VOP1_MOV_B32, 197, IK(0)                       ; v_mov_b32_e32 v197, 0
    V_VOP1      VOP1_MOV_B32, 198, IK(0)                       ; v_mov_b32_e32 v198, 0
    V_VOP1      VOP1_MOV_B32, 199, IK(0)                       ; v_mov_b32_e32 v199, 0
    V_VOP2      VOP2_XOR_B32, 205, 29, 162                     ; v_xor_b32_e32 v205, s29, v162
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 16                 ; v_fmac_f32_e32 v196, v204, v16
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 48                 ; v_fmac_f32_e32 v197, v204, v48
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 80                 ; v_fmac_f32_e32 v198, v204, v80
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 112                ; v_fmac_f32_e32 v199, v204, v112
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 17                 ; v_fmac_f32_e32 v196, v204, v17
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 49                 ; v_fmac_f32_e32 v197, v204, v49
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 81                 ; v_fmac_f32_e32 v198, v204, v81
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 113                ; v_fmac_f32_e32 v199, v204, v113
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 18                 ; v_fmac_f32_e32 v196, v204, v18
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 50                 ; v_fmac_f32_e32 v197, v204, v50
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 82                 ; v_fmac_f32_e32 v198, v204, v82
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 114                ; v_fmac_f32_e32 v199, v204, v114
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 19                 ; v_fmac_f32_e32 v196, v204, v19
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 51                 ; v_fmac_f32_e32 v197, v204, v51
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 83                 ; v_fmac_f32_e32 v198, v204, v83
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 115                ; v_fmac_f32_e32 v199, v204, v115
    V_VOP2      VOP2_XOR_B32, 205, 29, 163                     ; v_xor_b32_e32 v205, s29, v163
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 20                 ; v_fmac_f32_e32 v196, v204, v20
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 52                 ; v_fmac_f32_e32 v197, v204, v52
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 84                 ; v_fmac_f32_e32 v198, v204, v84
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 116                ; v_fmac_f32_e32 v199, v204, v116
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 21                 ; v_fmac_f32_e32 v196, v204, v21
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 53                 ; v_fmac_f32_e32 v197, v204, v53
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 85                 ; v_fmac_f32_e32 v198, v204, v85
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 117                ; v_fmac_f32_e32 v199, v204, v117
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 22                 ; v_fmac_f32_e32 v196, v204, v22
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 54                 ; v_fmac_f32_e32 v197, v204, v54
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 86                 ; v_fmac_f32_e32 v198, v204, v86
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 118                ; v_fmac_f32_e32 v199, v204, v118
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 23                 ; v_fmac_f32_e32 v196, v204, v23
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 55                 ; v_fmac_f32_e32 v197, v204, v55
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 87                 ; v_fmac_f32_e32 v198, v204, v87
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 119                ; v_fmac_f32_e32 v199, v204, v119
    V_VOP2      VOP2_XOR_B32, 205, 29, 164                     ; v_xor_b32_e32 v205, s29, v164
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 24                 ; v_fmac_f32_e32 v196, v204, v24
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 56                 ; v_fmac_f32_e32 v197, v204, v56
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 88                 ; v_fmac_f32_e32 v198, v204, v88
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 120                ; v_fmac_f32_e32 v199, v204, v120
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 25                 ; v_fmac_f32_e32 v196, v204, v25
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 57                 ; v_fmac_f32_e32 v197, v204, v57
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 89                 ; v_fmac_f32_e32 v198, v204, v89
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 121                ; v_fmac_f32_e32 v199, v204, v121
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 26                 ; v_fmac_f32_e32 v196, v204, v26
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 58                 ; v_fmac_f32_e32 v197, v204, v58
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 90                 ; v_fmac_f32_e32 v198, v204, v90
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 122                ; v_fmac_f32_e32 v199, v204, v122
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 27                 ; v_fmac_f32_e32 v196, v204, v27
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 59                 ; v_fmac_f32_e32 v197, v204, v59
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 91                 ; v_fmac_f32_e32 v198, v204, v91
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 123                ; v_fmac_f32_e32 v199, v204, v123
    V_VOP2      VOP2_XOR_B32, 205, 29, 165                     ; v_xor_b32_e32 v205, s29, v165
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 28                 ; v_fmac_f32_e32 v196, v204, v28
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 60                 ; v_fmac_f32_e32 v197, v204, v60
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 92                 ; v_fmac_f32_e32 v198, v204, v92
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 124                ; v_fmac_f32_e32 v199, v204, v124
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 29                 ; v_fmac_f32_e32 v196, v204, v29
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 61                 ; v_fmac_f32_e32 v197, v204, v61
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 93                 ; v_fmac_f32_e32 v198, v204, v93
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 125                ; v_fmac_f32_e32 v199, v204, v125
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 30                 ; v_fmac_f32_e32 v196, v204, v30
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 62                 ; v_fmac_f32_e32 v197, v204, v62
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 94                 ; v_fmac_f32_e32 v198, v204, v94
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 126                ; v_fmac_f32_e32 v199, v204, v126
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 31                 ; v_fmac_f32_e32 v196, v204, v31
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 63                 ; v_fmac_f32_e32 v197, v204, v63
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 95                 ; v_fmac_f32_e32 v198, v204, v95
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 127                ; v_fmac_f32_e32 v199, v204, v127
    V_VOP2      VOP2_XOR_B32, 205, 29, 166                     ; v_xor_b32_e32 v205, s29, v166
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 32                 ; v_fmac_f32_e32 v196, v204, v32
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 64                 ; v_fmac_f32_e32 v197, v204, v64
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 96                 ; v_fmac_f32_e32 v198, v204, v96
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 128                ; v_fmac_f32_e32 v199, v204, v128
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 33                 ; v_fmac_f32_e32 v196, v204, v33
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 65                 ; v_fmac_f32_e32 v197, v204, v65
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 97                 ; v_fmac_f32_e32 v198, v204, v97
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 129                ; v_fmac_f32_e32 v199, v204, v129
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 34                 ; v_fmac_f32_e32 v196, v204, v34
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 66                 ; v_fmac_f32_e32 v197, v204, v66
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 98                 ; v_fmac_f32_e32 v198, v204, v98
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 130                ; v_fmac_f32_e32 v199, v204, v130
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 35                 ; v_fmac_f32_e32 v196, v204, v35
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 67                 ; v_fmac_f32_e32 v197, v204, v67
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 99                 ; v_fmac_f32_e32 v198, v204, v99
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 131                ; v_fmac_f32_e32 v199, v204, v131
    V_VOP2      VOP2_XOR_B32, 205, 29, 167                     ; v_xor_b32_e32 v205, s29, v167
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 36                 ; v_fmac_f32_e32 v196, v204, v36
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 68                 ; v_fmac_f32_e32 v197, v204, v68
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 100                ; v_fmac_f32_e32 v198, v204, v100
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 132                ; v_fmac_f32_e32 v199, v204, v132
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 37                 ; v_fmac_f32_e32 v196, v204, v37
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 69                 ; v_fmac_f32_e32 v197, v204, v69
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 101                ; v_fmac_f32_e32 v198, v204, v101
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 133                ; v_fmac_f32_e32 v199, v204, v133
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 38                 ; v_fmac_f32_e32 v196, v204, v38
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 70                 ; v_fmac_f32_e32 v197, v204, v70
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 102                ; v_fmac_f32_e32 v198, v204, v102
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 134                ; v_fmac_f32_e32 v199, v204, v134
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 39                 ; v_fmac_f32_e32 v196, v204, v39
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 71                 ; v_fmac_f32_e32 v197, v204, v71
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 103                ; v_fmac_f32_e32 v198, v204, v103
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 135                ; v_fmac_f32_e32 v199, v204, v135
    V_VOP2      VOP2_XOR_B32, 205, 29, 168                     ; v_xor_b32_e32 v205, s29, v168
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 40                 ; v_fmac_f32_e32 v196, v204, v40
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 72                 ; v_fmac_f32_e32 v197, v204, v72
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 104                ; v_fmac_f32_e32 v198, v204, v104
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 136                ; v_fmac_f32_e32 v199, v204, v136
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 41                 ; v_fmac_f32_e32 v196, v204, v41
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 73                 ; v_fmac_f32_e32 v197, v204, v73
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 105                ; v_fmac_f32_e32 v198, v204, v105
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 137                ; v_fmac_f32_e32 v199, v204, v137
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 42                 ; v_fmac_f32_e32 v196, v204, v42
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 74                 ; v_fmac_f32_e32 v197, v204, v74
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 106                ; v_fmac_f32_e32 v198, v204, v106
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 138                ; v_fmac_f32_e32 v199, v204, v138
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 43                 ; v_fmac_f32_e32 v196, v204, v43
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 75                 ; v_fmac_f32_e32 v197, v204, v75
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 107                ; v_fmac_f32_e32 v198, v204, v107
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 139                ; v_fmac_f32_e32 v199, v204, v139
    V_VOP2      VOP2_XOR_B32, 205, 29, 169                     ; v_xor_b32_e32 v205, s29, v169
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 44                 ; v_fmac_f32_e32 v196, v204, v44
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 76                 ; v_fmac_f32_e32 v197, v204, v76
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 108                ; v_fmac_f32_e32 v198, v204, v108
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 140                ; v_fmac_f32_e32 v199, v204, v140
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 45                 ; v_fmac_f32_e32 v196, v204, v45
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 77                 ; v_fmac_f32_e32 v197, v204, v77
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 109                ; v_fmac_f32_e32 v198, v204, v109
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 141                ; v_fmac_f32_e32 v199, v204, v141
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 46                 ; v_fmac_f32_e32 v196, v204, v46
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 78                 ; v_fmac_f32_e32 v197, v204, v78
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 110                ; v_fmac_f32_e32 v198, v204, v110
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 142                ; v_fmac_f32_e32 v199, v204, v142
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 47                 ; v_fmac_f32_e32 v196, v204, v47
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 79                 ; v_fmac_f32_e32 v197, v204, v79
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 111                ; v_fmac_f32_e32 v198, v204, v111
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 143                ; v_fmac_f32_e32 v199, v204, v143
    V_VOP2      VOP2_FMAC_F32, 196, 30, 200                    ; v_fmac_f32_e32 v196, s30, v200
    V_VOP2      VOP2_FMAC_F32, 197, 30, 201                    ; v_fmac_f32_e32 v197, s30, v201
    V_VOP2      VOP2_FMAC_F32, 198, 30, 202                    ; v_fmac_f32_e32 v198, s30, v202
    V_VOP2      VOP2_FMAC_F32, 199, 30, 203                    ; v_fmac_f32_e32 v199, s30, v203
    V_VOP1      VOP1_CVT_F32_F16, 206, V(170)                  ; v_cvt_f32_f16_e32 v206, v170
    V_VOP2      VOP2_FMAC_F32, 188, V(206), 196                ; v_fmac_f32_e32 v188, v206, v196
    V_VOP2      VOP2_FMAC_F32, 189, V(206), 197                ; v_fmac_f32_e32 v189, v206, v197
    V_VOP2      VOP2_FMAC_F32, 190, V(206), 198                ; v_fmac_f32_e32 v190, v206, v198
    V_VOP2      VOP2_FMAC_F32, 191, V(206), 199                ; v_fmac_f32_e32 v191, v206, v199
    V_VOP1      VOP1_MOV_B32, 196, IK(0)                       ; v_mov_b32_e32 v196, 0
    V_VOP1      VOP1_MOV_B32, 197, IK(0)                       ; v_mov_b32_e32 v197, 0
    V_VOP1      VOP1_MOV_B32, 198, IK(0)                       ; v_mov_b32_e32 v198, 0
    V_VOP1      VOP1_MOV_B32, 199, IK(0)                       ; v_mov_b32_e32 v199, 0
    V_VOP2      VOP2_XOR_B32, 205, 29, 171                     ; v_xor_b32_e32 v205, s29, v171
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 16                 ; v_fmac_f32_e32 v196, v204, v16
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 48                 ; v_fmac_f32_e32 v197, v204, v48
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 80                 ; v_fmac_f32_e32 v198, v204, v80
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 112                ; v_fmac_f32_e32 v199, v204, v112
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 17                 ; v_fmac_f32_e32 v196, v204, v17
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 49                 ; v_fmac_f32_e32 v197, v204, v49
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 81                 ; v_fmac_f32_e32 v198, v204, v81
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 113                ; v_fmac_f32_e32 v199, v204, v113
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 18                 ; v_fmac_f32_e32 v196, v204, v18
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 50                 ; v_fmac_f32_e32 v197, v204, v50
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 82                 ; v_fmac_f32_e32 v198, v204, v82
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 114                ; v_fmac_f32_e32 v199, v204, v114
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 19                 ; v_fmac_f32_e32 v196, v204, v19
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 51                 ; v_fmac_f32_e32 v197, v204, v51
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 83                 ; v_fmac_f32_e32 v198, v204, v83
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 115                ; v_fmac_f32_e32 v199, v204, v115
    V_VOP2      VOP2_XOR_B32, 205, 29, 172                     ; v_xor_b32_e32 v205, s29, v172
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 20                 ; v_fmac_f32_e32 v196, v204, v20
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 52                 ; v_fmac_f32_e32 v197, v204, v52
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 84                 ; v_fmac_f32_e32 v198, v204, v84
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 116                ; v_fmac_f32_e32 v199, v204, v116
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 21                 ; v_fmac_f32_e32 v196, v204, v21
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 53                 ; v_fmac_f32_e32 v197, v204, v53
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 85                 ; v_fmac_f32_e32 v198, v204, v85
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 117                ; v_fmac_f32_e32 v199, v204, v117
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 22                 ; v_fmac_f32_e32 v196, v204, v22
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 54                 ; v_fmac_f32_e32 v197, v204, v54
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 86                 ; v_fmac_f32_e32 v198, v204, v86
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 118                ; v_fmac_f32_e32 v199, v204, v118
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 23                 ; v_fmac_f32_e32 v196, v204, v23
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 55                 ; v_fmac_f32_e32 v197, v204, v55
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 87                 ; v_fmac_f32_e32 v198, v204, v87
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 119                ; v_fmac_f32_e32 v199, v204, v119
    V_VOP2      VOP2_XOR_B32, 205, 29, 173                     ; v_xor_b32_e32 v205, s29, v173
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 24                 ; v_fmac_f32_e32 v196, v204, v24
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 56                 ; v_fmac_f32_e32 v197, v204, v56
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 88                 ; v_fmac_f32_e32 v198, v204, v88
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 120                ; v_fmac_f32_e32 v199, v204, v120
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 25                 ; v_fmac_f32_e32 v196, v204, v25
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 57                 ; v_fmac_f32_e32 v197, v204, v57
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 89                 ; v_fmac_f32_e32 v198, v204, v89
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 121                ; v_fmac_f32_e32 v199, v204, v121
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 26                 ; v_fmac_f32_e32 v196, v204, v26
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 58                 ; v_fmac_f32_e32 v197, v204, v58
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 90                 ; v_fmac_f32_e32 v198, v204, v90
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 122                ; v_fmac_f32_e32 v199, v204, v122
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 27                 ; v_fmac_f32_e32 v196, v204, v27
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 59                 ; v_fmac_f32_e32 v197, v204, v59
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 91                 ; v_fmac_f32_e32 v198, v204, v91
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 123                ; v_fmac_f32_e32 v199, v204, v123
    V_VOP2      VOP2_XOR_B32, 205, 29, 174                     ; v_xor_b32_e32 v205, s29, v174
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 28                 ; v_fmac_f32_e32 v196, v204, v28
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 60                 ; v_fmac_f32_e32 v197, v204, v60
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 92                 ; v_fmac_f32_e32 v198, v204, v92
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 124                ; v_fmac_f32_e32 v199, v204, v124
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 29                 ; v_fmac_f32_e32 v196, v204, v29
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 61                 ; v_fmac_f32_e32 v197, v204, v61
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 93                 ; v_fmac_f32_e32 v198, v204, v93
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 125                ; v_fmac_f32_e32 v199, v204, v125
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 30                 ; v_fmac_f32_e32 v196, v204, v30
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 62                 ; v_fmac_f32_e32 v197, v204, v62
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 94                 ; v_fmac_f32_e32 v198, v204, v94
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 126                ; v_fmac_f32_e32 v199, v204, v126
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 31                 ; v_fmac_f32_e32 v196, v204, v31
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 63                 ; v_fmac_f32_e32 v197, v204, v63
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 95                 ; v_fmac_f32_e32 v198, v204, v95
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 127                ; v_fmac_f32_e32 v199, v204, v127
    V_VOP2      VOP2_XOR_B32, 205, 29, 175                     ; v_xor_b32_e32 v205, s29, v175
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 32                 ; v_fmac_f32_e32 v196, v204, v32
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 64                 ; v_fmac_f32_e32 v197, v204, v64
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 96                 ; v_fmac_f32_e32 v198, v204, v96
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 128                ; v_fmac_f32_e32 v199, v204, v128
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 33                 ; v_fmac_f32_e32 v196, v204, v33
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 65                 ; v_fmac_f32_e32 v197, v204, v65
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 97                 ; v_fmac_f32_e32 v198, v204, v97
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 129                ; v_fmac_f32_e32 v199, v204, v129
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 34                 ; v_fmac_f32_e32 v196, v204, v34
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 66                 ; v_fmac_f32_e32 v197, v204, v66
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 98                 ; v_fmac_f32_e32 v198, v204, v98
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 130                ; v_fmac_f32_e32 v199, v204, v130
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 35                 ; v_fmac_f32_e32 v196, v204, v35
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 67                 ; v_fmac_f32_e32 v197, v204, v67
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 99                 ; v_fmac_f32_e32 v198, v204, v99
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 131                ; v_fmac_f32_e32 v199, v204, v131
    V_VOP2      VOP2_XOR_B32, 205, 29, 176                     ; v_xor_b32_e32 v205, s29, v176
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 36                 ; v_fmac_f32_e32 v196, v204, v36
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 68                 ; v_fmac_f32_e32 v197, v204, v68
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 100                ; v_fmac_f32_e32 v198, v204, v100
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 132                ; v_fmac_f32_e32 v199, v204, v132
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 37                 ; v_fmac_f32_e32 v196, v204, v37
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 69                 ; v_fmac_f32_e32 v197, v204, v69
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 101                ; v_fmac_f32_e32 v198, v204, v101
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 133                ; v_fmac_f32_e32 v199, v204, v133
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 38                 ; v_fmac_f32_e32 v196, v204, v38
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 70                 ; v_fmac_f32_e32 v197, v204, v70
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 102                ; v_fmac_f32_e32 v198, v204, v102
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 134                ; v_fmac_f32_e32 v199, v204, v134
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 39                 ; v_fmac_f32_e32 v196, v204, v39
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 71                 ; v_fmac_f32_e32 v197, v204, v71
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 103                ; v_fmac_f32_e32 v198, v204, v103
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 135                ; v_fmac_f32_e32 v199, v204, v135
    V_VOP2      VOP2_XOR_B32, 205, 29, 177                     ; v_xor_b32_e32 v205, s29, v177
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 40                 ; v_fmac_f32_e32 v196, v204, v40
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 72                 ; v_fmac_f32_e32 v197, v204, v72
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 104                ; v_fmac_f32_e32 v198, v204, v104
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 136                ; v_fmac_f32_e32 v199, v204, v136
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 41                 ; v_fmac_f32_e32 v196, v204, v41
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 73                 ; v_fmac_f32_e32 v197, v204, v73
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 105                ; v_fmac_f32_e32 v198, v204, v105
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 137                ; v_fmac_f32_e32 v199, v204, v137
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 42                 ; v_fmac_f32_e32 v196, v204, v42
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 74                 ; v_fmac_f32_e32 v197, v204, v74
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 106                ; v_fmac_f32_e32 v198, v204, v106
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 138                ; v_fmac_f32_e32 v199, v204, v138
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 43                 ; v_fmac_f32_e32 v196, v204, v43
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 75                 ; v_fmac_f32_e32 v197, v204, v75
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 107                ; v_fmac_f32_e32 v198, v204, v107
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 139                ; v_fmac_f32_e32 v199, v204, v139
    V_VOP2      VOP2_XOR_B32, 205, 29, 178                     ; v_xor_b32_e32 v205, s29, v178
    V_VOP1      VOP1_CVT_F32_UBYTE0, 204, V(205)               ; v_cvt_f32_ubyte0_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 44                 ; v_fmac_f32_e32 v196, v204, v44
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 76                 ; v_fmac_f32_e32 v197, v204, v76
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 108                ; v_fmac_f32_e32 v198, v204, v108
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 140                ; v_fmac_f32_e32 v199, v204, v140
    V_VOP1      VOP1_CVT_F32_UBYTE1, 204, V(205)               ; v_cvt_f32_ubyte1_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 45                 ; v_fmac_f32_e32 v196, v204, v45
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 77                 ; v_fmac_f32_e32 v197, v204, v77
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 109                ; v_fmac_f32_e32 v198, v204, v109
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 141                ; v_fmac_f32_e32 v199, v204, v141
    V_VOP1      VOP1_CVT_F32_UBYTE2, 204, V(205)               ; v_cvt_f32_ubyte2_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 46                 ; v_fmac_f32_e32 v196, v204, v46
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 78                 ; v_fmac_f32_e32 v197, v204, v78
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 110                ; v_fmac_f32_e32 v198, v204, v110
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 142                ; v_fmac_f32_e32 v199, v204, v142
    V_VOP1      VOP1_CVT_F32_UBYTE3, 204, V(205)               ; v_cvt_f32_ubyte3_e32 v204, v205
    V_VOP2      VOP2_FMAC_F32, 196, V(204), 47                 ; v_fmac_f32_e32 v196, v204, v47
    V_VOP2      VOP2_FMAC_F32, 197, V(204), 79                 ; v_fmac_f32_e32 v197, v204, v79
    V_VOP2      VOP2_FMAC_F32, 198, V(204), 111                ; v_fmac_f32_e32 v198, v204, v111
    V_VOP2      VOP2_FMAC_F32, 199, V(204), 143                ; v_fmac_f32_e32 v199, v204, v143
    V_VOP2      VOP2_FMAC_F32, 196, 30, 200                    ; v_fmac_f32_e32 v196, s30, v200
    V_VOP2      VOP2_FMAC_F32, 197, 30, 201                    ; v_fmac_f32_e32 v197, s30, v201
    V_VOP2      VOP2_FMAC_F32, 198, 30, 202                    ; v_fmac_f32_e32 v198, s30, v202
    V_VOP2      VOP2_FMAC_F32, 199, 30, 203                    ; v_fmac_f32_e32 v199, s30, v203
    V_VOP1      VOP1_CVT_F32_F16, 206, V(179)                  ; v_cvt_f32_f16_e32 v206, v179
    V_VOP2      VOP2_FMAC_F32, 192, V(206), 196                ; v_fmac_f32_e32 v192, v206, v196
    V_VOP2      VOP2_FMAC_F32, 193, V(206), 197                ; v_fmac_f32_e32 v193, v206, v197
    V_VOP2      VOP2_FMAC_F32, 194, V(206), 198                ; v_fmac_f32_e32 v194, v206, v198
    V_VOP2      VOP2_FMAC_F32, 195, V(206), 199                ; v_fmac_f32_e32 v195, v206, v199
    V_VOP2      VOP2_ADD_NC_U32, 2, 20, 2                      ; v_add_nc_u32_e32 v2, s20, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 21, 3                      ; v_add_nc_u32_e32 v3, s21, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 22, 4                      ; v_add_nc_u32_e32 v4, s22, v4
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                    ; s_sub_u32 s18, s18, 1
    S_SOPC      SOPC_CMP_LG_U32, 18, IK(0)                     ; s_cmp_lg_u32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 193                   ; s_mov_b32 exec_lo, -1
    DS_OP       DS_SWIZZLE_B32, 16, 180, 0, 0, 0x401f          ; ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 17, 181, 0, 0, 0x401f          ; ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 18, 182, 0, 0, 0x401f          ; ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 19, 183, 0, 0, 0x401f          ; ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 20, 184, 0, 0, 0x401f          ; ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 21, 185, 0, 0, 0x401f          ; ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 186, 0, 0, 0x401f          ; ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 23, 187, 0, 0, 0x401f          ; ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 24, 188, 0, 0, 0x401f          ; ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 25, 189, 0, 0, 0x401f          ; ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 26, 190, 0, 0, 0x401f          ; ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 27, 191, 0, 0, 0x401f          ; ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 28, 192, 0, 0, 0x401f          ; ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 29, 193, 0, 0, 0x401f          ; ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 30, 194, 0, 0, 0x401f          ; ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 31, 195, 0, 0, 0x401f          ; ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 180, V(180), 16                  ; v_add_f32_e32 v180, v180, v16
    V_VOP2      VOP2_ADD_F32, 181, V(181), 17                  ; v_add_f32_e32 v181, v181, v17
    V_VOP2      VOP2_ADD_F32, 182, V(182), 18                  ; v_add_f32_e32 v182, v182, v18
    V_VOP2      VOP2_ADD_F32, 183, V(183), 19                  ; v_add_f32_e32 v183, v183, v19
    V_VOP2      VOP2_ADD_F32, 184, V(184), 20                  ; v_add_f32_e32 v184, v184, v20
    V_VOP2      VOP2_ADD_F32, 185, V(185), 21                  ; v_add_f32_e32 v185, v185, v21
    V_VOP2      VOP2_ADD_F32, 186, V(186), 22                  ; v_add_f32_e32 v186, v186, v22
    V_VOP2      VOP2_ADD_F32, 187, V(187), 23                  ; v_add_f32_e32 v187, v187, v23
    V_VOP2      VOP2_ADD_F32, 188, V(188), 24                  ; v_add_f32_e32 v188, v188, v24
    V_VOP2      VOP2_ADD_F32, 189, V(189), 25                  ; v_add_f32_e32 v189, v189, v25
    V_VOP2      VOP2_ADD_F32, 190, V(190), 26                  ; v_add_f32_e32 v190, v190, v26
    V_VOP2      VOP2_ADD_F32, 191, V(191), 27                  ; v_add_f32_e32 v191, v191, v27
    V_VOP2      VOP2_ADD_F32, 192, V(192), 28                  ; v_add_f32_e32 v192, v192, v28
    V_VOP2      VOP2_ADD_F32, 193, V(193), 29                  ; v_add_f32_e32 v193, v193, v29
    V_VOP2      VOP2_ADD_F32, 194, V(194), 30                  ; v_add_f32_e32 v194, v194, v30
    V_VOP2      VOP2_ADD_F32, 195, V(195), 31                  ; v_add_f32_e32 v195, v195, v31
    DS_OP       DS_SWIZZLE_B32, 16, 180, 0, 0, 0x201f          ; ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 17, 181, 0, 0, 0x201f          ; ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 18, 182, 0, 0, 0x201f          ; ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 19, 183, 0, 0, 0x201f          ; ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 20, 184, 0, 0, 0x201f          ; ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 21, 185, 0, 0, 0x201f          ; ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 186, 0, 0, 0x201f          ; ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 23, 187, 0, 0, 0x201f          ; ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 24, 188, 0, 0, 0x201f          ; ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 25, 189, 0, 0, 0x201f          ; ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 26, 190, 0, 0, 0x201f          ; ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 27, 191, 0, 0, 0x201f          ; ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 28, 192, 0, 0, 0x201f          ; ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 29, 193, 0, 0, 0x201f          ; ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 30, 194, 0, 0, 0x201f          ; ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 31, 195, 0, 0, 0x201f          ; ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 180, V(180), 16                  ; v_add_f32_e32 v180, v180, v16
    V_VOP2      VOP2_ADD_F32, 181, V(181), 17                  ; v_add_f32_e32 v181, v181, v17
    V_VOP2      VOP2_ADD_F32, 182, V(182), 18                  ; v_add_f32_e32 v182, v182, v18
    V_VOP2      VOP2_ADD_F32, 183, V(183), 19                  ; v_add_f32_e32 v183, v183, v19
    V_VOP2      VOP2_ADD_F32, 184, V(184), 20                  ; v_add_f32_e32 v184, v184, v20
    V_VOP2      VOP2_ADD_F32, 185, V(185), 21                  ; v_add_f32_e32 v185, v185, v21
    V_VOP2      VOP2_ADD_F32, 186, V(186), 22                  ; v_add_f32_e32 v186, v186, v22
    V_VOP2      VOP2_ADD_F32, 187, V(187), 23                  ; v_add_f32_e32 v187, v187, v23
    V_VOP2      VOP2_ADD_F32, 188, V(188), 24                  ; v_add_f32_e32 v188, v188, v24
    V_VOP2      VOP2_ADD_F32, 189, V(189), 25                  ; v_add_f32_e32 v189, v189, v25
    V_VOP2      VOP2_ADD_F32, 190, V(190), 26                  ; v_add_f32_e32 v190, v190, v26
    V_VOP2      VOP2_ADD_F32, 191, V(191), 27                  ; v_add_f32_e32 v191, v191, v27
    V_VOP2      VOP2_ADD_F32, 192, V(192), 28                  ; v_add_f32_e32 v192, v192, v28
    V_VOP2      VOP2_ADD_F32, 193, V(193), 29                  ; v_add_f32_e32 v193, v193, v29
    V_VOP2      VOP2_ADD_F32, 194, V(194), 30                  ; v_add_f32_e32 v194, v194, v30
    V_VOP2      VOP2_ADD_F32, 195, V(195), 31                  ; v_add_f32_e32 v195, v195, v31
    DS_OP       DS_SWIZZLE_B32, 16, 180, 0, 0, 0x101f          ; ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 17, 181, 0, 0, 0x101f          ; ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 18, 182, 0, 0, 0x101f          ; ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 19, 183, 0, 0, 0x101f          ; ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 20, 184, 0, 0, 0x101f          ; ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 21, 185, 0, 0, 0x101f          ; ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 186, 0, 0, 0x101f          ; ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 23, 187, 0, 0, 0x101f          ; ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 24, 188, 0, 0, 0x101f          ; ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 25, 189, 0, 0, 0x101f          ; ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 26, 190, 0, 0, 0x101f          ; ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 27, 191, 0, 0, 0x101f          ; ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 28, 192, 0, 0, 0x101f          ; ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 29, 193, 0, 0, 0x101f          ; ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 30, 194, 0, 0, 0x101f          ; ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 31, 195, 0, 0, 0x101f          ; ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 180, V(180), 16                  ; v_add_f32_e32 v180, v180, v16
    V_VOP2      VOP2_ADD_F32, 181, V(181), 17                  ; v_add_f32_e32 v181, v181, v17
    V_VOP2      VOP2_ADD_F32, 182, V(182), 18                  ; v_add_f32_e32 v182, v182, v18
    V_VOP2      VOP2_ADD_F32, 183, V(183), 19                  ; v_add_f32_e32 v183, v183, v19
    V_VOP2      VOP2_ADD_F32, 184, V(184), 20                  ; v_add_f32_e32 v184, v184, v20
    V_VOP2      VOP2_ADD_F32, 185, V(185), 21                  ; v_add_f32_e32 v185, v185, v21
    V_VOP2      VOP2_ADD_F32, 186, V(186), 22                  ; v_add_f32_e32 v186, v186, v22
    V_VOP2      VOP2_ADD_F32, 187, V(187), 23                  ; v_add_f32_e32 v187, v187, v23
    V_VOP2      VOP2_ADD_F32, 188, V(188), 24                  ; v_add_f32_e32 v188, v188, v24
    V_VOP2      VOP2_ADD_F32, 189, V(189), 25                  ; v_add_f32_e32 v189, v189, v25
    V_VOP2      VOP2_ADD_F32, 190, V(190), 26                  ; v_add_f32_e32 v190, v190, v26
    V_VOP2      VOP2_ADD_F32, 191, V(191), 27                  ; v_add_f32_e32 v191, v191, v27
    V_VOP2      VOP2_ADD_F32, 192, V(192), 28                  ; v_add_f32_e32 v192, v192, v28
    V_VOP2      VOP2_ADD_F32, 193, V(193), 29                  ; v_add_f32_e32 v193, v193, v29
    V_VOP2      VOP2_ADD_F32, 194, V(194), 30                  ; v_add_f32_e32 v194, v194, v30
    V_VOP2      VOP2_ADD_F32, 195, V(195), 31                  ; v_add_f32_e32 v195, v195, v31
    DS_OP       DS_SWIZZLE_B32, 16, 180, 0, 0, 0x81f           ; ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 17, 181, 0, 0, 0x81f           ; ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 18, 182, 0, 0, 0x81f           ; ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 19, 183, 0, 0, 0x81f           ; ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 20, 184, 0, 0, 0x81f           ; ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 21, 185, 0, 0, 0x81f           ; ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 186, 0, 0, 0x81f           ; ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 23, 187, 0, 0, 0x81f           ; ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 24, 188, 0, 0, 0x81f           ; ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 25, 189, 0, 0, 0x81f           ; ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 26, 190, 0, 0, 0x81f           ; ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 27, 191, 0, 0, 0x81f           ; ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 28, 192, 0, 0, 0x81f           ; ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 29, 193, 0, 0, 0x81f           ; ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 30, 194, 0, 0, 0x81f           ; ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 31, 195, 0, 0, 0x81f           ; ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 180, V(180), 16                  ; v_add_f32_e32 v180, v180, v16
    V_VOP2      VOP2_ADD_F32, 181, V(181), 17                  ; v_add_f32_e32 v181, v181, v17
    V_VOP2      VOP2_ADD_F32, 182, V(182), 18                  ; v_add_f32_e32 v182, v182, v18
    V_VOP2      VOP2_ADD_F32, 183, V(183), 19                  ; v_add_f32_e32 v183, v183, v19
    V_VOP2      VOP2_ADD_F32, 184, V(184), 20                  ; v_add_f32_e32 v184, v184, v20
    V_VOP2      VOP2_ADD_F32, 185, V(185), 21                  ; v_add_f32_e32 v185, v185, v21
    V_VOP2      VOP2_ADD_F32, 186, V(186), 22                  ; v_add_f32_e32 v186, v186, v22
    V_VOP2      VOP2_ADD_F32, 187, V(187), 23                  ; v_add_f32_e32 v187, v187, v23
    V_VOP2      VOP2_ADD_F32, 188, V(188), 24                  ; v_add_f32_e32 v188, v188, v24
    V_VOP2      VOP2_ADD_F32, 189, V(189), 25                  ; v_add_f32_e32 v189, v189, v25
    V_VOP2      VOP2_ADD_F32, 190, V(190), 26                  ; v_add_f32_e32 v190, v190, v26
    V_VOP2      VOP2_ADD_F32, 191, V(191), 27                  ; v_add_f32_e32 v191, v191, v27
    V_VOP2      VOP2_ADD_F32, 192, V(192), 28                  ; v_add_f32_e32 v192, v192, v28
    V_VOP2      VOP2_ADD_F32, 193, V(193), 29                  ; v_add_f32_e32 v193, v193, v29
    V_VOP2      VOP2_ADD_F32, 194, V(194), 30                  ; v_add_f32_e32 v194, v194, v30
    V_VOP2      VOP2_ADD_F32, 195, V(195), 31                  ; v_add_f32_e32 v195, v195, v31
    DS_OP       DS_SWIZZLE_B32, 16, 180, 0, 0, 0x41f           ; ds_swizzle_b32 v16, v180 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 17, 181, 0, 0, 0x41f           ; ds_swizzle_b32 v17, v181 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 18, 182, 0, 0, 0x41f           ; ds_swizzle_b32 v18, v182 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 19, 183, 0, 0, 0x41f           ; ds_swizzle_b32 v19, v183 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 20, 184, 0, 0, 0x41f           ; ds_swizzle_b32 v20, v184 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 21, 185, 0, 0, 0x41f           ; ds_swizzle_b32 v21, v185 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 186, 0, 0, 0x41f           ; ds_swizzle_b32 v22, v186 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 23, 187, 0, 0, 0x41f           ; ds_swizzle_b32 v23, v187 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 24, 188, 0, 0, 0x41f           ; ds_swizzle_b32 v24, v188 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 25, 189, 0, 0, 0x41f           ; ds_swizzle_b32 v25, v189 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 26, 190, 0, 0, 0x41f           ; ds_swizzle_b32 v26, v190 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 27, 191, 0, 0, 0x41f           ; ds_swizzle_b32 v27, v191 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 28, 192, 0, 0, 0x41f           ; ds_swizzle_b32 v28, v192 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 29, 193, 0, 0, 0x41f           ; ds_swizzle_b32 v29, v193 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 30, 194, 0, 0, 0x41f           ; ds_swizzle_b32 v30, v194 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 31, 195, 0, 0, 0x41f           ; ds_swizzle_b32 v31, v195 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 180, V(180), 16                  ; v_add_f32_e32 v180, v180, v16
    V_VOP2      VOP2_ADD_F32, 181, V(181), 17                  ; v_add_f32_e32 v181, v181, v17
    V_VOP2      VOP2_ADD_F32, 182, V(182), 18                  ; v_add_f32_e32 v182, v182, v18
    V_VOP2      VOP2_ADD_F32, 183, V(183), 19                  ; v_add_f32_e32 v183, v183, v19
    V_VOP2      VOP2_ADD_F32, 184, V(184), 20                  ; v_add_f32_e32 v184, v184, v20
    V_VOP2      VOP2_ADD_F32, 185, V(185), 21                  ; v_add_f32_e32 v185, v185, v21
    V_VOP2      VOP2_ADD_F32, 186, V(186), 22                  ; v_add_f32_e32 v186, v186, v22
    V_VOP2      VOP2_ADD_F32, 187, V(187), 23                  ; v_add_f32_e32 v187, v187, v23
    V_VOP2      VOP2_ADD_F32, 188, V(188), 24                  ; v_add_f32_e32 v188, v188, v24
    V_VOP2      VOP2_ADD_F32, 189, V(189), 25                  ; v_add_f32_e32 v189, v189, v25
    V_VOP2      VOP2_ADD_F32, 190, V(190), 26                  ; v_add_f32_e32 v190, v190, v26
    V_VOP2      VOP2_ADD_F32, 191, V(191), 27                  ; v_add_f32_e32 v191, v191, v27
    V_VOP2      VOP2_ADD_F32, 192, V(192), 28                  ; v_add_f32_e32 v192, v192, v28
    V_VOP2      VOP2_ADD_F32, 193, V(193), 29                  ; v_add_f32_e32 v193, v193, v29
    V_VOP2      VOP2_ADD_F32, 194, V(194), 30                  ; v_add_f32_e32 v194, v194, v30
    V_VOP2      VOP2_ADD_F32, 195, V(195), 31                  ; v_add_f32_e32 v195, v195, v31
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(2)                   ; s_lshl_b32 s17, s16, 2
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(0)                     ; s_cmp_le_u32 s13, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(180)                       ; v_mov_b32_e32 v32, v180
    V_VOP1      VOP1_MOV_B32, 33, V(184)                       ; v_mov_b32_e32 v33, v184
    V_VOP1      VOP1_MOV_B32, 34, V(188)                       ; v_mov_b32_e32 v34, v188
    V_VOP1      VOP1_MOV_B32, 35, V(192)                       ; v_mov_b32_e32 v35, v192
    S_SOP2      SOP2_ADD_U32, 24, 56, 17                       ; s_add_u32 s24, s56, s17
    S_SOP2      SOP2_ADDC_U32, 25, 57, IK(0)                   ; s_addc_u32 s25, s57, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(1)                     ; s_cmp_le_u32 s13, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(181)                       ; v_mov_b32_e32 v32, v181
    V_VOP1      VOP1_MOV_B32, 33, V(185)                       ; v_mov_b32_e32 v33, v185
    V_VOP1      VOP1_MOV_B32, 34, V(189)                       ; v_mov_b32_e32 v34, v189
    V_VOP1      VOP1_MOV_B32, 35, V(193)                       ; v_mov_b32_e32 v35, v193
    S_SOP2      SOP2_ADD_U32, 24, 58, 17                       ; s_add_u32 s24, s58, s17
    S_SOP2      SOP2_ADDC_U32, 25, 59, IK(0)                   ; s_addc_u32 s25, s59, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(2)                     ; s_cmp_le_u32 s13, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(182)                       ; v_mov_b32_e32 v32, v182
    V_VOP1      VOP1_MOV_B32, 33, V(186)                       ; v_mov_b32_e32 v33, v186
    V_VOP1      VOP1_MOV_B32, 34, V(190)                       ; v_mov_b32_e32 v34, v190
    V_VOP1      VOP1_MOV_B32, 35, V(194)                       ; v_mov_b32_e32 v35, v194
    S_SOP2      SOP2_ADD_U32, 24, 60, 17                       ; s_add_u32 s24, s60, s17
    S_SOP2      SOP2_ADDC_U32, 25, 61, IK(0)                   ; s_addc_u32 s25, s61, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(3)                     ; s_cmp_le_u32 s13, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(183)                       ; v_mov_b32_e32 v32, v183
    V_VOP1      VOP1_MOV_B32, 33, V(187)                       ; v_mov_b32_e32 v33, v187
    V_VOP1      VOP1_MOV_B32, 34, V(191)                       ; v_mov_b32_e32 v34, v191
    V_VOP1      VOP1_MOV_B32, 35, V(195)                       ; v_mov_b32_e32 v35, v195
    S_SOP2      SOP2_ADD_U32, 24, 62, 17                       ; s_add_u32 s24, s62, s17
    S_SOP2      SOP2_ADDC_U32, 25, 63, IK(0)                   ; s_addc_u32 s25, s63, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_q8_mt_code_end:
    S_CODE_END_PAD
amd_gemv_q8_mt_end:
%define AMD_GEMV_Q8_MT_SIZE (amd_gemv_q8_mt_end - amd_gemv_q8_mt_kd)
