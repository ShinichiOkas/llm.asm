; gemv_q5k_mt_kernel.inc - RDNA2 (gfx1032).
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
; Generated from gemv_q5k_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_q5k_mt_kd, amd_gemv_q5k_mt_code, 64, 0, RSRC1_GFX10(208), RSRC2_KARG_TGIDX
amd_gemv_q5k_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX4, 40, 0, 0x30                 ; s_load_dwordx4 s[40:43], s[0:1], 0x30
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 16, V(1)               ; v_readfirstlane_b32 s16, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(5)                    ; s_lshl_b32 s17, s2, 5
    S_SOP2      SOP2_LSHL_B32, 16, 16, IK(2)                   ; s_lshl_b32 s16, s16, 2
    S_SOP2      SOP2_ADD_U32, 16, 17, 16                       ; s_add_u32 s16, s17, s16
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(7), 1                  ; v_lshlrev_b32_e32 v2, 7, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 1                  ; v_lshlrev_b32_e32 v3, 4, v1
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 1                  ; v_lshlrev_b32_e32 v4, 2, v1
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(1), 1                  ; v_lshlrev_b32_e32 v5, 1, v1
    V_VOP2      VOP2_LSHRREV_B32, 6, IK(3), 1                  ; v_lshrrev_b32_e32 v6, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(2), 6                  ; v_lshlrev_b32_e32 v6, 2, v6
    V_VOP1      VOP1_MOV_B32, 172, IK(0)                       ; v_mov_b32_e32 v172, 0
    V_VOP1      VOP1_MOV_B32, 173, IK(0)                       ; v_mov_b32_e32 v173, 0
    V_VOP1      VOP1_MOV_B32, 174, IK(0)                       ; v_mov_b32_e32 v174, 0
    V_VOP1      VOP1_MOV_B32, 175, IK(0)                       ; v_mov_b32_e32 v175, 0
    V_VOP1      VOP1_MOV_B32, 176, IK(0)                       ; v_mov_b32_e32 v176, 0
    V_VOP1      VOP1_MOV_B32, 177, IK(0)                       ; v_mov_b32_e32 v177, 0
    V_VOP1      VOP1_MOV_B32, 178, IK(0)                       ; v_mov_b32_e32 v178, 0
    V_VOP1      VOP1_MOV_B32, 179, IK(0)                       ; v_mov_b32_e32 v179, 0
    V_VOP1      VOP1_MOV_B32, 180, IK(0)                       ; v_mov_b32_e32 v180, 0
    V_VOP1      VOP1_MOV_B32, 181, IK(0)                       ; v_mov_b32_e32 v181, 0
    V_VOP1      VOP1_MOV_B32, 182, IK(0)                       ; v_mov_b32_e32 v182, 0
    V_VOP1      VOP1_MOV_B32, 183, IK(0)                       ; v_mov_b32_e32 v183, 0
    V_VOP1      VOP1_MOV_B32, 184, IK(0)                       ; v_mov_b32_e32 v184, 0
    V_VOP1      VOP1_MOV_B32, 185, IK(0)                       ; v_mov_b32_e32 v185, 0
    V_VOP1      VOP1_MOV_B32, 186, IK(0)                       ; v_mov_b32_e32 v186, 0
    V_VOP1      VOP1_MOV_B32, 187, IK(0)                       ; v_mov_b32_e32 v187, 0
    S_SOP1      SOP1_MOV_B32, 27, LIT                          ; s_mov_b32 s27, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOP1      SOP1_MOV_B32, 29, LIT                          ; s_mov_b32 s29, 0x10101010
    dd          0x10101010
    S_SOPK      SOPK_MOVK_I32, 20, 0x1000                      ; s_movk_i32 s20, 0x1000
    S_SOPK      SOPK_MOVK_I32, 21, 0x200                       ; s_movk_i32 s21, 0x200
    S_SOPK      SOPK_MOVK_I32, 22, 0x80                        ; s_movk_i32 s22, 0x80
    S_SOPK      SOPK_MOVK_I32, 23, 0x40                        ; s_movk_i32 s23, 0x40
    S_SOPK      SOPK_MOVK_I32, 24, 0x10                        ; s_movk_i32 s24, 0x10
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
    S_SOP2      SOP2_LSHR_B32, 26, 12, IK(1)                   ; s_lshr_b32 s26, s12, 1
    S_SOP2      SOP2_MUL_I32, 17, 16, 26                       ; s_mul_i32 s17, s16, s26
    S_SOP2      SOP2_ADD_U32, 64, 4, 17                        ; s_add_u32 s64, s4, s17
    S_SOP2      SOP2_ADDC_U32, 65, 5, IK(0)                    ; s_addc_u32 s65, s5, 0
    S_SOP2      SOP2_ADD_U32, 66, 64, 26                       ; s_add_u32 s66, s64, s26
    S_SOP2      SOP2_ADDC_U32, 67, 65, IK(0)                   ; s_addc_u32 s67, s65, 0
    S_SOP2      SOP2_ADD_U32, 68, 66, 26                       ; s_add_u32 s68, s66, s26
    S_SOP2      SOP2_ADDC_U32, 69, 67, IK(0)                   ; s_addc_u32 s69, s67, 0
    S_SOP2      SOP2_ADD_U32, 70, 68, 26                       ; s_add_u32 s70, s68, s26
    S_SOP2      SOP2_ADDC_U32, 71, 69, IK(0)                   ; s_addc_u32 s71, s69, 0
    S_SOP2      SOP2_LSHR_B32, 26, 12, IK(3)                   ; s_lshr_b32 s26, s12, 3
    S_SOP2      SOP2_MUL_I32, 17, 16, 26                       ; s_mul_i32 s17, s16, s26
    S_SOP2      SOP2_ADD_U32, 72, 6, 17                        ; s_add_u32 s72, s6, s17
    S_SOP2      SOP2_ADDC_U32, 73, 7, IK(0)                    ; s_addc_u32 s73, s7, 0
    S_SOP2      SOP2_ADD_U32, 74, 72, 26                       ; s_add_u32 s74, s72, s26
    S_SOP2      SOP2_ADDC_U32, 75, 73, IK(0)                   ; s_addc_u32 s75, s73, 0
    S_SOP2      SOP2_ADD_U32, 76, 74, 26                       ; s_add_u32 s76, s74, s26
    S_SOP2      SOP2_ADDC_U32, 77, 75, IK(0)                   ; s_addc_u32 s77, s75, 0
    S_SOP2      SOP2_ADD_U32, 78, 76, 26                       ; s_add_u32 s78, s76, s26
    S_SOP2      SOP2_ADDC_U32, 79, 77, IK(0)                   ; s_addc_u32 s79, s77, 0
    S_SOP2      SOP2_LSHR_B32, 26, 12, IK(4)                   ; s_lshr_b32 s26, s12, 4
    S_SOP2      SOP2_MUL_I32, 17, 16, 26                       ; s_mul_i32 s17, s16, s26
    S_SOP2      SOP2_ADD_U32, 80, 40, 17                       ; s_add_u32 s80, s40, s17
    S_SOP2      SOP2_ADDC_U32, 81, 41, IK(0)                   ; s_addc_u32 s81, s41, 0
    S_SOP2      SOP2_ADD_U32, 82, 80, 26                       ; s_add_u32 s82, s80, s26
    S_SOP2      SOP2_ADDC_U32, 83, 81, IK(0)                   ; s_addc_u32 s83, s81, 0
    S_SOP2      SOP2_ADD_U32, 84, 82, 26                       ; s_add_u32 s84, s82, s26
    S_SOP2      SOP2_ADDC_U32, 85, 83, IK(0)                   ; s_addc_u32 s85, s83, 0
    S_SOP2      SOP2_ADD_U32, 86, 84, 26                       ; s_add_u32 s86, s84, s26
    S_SOP2      SOP2_ADDC_U32, 87, 85, IK(0)                   ; s_addc_u32 s87, s85, 0
    S_SOP2      SOP2_LSHR_B32, 26, 12, IK(6)                   ; s_lshr_b32 s26, s12, 6
    S_SOP2      SOP2_MUL_I32, 17, 16, 26                       ; s_mul_i32 s17, s16, s26
    S_SOP2      SOP2_ADD_U32, 88, 42, 17                       ; s_add_u32 s88, s42, s17
    S_SOP2      SOP2_ADDC_U32, 89, 43, IK(0)                   ; s_addc_u32 s89, s43, 0
    S_SOP2      SOP2_ADD_U32, 90, 88, 26                       ; s_add_u32 s90, s88, s26
    S_SOP2      SOP2_ADDC_U32, 91, 89, IK(0)                   ; s_addc_u32 s91, s89, 0
    S_SOP2      SOP2_ADD_U32, 92, 90, 26                       ; s_add_u32 s92, s90, s26
    S_SOP2      SOP2_ADDC_U32, 93, 91, IK(0)                   ; s_addc_u32 s93, s91, 0
    S_SOP2      SOP2_ADD_U32, 94, 92, 26                       ; s_add_u32 s94, s92, s26
    S_SOP2      SOP2_ADDC_U32, 95, 93, IK(0)                   ; s_addc_u32 s95, s93, 0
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
    G_LOADX     GLOBAL_LOAD_DWORD, 148, 4, 72, 0               ; global_load_dword v148, v4, s[72:73]
    G_LOADX     GLOBAL_LOAD_USHORT, 149, 5, 80, 0              ; global_load_ushort v149, v5, s[80:81]
    G_LOADX     GLOBAL_LOAD_DWORD, 150, 6, 88, 0               ; global_load_dword v150, v6, s[88:89]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 151, 3, 66, 0             ; global_load_dwordx4 v[151:154], v3, s[66:67]
    G_LOADX     GLOBAL_LOAD_DWORD, 155, 4, 74, 0               ; global_load_dword v155, v4, s[74:75]
    G_LOADX     GLOBAL_LOAD_USHORT, 156, 5, 82, 0              ; global_load_ushort v156, v5, s[82:83]
    G_LOADX     GLOBAL_LOAD_DWORD, 157, 6, 90, 0               ; global_load_dword v157, v6, s[90:91]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 158, 3, 68, 0             ; global_load_dwordx4 v[158:161], v3, s[68:69]
    G_LOADX     GLOBAL_LOAD_DWORD, 162, 4, 76, 0               ; global_load_dword v162, v4, s[76:77]
    G_LOADX     GLOBAL_LOAD_USHORT, 163, 5, 84, 0              ; global_load_ushort v163, v5, s[84:85]
    G_LOADX     GLOBAL_LOAD_DWORD, 164, 6, 92, 0               ; global_load_dword v164, v6, s[92:93]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 165, 3, 70, 0             ; global_load_dwordx4 v[165:168], v3, s[70:71]
    G_LOADX     GLOBAL_LOAD_DWORD, 169, 4, 78, 0               ; global_load_dword v169, v4, s[78:79]
    G_LOADX     GLOBAL_LOAD_USHORT, 170, 5, 86, 0              ; global_load_ushort v170, v5, s[86:87]
    G_LOADX     GLOBAL_LOAD_DWORD, 171, 6, 94, 0               ; global_load_dword v171, v6, s[94:95]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_ADD_F32, 192, V(16), 17                   ; v_add_f32_e32 v192, v16, v17
    V_VOP2      VOP2_ADD_F32, 192, V(18), 192                  ; v_add_f32_e32 v192, v18, v192
    V_VOP2      VOP2_ADD_F32, 192, V(19), 192                  ; v_add_f32_e32 v192, v19, v192
    V_VOP2      VOP2_ADD_F32, 192, V(20), 192                  ; v_add_f32_e32 v192, v20, v192
    V_VOP2      VOP2_ADD_F32, 192, V(21), 192                  ; v_add_f32_e32 v192, v21, v192
    V_VOP2      VOP2_ADD_F32, 192, V(22), 192                  ; v_add_f32_e32 v192, v22, v192
    V_VOP2      VOP2_ADD_F32, 192, V(23), 192                  ; v_add_f32_e32 v192, v23, v192
    V_VOP2      VOP2_ADD_F32, 192, V(24), 192                  ; v_add_f32_e32 v192, v24, v192
    V_VOP2      VOP2_ADD_F32, 192, V(25), 192                  ; v_add_f32_e32 v192, v25, v192
    V_VOP2      VOP2_ADD_F32, 192, V(26), 192                  ; v_add_f32_e32 v192, v26, v192
    V_VOP2      VOP2_ADD_F32, 192, V(27), 192                  ; v_add_f32_e32 v192, v27, v192
    V_VOP2      VOP2_ADD_F32, 192, V(28), 192                  ; v_add_f32_e32 v192, v28, v192
    V_VOP2      VOP2_ADD_F32, 192, V(29), 192                  ; v_add_f32_e32 v192, v29, v192
    V_VOP2      VOP2_ADD_F32, 192, V(30), 192                  ; v_add_f32_e32 v192, v30, v192
    V_VOP2      VOP2_ADD_F32, 192, V(31), 192                  ; v_add_f32_e32 v192, v31, v192
    V_VOP2      VOP2_ADD_F32, 192, V(32), 192                  ; v_add_f32_e32 v192, v32, v192
    V_VOP2      VOP2_ADD_F32, 192, V(33), 192                  ; v_add_f32_e32 v192, v33, v192
    V_VOP2      VOP2_ADD_F32, 192, V(34), 192                  ; v_add_f32_e32 v192, v34, v192
    V_VOP2      VOP2_ADD_F32, 192, V(35), 192                  ; v_add_f32_e32 v192, v35, v192
    V_VOP2      VOP2_ADD_F32, 192, V(36), 192                  ; v_add_f32_e32 v192, v36, v192
    V_VOP2      VOP2_ADD_F32, 192, V(37), 192                  ; v_add_f32_e32 v192, v37, v192
    V_VOP2      VOP2_ADD_F32, 192, V(38), 192                  ; v_add_f32_e32 v192, v38, v192
    V_VOP2      VOP2_ADD_F32, 192, V(39), 192                  ; v_add_f32_e32 v192, v39, v192
    V_VOP2      VOP2_ADD_F32, 192, V(40), 192                  ; v_add_f32_e32 v192, v40, v192
    V_VOP2      VOP2_ADD_F32, 192, V(41), 192                  ; v_add_f32_e32 v192, v41, v192
    V_VOP2      VOP2_ADD_F32, 192, V(42), 192                  ; v_add_f32_e32 v192, v42, v192
    V_VOP2      VOP2_ADD_F32, 192, V(43), 192                  ; v_add_f32_e32 v192, v43, v192
    V_VOP2      VOP2_ADD_F32, 192, V(44), 192                  ; v_add_f32_e32 v192, v44, v192
    V_VOP2      VOP2_ADD_F32, 192, V(45), 192                  ; v_add_f32_e32 v192, v45, v192
    V_VOP2      VOP2_ADD_F32, 192, V(46), 192                  ; v_add_f32_e32 v192, v46, v192
    V_VOP2      VOP2_ADD_F32, 192, V(47), 192                  ; v_add_f32_e32 v192, v47, v192
    V_VOP2      VOP2_ADD_F32, 193, V(48), 49                   ; v_add_f32_e32 v193, v48, v49
    V_VOP2      VOP2_ADD_F32, 193, V(50), 193                  ; v_add_f32_e32 v193, v50, v193
    V_VOP2      VOP2_ADD_F32, 193, V(51), 193                  ; v_add_f32_e32 v193, v51, v193
    V_VOP2      VOP2_ADD_F32, 193, V(52), 193                  ; v_add_f32_e32 v193, v52, v193
    V_VOP2      VOP2_ADD_F32, 193, V(53), 193                  ; v_add_f32_e32 v193, v53, v193
    V_VOP2      VOP2_ADD_F32, 193, V(54), 193                  ; v_add_f32_e32 v193, v54, v193
    V_VOP2      VOP2_ADD_F32, 193, V(55), 193                  ; v_add_f32_e32 v193, v55, v193
    V_VOP2      VOP2_ADD_F32, 193, V(56), 193                  ; v_add_f32_e32 v193, v56, v193
    V_VOP2      VOP2_ADD_F32, 193, V(57), 193                  ; v_add_f32_e32 v193, v57, v193
    V_VOP2      VOP2_ADD_F32, 193, V(58), 193                  ; v_add_f32_e32 v193, v58, v193
    V_VOP2      VOP2_ADD_F32, 193, V(59), 193                  ; v_add_f32_e32 v193, v59, v193
    V_VOP2      VOP2_ADD_F32, 193, V(60), 193                  ; v_add_f32_e32 v193, v60, v193
    V_VOP2      VOP2_ADD_F32, 193, V(61), 193                  ; v_add_f32_e32 v193, v61, v193
    V_VOP2      VOP2_ADD_F32, 193, V(62), 193                  ; v_add_f32_e32 v193, v62, v193
    V_VOP2      VOP2_ADD_F32, 193, V(63), 193                  ; v_add_f32_e32 v193, v63, v193
    V_VOP2      VOP2_ADD_F32, 193, V(64), 193                  ; v_add_f32_e32 v193, v64, v193
    V_VOP2      VOP2_ADD_F32, 193, V(65), 193                  ; v_add_f32_e32 v193, v65, v193
    V_VOP2      VOP2_ADD_F32, 193, V(66), 193                  ; v_add_f32_e32 v193, v66, v193
    V_VOP2      VOP2_ADD_F32, 193, V(67), 193                  ; v_add_f32_e32 v193, v67, v193
    V_VOP2      VOP2_ADD_F32, 193, V(68), 193                  ; v_add_f32_e32 v193, v68, v193
    V_VOP2      VOP2_ADD_F32, 193, V(69), 193                  ; v_add_f32_e32 v193, v69, v193
    V_VOP2      VOP2_ADD_F32, 193, V(70), 193                  ; v_add_f32_e32 v193, v70, v193
    V_VOP2      VOP2_ADD_F32, 193, V(71), 193                  ; v_add_f32_e32 v193, v71, v193
    V_VOP2      VOP2_ADD_F32, 193, V(72), 193                  ; v_add_f32_e32 v193, v72, v193
    V_VOP2      VOP2_ADD_F32, 193, V(73), 193                  ; v_add_f32_e32 v193, v73, v193
    V_VOP2      VOP2_ADD_F32, 193, V(74), 193                  ; v_add_f32_e32 v193, v74, v193
    V_VOP2      VOP2_ADD_F32, 193, V(75), 193                  ; v_add_f32_e32 v193, v75, v193
    V_VOP2      VOP2_ADD_F32, 193, V(76), 193                  ; v_add_f32_e32 v193, v76, v193
    V_VOP2      VOP2_ADD_F32, 193, V(77), 193                  ; v_add_f32_e32 v193, v77, v193
    V_VOP2      VOP2_ADD_F32, 193, V(78), 193                  ; v_add_f32_e32 v193, v78, v193
    V_VOP2      VOP2_ADD_F32, 193, V(79), 193                  ; v_add_f32_e32 v193, v79, v193
    V_VOP2      VOP2_ADD_F32, 194, V(80), 81                   ; v_add_f32_e32 v194, v80, v81
    V_VOP2      VOP2_ADD_F32, 194, V(82), 194                  ; v_add_f32_e32 v194, v82, v194
    V_VOP2      VOP2_ADD_F32, 194, V(83), 194                  ; v_add_f32_e32 v194, v83, v194
    V_VOP2      VOP2_ADD_F32, 194, V(84), 194                  ; v_add_f32_e32 v194, v84, v194
    V_VOP2      VOP2_ADD_F32, 194, V(85), 194                  ; v_add_f32_e32 v194, v85, v194
    V_VOP2      VOP2_ADD_F32, 194, V(86), 194                  ; v_add_f32_e32 v194, v86, v194
    V_VOP2      VOP2_ADD_F32, 194, V(87), 194                  ; v_add_f32_e32 v194, v87, v194
    V_VOP2      VOP2_ADD_F32, 194, V(88), 194                  ; v_add_f32_e32 v194, v88, v194
    V_VOP2      VOP2_ADD_F32, 194, V(89), 194                  ; v_add_f32_e32 v194, v89, v194
    V_VOP2      VOP2_ADD_F32, 194, V(90), 194                  ; v_add_f32_e32 v194, v90, v194
    V_VOP2      VOP2_ADD_F32, 194, V(91), 194                  ; v_add_f32_e32 v194, v91, v194
    V_VOP2      VOP2_ADD_F32, 194, V(92), 194                  ; v_add_f32_e32 v194, v92, v194
    V_VOP2      VOP2_ADD_F32, 194, V(93), 194                  ; v_add_f32_e32 v194, v93, v194
    V_VOP2      VOP2_ADD_F32, 194, V(94), 194                  ; v_add_f32_e32 v194, v94, v194
    V_VOP2      VOP2_ADD_F32, 194, V(95), 194                  ; v_add_f32_e32 v194, v95, v194
    V_VOP2      VOP2_ADD_F32, 194, V(96), 194                  ; v_add_f32_e32 v194, v96, v194
    V_VOP2      VOP2_ADD_F32, 194, V(97), 194                  ; v_add_f32_e32 v194, v97, v194
    V_VOP2      VOP2_ADD_F32, 194, V(98), 194                  ; v_add_f32_e32 v194, v98, v194
    V_VOP2      VOP2_ADD_F32, 194, V(99), 194                  ; v_add_f32_e32 v194, v99, v194
    V_VOP2      VOP2_ADD_F32, 194, V(100), 194                 ; v_add_f32_e32 v194, v100, v194
    V_VOP2      VOP2_ADD_F32, 194, V(101), 194                 ; v_add_f32_e32 v194, v101, v194
    V_VOP2      VOP2_ADD_F32, 194, V(102), 194                 ; v_add_f32_e32 v194, v102, v194
    V_VOP2      VOP2_ADD_F32, 194, V(103), 194                 ; v_add_f32_e32 v194, v103, v194
    V_VOP2      VOP2_ADD_F32, 194, V(104), 194                 ; v_add_f32_e32 v194, v104, v194
    V_VOP2      VOP2_ADD_F32, 194, V(105), 194                 ; v_add_f32_e32 v194, v105, v194
    V_VOP2      VOP2_ADD_F32, 194, V(106), 194                 ; v_add_f32_e32 v194, v106, v194
    V_VOP2      VOP2_ADD_F32, 194, V(107), 194                 ; v_add_f32_e32 v194, v107, v194
    V_VOP2      VOP2_ADD_F32, 194, V(108), 194                 ; v_add_f32_e32 v194, v108, v194
    V_VOP2      VOP2_ADD_F32, 194, V(109), 194                 ; v_add_f32_e32 v194, v109, v194
    V_VOP2      VOP2_ADD_F32, 194, V(110), 194                 ; v_add_f32_e32 v194, v110, v194
    V_VOP2      VOP2_ADD_F32, 194, V(111), 194                 ; v_add_f32_e32 v194, v111, v194
    V_VOP2      VOP2_ADD_F32, 195, V(112), 113                 ; v_add_f32_e32 v195, v112, v113
    V_VOP2      VOP2_ADD_F32, 195, V(114), 195                 ; v_add_f32_e32 v195, v114, v195
    V_VOP2      VOP2_ADD_F32, 195, V(115), 195                 ; v_add_f32_e32 v195, v115, v195
    V_VOP2      VOP2_ADD_F32, 195, V(116), 195                 ; v_add_f32_e32 v195, v116, v195
    V_VOP2      VOP2_ADD_F32, 195, V(117), 195                 ; v_add_f32_e32 v195, v117, v195
    V_VOP2      VOP2_ADD_F32, 195, V(118), 195                 ; v_add_f32_e32 v195, v118, v195
    V_VOP2      VOP2_ADD_F32, 195, V(119), 195                 ; v_add_f32_e32 v195, v119, v195
    V_VOP2      VOP2_ADD_F32, 195, V(120), 195                 ; v_add_f32_e32 v195, v120, v195
    V_VOP2      VOP2_ADD_F32, 195, V(121), 195                 ; v_add_f32_e32 v195, v121, v195
    V_VOP2      VOP2_ADD_F32, 195, V(122), 195                 ; v_add_f32_e32 v195, v122, v195
    V_VOP2      VOP2_ADD_F32, 195, V(123), 195                 ; v_add_f32_e32 v195, v123, v195
    V_VOP2      VOP2_ADD_F32, 195, V(124), 195                 ; v_add_f32_e32 v195, v124, v195
    V_VOP2      VOP2_ADD_F32, 195, V(125), 195                 ; v_add_f32_e32 v195, v125, v195
    V_VOP2      VOP2_ADD_F32, 195, V(126), 195                 ; v_add_f32_e32 v195, v126, v195
    V_VOP2      VOP2_ADD_F32, 195, V(127), 195                 ; v_add_f32_e32 v195, v127, v195
    V_VOP2      VOP2_ADD_F32, 195, V(128), 195                 ; v_add_f32_e32 v195, v128, v195
    V_VOP2      VOP2_ADD_F32, 195, V(129), 195                 ; v_add_f32_e32 v195, v129, v195
    V_VOP2      VOP2_ADD_F32, 195, V(130), 195                 ; v_add_f32_e32 v195, v130, v195
    V_VOP2      VOP2_ADD_F32, 195, V(131), 195                 ; v_add_f32_e32 v195, v131, v195
    V_VOP2      VOP2_ADD_F32, 195, V(132), 195                 ; v_add_f32_e32 v195, v132, v195
    V_VOP2      VOP2_ADD_F32, 195, V(133), 195                 ; v_add_f32_e32 v195, v133, v195
    V_VOP2      VOP2_ADD_F32, 195, V(134), 195                 ; v_add_f32_e32 v195, v134, v195
    V_VOP2      VOP2_ADD_F32, 195, V(135), 195                 ; v_add_f32_e32 v195, v135, v195
    V_VOP2      VOP2_ADD_F32, 195, V(136), 195                 ; v_add_f32_e32 v195, v136, v195
    V_VOP2      VOP2_ADD_F32, 195, V(137), 195                 ; v_add_f32_e32 v195, v137, v195
    V_VOP2      VOP2_ADD_F32, 195, V(138), 195                 ; v_add_f32_e32 v195, v138, v195
    V_VOP2      VOP2_ADD_F32, 195, V(139), 195                 ; v_add_f32_e32 v195, v139, v195
    V_VOP2      VOP2_ADD_F32, 195, V(140), 195                 ; v_add_f32_e32 v195, v140, v195
    V_VOP2      VOP2_ADD_F32, 195, V(141), 195                 ; v_add_f32_e32 v195, v141, v195
    V_VOP2      VOP2_ADD_F32, 195, V(142), 195                 ; v_add_f32_e32 v195, v142, v195
    V_VOP2      VOP2_ADD_F32, 195, V(143), 195                 ; v_add_f32_e32 v195, v143, v195
    V_VOP1      VOP1_MOV_B32, 188, IK(0)                       ; v_mov_b32_e32 v188, 0
    V_VOP1      VOP1_MOV_B32, 189, IK(0)                       ; v_mov_b32_e32 v189, 0
    V_VOP1      VOP1_MOV_B32, 190, IK(0)                       ; v_mov_b32_e32 v190, 0
    V_VOP1      VOP1_MOV_B32, 191, IK(0)                       ; v_mov_b32_e32 v191, 0
    V_VOP2      VOP2_AND_B32, 197, 27, 144                     ; v_and_b32_e32 v197, s27, v144
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(4), 148              ; v_lshlrev_b32_e32 v198, 4, v148
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 16                 ; v_fmac_f32_e32 v188, v196, v16
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 48                 ; v_fmac_f32_e32 v189, v196, v48
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 80                 ; v_fmac_f32_e32 v190, v196, v80
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 112                ; v_fmac_f32_e32 v191, v196, v112
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 17                 ; v_fmac_f32_e32 v188, v196, v17
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 49                 ; v_fmac_f32_e32 v189, v196, v49
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 81                 ; v_fmac_f32_e32 v190, v196, v81
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 113                ; v_fmac_f32_e32 v191, v196, v113
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 18                 ; v_fmac_f32_e32 v188, v196, v18
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 50                 ; v_fmac_f32_e32 v189, v196, v50
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 82                 ; v_fmac_f32_e32 v190, v196, v82
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 114                ; v_fmac_f32_e32 v191, v196, v114
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 19                 ; v_fmac_f32_e32 v188, v196, v19
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 51                 ; v_fmac_f32_e32 v189, v196, v51
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 83                 ; v_fmac_f32_e32 v190, v196, v83
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 115                ; v_fmac_f32_e32 v191, v196, v115
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 144              ; v_lshrrev_b32_e32 v197, 4, v144
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP3      VOP3_AND_OR_B32, 197, V(148), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v148, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 32                 ; v_fmac_f32_e32 v188, v196, v32
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 64                 ; v_fmac_f32_e32 v189, v196, v64
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 96                 ; v_fmac_f32_e32 v190, v196, v96
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 128                ; v_fmac_f32_e32 v191, v196, v128
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 33                 ; v_fmac_f32_e32 v188, v196, v33
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 65                 ; v_fmac_f32_e32 v189, v196, v65
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 97                 ; v_fmac_f32_e32 v190, v196, v97
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 129                ; v_fmac_f32_e32 v191, v196, v129
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 34                 ; v_fmac_f32_e32 v188, v196, v34
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 66                 ; v_fmac_f32_e32 v189, v196, v66
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 98                 ; v_fmac_f32_e32 v190, v196, v98
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 130                ; v_fmac_f32_e32 v191, v196, v130
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 35                 ; v_fmac_f32_e32 v188, v196, v35
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 67                 ; v_fmac_f32_e32 v189, v196, v67
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 99                 ; v_fmac_f32_e32 v190, v196, v99
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 131                ; v_fmac_f32_e32 v191, v196, v131
    V_VOP2      VOP2_AND_B32, 197, 27, 145                     ; v_and_b32_e32 v197, s27, v145
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(3), 148              ; v_lshlrev_b32_e32 v198, 3, v148
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 20                 ; v_fmac_f32_e32 v188, v196, v20
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 52                 ; v_fmac_f32_e32 v189, v196, v52
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 84                 ; v_fmac_f32_e32 v190, v196, v84
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 116                ; v_fmac_f32_e32 v191, v196, v116
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 21                 ; v_fmac_f32_e32 v188, v196, v21
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 53                 ; v_fmac_f32_e32 v189, v196, v53
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 85                 ; v_fmac_f32_e32 v190, v196, v85
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 117                ; v_fmac_f32_e32 v191, v196, v117
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 22                 ; v_fmac_f32_e32 v188, v196, v22
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 54                 ; v_fmac_f32_e32 v189, v196, v54
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 86                 ; v_fmac_f32_e32 v190, v196, v86
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 118                ; v_fmac_f32_e32 v191, v196, v118
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 23                 ; v_fmac_f32_e32 v188, v196, v23
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 55                 ; v_fmac_f32_e32 v189, v196, v55
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 87                 ; v_fmac_f32_e32 v190, v196, v87
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 119                ; v_fmac_f32_e32 v191, v196, v119
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 145              ; v_lshrrev_b32_e32 v197, 4, v145
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(1), 148              ; v_lshrrev_b32_e32 v198, 1, v148
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 36                 ; v_fmac_f32_e32 v188, v196, v36
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 68                 ; v_fmac_f32_e32 v189, v196, v68
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 100                ; v_fmac_f32_e32 v190, v196, v100
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 132                ; v_fmac_f32_e32 v191, v196, v132
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 37                 ; v_fmac_f32_e32 v188, v196, v37
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 69                 ; v_fmac_f32_e32 v189, v196, v69
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 101                ; v_fmac_f32_e32 v190, v196, v101
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 133                ; v_fmac_f32_e32 v191, v196, v133
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 38                 ; v_fmac_f32_e32 v188, v196, v38
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 70                 ; v_fmac_f32_e32 v189, v196, v70
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 102                ; v_fmac_f32_e32 v190, v196, v102
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 134                ; v_fmac_f32_e32 v191, v196, v134
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 39                 ; v_fmac_f32_e32 v188, v196, v39
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 71                 ; v_fmac_f32_e32 v189, v196, v71
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 103                ; v_fmac_f32_e32 v190, v196, v103
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 135                ; v_fmac_f32_e32 v191, v196, v135
    V_VOP2      VOP2_AND_B32, 197, 27, 146                     ; v_and_b32_e32 v197, s27, v146
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(2), 148              ; v_lshlrev_b32_e32 v198, 2, v148
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 24                 ; v_fmac_f32_e32 v188, v196, v24
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 56                 ; v_fmac_f32_e32 v189, v196, v56
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 88                 ; v_fmac_f32_e32 v190, v196, v88
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 120                ; v_fmac_f32_e32 v191, v196, v120
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 25                 ; v_fmac_f32_e32 v188, v196, v25
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 57                 ; v_fmac_f32_e32 v189, v196, v57
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 89                 ; v_fmac_f32_e32 v190, v196, v89
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 121                ; v_fmac_f32_e32 v191, v196, v121
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 26                 ; v_fmac_f32_e32 v188, v196, v26
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 58                 ; v_fmac_f32_e32 v189, v196, v58
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 90                 ; v_fmac_f32_e32 v190, v196, v90
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 122                ; v_fmac_f32_e32 v191, v196, v122
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 27                 ; v_fmac_f32_e32 v188, v196, v27
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 59                 ; v_fmac_f32_e32 v189, v196, v59
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 91                 ; v_fmac_f32_e32 v190, v196, v91
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 123                ; v_fmac_f32_e32 v191, v196, v123
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 146              ; v_lshrrev_b32_e32 v197, 4, v146
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(2), 148              ; v_lshrrev_b32_e32 v198, 2, v148
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 40                 ; v_fmac_f32_e32 v188, v196, v40
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 72                 ; v_fmac_f32_e32 v189, v196, v72
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 104                ; v_fmac_f32_e32 v190, v196, v104
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 136                ; v_fmac_f32_e32 v191, v196, v136
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 41                 ; v_fmac_f32_e32 v188, v196, v41
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 73                 ; v_fmac_f32_e32 v189, v196, v73
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 105                ; v_fmac_f32_e32 v190, v196, v105
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 137                ; v_fmac_f32_e32 v191, v196, v137
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 42                 ; v_fmac_f32_e32 v188, v196, v42
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 74                 ; v_fmac_f32_e32 v189, v196, v74
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 106                ; v_fmac_f32_e32 v190, v196, v106
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 138                ; v_fmac_f32_e32 v191, v196, v138
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 43                 ; v_fmac_f32_e32 v188, v196, v43
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 75                 ; v_fmac_f32_e32 v189, v196, v75
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 107                ; v_fmac_f32_e32 v190, v196, v107
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 139                ; v_fmac_f32_e32 v191, v196, v139
    V_VOP2      VOP2_AND_B32, 197, 27, 147                     ; v_and_b32_e32 v197, s27, v147
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(1), 148              ; v_lshlrev_b32_e32 v198, 1, v148
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 28                 ; v_fmac_f32_e32 v188, v196, v28
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 60                 ; v_fmac_f32_e32 v189, v196, v60
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 92                 ; v_fmac_f32_e32 v190, v196, v92
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 124                ; v_fmac_f32_e32 v191, v196, v124
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 29                 ; v_fmac_f32_e32 v188, v196, v29
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 61                 ; v_fmac_f32_e32 v189, v196, v61
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 93                 ; v_fmac_f32_e32 v190, v196, v93
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 125                ; v_fmac_f32_e32 v191, v196, v125
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 30                 ; v_fmac_f32_e32 v188, v196, v30
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 62                 ; v_fmac_f32_e32 v189, v196, v62
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 94                 ; v_fmac_f32_e32 v190, v196, v94
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 126                ; v_fmac_f32_e32 v191, v196, v126
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 31                 ; v_fmac_f32_e32 v188, v196, v31
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 63                 ; v_fmac_f32_e32 v189, v196, v63
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 95                 ; v_fmac_f32_e32 v190, v196, v95
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 127                ; v_fmac_f32_e32 v191, v196, v127
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 147              ; v_lshrrev_b32_e32 v197, 4, v147
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(3), 148              ; v_lshrrev_b32_e32 v198, 3, v148
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 44                 ; v_fmac_f32_e32 v188, v196, v44
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 76                 ; v_fmac_f32_e32 v189, v196, v76
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 108                ; v_fmac_f32_e32 v190, v196, v108
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 140                ; v_fmac_f32_e32 v191, v196, v140
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 45                 ; v_fmac_f32_e32 v188, v196, v45
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 77                 ; v_fmac_f32_e32 v189, v196, v77
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 109                ; v_fmac_f32_e32 v190, v196, v109
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 141                ; v_fmac_f32_e32 v191, v196, v141
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 46                 ; v_fmac_f32_e32 v188, v196, v46
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 78                 ; v_fmac_f32_e32 v189, v196, v78
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 110                ; v_fmac_f32_e32 v190, v196, v110
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 142                ; v_fmac_f32_e32 v191, v196, v142
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 47                 ; v_fmac_f32_e32 v188, v196, v47
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 79                 ; v_fmac_f32_e32 v189, v196, v79
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 111                ; v_fmac_f32_e32 v190, v196, v111
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 143                ; v_fmac_f32_e32 v191, v196, v143
    V_VOP1      VOP1_CVT_F32_F16, 199, V(150)                  ; v_cvt_f32_f16_e32 v199, v150
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(149)               ; v_cvt_f32_ubyte0_e32 v196, v149
    V_VOP2      VOP2_MUL_F32, 199, V(199), 196                 ; v_mul_f32_e32 v199, v199, v196
    V_VOP2      VOP2_LSHRREV_B32, 200, IK(16), 150             ; v_lshrrev_b32_e32 v200, 16, v150
    V_VOP1      VOP1_CVT_F32_F16, 200, V(200)                  ; v_cvt_f32_f16_e32 v200, v200
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(149)               ; v_cvt_f32_ubyte1_e32 v196, v149
    V_VOP2      VOP2_MUL_F32, 200, V(200), 196                 ; v_mul_f32_e32 v200, v200, v196
    V_VOP2      VOP2_FMAC_F32, 172, V(199), 188                ; v_fmac_f32_e32 v172, v199, v188
    V_VOP2      VOP2_MUL_F32, 196, V(200), 192                 ; v_mul_f32_e32 v196, v200, v192
    V_VOP2      VOP2_SUB_F32, 172, V(172), 196                 ; v_sub_f32_e32 v172, v172, v196
    V_VOP2      VOP2_FMAC_F32, 173, V(199), 189                ; v_fmac_f32_e32 v173, v199, v189
    V_VOP2      VOP2_MUL_F32, 196, V(200), 193                 ; v_mul_f32_e32 v196, v200, v193
    V_VOP2      VOP2_SUB_F32, 173, V(173), 196                 ; v_sub_f32_e32 v173, v173, v196
    V_VOP2      VOP2_FMAC_F32, 174, V(199), 190                ; v_fmac_f32_e32 v174, v199, v190
    V_VOP2      VOP2_MUL_F32, 196, V(200), 194                 ; v_mul_f32_e32 v196, v200, v194
    V_VOP2      VOP2_SUB_F32, 174, V(174), 196                 ; v_sub_f32_e32 v174, v174, v196
    V_VOP2      VOP2_FMAC_F32, 175, V(199), 191                ; v_fmac_f32_e32 v175, v199, v191
    V_VOP2      VOP2_MUL_F32, 196, V(200), 195                 ; v_mul_f32_e32 v196, v200, v195
    V_VOP2      VOP2_SUB_F32, 175, V(175), 196                 ; v_sub_f32_e32 v175, v175, v196
    V_VOP1      VOP1_MOV_B32, 188, IK(0)                       ; v_mov_b32_e32 v188, 0
    V_VOP1      VOP1_MOV_B32, 189, IK(0)                       ; v_mov_b32_e32 v189, 0
    V_VOP1      VOP1_MOV_B32, 190, IK(0)                       ; v_mov_b32_e32 v190, 0
    V_VOP1      VOP1_MOV_B32, 191, IK(0)                       ; v_mov_b32_e32 v191, 0
    V_VOP2      VOP2_AND_B32, 197, 27, 151                     ; v_and_b32_e32 v197, s27, v151
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(4), 155              ; v_lshlrev_b32_e32 v198, 4, v155
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 16                 ; v_fmac_f32_e32 v188, v196, v16
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 48                 ; v_fmac_f32_e32 v189, v196, v48
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 80                 ; v_fmac_f32_e32 v190, v196, v80
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 112                ; v_fmac_f32_e32 v191, v196, v112
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 17                 ; v_fmac_f32_e32 v188, v196, v17
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 49                 ; v_fmac_f32_e32 v189, v196, v49
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 81                 ; v_fmac_f32_e32 v190, v196, v81
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 113                ; v_fmac_f32_e32 v191, v196, v113
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 18                 ; v_fmac_f32_e32 v188, v196, v18
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 50                 ; v_fmac_f32_e32 v189, v196, v50
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 82                 ; v_fmac_f32_e32 v190, v196, v82
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 114                ; v_fmac_f32_e32 v191, v196, v114
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 19                 ; v_fmac_f32_e32 v188, v196, v19
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 51                 ; v_fmac_f32_e32 v189, v196, v51
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 83                 ; v_fmac_f32_e32 v190, v196, v83
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 115                ; v_fmac_f32_e32 v191, v196, v115
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 151              ; v_lshrrev_b32_e32 v197, 4, v151
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP3      VOP3_AND_OR_B32, 197, V(155), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v155, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 32                 ; v_fmac_f32_e32 v188, v196, v32
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 64                 ; v_fmac_f32_e32 v189, v196, v64
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 96                 ; v_fmac_f32_e32 v190, v196, v96
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 128                ; v_fmac_f32_e32 v191, v196, v128
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 33                 ; v_fmac_f32_e32 v188, v196, v33
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 65                 ; v_fmac_f32_e32 v189, v196, v65
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 97                 ; v_fmac_f32_e32 v190, v196, v97
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 129                ; v_fmac_f32_e32 v191, v196, v129
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 34                 ; v_fmac_f32_e32 v188, v196, v34
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 66                 ; v_fmac_f32_e32 v189, v196, v66
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 98                 ; v_fmac_f32_e32 v190, v196, v98
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 130                ; v_fmac_f32_e32 v191, v196, v130
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 35                 ; v_fmac_f32_e32 v188, v196, v35
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 67                 ; v_fmac_f32_e32 v189, v196, v67
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 99                 ; v_fmac_f32_e32 v190, v196, v99
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 131                ; v_fmac_f32_e32 v191, v196, v131
    V_VOP2      VOP2_AND_B32, 197, 27, 152                     ; v_and_b32_e32 v197, s27, v152
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(3), 155              ; v_lshlrev_b32_e32 v198, 3, v155
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 20                 ; v_fmac_f32_e32 v188, v196, v20
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 52                 ; v_fmac_f32_e32 v189, v196, v52
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 84                 ; v_fmac_f32_e32 v190, v196, v84
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 116                ; v_fmac_f32_e32 v191, v196, v116
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 21                 ; v_fmac_f32_e32 v188, v196, v21
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 53                 ; v_fmac_f32_e32 v189, v196, v53
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 85                 ; v_fmac_f32_e32 v190, v196, v85
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 117                ; v_fmac_f32_e32 v191, v196, v117
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 22                 ; v_fmac_f32_e32 v188, v196, v22
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 54                 ; v_fmac_f32_e32 v189, v196, v54
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 86                 ; v_fmac_f32_e32 v190, v196, v86
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 118                ; v_fmac_f32_e32 v191, v196, v118
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 23                 ; v_fmac_f32_e32 v188, v196, v23
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 55                 ; v_fmac_f32_e32 v189, v196, v55
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 87                 ; v_fmac_f32_e32 v190, v196, v87
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 119                ; v_fmac_f32_e32 v191, v196, v119
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 152              ; v_lshrrev_b32_e32 v197, 4, v152
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(1), 155              ; v_lshrrev_b32_e32 v198, 1, v155
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 36                 ; v_fmac_f32_e32 v188, v196, v36
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 68                 ; v_fmac_f32_e32 v189, v196, v68
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 100                ; v_fmac_f32_e32 v190, v196, v100
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 132                ; v_fmac_f32_e32 v191, v196, v132
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 37                 ; v_fmac_f32_e32 v188, v196, v37
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 69                 ; v_fmac_f32_e32 v189, v196, v69
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 101                ; v_fmac_f32_e32 v190, v196, v101
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 133                ; v_fmac_f32_e32 v191, v196, v133
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 38                 ; v_fmac_f32_e32 v188, v196, v38
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 70                 ; v_fmac_f32_e32 v189, v196, v70
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 102                ; v_fmac_f32_e32 v190, v196, v102
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 134                ; v_fmac_f32_e32 v191, v196, v134
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 39                 ; v_fmac_f32_e32 v188, v196, v39
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 71                 ; v_fmac_f32_e32 v189, v196, v71
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 103                ; v_fmac_f32_e32 v190, v196, v103
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 135                ; v_fmac_f32_e32 v191, v196, v135
    V_VOP2      VOP2_AND_B32, 197, 27, 153                     ; v_and_b32_e32 v197, s27, v153
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(2), 155              ; v_lshlrev_b32_e32 v198, 2, v155
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 24                 ; v_fmac_f32_e32 v188, v196, v24
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 56                 ; v_fmac_f32_e32 v189, v196, v56
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 88                 ; v_fmac_f32_e32 v190, v196, v88
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 120                ; v_fmac_f32_e32 v191, v196, v120
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 25                 ; v_fmac_f32_e32 v188, v196, v25
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 57                 ; v_fmac_f32_e32 v189, v196, v57
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 89                 ; v_fmac_f32_e32 v190, v196, v89
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 121                ; v_fmac_f32_e32 v191, v196, v121
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 26                 ; v_fmac_f32_e32 v188, v196, v26
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 58                 ; v_fmac_f32_e32 v189, v196, v58
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 90                 ; v_fmac_f32_e32 v190, v196, v90
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 122                ; v_fmac_f32_e32 v191, v196, v122
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 27                 ; v_fmac_f32_e32 v188, v196, v27
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 59                 ; v_fmac_f32_e32 v189, v196, v59
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 91                 ; v_fmac_f32_e32 v190, v196, v91
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 123                ; v_fmac_f32_e32 v191, v196, v123
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 153              ; v_lshrrev_b32_e32 v197, 4, v153
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(2), 155              ; v_lshrrev_b32_e32 v198, 2, v155
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 40                 ; v_fmac_f32_e32 v188, v196, v40
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 72                 ; v_fmac_f32_e32 v189, v196, v72
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 104                ; v_fmac_f32_e32 v190, v196, v104
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 136                ; v_fmac_f32_e32 v191, v196, v136
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 41                 ; v_fmac_f32_e32 v188, v196, v41
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 73                 ; v_fmac_f32_e32 v189, v196, v73
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 105                ; v_fmac_f32_e32 v190, v196, v105
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 137                ; v_fmac_f32_e32 v191, v196, v137
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 42                 ; v_fmac_f32_e32 v188, v196, v42
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 74                 ; v_fmac_f32_e32 v189, v196, v74
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 106                ; v_fmac_f32_e32 v190, v196, v106
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 138                ; v_fmac_f32_e32 v191, v196, v138
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 43                 ; v_fmac_f32_e32 v188, v196, v43
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 75                 ; v_fmac_f32_e32 v189, v196, v75
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 107                ; v_fmac_f32_e32 v190, v196, v107
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 139                ; v_fmac_f32_e32 v191, v196, v139
    V_VOP2      VOP2_AND_B32, 197, 27, 154                     ; v_and_b32_e32 v197, s27, v154
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(1), 155              ; v_lshlrev_b32_e32 v198, 1, v155
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 28                 ; v_fmac_f32_e32 v188, v196, v28
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 60                 ; v_fmac_f32_e32 v189, v196, v60
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 92                 ; v_fmac_f32_e32 v190, v196, v92
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 124                ; v_fmac_f32_e32 v191, v196, v124
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 29                 ; v_fmac_f32_e32 v188, v196, v29
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 61                 ; v_fmac_f32_e32 v189, v196, v61
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 93                 ; v_fmac_f32_e32 v190, v196, v93
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 125                ; v_fmac_f32_e32 v191, v196, v125
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 30                 ; v_fmac_f32_e32 v188, v196, v30
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 62                 ; v_fmac_f32_e32 v189, v196, v62
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 94                 ; v_fmac_f32_e32 v190, v196, v94
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 126                ; v_fmac_f32_e32 v191, v196, v126
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 31                 ; v_fmac_f32_e32 v188, v196, v31
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 63                 ; v_fmac_f32_e32 v189, v196, v63
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 95                 ; v_fmac_f32_e32 v190, v196, v95
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 127                ; v_fmac_f32_e32 v191, v196, v127
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 154              ; v_lshrrev_b32_e32 v197, 4, v154
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(3), 155              ; v_lshrrev_b32_e32 v198, 3, v155
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 44                 ; v_fmac_f32_e32 v188, v196, v44
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 76                 ; v_fmac_f32_e32 v189, v196, v76
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 108                ; v_fmac_f32_e32 v190, v196, v108
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 140                ; v_fmac_f32_e32 v191, v196, v140
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 45                 ; v_fmac_f32_e32 v188, v196, v45
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 77                 ; v_fmac_f32_e32 v189, v196, v77
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 109                ; v_fmac_f32_e32 v190, v196, v109
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 141                ; v_fmac_f32_e32 v191, v196, v141
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 46                 ; v_fmac_f32_e32 v188, v196, v46
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 78                 ; v_fmac_f32_e32 v189, v196, v78
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 110                ; v_fmac_f32_e32 v190, v196, v110
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 142                ; v_fmac_f32_e32 v191, v196, v142
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 47                 ; v_fmac_f32_e32 v188, v196, v47
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 79                 ; v_fmac_f32_e32 v189, v196, v79
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 111                ; v_fmac_f32_e32 v190, v196, v111
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 143                ; v_fmac_f32_e32 v191, v196, v143
    V_VOP1      VOP1_CVT_F32_F16, 199, V(157)                  ; v_cvt_f32_f16_e32 v199, v157
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(156)               ; v_cvt_f32_ubyte0_e32 v196, v156
    V_VOP2      VOP2_MUL_F32, 199, V(199), 196                 ; v_mul_f32_e32 v199, v199, v196
    V_VOP2      VOP2_LSHRREV_B32, 200, IK(16), 157             ; v_lshrrev_b32_e32 v200, 16, v157
    V_VOP1      VOP1_CVT_F32_F16, 200, V(200)                  ; v_cvt_f32_f16_e32 v200, v200
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(156)               ; v_cvt_f32_ubyte1_e32 v196, v156
    V_VOP2      VOP2_MUL_F32, 200, V(200), 196                 ; v_mul_f32_e32 v200, v200, v196
    V_VOP2      VOP2_FMAC_F32, 176, V(199), 188                ; v_fmac_f32_e32 v176, v199, v188
    V_VOP2      VOP2_MUL_F32, 196, V(200), 192                 ; v_mul_f32_e32 v196, v200, v192
    V_VOP2      VOP2_SUB_F32, 176, V(176), 196                 ; v_sub_f32_e32 v176, v176, v196
    V_VOP2      VOP2_FMAC_F32, 177, V(199), 189                ; v_fmac_f32_e32 v177, v199, v189
    V_VOP2      VOP2_MUL_F32, 196, V(200), 193                 ; v_mul_f32_e32 v196, v200, v193
    V_VOP2      VOP2_SUB_F32, 177, V(177), 196                 ; v_sub_f32_e32 v177, v177, v196
    V_VOP2      VOP2_FMAC_F32, 178, V(199), 190                ; v_fmac_f32_e32 v178, v199, v190
    V_VOP2      VOP2_MUL_F32, 196, V(200), 194                 ; v_mul_f32_e32 v196, v200, v194
    V_VOP2      VOP2_SUB_F32, 178, V(178), 196                 ; v_sub_f32_e32 v178, v178, v196
    V_VOP2      VOP2_FMAC_F32, 179, V(199), 191                ; v_fmac_f32_e32 v179, v199, v191
    V_VOP2      VOP2_MUL_F32, 196, V(200), 195                 ; v_mul_f32_e32 v196, v200, v195
    V_VOP2      VOP2_SUB_F32, 179, V(179), 196                 ; v_sub_f32_e32 v179, v179, v196
    V_VOP1      VOP1_MOV_B32, 188, IK(0)                       ; v_mov_b32_e32 v188, 0
    V_VOP1      VOP1_MOV_B32, 189, IK(0)                       ; v_mov_b32_e32 v189, 0
    V_VOP1      VOP1_MOV_B32, 190, IK(0)                       ; v_mov_b32_e32 v190, 0
    V_VOP1      VOP1_MOV_B32, 191, IK(0)                       ; v_mov_b32_e32 v191, 0
    V_VOP2      VOP2_AND_B32, 197, 27, 158                     ; v_and_b32_e32 v197, s27, v158
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(4), 162              ; v_lshlrev_b32_e32 v198, 4, v162
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 16                 ; v_fmac_f32_e32 v188, v196, v16
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 48                 ; v_fmac_f32_e32 v189, v196, v48
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 80                 ; v_fmac_f32_e32 v190, v196, v80
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 112                ; v_fmac_f32_e32 v191, v196, v112
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 17                 ; v_fmac_f32_e32 v188, v196, v17
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 49                 ; v_fmac_f32_e32 v189, v196, v49
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 81                 ; v_fmac_f32_e32 v190, v196, v81
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 113                ; v_fmac_f32_e32 v191, v196, v113
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 18                 ; v_fmac_f32_e32 v188, v196, v18
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 50                 ; v_fmac_f32_e32 v189, v196, v50
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 82                 ; v_fmac_f32_e32 v190, v196, v82
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 114                ; v_fmac_f32_e32 v191, v196, v114
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 19                 ; v_fmac_f32_e32 v188, v196, v19
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 51                 ; v_fmac_f32_e32 v189, v196, v51
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 83                 ; v_fmac_f32_e32 v190, v196, v83
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 115                ; v_fmac_f32_e32 v191, v196, v115
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 158              ; v_lshrrev_b32_e32 v197, 4, v158
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP3      VOP3_AND_OR_B32, 197, V(162), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v162, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 32                 ; v_fmac_f32_e32 v188, v196, v32
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 64                 ; v_fmac_f32_e32 v189, v196, v64
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 96                 ; v_fmac_f32_e32 v190, v196, v96
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 128                ; v_fmac_f32_e32 v191, v196, v128
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 33                 ; v_fmac_f32_e32 v188, v196, v33
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 65                 ; v_fmac_f32_e32 v189, v196, v65
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 97                 ; v_fmac_f32_e32 v190, v196, v97
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 129                ; v_fmac_f32_e32 v191, v196, v129
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 34                 ; v_fmac_f32_e32 v188, v196, v34
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 66                 ; v_fmac_f32_e32 v189, v196, v66
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 98                 ; v_fmac_f32_e32 v190, v196, v98
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 130                ; v_fmac_f32_e32 v191, v196, v130
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 35                 ; v_fmac_f32_e32 v188, v196, v35
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 67                 ; v_fmac_f32_e32 v189, v196, v67
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 99                 ; v_fmac_f32_e32 v190, v196, v99
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 131                ; v_fmac_f32_e32 v191, v196, v131
    V_VOP2      VOP2_AND_B32, 197, 27, 159                     ; v_and_b32_e32 v197, s27, v159
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(3), 162              ; v_lshlrev_b32_e32 v198, 3, v162
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 20                 ; v_fmac_f32_e32 v188, v196, v20
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 52                 ; v_fmac_f32_e32 v189, v196, v52
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 84                 ; v_fmac_f32_e32 v190, v196, v84
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 116                ; v_fmac_f32_e32 v191, v196, v116
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 21                 ; v_fmac_f32_e32 v188, v196, v21
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 53                 ; v_fmac_f32_e32 v189, v196, v53
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 85                 ; v_fmac_f32_e32 v190, v196, v85
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 117                ; v_fmac_f32_e32 v191, v196, v117
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 22                 ; v_fmac_f32_e32 v188, v196, v22
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 54                 ; v_fmac_f32_e32 v189, v196, v54
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 86                 ; v_fmac_f32_e32 v190, v196, v86
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 118                ; v_fmac_f32_e32 v191, v196, v118
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 23                 ; v_fmac_f32_e32 v188, v196, v23
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 55                 ; v_fmac_f32_e32 v189, v196, v55
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 87                 ; v_fmac_f32_e32 v190, v196, v87
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 119                ; v_fmac_f32_e32 v191, v196, v119
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 159              ; v_lshrrev_b32_e32 v197, 4, v159
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(1), 162              ; v_lshrrev_b32_e32 v198, 1, v162
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 36                 ; v_fmac_f32_e32 v188, v196, v36
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 68                 ; v_fmac_f32_e32 v189, v196, v68
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 100                ; v_fmac_f32_e32 v190, v196, v100
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 132                ; v_fmac_f32_e32 v191, v196, v132
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 37                 ; v_fmac_f32_e32 v188, v196, v37
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 69                 ; v_fmac_f32_e32 v189, v196, v69
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 101                ; v_fmac_f32_e32 v190, v196, v101
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 133                ; v_fmac_f32_e32 v191, v196, v133
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 38                 ; v_fmac_f32_e32 v188, v196, v38
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 70                 ; v_fmac_f32_e32 v189, v196, v70
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 102                ; v_fmac_f32_e32 v190, v196, v102
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 134                ; v_fmac_f32_e32 v191, v196, v134
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 39                 ; v_fmac_f32_e32 v188, v196, v39
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 71                 ; v_fmac_f32_e32 v189, v196, v71
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 103                ; v_fmac_f32_e32 v190, v196, v103
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 135                ; v_fmac_f32_e32 v191, v196, v135
    V_VOP2      VOP2_AND_B32, 197, 27, 160                     ; v_and_b32_e32 v197, s27, v160
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(2), 162              ; v_lshlrev_b32_e32 v198, 2, v162
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 24                 ; v_fmac_f32_e32 v188, v196, v24
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 56                 ; v_fmac_f32_e32 v189, v196, v56
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 88                 ; v_fmac_f32_e32 v190, v196, v88
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 120                ; v_fmac_f32_e32 v191, v196, v120
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 25                 ; v_fmac_f32_e32 v188, v196, v25
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 57                 ; v_fmac_f32_e32 v189, v196, v57
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 89                 ; v_fmac_f32_e32 v190, v196, v89
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 121                ; v_fmac_f32_e32 v191, v196, v121
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 26                 ; v_fmac_f32_e32 v188, v196, v26
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 58                 ; v_fmac_f32_e32 v189, v196, v58
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 90                 ; v_fmac_f32_e32 v190, v196, v90
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 122                ; v_fmac_f32_e32 v191, v196, v122
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 27                 ; v_fmac_f32_e32 v188, v196, v27
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 59                 ; v_fmac_f32_e32 v189, v196, v59
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 91                 ; v_fmac_f32_e32 v190, v196, v91
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 123                ; v_fmac_f32_e32 v191, v196, v123
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 160              ; v_lshrrev_b32_e32 v197, 4, v160
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(2), 162              ; v_lshrrev_b32_e32 v198, 2, v162
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 40                 ; v_fmac_f32_e32 v188, v196, v40
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 72                 ; v_fmac_f32_e32 v189, v196, v72
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 104                ; v_fmac_f32_e32 v190, v196, v104
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 136                ; v_fmac_f32_e32 v191, v196, v136
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 41                 ; v_fmac_f32_e32 v188, v196, v41
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 73                 ; v_fmac_f32_e32 v189, v196, v73
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 105                ; v_fmac_f32_e32 v190, v196, v105
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 137                ; v_fmac_f32_e32 v191, v196, v137
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 42                 ; v_fmac_f32_e32 v188, v196, v42
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 74                 ; v_fmac_f32_e32 v189, v196, v74
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 106                ; v_fmac_f32_e32 v190, v196, v106
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 138                ; v_fmac_f32_e32 v191, v196, v138
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 43                 ; v_fmac_f32_e32 v188, v196, v43
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 75                 ; v_fmac_f32_e32 v189, v196, v75
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 107                ; v_fmac_f32_e32 v190, v196, v107
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 139                ; v_fmac_f32_e32 v191, v196, v139
    V_VOP2      VOP2_AND_B32, 197, 27, 161                     ; v_and_b32_e32 v197, s27, v161
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(1), 162              ; v_lshlrev_b32_e32 v198, 1, v162
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 28                 ; v_fmac_f32_e32 v188, v196, v28
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 60                 ; v_fmac_f32_e32 v189, v196, v60
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 92                 ; v_fmac_f32_e32 v190, v196, v92
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 124                ; v_fmac_f32_e32 v191, v196, v124
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 29                 ; v_fmac_f32_e32 v188, v196, v29
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 61                 ; v_fmac_f32_e32 v189, v196, v61
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 93                 ; v_fmac_f32_e32 v190, v196, v93
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 125                ; v_fmac_f32_e32 v191, v196, v125
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 30                 ; v_fmac_f32_e32 v188, v196, v30
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 62                 ; v_fmac_f32_e32 v189, v196, v62
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 94                 ; v_fmac_f32_e32 v190, v196, v94
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 126                ; v_fmac_f32_e32 v191, v196, v126
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 31                 ; v_fmac_f32_e32 v188, v196, v31
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 63                 ; v_fmac_f32_e32 v189, v196, v63
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 95                 ; v_fmac_f32_e32 v190, v196, v95
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 127                ; v_fmac_f32_e32 v191, v196, v127
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 161              ; v_lshrrev_b32_e32 v197, 4, v161
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(3), 162              ; v_lshrrev_b32_e32 v198, 3, v162
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 44                 ; v_fmac_f32_e32 v188, v196, v44
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 76                 ; v_fmac_f32_e32 v189, v196, v76
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 108                ; v_fmac_f32_e32 v190, v196, v108
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 140                ; v_fmac_f32_e32 v191, v196, v140
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 45                 ; v_fmac_f32_e32 v188, v196, v45
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 77                 ; v_fmac_f32_e32 v189, v196, v77
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 109                ; v_fmac_f32_e32 v190, v196, v109
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 141                ; v_fmac_f32_e32 v191, v196, v141
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 46                 ; v_fmac_f32_e32 v188, v196, v46
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 78                 ; v_fmac_f32_e32 v189, v196, v78
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 110                ; v_fmac_f32_e32 v190, v196, v110
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 142                ; v_fmac_f32_e32 v191, v196, v142
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 47                 ; v_fmac_f32_e32 v188, v196, v47
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 79                 ; v_fmac_f32_e32 v189, v196, v79
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 111                ; v_fmac_f32_e32 v190, v196, v111
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 143                ; v_fmac_f32_e32 v191, v196, v143
    V_VOP1      VOP1_CVT_F32_F16, 199, V(164)                  ; v_cvt_f32_f16_e32 v199, v164
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(163)               ; v_cvt_f32_ubyte0_e32 v196, v163
    V_VOP2      VOP2_MUL_F32, 199, V(199), 196                 ; v_mul_f32_e32 v199, v199, v196
    V_VOP2      VOP2_LSHRREV_B32, 200, IK(16), 164             ; v_lshrrev_b32_e32 v200, 16, v164
    V_VOP1      VOP1_CVT_F32_F16, 200, V(200)                  ; v_cvt_f32_f16_e32 v200, v200
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(163)               ; v_cvt_f32_ubyte1_e32 v196, v163
    V_VOP2      VOP2_MUL_F32, 200, V(200), 196                 ; v_mul_f32_e32 v200, v200, v196
    V_VOP2      VOP2_FMAC_F32, 180, V(199), 188                ; v_fmac_f32_e32 v180, v199, v188
    V_VOP2      VOP2_MUL_F32, 196, V(200), 192                 ; v_mul_f32_e32 v196, v200, v192
    V_VOP2      VOP2_SUB_F32, 180, V(180), 196                 ; v_sub_f32_e32 v180, v180, v196
    V_VOP2      VOP2_FMAC_F32, 181, V(199), 189                ; v_fmac_f32_e32 v181, v199, v189
    V_VOP2      VOP2_MUL_F32, 196, V(200), 193                 ; v_mul_f32_e32 v196, v200, v193
    V_VOP2      VOP2_SUB_F32, 181, V(181), 196                 ; v_sub_f32_e32 v181, v181, v196
    V_VOP2      VOP2_FMAC_F32, 182, V(199), 190                ; v_fmac_f32_e32 v182, v199, v190
    V_VOP2      VOP2_MUL_F32, 196, V(200), 194                 ; v_mul_f32_e32 v196, v200, v194
    V_VOP2      VOP2_SUB_F32, 182, V(182), 196                 ; v_sub_f32_e32 v182, v182, v196
    V_VOP2      VOP2_FMAC_F32, 183, V(199), 191                ; v_fmac_f32_e32 v183, v199, v191
    V_VOP2      VOP2_MUL_F32, 196, V(200), 195                 ; v_mul_f32_e32 v196, v200, v195
    V_VOP2      VOP2_SUB_F32, 183, V(183), 196                 ; v_sub_f32_e32 v183, v183, v196
    V_VOP1      VOP1_MOV_B32, 188, IK(0)                       ; v_mov_b32_e32 v188, 0
    V_VOP1      VOP1_MOV_B32, 189, IK(0)                       ; v_mov_b32_e32 v189, 0
    V_VOP1      VOP1_MOV_B32, 190, IK(0)                       ; v_mov_b32_e32 v190, 0
    V_VOP1      VOP1_MOV_B32, 191, IK(0)                       ; v_mov_b32_e32 v191, 0
    V_VOP2      VOP2_AND_B32, 197, 27, 165                     ; v_and_b32_e32 v197, s27, v165
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(4), 169              ; v_lshlrev_b32_e32 v198, 4, v169
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 16                 ; v_fmac_f32_e32 v188, v196, v16
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 48                 ; v_fmac_f32_e32 v189, v196, v48
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 80                 ; v_fmac_f32_e32 v190, v196, v80
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 112                ; v_fmac_f32_e32 v191, v196, v112
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 17                 ; v_fmac_f32_e32 v188, v196, v17
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 49                 ; v_fmac_f32_e32 v189, v196, v49
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 81                 ; v_fmac_f32_e32 v190, v196, v81
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 113                ; v_fmac_f32_e32 v191, v196, v113
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 18                 ; v_fmac_f32_e32 v188, v196, v18
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 50                 ; v_fmac_f32_e32 v189, v196, v50
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 82                 ; v_fmac_f32_e32 v190, v196, v82
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 114                ; v_fmac_f32_e32 v191, v196, v114
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 19                 ; v_fmac_f32_e32 v188, v196, v19
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 51                 ; v_fmac_f32_e32 v189, v196, v51
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 83                 ; v_fmac_f32_e32 v190, v196, v83
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 115                ; v_fmac_f32_e32 v191, v196, v115
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 165              ; v_lshrrev_b32_e32 v197, 4, v165
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP3      VOP3_AND_OR_B32, 197, V(169), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v169, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 32                 ; v_fmac_f32_e32 v188, v196, v32
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 64                 ; v_fmac_f32_e32 v189, v196, v64
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 96                 ; v_fmac_f32_e32 v190, v196, v96
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 128                ; v_fmac_f32_e32 v191, v196, v128
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 33                 ; v_fmac_f32_e32 v188, v196, v33
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 65                 ; v_fmac_f32_e32 v189, v196, v65
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 97                 ; v_fmac_f32_e32 v190, v196, v97
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 129                ; v_fmac_f32_e32 v191, v196, v129
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 34                 ; v_fmac_f32_e32 v188, v196, v34
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 66                 ; v_fmac_f32_e32 v189, v196, v66
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 98                 ; v_fmac_f32_e32 v190, v196, v98
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 130                ; v_fmac_f32_e32 v191, v196, v130
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 35                 ; v_fmac_f32_e32 v188, v196, v35
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 67                 ; v_fmac_f32_e32 v189, v196, v67
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 99                 ; v_fmac_f32_e32 v190, v196, v99
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 131                ; v_fmac_f32_e32 v191, v196, v131
    V_VOP2      VOP2_AND_B32, 197, 27, 166                     ; v_and_b32_e32 v197, s27, v166
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(3), 169              ; v_lshlrev_b32_e32 v198, 3, v169
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 20                 ; v_fmac_f32_e32 v188, v196, v20
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 52                 ; v_fmac_f32_e32 v189, v196, v52
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 84                 ; v_fmac_f32_e32 v190, v196, v84
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 116                ; v_fmac_f32_e32 v191, v196, v116
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 21                 ; v_fmac_f32_e32 v188, v196, v21
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 53                 ; v_fmac_f32_e32 v189, v196, v53
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 85                 ; v_fmac_f32_e32 v190, v196, v85
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 117                ; v_fmac_f32_e32 v191, v196, v117
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 22                 ; v_fmac_f32_e32 v188, v196, v22
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 54                 ; v_fmac_f32_e32 v189, v196, v54
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 86                 ; v_fmac_f32_e32 v190, v196, v86
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 118                ; v_fmac_f32_e32 v191, v196, v118
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 23                 ; v_fmac_f32_e32 v188, v196, v23
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 55                 ; v_fmac_f32_e32 v189, v196, v55
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 87                 ; v_fmac_f32_e32 v190, v196, v87
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 119                ; v_fmac_f32_e32 v191, v196, v119
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 166              ; v_lshrrev_b32_e32 v197, 4, v166
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(1), 169              ; v_lshrrev_b32_e32 v198, 1, v169
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 36                 ; v_fmac_f32_e32 v188, v196, v36
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 68                 ; v_fmac_f32_e32 v189, v196, v68
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 100                ; v_fmac_f32_e32 v190, v196, v100
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 132                ; v_fmac_f32_e32 v191, v196, v132
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 37                 ; v_fmac_f32_e32 v188, v196, v37
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 69                 ; v_fmac_f32_e32 v189, v196, v69
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 101                ; v_fmac_f32_e32 v190, v196, v101
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 133                ; v_fmac_f32_e32 v191, v196, v133
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 38                 ; v_fmac_f32_e32 v188, v196, v38
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 70                 ; v_fmac_f32_e32 v189, v196, v70
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 102                ; v_fmac_f32_e32 v190, v196, v102
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 134                ; v_fmac_f32_e32 v191, v196, v134
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 39                 ; v_fmac_f32_e32 v188, v196, v39
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 71                 ; v_fmac_f32_e32 v189, v196, v71
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 103                ; v_fmac_f32_e32 v190, v196, v103
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 135                ; v_fmac_f32_e32 v191, v196, v135
    V_VOP2      VOP2_AND_B32, 197, 27, 167                     ; v_and_b32_e32 v197, s27, v167
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(2), 169              ; v_lshlrev_b32_e32 v198, 2, v169
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 24                 ; v_fmac_f32_e32 v188, v196, v24
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 56                 ; v_fmac_f32_e32 v189, v196, v56
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 88                 ; v_fmac_f32_e32 v190, v196, v88
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 120                ; v_fmac_f32_e32 v191, v196, v120
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 25                 ; v_fmac_f32_e32 v188, v196, v25
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 57                 ; v_fmac_f32_e32 v189, v196, v57
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 89                 ; v_fmac_f32_e32 v190, v196, v89
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 121                ; v_fmac_f32_e32 v191, v196, v121
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 26                 ; v_fmac_f32_e32 v188, v196, v26
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 58                 ; v_fmac_f32_e32 v189, v196, v58
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 90                 ; v_fmac_f32_e32 v190, v196, v90
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 122                ; v_fmac_f32_e32 v191, v196, v122
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 27                 ; v_fmac_f32_e32 v188, v196, v27
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 59                 ; v_fmac_f32_e32 v189, v196, v59
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 91                 ; v_fmac_f32_e32 v190, v196, v91
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 123                ; v_fmac_f32_e32 v191, v196, v123
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 167              ; v_lshrrev_b32_e32 v197, 4, v167
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(2), 169              ; v_lshrrev_b32_e32 v198, 2, v169
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 40                 ; v_fmac_f32_e32 v188, v196, v40
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 72                 ; v_fmac_f32_e32 v189, v196, v72
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 104                ; v_fmac_f32_e32 v190, v196, v104
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 136                ; v_fmac_f32_e32 v191, v196, v136
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 41                 ; v_fmac_f32_e32 v188, v196, v41
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 73                 ; v_fmac_f32_e32 v189, v196, v73
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 105                ; v_fmac_f32_e32 v190, v196, v105
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 137                ; v_fmac_f32_e32 v191, v196, v137
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 42                 ; v_fmac_f32_e32 v188, v196, v42
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 74                 ; v_fmac_f32_e32 v189, v196, v74
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 106                ; v_fmac_f32_e32 v190, v196, v106
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 138                ; v_fmac_f32_e32 v191, v196, v138
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 43                 ; v_fmac_f32_e32 v188, v196, v43
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 75                 ; v_fmac_f32_e32 v189, v196, v75
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 107                ; v_fmac_f32_e32 v190, v196, v107
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 139                ; v_fmac_f32_e32 v191, v196, v139
    V_VOP2      VOP2_AND_B32, 197, 27, 168                     ; v_and_b32_e32 v197, s27, v168
    V_VOP2      VOP2_LSHLREV_B32, 198, IK(1), 169              ; v_lshlrev_b32_e32 v198, 1, v169
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 28                 ; v_fmac_f32_e32 v188, v196, v28
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 60                 ; v_fmac_f32_e32 v189, v196, v60
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 92                 ; v_fmac_f32_e32 v190, v196, v92
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 124                ; v_fmac_f32_e32 v191, v196, v124
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 29                 ; v_fmac_f32_e32 v188, v196, v29
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 61                 ; v_fmac_f32_e32 v189, v196, v61
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 93                 ; v_fmac_f32_e32 v190, v196, v93
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 125                ; v_fmac_f32_e32 v191, v196, v125
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 30                 ; v_fmac_f32_e32 v188, v196, v30
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 62                 ; v_fmac_f32_e32 v189, v196, v62
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 94                 ; v_fmac_f32_e32 v190, v196, v94
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 126                ; v_fmac_f32_e32 v191, v196, v126
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 31                 ; v_fmac_f32_e32 v188, v196, v31
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 63                 ; v_fmac_f32_e32 v189, v196, v63
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 95                 ; v_fmac_f32_e32 v190, v196, v95
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 127                ; v_fmac_f32_e32 v191, v196, v127
    V_VOP2      VOP2_LSHRREV_B32, 197, IK(4), 168              ; v_lshrrev_b32_e32 v197, 4, v168
    V_VOP2      VOP2_AND_B32, 197, 27, 197                     ; v_and_b32_e32 v197, s27, v197
    V_VOP2      VOP2_LSHRREV_B32, 198, IK(3), 169              ; v_lshrrev_b32_e32 v198, 3, v169
    V_VOP3      VOP3_AND_OR_B32, 197, V(198), 29, V(197), 0x0, 0x0 ; v_and_or_b32 v197, v198, s29, v197
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(197)               ; v_cvt_f32_ubyte0_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 44                 ; v_fmac_f32_e32 v188, v196, v44
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 76                 ; v_fmac_f32_e32 v189, v196, v76
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 108                ; v_fmac_f32_e32 v190, v196, v108
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 140                ; v_fmac_f32_e32 v191, v196, v140
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(197)               ; v_cvt_f32_ubyte1_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 45                 ; v_fmac_f32_e32 v188, v196, v45
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 77                 ; v_fmac_f32_e32 v189, v196, v77
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 109                ; v_fmac_f32_e32 v190, v196, v109
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 141                ; v_fmac_f32_e32 v191, v196, v141
    V_VOP1      VOP1_CVT_F32_UBYTE2, 196, V(197)               ; v_cvt_f32_ubyte2_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 46                 ; v_fmac_f32_e32 v188, v196, v46
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 78                 ; v_fmac_f32_e32 v189, v196, v78
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 110                ; v_fmac_f32_e32 v190, v196, v110
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 142                ; v_fmac_f32_e32 v191, v196, v142
    V_VOP1      VOP1_CVT_F32_UBYTE3, 196, V(197)               ; v_cvt_f32_ubyte3_e32 v196, v197
    V_VOP2      VOP2_FMAC_F32, 188, V(196), 47                 ; v_fmac_f32_e32 v188, v196, v47
    V_VOP2      VOP2_FMAC_F32, 189, V(196), 79                 ; v_fmac_f32_e32 v189, v196, v79
    V_VOP2      VOP2_FMAC_F32, 190, V(196), 111                ; v_fmac_f32_e32 v190, v196, v111
    V_VOP2      VOP2_FMAC_F32, 191, V(196), 143                ; v_fmac_f32_e32 v191, v196, v143
    V_VOP1      VOP1_CVT_F32_F16, 199, V(171)                  ; v_cvt_f32_f16_e32 v199, v171
    V_VOP1      VOP1_CVT_F32_UBYTE0, 196, V(170)               ; v_cvt_f32_ubyte0_e32 v196, v170
    V_VOP2      VOP2_MUL_F32, 199, V(199), 196                 ; v_mul_f32_e32 v199, v199, v196
    V_VOP2      VOP2_LSHRREV_B32, 200, IK(16), 171             ; v_lshrrev_b32_e32 v200, 16, v171
    V_VOP1      VOP1_CVT_F32_F16, 200, V(200)                  ; v_cvt_f32_f16_e32 v200, v200
    V_VOP1      VOP1_CVT_F32_UBYTE1, 196, V(170)               ; v_cvt_f32_ubyte1_e32 v196, v170
    V_VOP2      VOP2_MUL_F32, 200, V(200), 196                 ; v_mul_f32_e32 v200, v200, v196
    V_VOP2      VOP2_FMAC_F32, 184, V(199), 188                ; v_fmac_f32_e32 v184, v199, v188
    V_VOP2      VOP2_MUL_F32, 196, V(200), 192                 ; v_mul_f32_e32 v196, v200, v192
    V_VOP2      VOP2_SUB_F32, 184, V(184), 196                 ; v_sub_f32_e32 v184, v184, v196
    V_VOP2      VOP2_FMAC_F32, 185, V(199), 189                ; v_fmac_f32_e32 v185, v199, v189
    V_VOP2      VOP2_MUL_F32, 196, V(200), 193                 ; v_mul_f32_e32 v196, v200, v193
    V_VOP2      VOP2_SUB_F32, 185, V(185), 196                 ; v_sub_f32_e32 v185, v185, v196
    V_VOP2      VOP2_FMAC_F32, 186, V(199), 190                ; v_fmac_f32_e32 v186, v199, v190
    V_VOP2      VOP2_MUL_F32, 196, V(200), 194                 ; v_mul_f32_e32 v196, v200, v194
    V_VOP2      VOP2_SUB_F32, 186, V(186), 196                 ; v_sub_f32_e32 v186, v186, v196
    V_VOP2      VOP2_FMAC_F32, 187, V(199), 191                ; v_fmac_f32_e32 v187, v199, v191
    V_VOP2      VOP2_MUL_F32, 196, V(200), 195                 ; v_mul_f32_e32 v196, v200, v195
    V_VOP2      VOP2_SUB_F32, 187, V(187), 196                 ; v_sub_f32_e32 v187, v187, v196
    V_VOP2      VOP2_ADD_NC_U32, 2, 20, 2                      ; v_add_nc_u32_e32 v2, s20, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 21, 3                      ; v_add_nc_u32_e32 v3, s21, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 22, 4                      ; v_add_nc_u32_e32 v4, s22, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, 23, 5                      ; v_add_nc_u32_e32 v5, s23, v5
    V_VOP2      VOP2_ADD_NC_U32, 6, 24, 6                      ; v_add_nc_u32_e32 v6, s24, v6
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                    ; s_sub_u32 s18, s18, 1
    S_SOPC      SOPC_CMP_LG_U32, 18, IK(0)                     ; s_cmp_lg_u32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    DS_OP       DS_SWIZZLE_B32, 16, 172, 0, 0, 0x401f          ; ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 17, 173, 0, 0, 0x401f          ; ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 18, 174, 0, 0, 0x401f          ; ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 19, 175, 0, 0, 0x401f          ; ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 20, 176, 0, 0, 0x401f          ; ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 21, 177, 0, 0, 0x401f          ; ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 178, 0, 0, 0x401f          ; ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 23, 179, 0, 0, 0x401f          ; ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 24, 180, 0, 0, 0x401f          ; ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 25, 181, 0, 0, 0x401f          ; ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 26, 182, 0, 0, 0x401f          ; ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 27, 183, 0, 0, 0x401f          ; ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 28, 184, 0, 0, 0x401f          ; ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 29, 185, 0, 0, 0x401f          ; ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 30, 186, 0, 0, 0x401f          ; ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 31, 187, 0, 0, 0x401f          ; ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 172, V(172), 16                  ; v_add_f32_e32 v172, v172, v16
    V_VOP2      VOP2_ADD_F32, 173, V(173), 17                  ; v_add_f32_e32 v173, v173, v17
    V_VOP2      VOP2_ADD_F32, 174, V(174), 18                  ; v_add_f32_e32 v174, v174, v18
    V_VOP2      VOP2_ADD_F32, 175, V(175), 19                  ; v_add_f32_e32 v175, v175, v19
    V_VOP2      VOP2_ADD_F32, 176, V(176), 20                  ; v_add_f32_e32 v176, v176, v20
    V_VOP2      VOP2_ADD_F32, 177, V(177), 21                  ; v_add_f32_e32 v177, v177, v21
    V_VOP2      VOP2_ADD_F32, 178, V(178), 22                  ; v_add_f32_e32 v178, v178, v22
    V_VOP2      VOP2_ADD_F32, 179, V(179), 23                  ; v_add_f32_e32 v179, v179, v23
    V_VOP2      VOP2_ADD_F32, 180, V(180), 24                  ; v_add_f32_e32 v180, v180, v24
    V_VOP2      VOP2_ADD_F32, 181, V(181), 25                  ; v_add_f32_e32 v181, v181, v25
    V_VOP2      VOP2_ADD_F32, 182, V(182), 26                  ; v_add_f32_e32 v182, v182, v26
    V_VOP2      VOP2_ADD_F32, 183, V(183), 27                  ; v_add_f32_e32 v183, v183, v27
    V_VOP2      VOP2_ADD_F32, 184, V(184), 28                  ; v_add_f32_e32 v184, v184, v28
    V_VOP2      VOP2_ADD_F32, 185, V(185), 29                  ; v_add_f32_e32 v185, v185, v29
    V_VOP2      VOP2_ADD_F32, 186, V(186), 30                  ; v_add_f32_e32 v186, v186, v30
    V_VOP2      VOP2_ADD_F32, 187, V(187), 31                  ; v_add_f32_e32 v187, v187, v31
    DS_OP       DS_SWIZZLE_B32, 16, 172, 0, 0, 0x201f          ; ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 17, 173, 0, 0, 0x201f          ; ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 18, 174, 0, 0, 0x201f          ; ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 19, 175, 0, 0, 0x201f          ; ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 20, 176, 0, 0, 0x201f          ; ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 21, 177, 0, 0, 0x201f          ; ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 178, 0, 0, 0x201f          ; ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 23, 179, 0, 0, 0x201f          ; ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 24, 180, 0, 0, 0x201f          ; ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 25, 181, 0, 0, 0x201f          ; ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 26, 182, 0, 0, 0x201f          ; ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 27, 183, 0, 0, 0x201f          ; ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 28, 184, 0, 0, 0x201f          ; ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 29, 185, 0, 0, 0x201f          ; ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 30, 186, 0, 0, 0x201f          ; ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 31, 187, 0, 0, 0x201f          ; ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 172, V(172), 16                  ; v_add_f32_e32 v172, v172, v16
    V_VOP2      VOP2_ADD_F32, 173, V(173), 17                  ; v_add_f32_e32 v173, v173, v17
    V_VOP2      VOP2_ADD_F32, 174, V(174), 18                  ; v_add_f32_e32 v174, v174, v18
    V_VOP2      VOP2_ADD_F32, 175, V(175), 19                  ; v_add_f32_e32 v175, v175, v19
    V_VOP2      VOP2_ADD_F32, 176, V(176), 20                  ; v_add_f32_e32 v176, v176, v20
    V_VOP2      VOP2_ADD_F32, 177, V(177), 21                  ; v_add_f32_e32 v177, v177, v21
    V_VOP2      VOP2_ADD_F32, 178, V(178), 22                  ; v_add_f32_e32 v178, v178, v22
    V_VOP2      VOP2_ADD_F32, 179, V(179), 23                  ; v_add_f32_e32 v179, v179, v23
    V_VOP2      VOP2_ADD_F32, 180, V(180), 24                  ; v_add_f32_e32 v180, v180, v24
    V_VOP2      VOP2_ADD_F32, 181, V(181), 25                  ; v_add_f32_e32 v181, v181, v25
    V_VOP2      VOP2_ADD_F32, 182, V(182), 26                  ; v_add_f32_e32 v182, v182, v26
    V_VOP2      VOP2_ADD_F32, 183, V(183), 27                  ; v_add_f32_e32 v183, v183, v27
    V_VOP2      VOP2_ADD_F32, 184, V(184), 28                  ; v_add_f32_e32 v184, v184, v28
    V_VOP2      VOP2_ADD_F32, 185, V(185), 29                  ; v_add_f32_e32 v185, v185, v29
    V_VOP2      VOP2_ADD_F32, 186, V(186), 30                  ; v_add_f32_e32 v186, v186, v30
    V_VOP2      VOP2_ADD_F32, 187, V(187), 31                  ; v_add_f32_e32 v187, v187, v31
    DS_OP       DS_SWIZZLE_B32, 16, 172, 0, 0, 0x101f          ; ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 17, 173, 0, 0, 0x101f          ; ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 18, 174, 0, 0, 0x101f          ; ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 19, 175, 0, 0, 0x101f          ; ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 20, 176, 0, 0, 0x101f          ; ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 21, 177, 0, 0, 0x101f          ; ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 178, 0, 0, 0x101f          ; ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 23, 179, 0, 0, 0x101f          ; ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 24, 180, 0, 0, 0x101f          ; ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 25, 181, 0, 0, 0x101f          ; ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 26, 182, 0, 0, 0x101f          ; ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 27, 183, 0, 0, 0x101f          ; ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 28, 184, 0, 0, 0x101f          ; ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 29, 185, 0, 0, 0x101f          ; ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 30, 186, 0, 0, 0x101f          ; ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 31, 187, 0, 0, 0x101f          ; ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 172, V(172), 16                  ; v_add_f32_e32 v172, v172, v16
    V_VOP2      VOP2_ADD_F32, 173, V(173), 17                  ; v_add_f32_e32 v173, v173, v17
    V_VOP2      VOP2_ADD_F32, 174, V(174), 18                  ; v_add_f32_e32 v174, v174, v18
    V_VOP2      VOP2_ADD_F32, 175, V(175), 19                  ; v_add_f32_e32 v175, v175, v19
    V_VOP2      VOP2_ADD_F32, 176, V(176), 20                  ; v_add_f32_e32 v176, v176, v20
    V_VOP2      VOP2_ADD_F32, 177, V(177), 21                  ; v_add_f32_e32 v177, v177, v21
    V_VOP2      VOP2_ADD_F32, 178, V(178), 22                  ; v_add_f32_e32 v178, v178, v22
    V_VOP2      VOP2_ADD_F32, 179, V(179), 23                  ; v_add_f32_e32 v179, v179, v23
    V_VOP2      VOP2_ADD_F32, 180, V(180), 24                  ; v_add_f32_e32 v180, v180, v24
    V_VOP2      VOP2_ADD_F32, 181, V(181), 25                  ; v_add_f32_e32 v181, v181, v25
    V_VOP2      VOP2_ADD_F32, 182, V(182), 26                  ; v_add_f32_e32 v182, v182, v26
    V_VOP2      VOP2_ADD_F32, 183, V(183), 27                  ; v_add_f32_e32 v183, v183, v27
    V_VOP2      VOP2_ADD_F32, 184, V(184), 28                  ; v_add_f32_e32 v184, v184, v28
    V_VOP2      VOP2_ADD_F32, 185, V(185), 29                  ; v_add_f32_e32 v185, v185, v29
    V_VOP2      VOP2_ADD_F32, 186, V(186), 30                  ; v_add_f32_e32 v186, v186, v30
    V_VOP2      VOP2_ADD_F32, 187, V(187), 31                  ; v_add_f32_e32 v187, v187, v31
    DS_OP       DS_SWIZZLE_B32, 16, 172, 0, 0, 0x81f           ; ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 17, 173, 0, 0, 0x81f           ; ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 18, 174, 0, 0, 0x81f           ; ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 19, 175, 0, 0, 0x81f           ; ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 20, 176, 0, 0, 0x81f           ; ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 21, 177, 0, 0, 0x81f           ; ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 178, 0, 0, 0x81f           ; ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 23, 179, 0, 0, 0x81f           ; ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 24, 180, 0, 0, 0x81f           ; ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 25, 181, 0, 0, 0x81f           ; ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 26, 182, 0, 0, 0x81f           ; ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 27, 183, 0, 0, 0x81f           ; ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 28, 184, 0, 0, 0x81f           ; ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 29, 185, 0, 0, 0x81f           ; ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 30, 186, 0, 0, 0x81f           ; ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 31, 187, 0, 0, 0x81f           ; ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 172, V(172), 16                  ; v_add_f32_e32 v172, v172, v16
    V_VOP2      VOP2_ADD_F32, 173, V(173), 17                  ; v_add_f32_e32 v173, v173, v17
    V_VOP2      VOP2_ADD_F32, 174, V(174), 18                  ; v_add_f32_e32 v174, v174, v18
    V_VOP2      VOP2_ADD_F32, 175, V(175), 19                  ; v_add_f32_e32 v175, v175, v19
    V_VOP2      VOP2_ADD_F32, 176, V(176), 20                  ; v_add_f32_e32 v176, v176, v20
    V_VOP2      VOP2_ADD_F32, 177, V(177), 21                  ; v_add_f32_e32 v177, v177, v21
    V_VOP2      VOP2_ADD_F32, 178, V(178), 22                  ; v_add_f32_e32 v178, v178, v22
    V_VOP2      VOP2_ADD_F32, 179, V(179), 23                  ; v_add_f32_e32 v179, v179, v23
    V_VOP2      VOP2_ADD_F32, 180, V(180), 24                  ; v_add_f32_e32 v180, v180, v24
    V_VOP2      VOP2_ADD_F32, 181, V(181), 25                  ; v_add_f32_e32 v181, v181, v25
    V_VOP2      VOP2_ADD_F32, 182, V(182), 26                  ; v_add_f32_e32 v182, v182, v26
    V_VOP2      VOP2_ADD_F32, 183, V(183), 27                  ; v_add_f32_e32 v183, v183, v27
    V_VOP2      VOP2_ADD_F32, 184, V(184), 28                  ; v_add_f32_e32 v184, v184, v28
    V_VOP2      VOP2_ADD_F32, 185, V(185), 29                  ; v_add_f32_e32 v185, v185, v29
    V_VOP2      VOP2_ADD_F32, 186, V(186), 30                  ; v_add_f32_e32 v186, v186, v30
    V_VOP2      VOP2_ADD_F32, 187, V(187), 31                  ; v_add_f32_e32 v187, v187, v31
    DS_OP       DS_SWIZZLE_B32, 16, 172, 0, 0, 0x41f           ; ds_swizzle_b32 v16, v172 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 17, 173, 0, 0, 0x41f           ; ds_swizzle_b32 v17, v173 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 18, 174, 0, 0, 0x41f           ; ds_swizzle_b32 v18, v174 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 19, 175, 0, 0, 0x41f           ; ds_swizzle_b32 v19, v175 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 20, 176, 0, 0, 0x41f           ; ds_swizzle_b32 v20, v176 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 21, 177, 0, 0, 0x41f           ; ds_swizzle_b32 v21, v177 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 178, 0, 0, 0x41f           ; ds_swizzle_b32 v22, v178 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 23, 179, 0, 0, 0x41f           ; ds_swizzle_b32 v23, v179 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 24, 180, 0, 0, 0x41f           ; ds_swizzle_b32 v24, v180 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 25, 181, 0, 0, 0x41f           ; ds_swizzle_b32 v25, v181 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 26, 182, 0, 0, 0x41f           ; ds_swizzle_b32 v26, v182 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 27, 183, 0, 0, 0x41f           ; ds_swizzle_b32 v27, v183 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 28, 184, 0, 0, 0x41f           ; ds_swizzle_b32 v28, v184 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 29, 185, 0, 0, 0x41f           ; ds_swizzle_b32 v29, v185 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 30, 186, 0, 0, 0x41f           ; ds_swizzle_b32 v30, v186 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 31, 187, 0, 0, 0x41f           ; ds_swizzle_b32 v31, v187 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 172, V(172), 16                  ; v_add_f32_e32 v172, v172, v16
    V_VOP2      VOP2_ADD_F32, 173, V(173), 17                  ; v_add_f32_e32 v173, v173, v17
    V_VOP2      VOP2_ADD_F32, 174, V(174), 18                  ; v_add_f32_e32 v174, v174, v18
    V_VOP2      VOP2_ADD_F32, 175, V(175), 19                  ; v_add_f32_e32 v175, v175, v19
    V_VOP2      VOP2_ADD_F32, 176, V(176), 20                  ; v_add_f32_e32 v176, v176, v20
    V_VOP2      VOP2_ADD_F32, 177, V(177), 21                  ; v_add_f32_e32 v177, v177, v21
    V_VOP2      VOP2_ADD_F32, 178, V(178), 22                  ; v_add_f32_e32 v178, v178, v22
    V_VOP2      VOP2_ADD_F32, 179, V(179), 23                  ; v_add_f32_e32 v179, v179, v23
    V_VOP2      VOP2_ADD_F32, 180, V(180), 24                  ; v_add_f32_e32 v180, v180, v24
    V_VOP2      VOP2_ADD_F32, 181, V(181), 25                  ; v_add_f32_e32 v181, v181, v25
    V_VOP2      VOP2_ADD_F32, 182, V(182), 26                  ; v_add_f32_e32 v182, v182, v26
    V_VOP2      VOP2_ADD_F32, 183, V(183), 27                  ; v_add_f32_e32 v183, v183, v27
    V_VOP2      VOP2_ADD_F32, 184, V(184), 28                  ; v_add_f32_e32 v184, v184, v28
    V_VOP2      VOP2_ADD_F32, 185, V(185), 29                  ; v_add_f32_e32 v185, v185, v29
    V_VOP2      VOP2_ADD_F32, 186, V(186), 30                  ; v_add_f32_e32 v186, v186, v30
    V_VOP2      VOP2_ADD_F32, 187, V(187), 31                  ; v_add_f32_e32 v187, v187, v31
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(2)                   ; s_lshl_b32 s17, s16, 2
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(0)                     ; s_cmp_le_u32 s13, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(172)                       ; v_mov_b32_e32 v32, v172
    V_VOP1      VOP1_MOV_B32, 33, V(176)                       ; v_mov_b32_e32 v33, v176
    V_VOP1      VOP1_MOV_B32, 34, V(180)                       ; v_mov_b32_e32 v34, v180
    V_VOP1      VOP1_MOV_B32, 35, V(184)                       ; v_mov_b32_e32 v35, v184
    S_SOP2      SOP2_ADD_U32, 24, 56, 17                       ; s_add_u32 s24, s56, s17
    S_SOP2      SOP2_ADDC_U32, 25, 57, IK(0)                   ; s_addc_u32 s25, s57, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(1)                     ; s_cmp_le_u32 s13, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(173)                       ; v_mov_b32_e32 v32, v173
    V_VOP1      VOP1_MOV_B32, 33, V(177)                       ; v_mov_b32_e32 v33, v177
    V_VOP1      VOP1_MOV_B32, 34, V(181)                       ; v_mov_b32_e32 v34, v181
    V_VOP1      VOP1_MOV_B32, 35, V(185)                       ; v_mov_b32_e32 v35, v185
    S_SOP2      SOP2_ADD_U32, 24, 58, 17                       ; s_add_u32 s24, s58, s17
    S_SOP2      SOP2_ADDC_U32, 25, 59, IK(0)                   ; s_addc_u32 s25, s59, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(2)                     ; s_cmp_le_u32 s13, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(174)                       ; v_mov_b32_e32 v32, v174
    V_VOP1      VOP1_MOV_B32, 33, V(178)                       ; v_mov_b32_e32 v33, v178
    V_VOP1      VOP1_MOV_B32, 34, V(182)                       ; v_mov_b32_e32 v34, v182
    V_VOP1      VOP1_MOV_B32, 35, V(186)                       ; v_mov_b32_e32 v35, v186
    S_SOP2      SOP2_ADD_U32, 24, 60, 17                       ; s_add_u32 s24, s60, s17
    S_SOP2      SOP2_ADDC_U32, 25, 61, IK(0)                   ; s_addc_u32 s25, s61, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(3)                     ; s_cmp_le_u32 s13, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(175)                       ; v_mov_b32_e32 v32, v175
    V_VOP1      VOP1_MOV_B32, 33, V(179)                       ; v_mov_b32_e32 v33, v179
    V_VOP1      VOP1_MOV_B32, 34, V(183)                       ; v_mov_b32_e32 v34, v183
    V_VOP1      VOP1_MOV_B32, 35, V(187)                       ; v_mov_b32_e32 v35, v187
    S_SOP2      SOP2_ADD_U32, 24, 62, 17                       ; s_add_u32 s24, s62, s17
    S_SOP2      SOP2_ADDC_U32, 25, 63, IK(0)                   ; s_addc_u32 s25, s63, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_q5k_mt_code_end:
    S_CODE_END_PAD
amd_gemv_q5k_mt_end:
%define AMD_GEMV_Q5K_MT_SIZE (amd_gemv_q5k_mt_end - amd_gemv_q5k_mt_kd)
