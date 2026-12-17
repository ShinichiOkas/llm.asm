; gemv_q5k_gdn_kernel.inc - RDNA2 (gfx1032).
;   y[r] (+)= W[r] . x, W in repacked Q5_K (Q nibbles, QH bit 4, S sc/m bytes, D f16 d|dmin).
;   kernarg +0 Q, +8 QH, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc,
;           +48 S, +56 D
;   Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.
;   GDN variant: N=12288, K=2048 Q5_K GEMV with fused EW_GDNCONV on rows 0..8191.
;   kernarg +0 Q, +8 x, +16 z_out (rows 8192..12287), +24 co (rows 0..8191),
;           +32 st (L_CST[3][8192]), +40 cw (L_CONV[8192][4])
; Generated from gemv_q5k_gdn_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_q5k_gdn_kd, amd_gemv_q5k_gdn_code, 48, 0, RSRC1_GFX10(96), RSRC2_KARG_TGIDX
amd_gemv_q5k_gdn_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 72, 0, 0x20                 ; s_load_dwordx4 s[72:75], s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 14, V(1)               ; v_readfirstlane_b32 s14, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 15, 2, IK(5)                    ; s_lshl_b32 s15, s2, 5
    S_SOP2      SOP2_LSHL_B32, 14, 14, IK(2)                   ; s_lshl_b32 s14, s14, 2
    S_SOP2      SOP2_ADD_U32, 14, 15, 14                       ; s_add_u32 s14, s15, s14
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(7), 1                  ; v_lshlrev_b32_e32 v2, 7, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 1                  ; v_lshlrev_b32_e32 v3, 4, v1
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 1                  ; v_lshlrev_b32_e32 v4, 2, v1
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(1), 1                  ; v_lshlrev_b32_e32 v5, 1, v1
    V_VOP2      VOP2_LSHRREV_B32, 6, IK(3), 1                  ; v_lshrrev_b32_e32 v6, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(2), 6                  ; v_lshlrev_b32_e32 v6, 2, v6
    V_VOP1      VOP1_MOV_B32, 88, IK(0)                        ; v_mov_b32_e32 v88, 0
    V_VOP1      VOP1_MOV_B32, 89, IK(0)                        ; v_mov_b32_e32 v89, 0
    V_VOP1      VOP1_MOV_B32, 90, IK(0)                        ; v_mov_b32_e32 v90, 0
    V_VOP1      VOP1_MOV_B32, 91, IK(0)                        ; v_mov_b32_e32 v91, 0
    S_SOP1      SOP1_MOV_B32, 27, LIT                          ; s_mov_b32 s27, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOP1      SOP1_MOV_B32, 28, LIT                          ; s_mov_b32 s28, 0x10101010
    dd          0x10101010
    S_SOPK      SOPK_MOVK_I32, 32, 0x200                       ; s_movk_i32 s32, 0x200
    S_SOPK      SOPK_MOVK_I32, 33, 0x80                        ; s_movk_i32 s33, 0x80
    S_SOPK      SOPK_MOVK_I32, 34, 0x40                        ; s_movk_i32 s34, 0x40
    S_SOPK      SOPK_MOVK_I32, 35, 0x10                        ; s_movk_i32 s35, 0x10
    S_SOPK      SOPK_MOVK_I32, 36, 0x1000                      ; s_movk_i32 s36, 0x1000
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B64, 68, 8                            ; s_mov_b64 s[68:69], s[8:9]
    S_SOP1      SOP1_MOV_B64, 70, 10                           ; s_mov_b64 s[70:71], s[10:11]
    S_SOP1      SOP1_MOV_B64, 8, 6                             ; s_mov_b64 s[8:9], s[6:7]
    S_SOP2      SOP2_ADD_U32, 6, 4, LIT                        ; s_add_u32 s6, s4, 0xc00000
    dd          0x00C00000
    S_SOP2      SOP2_ADDC_U32, 7, 5, IK(0)                     ; s_addc_u32 s7, s5, 0
    S_SOP2      SOP2_ADD_U32, 40, 6, LIT                       ; s_add_u32 s40, s6, 0x300000
    dd          0x00300000
    S_SOP2      SOP2_ADDC_U32, 41, 7, IK(0)                    ; s_addc_u32 s41, s7, 0
    S_SOP2      SOP2_ADD_U32, 42, 40, LIT                      ; s_add_u32 s42, s40, 0x180000
    dd          0x00180000
    S_SOP2      SOP2_ADDC_U32, 43, 41, IK(0)                   ; s_addc_u32 s43, s41, 0
    S_SOP1      SOP1_MOV_B32, 12, IK(2)                        ; s_mov_b32 s12, 2
    S_SOPK      SOPK_MOVK_I32, 13, 0x800                       ; s_movk_i32 s13, 0x800
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(1)                   ; s_lshr_b32 s26, s13, 1
    S_SOP2      SOP2_MUL_I32, 15, 14, 26                       ; s_mul_i32 s15, s14, s26
    S_SOP2      SOP2_ADD_U32, 16, 4, 15                        ; s_add_u32 s16, s4, s15
    S_SOP2      SOP2_ADDC_U32, 17, 5, IK(0)                    ; s_addc_u32 s17, s5, 0
    S_SOP2      SOP2_ADD_U32, 18, 16, 26                       ; s_add_u32 s18, s16, s26
    S_SOP2      SOP2_ADDC_U32, 19, 17, IK(0)                   ; s_addc_u32 s19, s17, 0
    S_SOP2      SOP2_ADD_U32, 20, 18, 26                       ; s_add_u32 s20, s18, s26
    S_SOP2      SOP2_ADDC_U32, 21, 19, IK(0)                   ; s_addc_u32 s21, s19, 0
    S_SOP2      SOP2_ADD_U32, 22, 20, 26                       ; s_add_u32 s22, s20, s26
    S_SOP2      SOP2_ADDC_U32, 23, 21, IK(0)                   ; s_addc_u32 s23, s21, 0
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(3)                   ; s_lshr_b32 s26, s13, 3
    S_SOP2      SOP2_MUL_I32, 15, 14, 26                       ; s_mul_i32 s15, s14, s26
    S_SOP2      SOP2_ADD_U32, 44, 6, 15                        ; s_add_u32 s44, s6, s15
    S_SOP2      SOP2_ADDC_U32, 45, 7, IK(0)                    ; s_addc_u32 s45, s7, 0
    S_SOP2      SOP2_ADD_U32, 46, 44, 26                       ; s_add_u32 s46, s44, s26
    S_SOP2      SOP2_ADDC_U32, 47, 45, IK(0)                   ; s_addc_u32 s47, s45, 0
    S_SOP2      SOP2_ADD_U32, 48, 46, 26                       ; s_add_u32 s48, s46, s26
    S_SOP2      SOP2_ADDC_U32, 49, 47, IK(0)                   ; s_addc_u32 s49, s47, 0
    S_SOP2      SOP2_ADD_U32, 50, 48, 26                       ; s_add_u32 s50, s48, s26
    S_SOP2      SOP2_ADDC_U32, 51, 49, IK(0)                   ; s_addc_u32 s51, s49, 0
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(4)                   ; s_lshr_b32 s26, s13, 4
    S_SOP2      SOP2_MUL_I32, 15, 14, 26                       ; s_mul_i32 s15, s14, s26
    S_SOP2      SOP2_ADD_U32, 52, 40, 15                       ; s_add_u32 s52, s40, s15
    S_SOP2      SOP2_ADDC_U32, 53, 41, IK(0)                   ; s_addc_u32 s53, s41, 0
    S_SOP2      SOP2_ADD_U32, 54, 52, 26                       ; s_add_u32 s54, s52, s26
    S_SOP2      SOP2_ADDC_U32, 55, 53, IK(0)                   ; s_addc_u32 s55, s53, 0
    S_SOP2      SOP2_ADD_U32, 56, 54, 26                       ; s_add_u32 s56, s54, s26
    S_SOP2      SOP2_ADDC_U32, 57, 55, IK(0)                   ; s_addc_u32 s57, s55, 0
    S_SOP2      SOP2_ADD_U32, 58, 56, 26                       ; s_add_u32 s58, s56, s26
    S_SOP2      SOP2_ADDC_U32, 59, 57, IK(0)                   ; s_addc_u32 s59, s57, 0
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(6)                   ; s_lshr_b32 s26, s13, 6
    S_SOP2      SOP2_MUL_I32, 15, 14, 26                       ; s_mul_i32 s15, s14, s26
    S_SOP2      SOP2_ADD_U32, 60, 42, 15                       ; s_add_u32 s60, s42, s15
    S_SOP2      SOP2_ADDC_U32, 61, 43, IK(0)                   ; s_addc_u32 s61, s43, 0
    S_SOP2      SOP2_ADD_U32, 62, 60, 26                       ; s_add_u32 s62, s60, s26
    S_SOP2      SOP2_ADDC_U32, 63, 61, IK(0)                   ; s_addc_u32 s63, s61, 0
    S_SOP2      SOP2_ADD_U32, 64, 62, 26                       ; s_add_u32 s64, s62, s26
    S_SOP2      SOP2_ADDC_U32, 65, 63, IK(0)                   ; s_addc_u32 s65, s63, 0
    S_SOP2      SOP2_ADD_U32, 66, 64, 26                       ; s_add_u32 s66, s64, s26
    S_SOP2      SOP2_ADDC_U32, 67, 65, IK(0)                   ; s_addc_u32 s67, s65, 0
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 8, 0               ; global_load_dwordx4 v[16:19], v2, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 2, 8, 16              ; global_load_dwordx4 v[20:23], v2, s[8:9] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 8, 32              ; global_load_dwordx4 v[24:27], v2, s[8:9] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 2, 8, 48              ; global_load_dwordx4 v[28:31], v2, s[8:9] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 8, 64              ; global_load_dwordx4 v[32:35], v2, s[8:9] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 2, 8, 80              ; global_load_dwordx4 v[36:39], v2, s[8:9] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 2, 8, 96              ; global_load_dwordx4 v[40:43], v2, s[8:9] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 2, 8, 112             ; global_load_dwordx4 v[44:47], v2, s[8:9] offset:112
    G_LOADX     GLOBAL_LOAD_DWORDX4, 48, 3, 16, 0              ; global_load_dwordx4 v[48:51], v3, s[16:17]
    G_LOADX     GLOBAL_LOAD_DWORD, 52, 4, 44, 0                ; global_load_dword v52, v4, s[44:45]
    G_LOADX     GLOBAL_LOAD_USHORT, 53, 5, 52, 0               ; global_load_ushort v53, v5, s[52:53]
    G_LOADX     GLOBAL_LOAD_DWORD, 54, 6, 60, 0                ; global_load_dword v54, v6, s[60:61]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 55, 3, 18, 0              ; global_load_dwordx4 v[55:58], v3, s[18:19]
    G_LOADX     GLOBAL_LOAD_DWORD, 59, 4, 46, 0                ; global_load_dword v59, v4, s[46:47]
    G_LOADX     GLOBAL_LOAD_USHORT, 60, 5, 54, 0               ; global_load_ushort v60, v5, s[54:55]
    G_LOADX     GLOBAL_LOAD_DWORD, 61, 6, 62, 0                ; global_load_dword v61, v6, s[62:63]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 62, 3, 20, 0              ; global_load_dwordx4 v[62:65], v3, s[20:21]
    G_LOADX     GLOBAL_LOAD_DWORD, 66, 4, 48, 0                ; global_load_dword v66, v4, s[48:49]
    G_LOADX     GLOBAL_LOAD_USHORT, 67, 5, 56, 0               ; global_load_ushort v67, v5, s[56:57]
    G_LOADX     GLOBAL_LOAD_DWORD, 68, 6, 64, 0                ; global_load_dword v68, v6, s[64:65]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 69, 3, 22, 0              ; global_load_dwordx4 v[69:72], v3, s[22:23]
    G_LOADX     GLOBAL_LOAD_DWORD, 73, 4, 50, 0                ; global_load_dword v73, v4, s[50:51]
    G_LOADX     GLOBAL_LOAD_USHORT, 74, 5, 58, 0               ; global_load_ushort v74, v5, s[58:59]
    G_LOADX     GLOBAL_LOAD_DWORD, 75, 6, 66, 0                ; global_load_dword v75, v6, s[66:67]
    S_WAITCNT   16, 7, 63                                      ; s_waitcnt vmcnt(16)
    V_VOP2      VOP2_ADD_F32, 84, V(16), 17                    ; v_add_f32_e32 v84, v16, v17
    V_VOP2      VOP2_ADD_F32, 84, V(18), 84                    ; v_add_f32_e32 v84, v18, v84
    V_VOP2      VOP2_ADD_F32, 84, V(19), 84                    ; v_add_f32_e32 v84, v19, v84
    V_VOP2      VOP2_ADD_F32, 84, V(20), 84                    ; v_add_f32_e32 v84, v20, v84
    V_VOP2      VOP2_ADD_F32, 84, V(21), 84                    ; v_add_f32_e32 v84, v21, v84
    V_VOP2      VOP2_ADD_F32, 84, V(22), 84                    ; v_add_f32_e32 v84, v22, v84
    V_VOP2      VOP2_ADD_F32, 84, V(23), 84                    ; v_add_f32_e32 v84, v23, v84
    V_VOP2      VOP2_ADD_F32, 84, V(24), 84                    ; v_add_f32_e32 v84, v24, v84
    V_VOP2      VOP2_ADD_F32, 84, V(25), 84                    ; v_add_f32_e32 v84, v25, v84
    V_VOP2      VOP2_ADD_F32, 84, V(26), 84                    ; v_add_f32_e32 v84, v26, v84
    V_VOP2      VOP2_ADD_F32, 84, V(27), 84                    ; v_add_f32_e32 v84, v27, v84
    V_VOP2      VOP2_ADD_F32, 84, V(28), 84                    ; v_add_f32_e32 v84, v28, v84
    V_VOP2      VOP2_ADD_F32, 84, V(29), 84                    ; v_add_f32_e32 v84, v29, v84
    V_VOP2      VOP2_ADD_F32, 84, V(30), 84                    ; v_add_f32_e32 v84, v30, v84
    V_VOP2      VOP2_ADD_F32, 84, V(31), 84                    ; v_add_f32_e32 v84, v31, v84
    V_VOP2      VOP2_ADD_F32, 84, V(32), 84                    ; v_add_f32_e32 v84, v32, v84
    V_VOP2      VOP2_ADD_F32, 84, V(33), 84                    ; v_add_f32_e32 v84, v33, v84
    V_VOP2      VOP2_ADD_F32, 84, V(34), 84                    ; v_add_f32_e32 v84, v34, v84
    V_VOP2      VOP2_ADD_F32, 84, V(35), 84                    ; v_add_f32_e32 v84, v35, v84
    V_VOP2      VOP2_ADD_F32, 84, V(36), 84                    ; v_add_f32_e32 v84, v36, v84
    V_VOP2      VOP2_ADD_F32, 84, V(37), 84                    ; v_add_f32_e32 v84, v37, v84
    V_VOP2      VOP2_ADD_F32, 84, V(38), 84                    ; v_add_f32_e32 v84, v38, v84
    V_VOP2      VOP2_ADD_F32, 84, V(39), 84                    ; v_add_f32_e32 v84, v39, v84
    V_VOP2      VOP2_ADD_F32, 84, V(40), 84                    ; v_add_f32_e32 v84, v40, v84
    V_VOP2      VOP2_ADD_F32, 84, V(41), 84                    ; v_add_f32_e32 v84, v41, v84
    V_VOP2      VOP2_ADD_F32, 84, V(42), 84                    ; v_add_f32_e32 v84, v42, v84
    V_VOP2      VOP2_ADD_F32, 84, V(43), 84                    ; v_add_f32_e32 v84, v43, v84
    V_VOP2      VOP2_ADD_F32, 84, V(44), 84                    ; v_add_f32_e32 v84, v44, v84
    V_VOP2      VOP2_ADD_F32, 84, V(45), 84                    ; v_add_f32_e32 v84, v45, v84
    V_VOP2      VOP2_ADD_F32, 84, V(46), 84                    ; v_add_f32_e32 v84, v46, v84
    V_VOP2      VOP2_ADD_F32, 84, V(47), 84                    ; v_add_f32_e32 v84, v47, v84
    S_WAITCNT   12, 7, 63                                      ; s_waitcnt vmcnt(12)
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP2      VOP2_AND_B32, 87, 27, 48                       ; v_and_b32_e32 v87, s27, v48
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(4), 52                ; v_lshlrev_b32_e32 v78, 4, v52
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 48                ; v_lshrrev_b32_e32 v87, 4, v48
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP3      VOP3_AND_OR_B32, 87, V(52), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v52, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_AND_B32, 87, 27, 49                       ; v_and_b32_e32 v87, s27, v49
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(3), 52                ; v_lshlrev_b32_e32 v78, 3, v52
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 49                ; v_lshrrev_b32_e32 v87, 4, v49
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(1), 52                ; v_lshrrev_b32_e32 v78, 1, v52
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_AND_B32, 87, 27, 50                       ; v_and_b32_e32 v87, s27, v50
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(2), 52                ; v_lshlrev_b32_e32 v78, 2, v52
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 50                ; v_lshrrev_b32_e32 v87, 4, v50
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(2), 52                ; v_lshrrev_b32_e32 v78, 2, v52
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_AND_B32, 87, 27, 51                       ; v_and_b32_e32 v87, s27, v51
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(1), 52                ; v_lshlrev_b32_e32 v78, 1, v52
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 51                ; v_lshrrev_b32_e32 v87, 4, v51
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 52                ; v_lshrrev_b32_e32 v78, 3, v52
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP1      VOP1_CVT_F32_F16, 76, V(54)                    ; v_cvt_f32_f16_e32 v76, v54
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(53)                 ; v_cvt_f32_ubyte0_e32 v86, v53
    V_VOP2      VOP2_MUL_F32, 76, V(76), 86                    ; v_mul_f32_e32 v76, v76, v86
    V_VOP2      VOP2_FMAC_F32, 88, V(76), 85                   ; v_fmac_f32_e32 v88, v76, v85
    V_VOP2      VOP2_LSHRREV_B32, 77, IK(16), 54               ; v_lshrrev_b32_e32 v77, 16, v54
    V_VOP1      VOP1_CVT_F32_F16, 77, V(77)                    ; v_cvt_f32_f16_e32 v77, v77
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(53)                 ; v_cvt_f32_ubyte1_e32 v86, v53
    V_VOP2      VOP2_MUL_F32, 77, V(77), 86                    ; v_mul_f32_e32 v77, v77, v86
    V_VOP2      VOP2_MUL_F32, 77, V(77), 84                    ; v_mul_f32_e32 v77, v77, v84
    V_VOP2      VOP2_SUB_F32, 88, V(88), 77                    ; v_sub_f32_e32 v88, v88, v77
    S_WAITCNT   8, 7, 63                                       ; s_waitcnt vmcnt(8)
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP2      VOP2_AND_B32, 87, 27, 55                       ; v_and_b32_e32 v87, s27, v55
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(4), 59                ; v_lshlrev_b32_e32 v78, 4, v59
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 55                ; v_lshrrev_b32_e32 v87, 4, v55
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP3      VOP3_AND_OR_B32, 87, V(59), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v59, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_AND_B32, 87, 27, 56                       ; v_and_b32_e32 v87, s27, v56
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(3), 59                ; v_lshlrev_b32_e32 v78, 3, v59
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 56                ; v_lshrrev_b32_e32 v87, 4, v56
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(1), 59                ; v_lshrrev_b32_e32 v78, 1, v59
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_AND_B32, 87, 27, 57                       ; v_and_b32_e32 v87, s27, v57
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(2), 59                ; v_lshlrev_b32_e32 v78, 2, v59
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 57                ; v_lshrrev_b32_e32 v87, 4, v57
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(2), 59                ; v_lshrrev_b32_e32 v78, 2, v59
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_AND_B32, 87, 27, 58                       ; v_and_b32_e32 v87, s27, v58
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(1), 59                ; v_lshlrev_b32_e32 v78, 1, v59
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 58                ; v_lshrrev_b32_e32 v87, 4, v58
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 59                ; v_lshrrev_b32_e32 v78, 3, v59
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP1      VOP1_CVT_F32_F16, 76, V(61)                    ; v_cvt_f32_f16_e32 v76, v61
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(60)                 ; v_cvt_f32_ubyte0_e32 v86, v60
    V_VOP2      VOP2_MUL_F32, 76, V(76), 86                    ; v_mul_f32_e32 v76, v76, v86
    V_VOP2      VOP2_FMAC_F32, 89, V(76), 85                   ; v_fmac_f32_e32 v89, v76, v85
    V_VOP2      VOP2_LSHRREV_B32, 77, IK(16), 61               ; v_lshrrev_b32_e32 v77, 16, v61
    V_VOP1      VOP1_CVT_F32_F16, 77, V(77)                    ; v_cvt_f32_f16_e32 v77, v77
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(60)                 ; v_cvt_f32_ubyte1_e32 v86, v60
    V_VOP2      VOP2_MUL_F32, 77, V(77), 86                    ; v_mul_f32_e32 v77, v77, v86
    V_VOP2      VOP2_MUL_F32, 77, V(77), 84                    ; v_mul_f32_e32 v77, v77, v84
    V_VOP2      VOP2_SUB_F32, 89, V(89), 77                    ; v_sub_f32_e32 v89, v89, v77
    S_WAITCNT   4, 7, 63                                       ; s_waitcnt vmcnt(4)
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP2      VOP2_AND_B32, 87, 27, 62                       ; v_and_b32_e32 v87, s27, v62
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(4), 66                ; v_lshlrev_b32_e32 v78, 4, v66
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 62                ; v_lshrrev_b32_e32 v87, 4, v62
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP3      VOP3_AND_OR_B32, 87, V(66), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v66, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_AND_B32, 87, 27, 63                       ; v_and_b32_e32 v87, s27, v63
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(3), 66                ; v_lshlrev_b32_e32 v78, 3, v66
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 63                ; v_lshrrev_b32_e32 v87, 4, v63
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(1), 66                ; v_lshrrev_b32_e32 v78, 1, v66
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_AND_B32, 87, 27, 64                       ; v_and_b32_e32 v87, s27, v64
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(2), 66                ; v_lshlrev_b32_e32 v78, 2, v66
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 64                ; v_lshrrev_b32_e32 v87, 4, v64
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(2), 66                ; v_lshrrev_b32_e32 v78, 2, v66
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_AND_B32, 87, 27, 65                       ; v_and_b32_e32 v87, s27, v65
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(1), 66                ; v_lshlrev_b32_e32 v78, 1, v66
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 65                ; v_lshrrev_b32_e32 v87, 4, v65
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 66                ; v_lshrrev_b32_e32 v78, 3, v66
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP1      VOP1_CVT_F32_F16, 76, V(68)                    ; v_cvt_f32_f16_e32 v76, v68
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(67)                 ; v_cvt_f32_ubyte0_e32 v86, v67
    V_VOP2      VOP2_MUL_F32, 76, V(76), 86                    ; v_mul_f32_e32 v76, v76, v86
    V_VOP2      VOP2_FMAC_F32, 90, V(76), 85                   ; v_fmac_f32_e32 v90, v76, v85
    V_VOP2      VOP2_LSHRREV_B32, 77, IK(16), 68               ; v_lshrrev_b32_e32 v77, 16, v68
    V_VOP1      VOP1_CVT_F32_F16, 77, V(77)                    ; v_cvt_f32_f16_e32 v77, v77
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(67)                 ; v_cvt_f32_ubyte1_e32 v86, v67
    V_VOP2      VOP2_MUL_F32, 77, V(77), 86                    ; v_mul_f32_e32 v77, v77, v86
    V_VOP2      VOP2_MUL_F32, 77, V(77), 84                    ; v_mul_f32_e32 v77, v77, v84
    V_VOP2      VOP2_SUB_F32, 90, V(90), 77                    ; v_sub_f32_e32 v90, v90, v77
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP2      VOP2_AND_B32, 87, 27, 69                       ; v_and_b32_e32 v87, s27, v69
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(4), 73                ; v_lshlrev_b32_e32 v78, 4, v73
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 69                ; v_lshrrev_b32_e32 v87, 4, v69
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP3      VOP3_AND_OR_B32, 87, V(73), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v73, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_AND_B32, 87, 27, 70                       ; v_and_b32_e32 v87, s27, v70
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(3), 73                ; v_lshlrev_b32_e32 v78, 3, v73
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 70                ; v_lshrrev_b32_e32 v87, 4, v70
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(1), 73                ; v_lshrrev_b32_e32 v78, 1, v73
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_AND_B32, 87, 27, 71                       ; v_and_b32_e32 v87, s27, v71
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(2), 73                ; v_lshlrev_b32_e32 v78, 2, v73
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 71                ; v_lshrrev_b32_e32 v87, 4, v71
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(2), 73                ; v_lshrrev_b32_e32 v78, 2, v73
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_AND_B32, 87, 27, 72                       ; v_and_b32_e32 v87, s27, v72
    V_VOP2      VOP2_LSHLREV_B32, 78, IK(1), 73                ; v_lshlrev_b32_e32 v78, 1, v73
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 72                ; v_lshrrev_b32_e32 v87, 4, v72
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 73                ; v_lshrrev_b32_e32 v78, 3, v73
    V_VOP3      VOP3_AND_OR_B32, 87, V(78), 28, V(87), 0x0, 0x0 ; v_and_or_b32 v87, v78, s28, v87
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(87)                 ; v_cvt_f32_ubyte0_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(87)                 ; v_cvt_f32_ubyte1_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(87)                 ; v_cvt_f32_ubyte2_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(87)                 ; v_cvt_f32_ubyte3_e32 v86, v87
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP1      VOP1_CVT_F32_F16, 76, V(75)                    ; v_cvt_f32_f16_e32 v76, v75
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(74)                 ; v_cvt_f32_ubyte0_e32 v86, v74
    V_VOP2      VOP2_MUL_F32, 76, V(76), 86                    ; v_mul_f32_e32 v76, v76, v86
    V_VOP2      VOP2_FMAC_F32, 91, V(76), 85                   ; v_fmac_f32_e32 v91, v76, v85
    V_VOP2      VOP2_LSHRREV_B32, 77, IK(16), 75               ; v_lshrrev_b32_e32 v77, 16, v75
    V_VOP1      VOP1_CVT_F32_F16, 77, V(77)                    ; v_cvt_f32_f16_e32 v77, v77
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(74)                 ; v_cvt_f32_ubyte1_e32 v86, v74
    V_VOP2      VOP2_MUL_F32, 77, V(77), 86                    ; v_mul_f32_e32 v77, v77, v86
    V_VOP2      VOP2_MUL_F32, 77, V(77), 84                    ; v_mul_f32_e32 v77, v77, v84
    V_VOP2      VOP2_SUB_F32, 91, V(91), 77                    ; v_sub_f32_e32 v91, v91, v77
    V_VOP2      VOP2_ADD_NC_U32, 2, 36, 2                      ; v_add_nc_u32_e32 v2, s36, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 32, 3                      ; v_add_nc_u32_e32 v3, s32, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 33, 4                      ; v_add_nc_u32_e32 v4, s33, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, 34, 5                      ; v_add_nc_u32_e32 v5, s34, v5
    V_VOP2      VOP2_ADD_NC_U32, 6, 35, 6                      ; v_add_nc_u32_e32 v6, s35, v6
    S_SOP2      SOP2_SUB_U32, 12, 12, IK(1)                    ; s_sub_u32 s12, s12, 1
    S_SOPC      SOPC_CMP_LG_U32, 12, IK(0)                     ; s_cmp_lg_u32 s12, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    DS_OP       DS_SWIZZLE_B32, 92, 88, 0, 0, 0x401f           ; ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 93, 89, 0, 0, 0x401f           ; ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 94, 90, 0, 0, 0x401f           ; ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 95, 91, 0, 0, 0x401f           ; ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 92                    ; v_add_f32_e32 v88, v88, v92
    V_VOP2      VOP2_ADD_F32, 89, V(89), 93                    ; v_add_f32_e32 v89, v89, v93
    V_VOP2      VOP2_ADD_F32, 90, V(90), 94                    ; v_add_f32_e32 v90, v90, v94
    V_VOP2      VOP2_ADD_F32, 91, V(91), 95                    ; v_add_f32_e32 v91, v91, v95
    DS_OP       DS_SWIZZLE_B32, 92, 88, 0, 0, 0x201f           ; ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 93, 89, 0, 0, 0x201f           ; ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 94, 90, 0, 0, 0x201f           ; ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 95, 91, 0, 0, 0x201f           ; ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 92                    ; v_add_f32_e32 v88, v88, v92
    V_VOP2      VOP2_ADD_F32, 89, V(89), 93                    ; v_add_f32_e32 v89, v89, v93
    V_VOP2      VOP2_ADD_F32, 90, V(90), 94                    ; v_add_f32_e32 v90, v90, v94
    V_VOP2      VOP2_ADD_F32, 91, V(91), 95                    ; v_add_f32_e32 v91, v91, v95
    DS_OP       DS_SWIZZLE_B32, 92, 88, 0, 0, 0x101f           ; ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 93, 89, 0, 0, 0x101f           ; ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 94, 90, 0, 0, 0x101f           ; ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 95, 91, 0, 0, 0x101f           ; ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 92                    ; v_add_f32_e32 v88, v88, v92
    V_VOP2      VOP2_ADD_F32, 89, V(89), 93                    ; v_add_f32_e32 v89, v89, v93
    V_VOP2      VOP2_ADD_F32, 90, V(90), 94                    ; v_add_f32_e32 v90, v90, v94
    V_VOP2      VOP2_ADD_F32, 91, V(91), 95                    ; v_add_f32_e32 v91, v91, v95
    DS_OP       DS_SWIZZLE_B32, 92, 88, 0, 0, 0x81f            ; ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 93, 89, 0, 0, 0x81f            ; ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 94, 90, 0, 0, 0x81f            ; ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 95, 91, 0, 0, 0x81f            ; ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 92                    ; v_add_f32_e32 v88, v88, v92
    V_VOP2      VOP2_ADD_F32, 89, V(89), 93                    ; v_add_f32_e32 v89, v89, v93
    V_VOP2      VOP2_ADD_F32, 90, V(90), 94                    ; v_add_f32_e32 v90, v90, v94
    V_VOP2      VOP2_ADD_F32, 91, V(91), 95                    ; v_add_f32_e32 v91, v91, v95
    DS_OP       DS_SWIZZLE_B32, 92, 88, 0, 0, 0x41f            ; ds_swizzle_b32 v92, v88 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 93, 89, 0, 0, 0x41f            ; ds_swizzle_b32 v93, v89 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 94, 90, 0, 0, 0x41f            ; ds_swizzle_b32 v94, v90 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 95, 91, 0, 0, 0x41f            ; ds_swizzle_b32 v95, v91 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 92                    ; v_add_f32_e32 v88, v88, v92
    V_VOP2      VOP2_ADD_F32, 89, V(89), 93                    ; v_add_f32_e32 v89, v89, v93
    V_VOP2      VOP2_ADD_F32, 90, V(90), 94                    ; v_add_f32_e32 v90, v90, v94
    V_VOP2      VOP2_ADD_F32, 91, V(91), 95                    ; v_add_f32_e32 v91, v91, v95
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    S_SOPC      SOPC_CMP_GE_U32, 14, LIT                       ; s_cmp_ge_u32 s14, 0x2000
    dd          0x00002000
    S_CBRANCH   SOPP_CBRANCH_SCC1, .zstore                     ; s_cbranch_scc1 .Lzstore
    S_SOP2      SOP2_LSHL_B32, 15, 14, IK(2)                   ; s_lshl_b32 s15, s14, 2
    V_VOP1      VOP1_MOV_B32, 2, 15                            ; v_mov_b32_e32 v2, s15
    S_SOP2      SOP2_LSHL_B32, 16, 14, IK(4)                   ; s_lshl_b32 s16, s14, 4
    V_VOP1      VOP1_MOV_B32, 3, 16                            ; v_mov_b32_e32 v3, s16
    S_SOP2      SOP2_ADD_U32, 76, 72, LIT                      ; s_add_u32 s76, s72, 0x8000
    dd          0x00008000
    S_SOP2      SOP2_ADDC_U32, 77, 73, IK(0)                   ; s_addc_u32 s77, s73, 0
    S_SOP2      SOP2_ADD_U32, 78, 76, LIT                      ; s_add_u32 s78, s76, 0x8000
    dd          0x00008000
    S_SOP2      SOP2_ADDC_U32, 79, 77, IK(0)                   ; s_addc_u32 s79, s77, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 4, 2, 72, 0               ; global_load_dwordx4 v[4:7], v2, s[72:73]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 76, 0               ; global_load_dwordx4 v[8:11], v2, s[76:77]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 2, 78, 0              ; global_load_dwordx4 v[12:15], v2, s[78:79]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 3, 74, 0              ; global_load_dwordx4 v[16:19], v3, s[74:75]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 3, 74, 16             ; global_load_dwordx4 v[20:23], v3, s[74:75] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 3, 74, 32             ; global_load_dwordx4 v[24:27], v3, s[74:75] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 3, 74, 48             ; global_load_dwordx4 v[28:31], v3, s[74:75] offset:48
    S_SOP1      SOP1_MOV_B32, 26, LIT                          ; s_mov_b32 s26, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 8, 72, 0              ; global_store_dwordx4 v2, v[8:11], s[72:73]
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 12, 76, 0             ; global_store_dwordx4 v2, v[12:15], s[76:77]
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 88, 78, 0             ; global_store_dwordx4 v2, v[88:91], s[78:79]
    V_VOP2      VOP2_MUL_F32, 92, V(16), 4                     ; v_mul_f32_e32 v92, v16, v4
    V_VOP2      VOP2_FMAC_F32, 92, V(17), 8                    ; v_fmac_f32_e32 v92, v17, v8
    V_VOP2      VOP2_FMAC_F32, 92, V(18), 12                   ; v_fmac_f32_e32 v92, v18, v12
    V_VOP2      VOP2_FMAC_F32, 92, V(19), 88                   ; v_fmac_f32_e32 v92, v19, v88
    V_VOP2      VOP2_MUL_F32, 32, 26, 92                       ; v_mul_f32_e32 v32, s26, v92
    V_VOP1      VOP1_EXP_F32, 32, V(32)                        ; v_exp_f32_e32 v32, v32
    V_VOP2      VOP2_ADD_F32, 32, 242, 32                      ; v_add_f32_e32 v32, 1.0, v32
    V_VOP1      VOP1_RCP_F32, 32, V(32)                        ; v_rcp_f32_e32 v32, v32
    V_VOP2      VOP2_MUL_F32, 92, V(92), 32                    ; v_mul_f32_e32 v92, v92, v32
    V_VOP2      VOP2_MUL_F32, 93, V(20), 5                     ; v_mul_f32_e32 v93, v20, v5
    V_VOP2      VOP2_FMAC_F32, 93, V(21), 9                    ; v_fmac_f32_e32 v93, v21, v9
    V_VOP2      VOP2_FMAC_F32, 93, V(22), 13                   ; v_fmac_f32_e32 v93, v22, v13
    V_VOP2      VOP2_FMAC_F32, 93, V(23), 89                   ; v_fmac_f32_e32 v93, v23, v89
    V_VOP2      VOP2_MUL_F32, 32, 26, 93                       ; v_mul_f32_e32 v32, s26, v93
    V_VOP1      VOP1_EXP_F32, 32, V(32)                        ; v_exp_f32_e32 v32, v32
    V_VOP2      VOP2_ADD_F32, 32, 242, 32                      ; v_add_f32_e32 v32, 1.0, v32
    V_VOP1      VOP1_RCP_F32, 32, V(32)                        ; v_rcp_f32_e32 v32, v32
    V_VOP2      VOP2_MUL_F32, 93, V(93), 32                    ; v_mul_f32_e32 v93, v93, v32
    V_VOP2      VOP2_MUL_F32, 94, V(24), 6                     ; v_mul_f32_e32 v94, v24, v6
    V_VOP2      VOP2_FMAC_F32, 94, V(25), 10                   ; v_fmac_f32_e32 v94, v25, v10
    V_VOP2      VOP2_FMAC_F32, 94, V(26), 14                   ; v_fmac_f32_e32 v94, v26, v14
    V_VOP2      VOP2_FMAC_F32, 94, V(27), 90                   ; v_fmac_f32_e32 v94, v27, v90
    V_VOP2      VOP2_MUL_F32, 32, 26, 94                       ; v_mul_f32_e32 v32, s26, v94
    V_VOP1      VOP1_EXP_F32, 32, V(32)                        ; v_exp_f32_e32 v32, v32
    V_VOP2      VOP2_ADD_F32, 32, 242, 32                      ; v_add_f32_e32 v32, 1.0, v32
    V_VOP1      VOP1_RCP_F32, 32, V(32)                        ; v_rcp_f32_e32 v32, v32
    V_VOP2      VOP2_MUL_F32, 94, V(94), 32                    ; v_mul_f32_e32 v94, v94, v32
    V_VOP2      VOP2_MUL_F32, 95, V(28), 7                     ; v_mul_f32_e32 v95, v28, v7
    V_VOP2      VOP2_FMAC_F32, 95, V(29), 11                   ; v_fmac_f32_e32 v95, v29, v11
    V_VOP2      VOP2_FMAC_F32, 95, V(30), 15                   ; v_fmac_f32_e32 v95, v30, v15
    V_VOP2      VOP2_FMAC_F32, 95, V(31), 91                   ; v_fmac_f32_e32 v95, v31, v91
    V_VOP2      VOP2_MUL_F32, 32, 26, 95                       ; v_mul_f32_e32 v32, s26, v95
    V_VOP1      VOP1_EXP_F32, 32, V(32)                        ; v_exp_f32_e32 v32, v32
    V_VOP2      VOP2_ADD_F32, 32, 242, 32                      ; v_add_f32_e32 v32, 1.0, v32
    V_VOP1      VOP1_RCP_F32, 32, V(32)                        ; v_rcp_f32_e32 v32, v32
    V_VOP2      VOP2_MUL_F32, 95, V(95), 32                    ; v_mul_f32_e32 v95, v95, v32
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 92, 70, 0             ; global_store_dwordx4 v2, v[92:95], s[70:71]
    S_ENDPGM                                                   ; s_endpgm
.zstore:
    S_SOP2      SOP2_SUB_U32, 15, 14, LIT                      ; s_sub_u32 s15, s14, 0x2000
    dd          0x00002000
    S_SOP2      SOP2_LSHL_B32, 15, 15, IK(2)                   ; s_lshl_b32 s15, s15, 2
    V_VOP1      VOP1_MOV_B32, 2, 15                            ; v_mov_b32_e32 v2, s15
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 88, 68, 0             ; global_store_dwordx4 v2, v[88:91], s[68:69]
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_q5k_gdn_code_end:
    S_CODE_END_PAD
amd_gemv_q5k_gdn_end:
%define AMD_GEMV_Q5K_GDN_SIZE (amd_gemv_q5k_gdn_end - amd_gemv_q5k_gdn_kd)
