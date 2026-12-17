; gemv_q8_kernel.inc - RDNA2 (gfx1032).
; Generated from gemv_q8_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_q8_kd, amd_gemv_q8_code, 48, 128, RSRC1_GFX10(96), RSRC2_KARG_TGIDX
amd_gemv_q8_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 12, 0, 0x20                 ; s_load_dwordx2 s[12:13], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORD, 39, 0, 0x28                   ; s_load_dword s39, s[0:1], 0x28
    S_LOAD      SMEM_LOAD_DWORD, 40, 0, 0x2c                   ; s_load_dword s40, s[0:1], 0x2c
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 44, V(1)               ; v_readfirstlane_b32 s44, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 41, IK(1), 40                   ; s_lshl_b32 s41, 1, s40
    S_SOP2      SOP2_SUB_U32, 41, 41, IK(1)                    ; s_sub_u32 s41, s41, 1
    S_SOP2      SOP2_AND_B32, 41, 44, 41                       ; s_and_b32 s41, s44, s41
    S_SOP2      SOP2_LSHR_B32, 42, 44, 40                      ; s_lshr_b32 s42, s44, s40
    S_SOP2      SOP2_SUB_U32, 15, IK(5), 40                    ; s_sub_u32 s15, 5, s40
    S_SOP2      SOP2_LSHL_B32, 15, 2, 15                       ; s_lshl_b32 s15, s2, s15
    S_SOP2      SOP2_LSHL_B32, 14, 42, IK(2)                   ; s_lshl_b32 s14, s42, 2
    S_SOP2      SOP2_ADD_U32, 14, 15, 14                       ; s_add_u32 s14, s15, s14
    S_SOPC      SOPC_CMP_GT_U32, 39, IK(1)                     ; s_cmp_gt_u32 s39, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .nosg0                      ; s_cbranch_scc0 .Lnosg0
    S_SOP2      SOP2_LSHR_B32, 14, 14, IK(1)                   ; s_lshr_b32 s14, s14, 1
.nosg0:
    S_SOP2      SOP2_LSHR_B32, 12, 12, 40                      ; s_lshr_b32 s12, s12, s40
    S_SOP2      SOP2_MUL_I32, 43, 41, 12                       ; s_mul_i32 s43, s41, s12
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(5), 1                  ; v_lshlrev_b32_e32 v2, 5, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(7), 1                  ; v_lshlrev_b32_e32 v3, 7, v1
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(1), 1                  ; v_lshlrev_b32_e32 v4, 1, v1
    S_SOP2      SOP2_LSHL_B32, 45, 43, IK(10)                  ; s_lshl_b32 s45, s43, 10
    V_VOP2      VOP2_ADD_NC_U32, 2, 45, 2                      ; v_add_nc_u32_e32 v2, s45, v2
    S_SOP2      SOP2_LSHL_B32, 45, 43, IK(12)                  ; s_lshl_b32 s45, s43, 12
    V_VOP2      VOP2_ADD_NC_U32, 3, 45, 3                      ; v_add_nc_u32_e32 v3, s45, v3
    S_SOP2      SOP2_LSHL_B32, 45, 43, IK(6)                   ; s_lshl_b32 s45, s43, 6
    V_VOP2      VOP2_ADD_NC_U32, 4, 45, 4                      ; v_add_nc_u32_e32 v4, s45, v4
    V_VOP1      VOP1_MOV_B32, 88, IK(0)                        ; v_mov_b32_e32 v88, 0
    V_VOP1      VOP1_MOV_B32, 89, IK(0)                        ; v_mov_b32_e32 v89, 0
    V_VOP1      VOP1_MOV_B32, 90, IK(0)                        ; v_mov_b32_e32 v90, 0
    V_VOP1      VOP1_MOV_B32, 91, IK(0)                        ; v_mov_b32_e32 v91, 0
    S_SOP1      SOP1_MOV_B32, 27, LIT                          ; s_mov_b32 s27, 0x80808080
    dd          0x80808080
    S_SOPK      SOPK_MOVK_I32, 28, 0x400                       ; s_movk_i32 s28, 0x400
    S_SOPK      SOPK_MOVK_I32, 29, 0x1000                      ; s_movk_i32 s29, 0x1000
    S_SOPK      SOPK_MOVK_I32, 38, 0x40                        ; s_movk_i32 s38, 0x40
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_MUL_I32, 15, 14, 13                       ; s_mul_i32 s15, s14, s13
    S_SOP2      SOP2_ADD_U32, 16, 4, 15                        ; s_add_u32 s16, s4, s15
    S_SOP2      SOP2_ADDC_U32, 17, 5, IK(0)                    ; s_addc_u32 s17, s5, 0
    S_SOP2      SOP2_ADD_U32, 18, 16, 13                       ; s_add_u32 s18, s16, s13
    S_SOP2      SOP2_ADDC_U32, 19, 17, IK(0)                   ; s_addc_u32 s19, s17, 0
    S_SOPC      SOPC_CMP_GT_U32, 39, IK(1)                     ; s_cmp_gt_u32 s39, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .qsg                        ; s_cbranch_scc1 .Lqsg
    S_SOP2      SOP2_ADD_U32, 20, 18, 13                       ; s_add_u32 s20, s18, s13
    S_SOP2      SOP2_ADDC_U32, 21, 19, IK(0)                   ; s_addc_u32 s21, s19, 0
    S_CBRANCH   SOPP_BRANCH, .q2                               ; s_branch .Lq2
.qsg:
    S_SOP2      SOP2_MUL_I32, 15, 39, 13                       ; s_mul_i32 s15, s39, s13
    S_SOP2      SOP2_ADD_U32, 20, 16, 15                       ; s_add_u32 s20, s16, s15
    S_SOP2      SOP2_ADDC_U32, 21, 17, IK(0)                   ; s_addc_u32 s21, s17, 0
.q2:
    S_SOP2      SOP2_ADD_U32, 22, 20, 13                       ; s_add_u32 s22, s20, s13
    S_SOP2      SOP2_ADDC_U32, 23, 21, IK(0)                   ; s_addc_u32 s23, s21, 0
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(4)                   ; s_lshr_b32 s26, s13, 4
    S_SOP2      SOP2_MUL_I32, 15, 14, 26                       ; s_mul_i32 s15, s14, s26
    S_SOP2      SOP2_ADD_U32, 30, 6, 15                        ; s_add_u32 s30, s6, s15
    S_SOP2      SOP2_ADDC_U32, 31, 7, IK(0)                    ; s_addc_u32 s31, s7, 0
    S_SOP2      SOP2_ADD_U32, 32, 30, 26                       ; s_add_u32 s32, s30, s26
    S_SOP2      SOP2_ADDC_U32, 33, 31, IK(0)                   ; s_addc_u32 s33, s31, 0
    S_SOPC      SOPC_CMP_GT_U32, 39, IK(1)                     ; s_cmp_gt_u32 s39, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .dsg                        ; s_cbranch_scc1 .Ldsg
    S_SOP2      SOP2_ADD_U32, 34, 32, 26                       ; s_add_u32 s34, s32, s26
    S_SOP2      SOP2_ADDC_U32, 35, 33, IK(0)                   ; s_addc_u32 s35, s33, 0
    S_CBRANCH   SOPP_BRANCH, .d2                               ; s_branch .Ld2
.dsg:
    S_SOP2      SOP2_MUL_I32, 15, 39, 26                       ; s_mul_i32 s15, s39, s26
    S_SOP2      SOP2_ADD_U32, 34, 30, 15                       ; s_add_u32 s34, s30, s15
    S_SOP2      SOP2_ADDC_U32, 35, 31, IK(0)                   ; s_addc_u32 s35, s31, 0
.d2:
    S_SOP2      SOP2_ADD_U32, 36, 34, 26                       ; s_add_u32 s36, s34, s26
    S_SOP2      SOP2_ADDC_U32, 37, 35, IK(0)                   ; s_addc_u32 s37, s35, 0
    S_SOP2      SOP2_LSHL_B32, 26, 14, IK(2)                   ; s_lshl_b32 s26, s14, 2
    S_SOP2      SOP2_ADD_U32, 24, 10, 26                       ; s_add_u32 s24, s10, s26
    S_SOP2      SOP2_ADDC_U32, 25, 11, IK(0)                   ; s_addc_u32 s25, s11, 0
    S_SOPC      SOPC_CMP_EQ_U32, 12, IK(0)                     ; s_cmp_eq_u32 s12, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .loop                       ; s_cbranch_scc0 .Lloop
    S_SOP1      SOP1_MOV_B32, 12, IK(1)                        ; s_mov_b32 s12, 1
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, LIT                   ; s_mov_b32 exec_lo, 0xffff
    dd          0x0000FFFF
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 3, 8, 0               ; global_load_dwordx4 v[16:19], v3, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 3, 8, 16              ; global_load_dwordx4 v[20:23], v3, s[8:9] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 3, 8, 32              ; global_load_dwordx4 v[24:27], v3, s[8:9] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 3, 8, 48              ; global_load_dwordx4 v[28:31], v3, s[8:9] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 3, 8, 64              ; global_load_dwordx4 v[32:35], v3, s[8:9] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 3, 8, 80              ; global_load_dwordx4 v[36:39], v3, s[8:9] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 3, 8, 96              ; global_load_dwordx4 v[40:43], v3, s[8:9] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 3, 8, 112             ; global_load_dwordx4 v[44:47], v3, s[8:9] offset:112
    G_LOADX     GLOBAL_LOAD_USHORT, 48, 4, 30, 0               ; global_load_ushort v48, v4, s[30:31]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 52, 2, 16, 0              ; global_load_dwordx4 v[52:55], v2, s[16:17]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 56, 2, 16, 16             ; global_load_dwordx4 v[56:59], v2, s[16:17] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 49, 4, 32, 0               ; global_load_ushort v49, v4, s[32:33]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 60, 2, 18, 0              ; global_load_dwordx4 v[60:63], v2, s[18:19]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 2, 18, 16             ; global_load_dwordx4 v[64:67], v2, s[18:19] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 50, 4, 34, 0               ; global_load_ushort v50, v4, s[34:35]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 68, 2, 20, 0              ; global_load_dwordx4 v[68:71], v2, s[20:21]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 72, 2, 20, 16             ; global_load_dwordx4 v[72:75], v2, s[20:21] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 51, 4, 36, 0               ; global_load_ushort v51, v4, s[36:37]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 76, 2, 22, 0              ; global_load_dwordx4 v[76:79], v2, s[22:23]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 80, 2, 22, 16             ; global_load_dwordx4 v[80:83], v2, s[22:23] offset:16
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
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
    V_VOP2      VOP2_MUL_F32, 84, LIT, 84                      ; v_mul_f32_e32 v84, 0xc3000000, v84
    dd          0xC3000000
    V_VOP1      VOP1_MOV_B32, 85, V(84)                        ; v_mov_b32_e32 v85, v84
    V_VOP2      VOP2_XOR_B32, 52, 27, 52                       ; v_xor_b32_e32 v52, s27, v52
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(52)                 ; v_cvt_f32_ubyte0_e32 v86, v52
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(52)                 ; v_cvt_f32_ubyte1_e32 v86, v52
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(52)                 ; v_cvt_f32_ubyte2_e32 v86, v52
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(52)                 ; v_cvt_f32_ubyte3_e32 v86, v52
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_XOR_B32, 53, 27, 53                       ; v_xor_b32_e32 v53, s27, v53
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(53)                 ; v_cvt_f32_ubyte0_e32 v86, v53
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(53)                 ; v_cvt_f32_ubyte1_e32 v86, v53
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(53)                 ; v_cvt_f32_ubyte2_e32 v86, v53
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(53)                 ; v_cvt_f32_ubyte3_e32 v86, v53
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_XOR_B32, 54, 27, 54                       ; v_xor_b32_e32 v54, s27, v54
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(54)                 ; v_cvt_f32_ubyte0_e32 v86, v54
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(54)                 ; v_cvt_f32_ubyte1_e32 v86, v54
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(54)                 ; v_cvt_f32_ubyte2_e32 v86, v54
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(54)                 ; v_cvt_f32_ubyte3_e32 v86, v54
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_XOR_B32, 55, 27, 55                       ; v_xor_b32_e32 v55, s27, v55
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(55)                 ; v_cvt_f32_ubyte0_e32 v86, v55
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(55)                 ; v_cvt_f32_ubyte1_e32 v86, v55
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(55)                 ; v_cvt_f32_ubyte2_e32 v86, v55
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(55)                 ; v_cvt_f32_ubyte3_e32 v86, v55
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_XOR_B32, 56, 27, 56                       ; v_xor_b32_e32 v56, s27, v56
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(56)                 ; v_cvt_f32_ubyte0_e32 v86, v56
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(56)                 ; v_cvt_f32_ubyte1_e32 v86, v56
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(56)                 ; v_cvt_f32_ubyte2_e32 v86, v56
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(56)                 ; v_cvt_f32_ubyte3_e32 v86, v56
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_XOR_B32, 57, 27, 57                       ; v_xor_b32_e32 v57, s27, v57
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(57)                 ; v_cvt_f32_ubyte0_e32 v86, v57
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(57)                 ; v_cvt_f32_ubyte1_e32 v86, v57
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(57)                 ; v_cvt_f32_ubyte2_e32 v86, v57
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(57)                 ; v_cvt_f32_ubyte3_e32 v86, v57
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_XOR_B32, 58, 27, 58                       ; v_xor_b32_e32 v58, s27, v58
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(58)                 ; v_cvt_f32_ubyte0_e32 v86, v58
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(58)                 ; v_cvt_f32_ubyte1_e32 v86, v58
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(58)                 ; v_cvt_f32_ubyte2_e32 v86, v58
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(58)                 ; v_cvt_f32_ubyte3_e32 v86, v58
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_XOR_B32, 59, 27, 59                       ; v_xor_b32_e32 v59, s27, v59
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(59)                 ; v_cvt_f32_ubyte0_e32 v86, v59
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(59)                 ; v_cvt_f32_ubyte1_e32 v86, v59
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(59)                 ; v_cvt_f32_ubyte2_e32 v86, v59
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(59)                 ; v_cvt_f32_ubyte3_e32 v86, v59
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP1      VOP1_CVT_F32_F16, 87, V(48)                    ; v_cvt_f32_f16_e32 v87, v48
    V_VOP2      VOP2_FMAC_F32, 88, V(87), 85                   ; v_fmac_f32_e32 v88, v87, v85
    V_VOP1      VOP1_MOV_B32, 85, V(84)                        ; v_mov_b32_e32 v85, v84
    V_VOP2      VOP2_XOR_B32, 60, 27, 60                       ; v_xor_b32_e32 v60, s27, v60
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(60)                 ; v_cvt_f32_ubyte0_e32 v86, v60
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(60)                 ; v_cvt_f32_ubyte1_e32 v86, v60
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(60)                 ; v_cvt_f32_ubyte2_e32 v86, v60
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(60)                 ; v_cvt_f32_ubyte3_e32 v86, v60
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_XOR_B32, 61, 27, 61                       ; v_xor_b32_e32 v61, s27, v61
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(61)                 ; v_cvt_f32_ubyte0_e32 v86, v61
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(61)                 ; v_cvt_f32_ubyte1_e32 v86, v61
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(61)                 ; v_cvt_f32_ubyte2_e32 v86, v61
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(61)                 ; v_cvt_f32_ubyte3_e32 v86, v61
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_XOR_B32, 62, 27, 62                       ; v_xor_b32_e32 v62, s27, v62
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(62)                 ; v_cvt_f32_ubyte0_e32 v86, v62
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(62)                 ; v_cvt_f32_ubyte1_e32 v86, v62
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(62)                 ; v_cvt_f32_ubyte2_e32 v86, v62
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(62)                 ; v_cvt_f32_ubyte3_e32 v86, v62
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_XOR_B32, 63, 27, 63                       ; v_xor_b32_e32 v63, s27, v63
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(63)                 ; v_cvt_f32_ubyte0_e32 v86, v63
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(63)                 ; v_cvt_f32_ubyte1_e32 v86, v63
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(63)                 ; v_cvt_f32_ubyte2_e32 v86, v63
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(63)                 ; v_cvt_f32_ubyte3_e32 v86, v63
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_XOR_B32, 64, 27, 64                       ; v_xor_b32_e32 v64, s27, v64
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(64)                 ; v_cvt_f32_ubyte0_e32 v86, v64
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(64)                 ; v_cvt_f32_ubyte1_e32 v86, v64
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(64)                 ; v_cvt_f32_ubyte2_e32 v86, v64
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(64)                 ; v_cvt_f32_ubyte3_e32 v86, v64
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_XOR_B32, 65, 27, 65                       ; v_xor_b32_e32 v65, s27, v65
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(65)                 ; v_cvt_f32_ubyte0_e32 v86, v65
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(65)                 ; v_cvt_f32_ubyte1_e32 v86, v65
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(65)                 ; v_cvt_f32_ubyte2_e32 v86, v65
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(65)                 ; v_cvt_f32_ubyte3_e32 v86, v65
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_XOR_B32, 66, 27, 66                       ; v_xor_b32_e32 v66, s27, v66
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(66)                 ; v_cvt_f32_ubyte0_e32 v86, v66
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(66)                 ; v_cvt_f32_ubyte1_e32 v86, v66
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(66)                 ; v_cvt_f32_ubyte2_e32 v86, v66
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(66)                 ; v_cvt_f32_ubyte3_e32 v86, v66
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_XOR_B32, 67, 27, 67                       ; v_xor_b32_e32 v67, s27, v67
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(67)                 ; v_cvt_f32_ubyte0_e32 v86, v67
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(67)                 ; v_cvt_f32_ubyte1_e32 v86, v67
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(67)                 ; v_cvt_f32_ubyte2_e32 v86, v67
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(67)                 ; v_cvt_f32_ubyte3_e32 v86, v67
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP1      VOP1_CVT_F32_F16, 87, V(49)                    ; v_cvt_f32_f16_e32 v87, v49
    V_VOP2      VOP2_FMAC_F32, 89, V(87), 85                   ; v_fmac_f32_e32 v89, v87, v85
    V_VOP1      VOP1_MOV_B32, 85, V(84)                        ; v_mov_b32_e32 v85, v84
    V_VOP2      VOP2_XOR_B32, 68, 27, 68                       ; v_xor_b32_e32 v68, s27, v68
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(68)                 ; v_cvt_f32_ubyte0_e32 v86, v68
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(68)                 ; v_cvt_f32_ubyte1_e32 v86, v68
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(68)                 ; v_cvt_f32_ubyte2_e32 v86, v68
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(68)                 ; v_cvt_f32_ubyte3_e32 v86, v68
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_XOR_B32, 69, 27, 69                       ; v_xor_b32_e32 v69, s27, v69
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(69)                 ; v_cvt_f32_ubyte0_e32 v86, v69
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(69)                 ; v_cvt_f32_ubyte1_e32 v86, v69
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(69)                 ; v_cvt_f32_ubyte2_e32 v86, v69
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(69)                 ; v_cvt_f32_ubyte3_e32 v86, v69
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_XOR_B32, 70, 27, 70                       ; v_xor_b32_e32 v70, s27, v70
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(70)                 ; v_cvt_f32_ubyte0_e32 v86, v70
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(70)                 ; v_cvt_f32_ubyte1_e32 v86, v70
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(70)                 ; v_cvt_f32_ubyte2_e32 v86, v70
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(70)                 ; v_cvt_f32_ubyte3_e32 v86, v70
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_XOR_B32, 71, 27, 71                       ; v_xor_b32_e32 v71, s27, v71
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(71)                 ; v_cvt_f32_ubyte0_e32 v86, v71
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(71)                 ; v_cvt_f32_ubyte1_e32 v86, v71
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(71)                 ; v_cvt_f32_ubyte2_e32 v86, v71
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(71)                 ; v_cvt_f32_ubyte3_e32 v86, v71
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_XOR_B32, 72, 27, 72                       ; v_xor_b32_e32 v72, s27, v72
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(72)                 ; v_cvt_f32_ubyte0_e32 v86, v72
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(72)                 ; v_cvt_f32_ubyte1_e32 v86, v72
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(72)                 ; v_cvt_f32_ubyte2_e32 v86, v72
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(72)                 ; v_cvt_f32_ubyte3_e32 v86, v72
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_XOR_B32, 73, 27, 73                       ; v_xor_b32_e32 v73, s27, v73
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(73)                 ; v_cvt_f32_ubyte0_e32 v86, v73
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(73)                 ; v_cvt_f32_ubyte1_e32 v86, v73
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(73)                 ; v_cvt_f32_ubyte2_e32 v86, v73
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(73)                 ; v_cvt_f32_ubyte3_e32 v86, v73
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_XOR_B32, 74, 27, 74                       ; v_xor_b32_e32 v74, s27, v74
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(74)                 ; v_cvt_f32_ubyte0_e32 v86, v74
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(74)                 ; v_cvt_f32_ubyte1_e32 v86, v74
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(74)                 ; v_cvt_f32_ubyte2_e32 v86, v74
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(74)                 ; v_cvt_f32_ubyte3_e32 v86, v74
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_XOR_B32, 75, 27, 75                       ; v_xor_b32_e32 v75, s27, v75
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(75)                 ; v_cvt_f32_ubyte0_e32 v86, v75
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(75)                 ; v_cvt_f32_ubyte1_e32 v86, v75
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(75)                 ; v_cvt_f32_ubyte2_e32 v86, v75
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(75)                 ; v_cvt_f32_ubyte3_e32 v86, v75
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP1      VOP1_CVT_F32_F16, 87, V(50)                    ; v_cvt_f32_f16_e32 v87, v50
    V_VOP2      VOP2_FMAC_F32, 90, V(87), 85                   ; v_fmac_f32_e32 v90, v87, v85
    V_VOP1      VOP1_MOV_B32, 85, V(84)                        ; v_mov_b32_e32 v85, v84
    V_VOP2      VOP2_XOR_B32, 76, 27, 76                       ; v_xor_b32_e32 v76, s27, v76
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(76)                 ; v_cvt_f32_ubyte0_e32 v86, v76
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(76)                 ; v_cvt_f32_ubyte1_e32 v86, v76
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(76)                 ; v_cvt_f32_ubyte2_e32 v86, v76
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(76)                 ; v_cvt_f32_ubyte3_e32 v86, v76
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_XOR_B32, 77, 27, 77                       ; v_xor_b32_e32 v77, s27, v77
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(77)                 ; v_cvt_f32_ubyte0_e32 v86, v77
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(77)                 ; v_cvt_f32_ubyte1_e32 v86, v77
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(77)                 ; v_cvt_f32_ubyte2_e32 v86, v77
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(77)                 ; v_cvt_f32_ubyte3_e32 v86, v77
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_XOR_B32, 78, 27, 78                       ; v_xor_b32_e32 v78, s27, v78
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(78)                 ; v_cvt_f32_ubyte0_e32 v86, v78
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(78)                 ; v_cvt_f32_ubyte1_e32 v86, v78
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(78)                 ; v_cvt_f32_ubyte2_e32 v86, v78
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(78)                 ; v_cvt_f32_ubyte3_e32 v86, v78
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_XOR_B32, 79, 27, 79                       ; v_xor_b32_e32 v79, s27, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_XOR_B32, 80, 27, 80                       ; v_xor_b32_e32 v80, s27, v80
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(80)                 ; v_cvt_f32_ubyte0_e32 v86, v80
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(80)                 ; v_cvt_f32_ubyte1_e32 v86, v80
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(80)                 ; v_cvt_f32_ubyte2_e32 v86, v80
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(80)                 ; v_cvt_f32_ubyte3_e32 v86, v80
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_XOR_B32, 81, 27, 81                       ; v_xor_b32_e32 v81, s27, v81
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(81)                 ; v_cvt_f32_ubyte0_e32 v86, v81
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(81)                 ; v_cvt_f32_ubyte1_e32 v86, v81
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(81)                 ; v_cvt_f32_ubyte2_e32 v86, v81
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(81)                 ; v_cvt_f32_ubyte3_e32 v86, v81
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_XOR_B32, 82, 27, 82                       ; v_xor_b32_e32 v82, s27, v82
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(82)                 ; v_cvt_f32_ubyte0_e32 v86, v82
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(82)                 ; v_cvt_f32_ubyte1_e32 v86, v82
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(82)                 ; v_cvt_f32_ubyte2_e32 v86, v82
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(82)                 ; v_cvt_f32_ubyte3_e32 v86, v82
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_XOR_B32, 83, 27, 83                       ; v_xor_b32_e32 v83, s27, v83
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(83)                 ; v_cvt_f32_ubyte0_e32 v86, v83
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(83)                 ; v_cvt_f32_ubyte1_e32 v86, v83
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(83)                 ; v_cvt_f32_ubyte2_e32 v86, v83
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(83)                 ; v_cvt_f32_ubyte3_e32 v86, v83
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP1      VOP1_CVT_F32_F16, 87, V(51)                    ; v_cvt_f32_f16_e32 v87, v51
    V_VOP2      VOP2_FMAC_F32, 91, V(87), 85                   ; v_fmac_f32_e32 v91, v87, v85
    V_VOP2      VOP2_ADD_NC_U32, 2, 28, 2                      ; v_add_nc_u32_e32 v2, s28, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 29, 3                      ; v_add_nc_u32_e32 v3, s29, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 38, 4                      ; v_add_nc_u32_e32 v4, s38, v4
    S_SOP2      SOP2_SUB_U32, 12, 12, IK(1)                    ; s_sub_u32 s12, s12, 1
    S_SOPC      SOPC_CMP_LG_U32, 12, IK(0)                     ; s_cmp_lg_u32 s12, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 193                   ; s_mov_b32 exec_lo, -1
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
    S_SOPC      SOPC_CMP_EQ_U32, 40, IK(0)                     ; s_cmp_eq_u32 s40, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .one                        ; s_cbranch_scc1 .Lone
    S_SOP2      SOP2_LSHL_B32, 45, 44, IK(4)                   ; s_lshl_b32 s45, s44, 4
    V_VOP1      VOP1_MOV_B32, 86, 45                           ; v_mov_b32_e32 v86, s45
    DS_OP       DS_WRITE_B128, 0, 86, 88, 0, 0x0               ; ds_write_b128 v86, v[88:91]
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOPC      SOPC_CMP_LG_U32, 41, IK(0)                     ; s_cmp_lg_u32 s41, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .end                        ; s_cbranch_scc1 .Lend
    S_SOP2      SOP2_LSHL_B32, 46, IK(1), 40                   ; s_lshl_b32 s46, 1, s40
    S_SOP2      SOP2_SUB_U32, 46, 46, IK(1)                    ; s_sub_u32 s46, s46, 1
.red:
    V_VOP2      VOP2_ADD_NC_U32, 86, IK(16), 86                ; v_add_nc_u32_e32 v86, 16, v86
    DS_OP       DS_READ_B128, 92, 86, 0, 0, 0x0                ; ds_read_b128 v[92:95], v86
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 92                    ; v_add_f32_e32 v88, v88, v92
    V_VOP2      VOP2_ADD_F32, 89, V(89), 93                    ; v_add_f32_e32 v89, v89, v93
    V_VOP2      VOP2_ADD_F32, 90, V(90), 94                    ; v_add_f32_e32 v90, v90, v94
    V_VOP2      VOP2_ADD_F32, 91, V(91), 95                    ; v_add_f32_e32 v91, v91, v95
    S_SOP2      SOP2_SUB_U32, 46, 46, IK(1)                    ; s_sub_u32 s46, s46, 1
    S_SOPC      SOPC_CMP_LG_U32, 46, IK(0)                     ; s_cmp_lg_u32 s46, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .red                        ; s_cbranch_scc1 .Lred
.one:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOPC      SOPC_CMP_GT_U32, 39, IK(1)                     ; s_cmp_gt_u32 s39, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .swiglu                     ; s_cbranch_scc1 .Lswiglu
    S_SOPC      SOPC_CMP_EQ_U32, 39, IK(0)                     ; s_cmp_eq_u32 s39, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .store                      ; s_cbranch_scc1 .Lstore
    G_LOADX     GLOBAL_LOAD_DWORDX4, 92, 2, 24, 0              ; global_load_dwordx4 v[92:95], v2, s[24:25]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 92                    ; v_add_f32_e32 v88, v88, v92
    V_VOP2      VOP2_ADD_F32, 89, V(89), 93                    ; v_add_f32_e32 v89, v89, v93
    V_VOP2      VOP2_ADD_F32, 90, V(90), 94                    ; v_add_f32_e32 v90, v90, v94
    V_VOP2      VOP2_ADD_F32, 91, V(91), 95                    ; v_add_f32_e32 v91, v91, v95
.store:
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 88, 24, 0             ; global_store_dwordx4 v2, v[88:91], s[24:25]
    S_ENDPGM                                                   ; s_endpgm
.swiglu:
    S_SOP1      SOP1_MOV_B32, 26, LIT                          ; s_mov_b32 s26, 0xbfb8aa3b
    dd          0xBFB8AA3B
    V_VOP2      VOP2_MUL_F32, 92, 26, 88                       ; v_mul_f32_e32 v92, s26, v88
    V_VOP1      VOP1_EXP_F32, 92, V(92)                        ; v_exp_f32_e32 v92, v92
    V_VOP2      VOP2_ADD_F32, 92, 242, 92                      ; v_add_f32_e32 v92, 1.0, v92
    V_VOP1      VOP1_RCP_F32, 92, V(92)                        ; v_rcp_f32_e32 v92, v92
    V_VOP2      VOP2_MUL_F32, 88, V(88), 92                    ; v_mul_f32_e32 v88, v88, v92
    V_VOP2      VOP2_MUL_F32, 88, V(88), 90                    ; v_mul_f32_e32 v88, v88, v90
    V_VOP2      VOP2_MUL_F32, 93, 26, 89                       ; v_mul_f32_e32 v93, s26, v89
    V_VOP1      VOP1_EXP_F32, 93, V(93)                        ; v_exp_f32_e32 v93, v93
    V_VOP2      VOP2_ADD_F32, 93, 242, 93                      ; v_add_f32_e32 v93, 1.0, v93
    V_VOP1      VOP1_RCP_F32, 93, V(93)                        ; v_rcp_f32_e32 v93, v93
    V_VOP2      VOP2_MUL_F32, 89, V(89), 93                    ; v_mul_f32_e32 v89, v89, v93
    V_VOP2      VOP2_MUL_F32, 89, V(89), 91                    ; v_mul_f32_e32 v89, v89, v91
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 88, 24, 0             ; global_store_dwordx2 v2, v[88:89], s[24:25]
.end:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_q8_code_end:
    S_CODE_END_PAD
amd_gemv_q8_end:
%define AMD_GEMV_Q8_SIZE (amd_gemv_q8_end - amd_gemv_q8_kd)
