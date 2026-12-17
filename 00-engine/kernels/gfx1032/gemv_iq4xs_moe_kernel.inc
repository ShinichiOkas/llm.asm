; gemv_iq4xs_moe_kernel.inc - RDNA2 (gfx1032).
;   y[r] (+)= W[r] . x, W in repacked IQ4_XS (Q nibbles, SC i8 per 32, D f16 per 256).
;   kernarg +0 Q, +8 SC, +16 x, +24 y, +32 u32 iters = K/1024, +36 u32 K, +40 u32 acc, +48 D
;   Launch: grid N*8, workgroup 256 (8 waves x 4 rows). N % 32 == 0, K % 1024 == 0.
;   MoE variant: the weights of expert ids[slot] start at table[ids[slot]], one
;   [Q | S/SC | D] block of N rows per expert. slot = workgroup id / 32.
;   kernarg +0 u64 table[n_expert], +8 u32 ids[], +16 x, +24 y, +32 iters, +36 K,
;           +40 acc, +44 u32 N, +48 u32 x stride per slot (bytes); y += slot * N * 4
;   grid N*8 per slot, N / 32 == 32 workgroups per slot.
; Generated from gemv_iq4xs_moe_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_iq4xs_moe_kd, amd_gemv_iq4xs_moe_code, 52, 0, RSRC1_GFX10(96), RSRC2_KARG_TGIDX
amd_gemv_iq4xs_moe_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 12, 0, 0x20                 ; s_load_dwordx2 s[12:13], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORD, 39, 0, 0x28                   ; s_load_dword s39, s[0:1], 0x28
    S_LOAD      SMEM_LOAD_DWORDX2, 42, 0, 0x2c                 ; s_load_dwordx2 s[42:43], s[0:1], 0x2c
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 14, V(1)               ; v_readfirstlane_b32 s14, v1
    S_SOP2      SOP2_LSHR_B32, 38, 2, IK(5)                    ; s_lshr_b32 s38, s2, 5
    S_SOP2      SOP2_AND_B32, 2, 2, IK(31)                     ; s_and_b32 s2, s2, 31
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 15, 2, IK(4)                    ; s_lshl_b32 s15, s2, 4
    S_SOP2      SOP2_LSHL_B32, 14, 14, IK(1)                   ; s_lshl_b32 s14, s14, 1
    S_SOP2      SOP2_ADD_U32, 14, 15, 14                       ; s_add_u32 s14, s15, s14
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(7), 1                  ; v_lshlrev_b32_e32 v2, 7, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 1                  ; v_lshlrev_b32_e32 v3, 4, v1
    V_VOP1      VOP1_MOV_B32, 4, V(1)                          ; v_mov_b32_e32 v4, v1
    V_VOP2      VOP2_LSHRREV_B32, 5, IK(3), 1                  ; v_lshrrev_b32_e32 v5, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(1), 5                  ; v_lshlrev_b32_e32 v5, 1, v5
    V_VOP1      VOP1_MOV_B32, 8, LIT                           ; v_mov_b32_e32 v8, 0x3f2d1801
    dd          0x3F2D1801
    V_VOP1      VOP1_MOV_B32, 9, LIT                           ; v_mov_b32_e32 v9, 0x766a5d4f
    dd          0x766A5D4F
    V_VOP1      VOP1_MOV_B32, 10, LIT                          ; v_mov_b32_e32 v10, 0xa6998d81
    dd          0xA6998D81
    V_VOP1      VOP1_MOV_B32, 11, LIT                          ; v_mov_b32_e32 v11, 0xf1d9c5b5
    dd          0xF1D9C5B5
    V_VOP1      VOP1_MOV_B32, 88, IK(0)                        ; v_mov_b32_e32 v88, 0
    V_VOP1      VOP1_MOV_B32, 89, IK(0)                        ; v_mov_b32_e32 v89, 0
    V_VOP1      VOP1_MOV_B32, 90, IK(0)                        ; v_mov_b32_e32 v90, 0
    V_VOP1      VOP1_MOV_B32, 91, IK(0)                        ; v_mov_b32_e32 v91, 0
    S_SOP1      SOP1_MOV_B32, 27, LIT                          ; s_mov_b32 s27, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOP1      SOP1_MOV_B32, 28, LIT                          ; s_mov_b32 s28, 0x7070707
    dd          0x07070707
    S_SOP1      SOP1_MOV_B32, 29, LIT                          ; s_mov_b32 s29, 0xc3000000
    dd          0xC3000000
    S_SOP1      SOP1_MOV_B32, 30, LIT                          ; s_mov_b32 s30, 0x1010101
    dd          0x01010101
    S_SOPK      SOPK_MOVK_I32, 32, 0x200                       ; s_movk_i32 s32, 0x200
    S_SOPK      SOPK_MOVK_I32, 33, 0x20                        ; s_movk_i32 s33, 0x20
    S_SOPK      SOPK_MOVK_I32, 34, 0x8                         ; s_movk_i32 s34, 0x8
    S_SOPK      SOPK_MOVK_I32, 35, 0x1000                      ; s_movk_i32 s35, 0x1000
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 20, 38, IK(2)                   ; s_lshl_b32 s20, s38, 2
    S_LOAD_SO   SMEM_LOAD_DWORD, 20, 6, 20, 0x0                ; s_load_dword s20, s[6:7], s20
    S_SOP2      SOP2_MUL_I32, 21, 38, 42                       ; s_mul_i32 s21, s38, s42
    S_SOP2      SOP2_LSHL_B32, 21, 21, IK(1)                   ; s_lshl_b32 s21, s21, 1
    S_SOP2      SOP2_ADD_U32, 10, 10, 21                       ; s_add_u32 s10, s10, s21
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                   ; s_addc_u32 s11, s11, 0
    S_SOP2      SOP2_MUL_I32, 21, 38, 43                       ; s_mul_i32 s21, s38, s43
    S_SOP2      SOP2_ADD_U32, 8, 8, 21                         ; s_add_u32 s8, s8, s21
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(3)                   ; s_lshl_b32 s20, s20, 3
    S_LOAD_SO   SMEM_LOAD_DWORDX2, 4, 4, 20, 0x0               ; s_load_dwordx2 s[4:5], s[4:5], s20
    S_SOP2      SOP2_MUL_I32, 21, 42, 13                       ; s_mul_i32 s21, s42, s13
    S_SOP2      SOP2_LSHL_B32, 26, 14, IK(2)                   ; s_lshl_b32 s26, s14, 2
    S_SOP2      SOP2_ADD_U32, 24, 10, 26                       ; s_add_u32 s24, s10, s26
    S_SOP2      SOP2_ADDC_U32, 25, 11, IK(0)                   ; s_addc_u32 s25, s11, 0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOPC      SOPC_CMP_EQ_U64, 4, IK(0)                      ; s_cmp_eq_u64 s[4:5], 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .zero_out                   ; s_cbranch_scc1 .Lzero_out
    S_SOP2      SOP2_LSHR_B32, 22, 21, IK(1)                   ; s_lshr_b32 s22, s21, 1
    S_SOP2      SOP2_ADD_U32, 6, 4, 22                         ; s_add_u32 s6, s4, s22
    S_SOP2      SOP2_ADDC_U32, 7, 5, IK(0)                     ; s_addc_u32 s7, s5, 0
    S_SOP2      SOP2_LSHR_B32, 22, 21, IK(5)                   ; s_lshr_b32 s22, s21, 5
    S_SOP2      SOP2_ADD_U32, 40, 6, 22                        ; s_add_u32 s40, s6, s22
    S_SOP2      SOP2_ADDC_U32, 41, 7, IK(0)                    ; s_addc_u32 s41, s7, 0
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(1)                   ; s_lshr_b32 s26, s13, 1
    S_SOP2      SOP2_MUL_I32, 15, 14, 26                       ; s_mul_i32 s15, s14, s26
    S_SOP2      SOP2_ADD_U32, 16, 4, 15                        ; s_add_u32 s16, s4, s15
    S_SOP2      SOP2_ADDC_U32, 17, 5, IK(0)                    ; s_addc_u32 s17, s5, 0
    S_SOP2      SOP2_ADD_U32, 18, 16, 26                       ; s_add_u32 s18, s16, s26
    S_SOP2      SOP2_ADDC_U32, 19, 17, IK(0)                   ; s_addc_u32 s19, s17, 0
    S_SOP2      SOP2_LSHR_B32, 38, 42, IK(1)                   ; s_lshr_b32 s38, s42, 1
    S_SOP2      SOP2_MUL_I32, 38, 38, 26                       ; s_mul_i32 s38, s38, s26
    S_SOP2      SOP2_ADD_U32, 20, 16, 38                       ; s_add_u32 s20, s16, s38
    S_SOP2      SOP2_ADDC_U32, 21, 17, IK(0)                   ; s_addc_u32 s21, s17, 0
    S_SOP2      SOP2_ADD_U32, 22, 20, 26                       ; s_add_u32 s22, s20, s26
    S_SOP2      SOP2_ADDC_U32, 23, 21, IK(0)                   ; s_addc_u32 s23, s21, 0
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(5)                   ; s_lshr_b32 s26, s13, 5
    S_SOP2      SOP2_MUL_I32, 15, 14, 26                       ; s_mul_i32 s15, s14, s26
    S_SOP2      SOP2_ADD_U32, 44, 6, 15                        ; s_add_u32 s44, s6, s15
    S_SOP2      SOP2_ADDC_U32, 45, 7, IK(0)                    ; s_addc_u32 s45, s7, 0
    S_SOP2      SOP2_ADD_U32, 46, 44, 26                       ; s_add_u32 s46, s44, s26
    S_SOP2      SOP2_ADDC_U32, 47, 45, IK(0)                   ; s_addc_u32 s47, s45, 0
    S_SOP2      SOP2_LSHR_B32, 38, 42, IK(1)                   ; s_lshr_b32 s38, s42, 1
    S_SOP2      SOP2_MUL_I32, 38, 38, 26                       ; s_mul_i32 s38, s38, s26
    S_SOP2      SOP2_ADD_U32, 48, 44, 38                       ; s_add_u32 s48, s44, s38
    S_SOP2      SOP2_ADDC_U32, 49, 45, IK(0)                   ; s_addc_u32 s49, s45, 0
    S_SOP2      SOP2_ADD_U32, 50, 48, 26                       ; s_add_u32 s50, s48, s26
    S_SOP2      SOP2_ADDC_U32, 51, 49, IK(0)                   ; s_addc_u32 s51, s49, 0
    S_SOP2      SOP2_LSHR_B32, 26, 13, IK(7)                   ; s_lshr_b32 s26, s13, 7
    S_SOP2      SOP2_MUL_I32, 15, 14, 26                       ; s_mul_i32 s15, s14, s26
    S_SOP2      SOP2_ADD_U32, 52, 40, 15                       ; s_add_u32 s52, s40, s15
    S_SOP2      SOP2_ADDC_U32, 53, 41, IK(0)                   ; s_addc_u32 s53, s41, 0
    S_SOP2      SOP2_ADD_U32, 54, 52, 26                       ; s_add_u32 s54, s52, s26
    S_SOP2      SOP2_ADDC_U32, 55, 53, IK(0)                   ; s_addc_u32 s55, s53, 0
    S_SOP2      SOP2_LSHR_B32, 38, 42, IK(1)                   ; s_lshr_b32 s38, s42, 1
    S_SOP2      SOP2_MUL_I32, 38, 38, 26                       ; s_mul_i32 s38, s38, s26
    S_SOP2      SOP2_ADD_U32, 56, 52, 38                       ; s_add_u32 s56, s52, s38
    S_SOP2      SOP2_ADDC_U32, 57, 53, IK(0)                   ; s_addc_u32 s57, s53, 0
    S_SOP2      SOP2_ADD_U32, 58, 56, 26                       ; s_add_u32 s58, s56, s26
    S_SOP2      SOP2_ADDC_U32, 59, 57, IK(0)                   ; s_addc_u32 s59, s57, 0
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 8, 0               ; global_load_dwordx4 v[16:19], v2, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 2, 8, 16              ; global_load_dwordx4 v[20:23], v2, s[8:9] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 8, 32              ; global_load_dwordx4 v[24:27], v2, s[8:9] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 2, 8, 48              ; global_load_dwordx4 v[28:31], v2, s[8:9] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 8, 64              ; global_load_dwordx4 v[32:35], v2, s[8:9] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 2, 8, 80              ; global_load_dwordx4 v[36:39], v2, s[8:9] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 2, 8, 96              ; global_load_dwordx4 v[40:43], v2, s[8:9] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 2, 8, 112             ; global_load_dwordx4 v[44:47], v2, s[8:9] offset:112
    G_LOADX     GLOBAL_LOAD_DWORDX4, 52, 3, 16, 0              ; global_load_dwordx4 v[52:55], v3, s[16:17]
    G_LOADX     GLOBAL_LOAD_SBYTE, 56, 4, 44, 0                ; global_load_sbyte v56, v4, s[44:45]
    G_LOADX     GLOBAL_LOAD_USHORT, 57, 5, 52, 0               ; global_load_ushort v57, v5, s[52:53]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 58, 3, 18, 0              ; global_load_dwordx4 v[58:61], v3, s[18:19]
    G_LOADX     GLOBAL_LOAD_SBYTE, 62, 4, 46, 0                ; global_load_sbyte v62, v4, s[46:47]
    G_LOADX     GLOBAL_LOAD_USHORT, 63, 5, 54, 0               ; global_load_ushort v63, v5, s[54:55]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 3, 20, 0              ; global_load_dwordx4 v[64:67], v3, s[20:21]
    G_LOADX     GLOBAL_LOAD_SBYTE, 68, 4, 48, 0                ; global_load_sbyte v68, v4, s[48:49]
    G_LOADX     GLOBAL_LOAD_USHORT, 69, 5, 56, 0               ; global_load_ushort v69, v5, s[56:57]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 70, 3, 22, 0              ; global_load_dwordx4 v[70:73], v3, s[22:23]
    G_LOADX     GLOBAL_LOAD_SBYTE, 74, 4, 50, 0                ; global_load_sbyte v74, v4, s[50:51]
    G_LOADX     GLOBAL_LOAD_USHORT, 75, 5, 58, 0               ; global_load_ushort v75, v5, s[58:59]
    S_WAITCNT   12, 7, 63                                      ; s_waitcnt vmcnt(12)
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
    S_WAITCNT   9, 7, 63                                       ; s_waitcnt vmcnt(9)
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP2      VOP2_AND_B32, 87, 27, 52                       ; v_and_b32_e32 v87, s27, v52
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 52                ; v_lshrrev_b32_e32 v87, 4, v52
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_AND_B32, 87, 27, 53                       ; v_and_b32_e32 v87, s27, v53
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 53                ; v_lshrrev_b32_e32 v87, 4, v53
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_AND_B32, 87, 27, 54                       ; v_and_b32_e32 v87, s27, v54
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 54                ; v_lshrrev_b32_e32 v87, 4, v54
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_AND_B32, 87, 27, 55                       ; v_and_b32_e32 v87, s27, v55
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 55                ; v_lshrrev_b32_e32 v87, 4, v55
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP2      VOP2_FMAC_F32, 85, 29, 84                      ; v_fmac_f32_e32 v85, s29, v84
    V_VOP1      VOP1_CVT_F32_I32, 76, V(56)                    ; v_cvt_f32_i32_e32 v76, v56
    V_VOP1      VOP1_CVT_F32_F16, 77, V(57)                    ; v_cvt_f32_f16_e32 v77, v57
    V_VOP2      VOP2_MUL_F32, 76, V(76), 77                    ; v_mul_f32_e32 v76, v76, v77
    V_VOP2      VOP2_FMAC_F32, 88, V(76), 85                   ; v_fmac_f32_e32 v88, v76, v85
    S_WAITCNT   6, 7, 63                                       ; s_waitcnt vmcnt(6)
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP2      VOP2_AND_B32, 87, 27, 58                       ; v_and_b32_e32 v87, s27, v58
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 58                ; v_lshrrev_b32_e32 v87, 4, v58
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_AND_B32, 87, 27, 59                       ; v_and_b32_e32 v87, s27, v59
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 59                ; v_lshrrev_b32_e32 v87, 4, v59
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_AND_B32, 87, 27, 60                       ; v_and_b32_e32 v87, s27, v60
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 60                ; v_lshrrev_b32_e32 v87, 4, v60
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_AND_B32, 87, 27, 61                       ; v_and_b32_e32 v87, s27, v61
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 61                ; v_lshrrev_b32_e32 v87, 4, v61
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP2      VOP2_FMAC_F32, 85, 29, 84                      ; v_fmac_f32_e32 v85, s29, v84
    V_VOP1      VOP1_CVT_F32_I32, 76, V(62)                    ; v_cvt_f32_i32_e32 v76, v62
    V_VOP1      VOP1_CVT_F32_F16, 77, V(63)                    ; v_cvt_f32_f16_e32 v77, v63
    V_VOP2      VOP2_MUL_F32, 76, V(76), 77                    ; v_mul_f32_e32 v76, v76, v77
    V_VOP2      VOP2_FMAC_F32, 89, V(76), 85                   ; v_fmac_f32_e32 v89, v76, v85
    S_WAITCNT   3, 7, 63                                       ; s_waitcnt vmcnt(3)
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP2      VOP2_AND_B32, 87, 27, 64                       ; v_and_b32_e32 v87, s27, v64
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 64                ; v_lshrrev_b32_e32 v87, 4, v64
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_AND_B32, 87, 27, 65                       ; v_and_b32_e32 v87, s27, v65
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 65                ; v_lshrrev_b32_e32 v87, 4, v65
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_AND_B32, 87, 27, 66                       ; v_and_b32_e32 v87, s27, v66
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 66                ; v_lshrrev_b32_e32 v87, 4, v66
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_AND_B32, 87, 27, 67                       ; v_and_b32_e32 v87, s27, v67
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 67                ; v_lshrrev_b32_e32 v87, 4, v67
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP2      VOP2_FMAC_F32, 85, 29, 84                      ; v_fmac_f32_e32 v85, s29, v84
    V_VOP1      VOP1_CVT_F32_I32, 76, V(68)                    ; v_cvt_f32_i32_e32 v76, v68
    V_VOP1      VOP1_CVT_F32_F16, 77, V(69)                    ; v_cvt_f32_f16_e32 v77, v69
    V_VOP2      VOP2_MUL_F32, 76, V(76), 77                    ; v_mul_f32_e32 v76, v76, v77
    V_VOP2      VOP2_FMAC_F32, 90, V(76), 85                   ; v_fmac_f32_e32 v90, v76, v85
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP2      VOP2_AND_B32, 87, 27, 70                       ; v_and_b32_e32 v87, s27, v70
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 16                   ; v_fmac_f32_e32 v85, v86, v16
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 17                   ; v_fmac_f32_e32 v85, v86, v17
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 18                   ; v_fmac_f32_e32 v85, v86, v18
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 19                   ; v_fmac_f32_e32 v85, v86, v19
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 70                ; v_lshrrev_b32_e32 v87, 4, v70
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 32                   ; v_fmac_f32_e32 v85, v86, v32
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 33                   ; v_fmac_f32_e32 v85, v86, v33
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 34                   ; v_fmac_f32_e32 v85, v86, v34
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 35                   ; v_fmac_f32_e32 v85, v86, v35
    V_VOP2      VOP2_AND_B32, 87, 27, 71                       ; v_and_b32_e32 v87, s27, v71
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 20                   ; v_fmac_f32_e32 v85, v86, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 21                   ; v_fmac_f32_e32 v85, v86, v21
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 22                   ; v_fmac_f32_e32 v85, v86, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 23                   ; v_fmac_f32_e32 v85, v86, v23
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 71                ; v_lshrrev_b32_e32 v87, 4, v71
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 36                   ; v_fmac_f32_e32 v85, v86, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 37                   ; v_fmac_f32_e32 v85, v86, v37
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 38                   ; v_fmac_f32_e32 v85, v86, v38
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 39                   ; v_fmac_f32_e32 v85, v86, v39
    V_VOP2      VOP2_AND_B32, 87, 27, 72                       ; v_and_b32_e32 v87, s27, v72
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 24                   ; v_fmac_f32_e32 v85, v86, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 25                   ; v_fmac_f32_e32 v85, v86, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 26                   ; v_fmac_f32_e32 v85, v86, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 27                   ; v_fmac_f32_e32 v85, v86, v27
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 72                ; v_lshrrev_b32_e32 v87, 4, v72
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 40                   ; v_fmac_f32_e32 v85, v86, v40
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 41                   ; v_fmac_f32_e32 v85, v86, v41
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 42                   ; v_fmac_f32_e32 v85, v86, v42
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 43                   ; v_fmac_f32_e32 v85, v86, v43
    V_VOP2      VOP2_AND_B32, 87, 27, 73                       ; v_and_b32_e32 v87, s27, v73
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 28                   ; v_fmac_f32_e32 v85, v86, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 29                   ; v_fmac_f32_e32 v85, v86, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 30                   ; v_fmac_f32_e32 v85, v86, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 31                   ; v_fmac_f32_e32 v85, v86, v31
    V_VOP2      VOP2_LSHRREV_B32, 87, IK(4), 73                ; v_lshrrev_b32_e32 v87, 4, v73
    V_VOP2      VOP2_AND_B32, 87, 27, 87                       ; v_and_b32_e32 v87, s27, v87
    V_VOP2      VOP2_AND_B32, 78, 28, 87                       ; v_and_b32_e32 v78, s28, v87
    V_VOP3      VOP3_PERM_B32, 79, V(9), V(8), V(78), 0x0, 0x0 ; v_perm_b32 v79, v9, v8, v78
    V_VOP3      VOP3_PERM_B32, 80, V(11), V(10), V(78), 0x0, 0x0 ; v_perm_b32 v80, v11, v10, v78
    V_VOP2      VOP2_LSHRREV_B32, 78, IK(3), 87                ; v_lshrrev_b32_e32 v78, 3, v87
    V_VOP2      VOP2_AND_B32, 78, 30, 78                       ; v_and_b32_e32 v78, s30, v78
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(8), 78                ; v_lshlrev_b32_e32 v81, 8, v78
    V_VOP2      VOP2_SUB_NC_U32, 81, V(81), 78                 ; v_sub_nc_u32_e32 v81, v81, v78
    V_VOP3      VOP3_BFI_B32, 79, V(81), V(80), V(79), 0x0, 0x0 ; v_bfi_b32 v79, v81, v80, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 86, V(79)                 ; v_cvt_f32_ubyte0_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 44                   ; v_fmac_f32_e32 v85, v86, v44
    V_VOP1      VOP1_CVT_F32_UBYTE1, 86, V(79)                 ; v_cvt_f32_ubyte1_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 45                   ; v_fmac_f32_e32 v85, v86, v45
    V_VOP1      VOP1_CVT_F32_UBYTE2, 86, V(79)                 ; v_cvt_f32_ubyte2_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 46                   ; v_fmac_f32_e32 v85, v86, v46
    V_VOP1      VOP1_CVT_F32_UBYTE3, 86, V(79)                 ; v_cvt_f32_ubyte3_e32 v86, v79
    V_VOP2      VOP2_FMAC_F32, 85, V(86), 47                   ; v_fmac_f32_e32 v85, v86, v47
    V_VOP2      VOP2_FMAC_F32, 85, 29, 84                      ; v_fmac_f32_e32 v85, s29, v84
    V_VOP1      VOP1_CVT_F32_I32, 76, V(74)                    ; v_cvt_f32_i32_e32 v76, v74
    V_VOP1      VOP1_CVT_F32_F16, 77, V(75)                    ; v_cvt_f32_f16_e32 v77, v75
    V_VOP2      VOP2_MUL_F32, 76, V(76), 77                    ; v_mul_f32_e32 v76, v76, v77
    V_VOP2      VOP2_FMAC_F32, 91, V(76), 85                   ; v_fmac_f32_e32 v91, v76, v85
    V_VOP2      VOP2_ADD_NC_U32, 2, 35, 2                      ; v_add_nc_u32_e32 v2, s35, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 32, 3                      ; v_add_nc_u32_e32 v3, s32, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 33, 4                      ; v_add_nc_u32_e32 v4, s33, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, 34, 5                      ; v_add_nc_u32_e32 v5, s34, v5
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
.zero_out:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 88, 24, 0             ; global_store_dwordx2 v2, v[88:89], s[24:25]
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_iq4xs_moe_code_end:
    S_CODE_END_PAD
amd_gemv_iq4xs_moe_end:
%define AMD_GEMV_IQ4XS_MOE_SIZE (amd_gemv_iq4xs_moe_end - amd_gemv_iq4xs_moe_kd)
