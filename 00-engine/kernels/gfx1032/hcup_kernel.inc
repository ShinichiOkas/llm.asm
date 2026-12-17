; hcup_kernel.inc - RDNA2 (gfx1032).
;   One wave per output i < 2048 (grid 2048 * 32, groups of 256). With the Q6_K
;   up matrix U [8192][256] (rows repacked to 224 bytes: ql[128] qh[64] sc[16] d):
;     h = silu(s_in * li[0..255])
;     g_t = U[t * 2048 + i] . h,   t < 4
;     out[i] = s_out * sum_t xn[t * 2048 + i] * sigmoid(g_t)
;   Lane l holds elements n * 128 + l + 32 m (n < 2, m < 4) of h and of each row.
;   kernarg: +0 U, +8 li, +16 xn [4][2048], +24 out [2048], +32 f32 s_in, +36 f32 s_out
; Generated from hcup_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_hcup_kd, amd_hcup_code, 40, 0, RSRC1_GFX10(72), RSRC2_KARG_TGIDX
amd_hcup_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 12, 0, 0x20                 ; s_load_dwordx2 s[12:13], s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 14, V(1)               ; v_readfirstlane_b32 s14, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 1                  ; v_lshlrev_b32_e32 v2, 2, v1
    S_SOP2      SOP2_LSHL_B32, 15, 2, IK(3)                    ; s_lshl_b32 s15, s2, 3
    S_SOP2      SOP2_ADD_U32, 15, 15, 14                       ; s_add_u32 s15, s15, s14
    S_SOP2      SOP2_LSHL_B32, 16, 15, IK(2)                   ; s_lshl_b32 s16, s15, 2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 2, 6, 0                  ; global_load_dword v8, v2, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 9, 2, 6, 128                ; global_load_dword v9, v2, s[6:7] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 2, 6, 256               ; global_load_dword v10, v2, s[6:7] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 2, 6, 384               ; global_load_dword v11, v2, s[6:7] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 2, 6, 512               ; global_load_dword v12, v2, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 2, 6, 640               ; global_load_dword v13, v2, s[6:7] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 14, 2, 6, 768               ; global_load_dword v14, v2, s[6:7] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 15, 2, 6, 896               ; global_load_dword v15, v2, s[6:7] offset:896
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                         ; v_mov_b32_e32 v4, 0
    V_VOP2      VOP2_ADD_NC_U32, 4, 16, 4                      ; v_add_nc_u32_e32 v4, s16, v4
    G_LOADX     GLOBAL_LOAD_DWORD, 16, 4, 8, 0                 ; global_load_dword v16, v4, s[8:9]
    V_VOP1      VOP1_MOV_B32, 4, LIT                           ; v_mov_b32_e32 v4, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 4, 16, 4                      ; v_add_nc_u32_e32 v4, s16, v4
    G_LOADX     GLOBAL_LOAD_DWORD, 17, 4, 8, 0                 ; global_load_dword v17, v4, s[8:9]
    V_VOP1      VOP1_MOV_B32, 4, LIT                           ; v_mov_b32_e32 v4, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 4, 16, 4                      ; v_add_nc_u32_e32 v4, s16, v4
    G_LOADX     GLOBAL_LOAD_DWORD, 18, 4, 8, 0                 ; global_load_dword v18, v4, s[8:9]
    V_VOP1      VOP1_MOV_B32, 4, LIT                           ; v_mov_b32_e32 v4, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 4, 16, 4                      ; v_add_nc_u32_e32 v4, s16, v4
    G_LOADX     GLOBAL_LOAD_DWORD, 19, 4, 8, 0                 ; global_load_dword v19, v4, s[8:9]
    S_SOP2      SOP2_MUL_I32, 17, 15, LIT                      ; s_mul_i32 s17, s15, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 17, 17, IK(0)                    ; s_add_u32 s17, s17, 0
    S_SOP2      SOP2_ADD_U32, 20, 4, 17                        ; s_add_u32 s20, s4, s17
    S_SOP2      SOP2_ADDC_U32, 21, 5, IK(0)                    ; s_addc_u32 s21, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 28, 20, 0xc0                ; s_load_dwordx4 s[28:31], s[20:21], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 32, 20, 0xd0                  ; s_load_dword s32, s[20:21], 0xd0
    G_LOADX     GLOBAL_LOAD_UBYTE, 24, 1, 20, 0                ; global_load_ubyte v24, v1, s[20:21]
    G_LOADX     GLOBAL_LOAD_UBYTE, 25, 1, 20, 32               ; global_load_ubyte v25, v1, s[20:21] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 26, 1, 20, 128              ; global_load_ubyte v26, v1, s[20:21] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 27, 1, 20, 64               ; global_load_ubyte v27, v1, s[20:21] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 28, 1, 20, 96               ; global_load_ubyte v28, v1, s[20:21] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 29, 1, 20, 160              ; global_load_ubyte v29, v1, s[20:21] offset:160
    S_SOP2      SOP2_MUL_I32, 17, 15, LIT                      ; s_mul_i32 s17, s15, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 17, 17, LIT                      ; s_add_u32 s17, s17, 0x70000
    dd          0x00070000
    S_SOP2      SOP2_ADD_U32, 22, 4, 17                        ; s_add_u32 s22, s4, s17
    S_SOP2      SOP2_ADDC_U32, 23, 5, IK(0)                    ; s_addc_u32 s23, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 36, 22, 0xc0                ; s_load_dwordx4 s[36:39], s[22:23], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 40, 22, 0xd0                  ; s_load_dword s40, s[22:23], 0xd0
    G_LOADX     GLOBAL_LOAD_UBYTE, 30, 1, 22, 0                ; global_load_ubyte v30, v1, s[22:23]
    G_LOADX     GLOBAL_LOAD_UBYTE, 31, 1, 22, 32               ; global_load_ubyte v31, v1, s[22:23] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 32, 1, 22, 128              ; global_load_ubyte v32, v1, s[22:23] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 33, 1, 22, 64               ; global_load_ubyte v33, v1, s[22:23] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 34, 1, 22, 96               ; global_load_ubyte v34, v1, s[22:23] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 35, 1, 22, 160              ; global_load_ubyte v35, v1, s[22:23] offset:160
    S_SOP2      SOP2_MUL_I32, 17, 15, LIT                      ; s_mul_i32 s17, s15, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 17, 17, LIT                      ; s_add_u32 s17, s17, 0xe0000
    dd          0x000E0000
    S_SOP2      SOP2_ADD_U32, 24, 4, 17                        ; s_add_u32 s24, s4, s17
    S_SOP2      SOP2_ADDC_U32, 25, 5, IK(0)                    ; s_addc_u32 s25, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 44, 24, 0xc0                ; s_load_dwordx4 s[44:47], s[24:25], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 48, 24, 0xd0                  ; s_load_dword s48, s[24:25], 0xd0
    G_LOADX     GLOBAL_LOAD_UBYTE, 36, 1, 24, 0                ; global_load_ubyte v36, v1, s[24:25]
    G_LOADX     GLOBAL_LOAD_UBYTE, 37, 1, 24, 32               ; global_load_ubyte v37, v1, s[24:25] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 38, 1, 24, 128              ; global_load_ubyte v38, v1, s[24:25] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 39, 1, 24, 64               ; global_load_ubyte v39, v1, s[24:25] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 40, 1, 24, 96               ; global_load_ubyte v40, v1, s[24:25] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 41, 1, 24, 160              ; global_load_ubyte v41, v1, s[24:25] offset:160
    S_SOP2      SOP2_MUL_I32, 17, 15, LIT                      ; s_mul_i32 s17, s15, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 17, 17, LIT                      ; s_add_u32 s17, s17, 0x150000
    dd          0x00150000
    S_SOP2      SOP2_ADD_U32, 26, 4, 17                        ; s_add_u32 s26, s4, s17
    S_SOP2      SOP2_ADDC_U32, 27, 5, IK(0)                    ; s_addc_u32 s27, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 52, 26, 0xc0                ; s_load_dwordx4 s[52:55], s[26:27], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 56, 26, 0xd0                  ; s_load_dword s56, s[26:27], 0xd0
    G_LOADX     GLOBAL_LOAD_UBYTE, 42, 1, 26, 0                ; global_load_ubyte v42, v1, s[26:27]
    G_LOADX     GLOBAL_LOAD_UBYTE, 43, 1, 26, 32               ; global_load_ubyte v43, v1, s[26:27] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 44, 1, 26, 128              ; global_load_ubyte v44, v1, s[26:27] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 45, 1, 26, 64               ; global_load_ubyte v45, v1, s[26:27] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 46, 1, 26, 96               ; global_load_ubyte v46, v1, s[26:27] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 47, 1, 26, 160              ; global_load_ubyte v47, v1, s[26:27] offset:160
    V_VOP3      VOP3_CMP_LE_U32, 60, IK(16), V(1), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s60, 16, v1
    S_SOP1      SOP1_MOV_B32, 61, LIT                          ; s_mov_b32 s61, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_WAITCNT   28, 7, 63                                      ; s_waitcnt vmcnt(28)
    V_VOP2      VOP2_MUL_F32, 8, 12, 8                         ; v_mul_f32_e32 v8, s12, v8
    V_VOP2      VOP2_MUL_F32, 48, 61, 8                        ; v_mul_f32_e32 v48, s61, v8
    V_VOP1      VOP1_EXP_F32, 48, V(48)                        ; v_exp_f32_e32 v48, v48
    V_VOP2      VOP2_ADD_F32, 48, 242, 48                      ; v_add_f32_e32 v48, 1.0, v48
    V_VOP1      VOP1_RCP_F32, 48, V(48)                        ; v_rcp_f32_e32 v48, v48
    V_VOP2      VOP2_MUL_F32, 8, V(8), 48                      ; v_mul_f32_e32 v8, v8, v48
    V_VOP2      VOP2_MUL_F32, 9, 12, 9                         ; v_mul_f32_e32 v9, s12, v9
    V_VOP2      VOP2_MUL_F32, 48, 61, 9                        ; v_mul_f32_e32 v48, s61, v9
    V_VOP1      VOP1_EXP_F32, 48, V(48)                        ; v_exp_f32_e32 v48, v48
    V_VOP2      VOP2_ADD_F32, 48, 242, 48                      ; v_add_f32_e32 v48, 1.0, v48
    V_VOP1      VOP1_RCP_F32, 48, V(48)                        ; v_rcp_f32_e32 v48, v48
    V_VOP2      VOP2_MUL_F32, 9, V(9), 48                      ; v_mul_f32_e32 v9, v9, v48
    V_VOP2      VOP2_MUL_F32, 10, 12, 10                       ; v_mul_f32_e32 v10, s12, v10
    V_VOP2      VOP2_MUL_F32, 48, 61, 10                       ; v_mul_f32_e32 v48, s61, v10
    V_VOP1      VOP1_EXP_F32, 48, V(48)                        ; v_exp_f32_e32 v48, v48
    V_VOP2      VOP2_ADD_F32, 48, 242, 48                      ; v_add_f32_e32 v48, 1.0, v48
    V_VOP1      VOP1_RCP_F32, 48, V(48)                        ; v_rcp_f32_e32 v48, v48
    V_VOP2      VOP2_MUL_F32, 10, V(10), 48                    ; v_mul_f32_e32 v10, v10, v48
    V_VOP2      VOP2_MUL_F32, 11, 12, 11                       ; v_mul_f32_e32 v11, s12, v11
    V_VOP2      VOP2_MUL_F32, 48, 61, 11                       ; v_mul_f32_e32 v48, s61, v11
    V_VOP1      VOP1_EXP_F32, 48, V(48)                        ; v_exp_f32_e32 v48, v48
    V_VOP2      VOP2_ADD_F32, 48, 242, 48                      ; v_add_f32_e32 v48, 1.0, v48
    V_VOP1      VOP1_RCP_F32, 48, V(48)                        ; v_rcp_f32_e32 v48, v48
    V_VOP2      VOP2_MUL_F32, 11, V(11), 48                    ; v_mul_f32_e32 v11, v11, v48
    V_VOP2      VOP2_MUL_F32, 12, 12, 12                       ; v_mul_f32_e32 v12, s12, v12
    V_VOP2      VOP2_MUL_F32, 48, 61, 12                       ; v_mul_f32_e32 v48, s61, v12
    V_VOP1      VOP1_EXP_F32, 48, V(48)                        ; v_exp_f32_e32 v48, v48
    V_VOP2      VOP2_ADD_F32, 48, 242, 48                      ; v_add_f32_e32 v48, 1.0, v48
    V_VOP1      VOP1_RCP_F32, 48, V(48)                        ; v_rcp_f32_e32 v48, v48
    V_VOP2      VOP2_MUL_F32, 12, V(12), 48                    ; v_mul_f32_e32 v12, v12, v48
    V_VOP2      VOP2_MUL_F32, 13, 12, 13                       ; v_mul_f32_e32 v13, s12, v13
    V_VOP2      VOP2_MUL_F32, 48, 61, 13                       ; v_mul_f32_e32 v48, s61, v13
    V_VOP1      VOP1_EXP_F32, 48, V(48)                        ; v_exp_f32_e32 v48, v48
    V_VOP2      VOP2_ADD_F32, 48, 242, 48                      ; v_add_f32_e32 v48, 1.0, v48
    V_VOP1      VOP1_RCP_F32, 48, V(48)                        ; v_rcp_f32_e32 v48, v48
    V_VOP2      VOP2_MUL_F32, 13, V(13), 48                    ; v_mul_f32_e32 v13, v13, v48
    V_VOP2      VOP2_MUL_F32, 14, 12, 14                       ; v_mul_f32_e32 v14, s12, v14
    V_VOP2      VOP2_MUL_F32, 48, 61, 14                       ; v_mul_f32_e32 v48, s61, v14
    V_VOP1      VOP1_EXP_F32, 48, V(48)                        ; v_exp_f32_e32 v48, v48
    V_VOP2      VOP2_ADD_F32, 48, 242, 48                      ; v_add_f32_e32 v48, 1.0, v48
    V_VOP1      VOP1_RCP_F32, 48, V(48)                        ; v_rcp_f32_e32 v48, v48
    V_VOP2      VOP2_MUL_F32, 14, V(14), 48                    ; v_mul_f32_e32 v14, v14, v48
    V_VOP2      VOP2_MUL_F32, 15, 12, 15                       ; v_mul_f32_e32 v15, s12, v15
    V_VOP2      VOP2_MUL_F32, 48, 61, 15                       ; v_mul_f32_e32 v48, s61, v15
    V_VOP1      VOP1_EXP_F32, 48, V(48)                        ; v_exp_f32_e32 v48, v48
    V_VOP2      VOP2_ADD_F32, 48, 242, 48                      ; v_add_f32_e32 v48, 1.0, v48
    V_VOP1      VOP1_RCP_F32, 48, V(48)                        ; v_rcp_f32_e32 v48, v48
    V_VOP2      VOP2_MUL_F32, 15, V(15), 48                    ; v_mul_f32_e32 v15, v15, v48
    S_WAITCNT   18, 7, 0                                       ; s_waitcnt vmcnt(18) lgkmcnt(0)
    V_VOP1      VOP1_MOV_B32, 61, IK(0)                        ; v_mov_b32_e32 v61, 0
    V_VOP3      VOP3_BFE_U32, 49, V(24), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v24, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(26), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v26, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 8                     ; v_mul_f32_e32 v49, v49, v8
    S_SOP2      SOP2_BFE_I32, 17, 28, LIT                      ; s_bfe_i32 s17, s28, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 28, LIT                      ; s_bfe_i32 s17, s28, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 61, V(49), 51                   ; v_fmac_f32_e32 v61, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(25), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v25, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(26), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v26, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 9                     ; v_mul_f32_e32 v49, v49, v9
    S_SOP2      SOP2_BFE_I32, 17, 28, LIT                      ; s_bfe_i32 s17, s28, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 28, LIT                      ; s_bfe_i32 s17, s28, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 61, V(49), 51                   ; v_fmac_f32_e32 v61, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(24), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v24, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(26), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v26, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 10                    ; v_mul_f32_e32 v49, v49, v10
    S_SOP2      SOP2_BFE_I32, 17, 29, LIT                      ; s_bfe_i32 s17, s29, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 29, LIT                      ; s_bfe_i32 s17, s29, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 61, V(49), 51                   ; v_fmac_f32_e32 v61, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(25), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v25, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(26), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v26, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 11                    ; v_mul_f32_e32 v49, v49, v11
    S_SOP2      SOP2_BFE_I32, 17, 29, LIT                      ; s_bfe_i32 s17, s29, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 29, LIT                      ; s_bfe_i32 s17, s29, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 61, V(49), 51                   ; v_fmac_f32_e32 v61, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(27), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v27, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(29), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v29, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 12                    ; v_mul_f32_e32 v49, v49, v12
    S_SOP2      SOP2_BFE_I32, 17, 30, LIT                      ; s_bfe_i32 s17, s30, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 30, LIT                      ; s_bfe_i32 s17, s30, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 61, V(49), 51                   ; v_fmac_f32_e32 v61, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(28), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v28, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(29), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v29, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 13                    ; v_mul_f32_e32 v49, v49, v13
    S_SOP2      SOP2_BFE_I32, 17, 30, LIT                      ; s_bfe_i32 s17, s30, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 30, LIT                      ; s_bfe_i32 s17, s30, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 61, V(49), 51                   ; v_fmac_f32_e32 v61, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(27), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v27, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(29), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v29, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 14                    ; v_mul_f32_e32 v49, v49, v14
    S_SOP2      SOP2_BFE_I32, 17, 31, LIT                      ; s_bfe_i32 s17, s31, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 31, LIT                      ; s_bfe_i32 s17, s31, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 61, V(49), 51                   ; v_fmac_f32_e32 v61, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(28), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v28, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(29), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v29, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 15                    ; v_mul_f32_e32 v49, v49, v15
    S_SOP2      SOP2_BFE_I32, 17, 31, LIT                      ; s_bfe_i32 s17, s31, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 31, LIT                      ; s_bfe_i32 s17, s31, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 61, V(49), 51                   ; v_fmac_f32_e32 v61, v49, v51
    S_WAITCNT   12, 7, 63                                      ; s_waitcnt vmcnt(12)
    V_VOP1      VOP1_MOV_B32, 62, IK(0)                        ; v_mov_b32_e32 v62, 0
    V_VOP3      VOP3_BFE_U32, 49, V(30), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v30, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(32), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v32, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 8                     ; v_mul_f32_e32 v49, v49, v8
    S_SOP2      SOP2_BFE_I32, 17, 36, LIT                      ; s_bfe_i32 s17, s36, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 36, LIT                      ; s_bfe_i32 s17, s36, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 51                   ; v_fmac_f32_e32 v62, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(31), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v31, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(32), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v32, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 9                     ; v_mul_f32_e32 v49, v49, v9
    S_SOP2      SOP2_BFE_I32, 17, 36, LIT                      ; s_bfe_i32 s17, s36, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 36, LIT                      ; s_bfe_i32 s17, s36, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 51                   ; v_fmac_f32_e32 v62, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(30), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v30, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(32), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v32, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 10                    ; v_mul_f32_e32 v49, v49, v10
    S_SOP2      SOP2_BFE_I32, 17, 37, LIT                      ; s_bfe_i32 s17, s37, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 37, LIT                      ; s_bfe_i32 s17, s37, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 51                   ; v_fmac_f32_e32 v62, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(31), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v31, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(32), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v32, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 11                    ; v_mul_f32_e32 v49, v49, v11
    S_SOP2      SOP2_BFE_I32, 17, 37, LIT                      ; s_bfe_i32 s17, s37, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 37, LIT                      ; s_bfe_i32 s17, s37, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 51                   ; v_fmac_f32_e32 v62, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(33), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v33, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(35), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v35, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 12                    ; v_mul_f32_e32 v49, v49, v12
    S_SOP2      SOP2_BFE_I32, 17, 38, LIT                      ; s_bfe_i32 s17, s38, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 38, LIT                      ; s_bfe_i32 s17, s38, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 51                   ; v_fmac_f32_e32 v62, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(34), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v34, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(35), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v35, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 13                    ; v_mul_f32_e32 v49, v49, v13
    S_SOP2      SOP2_BFE_I32, 17, 38, LIT                      ; s_bfe_i32 s17, s38, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 38, LIT                      ; s_bfe_i32 s17, s38, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 51                   ; v_fmac_f32_e32 v62, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(33), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v33, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(35), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v35, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 14                    ; v_mul_f32_e32 v49, v49, v14
    S_SOP2      SOP2_BFE_I32, 17, 39, LIT                      ; s_bfe_i32 s17, s39, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 39, LIT                      ; s_bfe_i32 s17, s39, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 51                   ; v_fmac_f32_e32 v62, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(34), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v34, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(35), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v35, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 15                    ; v_mul_f32_e32 v49, v49, v15
    S_SOP2      SOP2_BFE_I32, 17, 39, LIT                      ; s_bfe_i32 s17, s39, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 39, LIT                      ; s_bfe_i32 s17, s39, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 51                   ; v_fmac_f32_e32 v62, v49, v51
    S_WAITCNT   6, 7, 63                                       ; s_waitcnt vmcnt(6)
    V_VOP1      VOP1_MOV_B32, 63, IK(0)                        ; v_mov_b32_e32 v63, 0
    V_VOP3      VOP3_BFE_U32, 49, V(36), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v36, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(38), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v38, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 8                     ; v_mul_f32_e32 v49, v49, v8
    S_SOP2      SOP2_BFE_I32, 17, 44, LIT                      ; s_bfe_i32 s17, s44, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 44, LIT                      ; s_bfe_i32 s17, s44, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 63, V(49), 51                   ; v_fmac_f32_e32 v63, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(37), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v37, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(38), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v38, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 9                     ; v_mul_f32_e32 v49, v49, v9
    S_SOP2      SOP2_BFE_I32, 17, 44, LIT                      ; s_bfe_i32 s17, s44, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 44, LIT                      ; s_bfe_i32 s17, s44, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 63, V(49), 51                   ; v_fmac_f32_e32 v63, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(36), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v36, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(38), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v38, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 10                    ; v_mul_f32_e32 v49, v49, v10
    S_SOP2      SOP2_BFE_I32, 17, 45, LIT                      ; s_bfe_i32 s17, s45, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 45, LIT                      ; s_bfe_i32 s17, s45, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 63, V(49), 51                   ; v_fmac_f32_e32 v63, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(37), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v37, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(38), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v38, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 11                    ; v_mul_f32_e32 v49, v49, v11
    S_SOP2      SOP2_BFE_I32, 17, 45, LIT                      ; s_bfe_i32 s17, s45, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 45, LIT                      ; s_bfe_i32 s17, s45, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 63, V(49), 51                   ; v_fmac_f32_e32 v63, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(39), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v39, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(41), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v41, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 12                    ; v_mul_f32_e32 v49, v49, v12
    S_SOP2      SOP2_BFE_I32, 17, 46, LIT                      ; s_bfe_i32 s17, s46, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 46, LIT                      ; s_bfe_i32 s17, s46, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 63, V(49), 51                   ; v_fmac_f32_e32 v63, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(40), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v40, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(41), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v41, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 13                    ; v_mul_f32_e32 v49, v49, v13
    S_SOP2      SOP2_BFE_I32, 17, 46, LIT                      ; s_bfe_i32 s17, s46, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 46, LIT                      ; s_bfe_i32 s17, s46, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 63, V(49), 51                   ; v_fmac_f32_e32 v63, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(39), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v39, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(41), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v41, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 14                    ; v_mul_f32_e32 v49, v49, v14
    S_SOP2      SOP2_BFE_I32, 17, 47, LIT                      ; s_bfe_i32 s17, s47, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 47, LIT                      ; s_bfe_i32 s17, s47, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 63, V(49), 51                   ; v_fmac_f32_e32 v63, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(40), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v40, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(41), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v41, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 15                    ; v_mul_f32_e32 v49, v49, v15
    S_SOP2      SOP2_BFE_I32, 17, 47, LIT                      ; s_bfe_i32 s17, s47, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 47, LIT                      ; s_bfe_i32 s17, s47, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 63, V(49), 51                   ; v_fmac_f32_e32 v63, v49, v51
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 64, IK(0)                        ; v_mov_b32_e32 v64, 0
    V_VOP3      VOP3_BFE_U32, 49, V(42), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v42, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(44), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v44, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 8                     ; v_mul_f32_e32 v49, v49, v8
    S_SOP2      SOP2_BFE_I32, 17, 52, LIT                      ; s_bfe_i32 s17, s52, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 52, LIT                      ; s_bfe_i32 s17, s52, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 64, V(49), 51                   ; v_fmac_f32_e32 v64, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(43), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v43, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(44), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v44, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 9                     ; v_mul_f32_e32 v49, v49, v9
    S_SOP2      SOP2_BFE_I32, 17, 52, LIT                      ; s_bfe_i32 s17, s52, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 52, LIT                      ; s_bfe_i32 s17, s52, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 64, V(49), 51                   ; v_fmac_f32_e32 v64, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(42), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v42, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(44), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v44, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 10                    ; v_mul_f32_e32 v49, v49, v10
    S_SOP2      SOP2_BFE_I32, 17, 53, LIT                      ; s_bfe_i32 s17, s53, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 53, LIT                      ; s_bfe_i32 s17, s53, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 64, V(49), 51                   ; v_fmac_f32_e32 v64, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(43), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v43, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(44), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v44, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 11                    ; v_mul_f32_e32 v49, v49, v11
    S_SOP2      SOP2_BFE_I32, 17, 53, LIT                      ; s_bfe_i32 s17, s53, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 53, LIT                      ; s_bfe_i32 s17, s53, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 64, V(49), 51                   ; v_fmac_f32_e32 v64, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(45), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v45, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(47), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v47, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 12                    ; v_mul_f32_e32 v49, v49, v12
    S_SOP2      SOP2_BFE_I32, 17, 54, LIT                      ; s_bfe_i32 s17, s54, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 54, LIT                      ; s_bfe_i32 s17, s54, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 64, V(49), 51                   ; v_fmac_f32_e32 v64, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(46), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v46, 0, 4
    V_VOP3      VOP3_BFE_U32, 50, V(47), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v47, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 13                    ; v_mul_f32_e32 v49, v49, v13
    S_SOP2      SOP2_BFE_I32, 17, 54, LIT                      ; s_bfe_i32 s17, s54, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 54, LIT                      ; s_bfe_i32 s17, s54, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 64, V(49), 51                   ; v_fmac_f32_e32 v64, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(45), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v45, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(47), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v47, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 14                    ; v_mul_f32_e32 v49, v49, v14
    S_SOP2      SOP2_BFE_I32, 17, 55, LIT                      ; s_bfe_i32 s17, s55, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 55, LIT                      ; s_bfe_i32 s17, s55, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 64, V(49), 51                   ; v_fmac_f32_e32 v64, v49, v51
    V_VOP3      VOP3_BFE_U32, 49, V(46), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v49, v46, 4, 4
    V_VOP3      VOP3_BFE_U32, 50, V(47), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v50, v47, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 49, V(50), IK(4), V(49), 0x0, 0x0 ; v_lshl_or_b32 v49, v50, 4, v49
    V_VOP2      VOP2_SUBREV_NC_U32, 49, IK(32), 49             ; v_subrev_nc_u32_e32 v49, 32, v49
    V_VOP1      VOP1_CVT_F32_I32, 49, V(49)                    ; v_cvt_f32_i32_e32 v49, v49
    V_VOP2      VOP2_MUL_F32, 49, V(49), 15                    ; v_mul_f32_e32 v49, v49, v15
    S_SOP2      SOP2_BFE_I32, 17, 55, LIT                      ; s_bfe_i32 s17, s55, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 51, 17                       ; v_cvt_f32_i32_e32 v51, s17
    S_SOP2      SOP2_BFE_I32, 17, 55, LIT                      ; s_bfe_i32 s17, s55, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 52, 17                       ; v_cvt_f32_i32_e32 v52, s17
    V_VOP3      VOP3_CNDMASK_B32, 51, V(51), V(52), 60, 0x0, 0x0 ; v_cndmask_b32_e64 v51, v51, v52, s60
    V_VOP2      VOP2_FMAC_F32, 64, V(49), 51                   ; v_fmac_f32_e32 v64, v49, v51
    DS_OP       DS_SWIZZLE_B32, 53, 61, 0, 0, 0x401f           ; ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 54, 62, 0, 0, 0x401f           ; ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 55, 63, 0, 0, 0x401f           ; ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 56, 64, 0, 0, 0x401f           ; ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 61, V(61), 53                    ; v_add_f32_e32 v61, v61, v53
    V_VOP2      VOP2_ADD_F32, 62, V(62), 54                    ; v_add_f32_e32 v62, v62, v54
    V_VOP2      VOP2_ADD_F32, 63, V(63), 55                    ; v_add_f32_e32 v63, v63, v55
    V_VOP2      VOP2_ADD_F32, 64, V(64), 56                    ; v_add_f32_e32 v64, v64, v56
    DS_OP       DS_SWIZZLE_B32, 53, 61, 0, 0, 0x201f           ; ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 54, 62, 0, 0, 0x201f           ; ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 55, 63, 0, 0, 0x201f           ; ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 56, 64, 0, 0, 0x201f           ; ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 61, V(61), 53                    ; v_add_f32_e32 v61, v61, v53
    V_VOP2      VOP2_ADD_F32, 62, V(62), 54                    ; v_add_f32_e32 v62, v62, v54
    V_VOP2      VOP2_ADD_F32, 63, V(63), 55                    ; v_add_f32_e32 v63, v63, v55
    V_VOP2      VOP2_ADD_F32, 64, V(64), 56                    ; v_add_f32_e32 v64, v64, v56
    DS_OP       DS_SWIZZLE_B32, 53, 61, 0, 0, 0x101f           ; ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 54, 62, 0, 0, 0x101f           ; ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 55, 63, 0, 0, 0x101f           ; ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 56, 64, 0, 0, 0x101f           ; ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 61, V(61), 53                    ; v_add_f32_e32 v61, v61, v53
    V_VOP2      VOP2_ADD_F32, 62, V(62), 54                    ; v_add_f32_e32 v62, v62, v54
    V_VOP2      VOP2_ADD_F32, 63, V(63), 55                    ; v_add_f32_e32 v63, v63, v55
    V_VOP2      VOP2_ADD_F32, 64, V(64), 56                    ; v_add_f32_e32 v64, v64, v56
    DS_OP       DS_SWIZZLE_B32, 53, 61, 0, 0, 0x81f            ; ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 54, 62, 0, 0, 0x81f            ; ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 55, 63, 0, 0, 0x81f            ; ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 56, 64, 0, 0, 0x81f            ; ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 61, V(61), 53                    ; v_add_f32_e32 v61, v61, v53
    V_VOP2      VOP2_ADD_F32, 62, V(62), 54                    ; v_add_f32_e32 v62, v62, v54
    V_VOP2      VOP2_ADD_F32, 63, V(63), 55                    ; v_add_f32_e32 v63, v63, v55
    V_VOP2      VOP2_ADD_F32, 64, V(64), 56                    ; v_add_f32_e32 v64, v64, v56
    DS_OP       DS_SWIZZLE_B32, 53, 61, 0, 0, 0x41f            ; ds_swizzle_b32 v53, v61 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 54, 62, 0, 0, 0x41f            ; ds_swizzle_b32 v54, v62 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 55, 63, 0, 0, 0x41f            ; ds_swizzle_b32 v55, v63 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 56, 64, 0, 0, 0x41f            ; ds_swizzle_b32 v56, v64 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 61, V(61), 53                    ; v_add_f32_e32 v61, v61, v53
    V_VOP2      VOP2_ADD_F32, 62, V(62), 54                    ; v_add_f32_e32 v62, v62, v54
    V_VOP2      VOP2_ADD_F32, 63, V(63), 55                    ; v_add_f32_e32 v63, v63, v55
    V_VOP2      VOP2_ADD_F32, 64, V(64), 56                    ; v_add_f32_e32 v64, v64, v56
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_CVT_F32_F16, 53, 32                       ; v_cvt_f32_f16_e32 v53, s32
    V_VOP2      VOP2_MUL_F32, 61, V(61), 53                    ; v_mul_f32_e32 v61, v61, v53
    V_VOP2      VOP2_MUL_F32, 61, 61, 61                       ; v_mul_f32_e32 v61, s61, v61
    V_VOP1      VOP1_EXP_F32, 61, V(61)                        ; v_exp_f32_e32 v61, v61
    V_VOP2      VOP2_ADD_F32, 61, 242, 61                      ; v_add_f32_e32 v61, 1.0, v61
    V_VOP1      VOP1_RCP_F32, 61, V(61)                        ; v_rcp_f32_e32 v61, v61
    V_VOP1      VOP1_CVT_F32_F16, 53, 40                       ; v_cvt_f32_f16_e32 v53, s40
    V_VOP2      VOP2_MUL_F32, 62, V(62), 53                    ; v_mul_f32_e32 v62, v62, v53
    V_VOP2      VOP2_MUL_F32, 62, 61, 62                       ; v_mul_f32_e32 v62, s61, v62
    V_VOP1      VOP1_EXP_F32, 62, V(62)                        ; v_exp_f32_e32 v62, v62
    V_VOP2      VOP2_ADD_F32, 62, 242, 62                      ; v_add_f32_e32 v62, 1.0, v62
    V_VOP1      VOP1_RCP_F32, 62, V(62)                        ; v_rcp_f32_e32 v62, v62
    V_VOP1      VOP1_CVT_F32_F16, 53, 48                       ; v_cvt_f32_f16_e32 v53, s48
    V_VOP2      VOP2_MUL_F32, 63, V(63), 53                    ; v_mul_f32_e32 v63, v63, v53
    V_VOP2      VOP2_MUL_F32, 63, 61, 63                       ; v_mul_f32_e32 v63, s61, v63
    V_VOP1      VOP1_EXP_F32, 63, V(63)                        ; v_exp_f32_e32 v63, v63
    V_VOP2      VOP2_ADD_F32, 63, 242, 63                      ; v_add_f32_e32 v63, 1.0, v63
    V_VOP1      VOP1_RCP_F32, 63, V(63)                        ; v_rcp_f32_e32 v63, v63
    V_VOP1      VOP1_CVT_F32_F16, 53, 56                       ; v_cvt_f32_f16_e32 v53, s56
    V_VOP2      VOP2_MUL_F32, 64, V(64), 53                    ; v_mul_f32_e32 v64, v64, v53
    V_VOP2      VOP2_MUL_F32, 64, 61, 64                       ; v_mul_f32_e32 v64, s61, v64
    V_VOP1      VOP1_EXP_F32, 64, V(64)                        ; v_exp_f32_e32 v64, v64
    V_VOP2      VOP2_ADD_F32, 64, 242, 64                      ; v_add_f32_e32 v64, 1.0, v64
    V_VOP1      VOP1_RCP_F32, 64, V(64)                        ; v_rcp_f32_e32 v64, v64
    V_VOP2      VOP2_MUL_F32, 5, V(16), 61                     ; v_mul_f32_e32 v5, v16, v61
    V_VOP2      VOP2_FMAC_F32, 5, V(17), 62                    ; v_fmac_f32_e32 v5, v17, v62
    V_VOP2      VOP2_FMAC_F32, 5, V(18), 63                    ; v_fmac_f32_e32 v5, v18, v63
    V_VOP2      VOP2_FMAC_F32, 5, V(19), 64                    ; v_fmac_f32_e32 v5, v19, v64
    V_VOP2      VOP2_MUL_F32, 5, 13, 5                         ; v_mul_f32_e32 v5, s13, v5
    V_VOP1      VOP1_MOV_B32, 6, 16                            ; v_mov_b32_e32 v6, s16
    G_STOREX    GLOBAL_STORE_DWORD, 6, 5, 10, 0                ; global_store_dword v6, v5, s[10:11]
    S_ENDPGM                                                   ; s_endpgm
amd_hcup_code_end:
    S_CODE_END_PAD
amd_hcup_end:
%define AMD_HCUP_SIZE (amd_hcup_end - amd_hcup_kd)
