; attn256_kernel.inc - RDNA2 (gfx1032).
;   Qwen4 QSA attention for one decode token: one q head (head_dim 256) per 256-thread
;   group, kv head = h / 8, softmax(q K^T * scale) V over the cells of the list (count
;   <= 2051 at +0, cell indices follow: qsasel), then * sigmoid(gate), gate = qg[h*512 + 256 + t].
;   kernarg +0 q [16][256], +8 K cache, +16 V cache ([kvh][max_seq][256]), +24 out [16][256],
;           +32 P, +40 u32 max_seq, +44 f32 scale, +48 qg, +56 cell list
; Generated from attn256_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_attn256_kd, amd_attn256_code, 64, 9536, RSRC1_GFX10(40), RSRC2_KARG_TGIDX
amd_attn256_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX4, 16, 0, 0x30                 ; s_load_dwordx4 s[16:19], s[0:1], 0x30
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    V_VOP2      VOP2_LSHRREV_B32, 2, IK(5), 0                  ; v_lshrrev_b32_e32 v2, 5, v0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B32, 28, 18                           ; s_mov_b32 s28, s18
    S_SOP1      SOP1_MOV_B32, 29, 19                           ; s_mov_b32 s29, s19
    V_VOP1      VOP1_READFIRSTLANE_B32, 18, V(2)               ; v_readfirstlane_b32 s18, v2
    V_VOP2      VOP2_AND_B32, 2, IK(31), 0                     ; v_and_b32_e32 v2, 31, v0
    S_LOAD      SMEM_LOAD_DWORD, 19, 28, 0x0                   ; s_load_dword s19, s[28:29], 0x0
    S_SOP2      SOP2_LSHR_B32, 20, 2, IK(3)                    ; s_lshr_b32 s20, s2, 3
    S_SOP2      SOP2_MUL_I32, 20, 20, 14                       ; s_mul_i32 s20, s20, s14
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(10)                  ; s_lshl_b32 s20, s20, 10
    S_SOP2      SOP2_ADD_U32, 6, 6, 20                         ; s_add_u32 s6, s6, s20
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_ADD_U32, 8, 8, 20                         ; s_add_u32 s8, s8, s20
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_LSHL_B32, 21, 2, IK(10)                   ; s_lshl_b32 s21, s2, 10
    S_SOP2      SOP2_ADD_U32, 4, 4, 21                         ; s_add_u32 s4, s4, s21
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_ADD_U32, 10, 10, 21                       ; s_add_u32 s10, s10, s21
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                   ; s_addc_u32 s11, s11, 0
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 1, 3, 0, 0x0                  ; ds_write_b32 v1, v3
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(5), 2                  ; v_lshlrev_b32_e32 v4, 5, v2
    DS_OP       DS_READ_B128, 20, 4, 0, 0, 0x0                 ; ds_read_b128 v[20:23], v4
    DS_OP       DS_READ_B128, 24, 4, 0, 0, 0x10                ; ds_read_b128 v[24:27], v4 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B32, 22, 18                           ; s_mov_b32 s22, s18
.score:
    S_SOPC      SOPC_CMP_GE_U32, 22, 19                        ; s_cmp_ge_u32 s22, s19
    S_CBRANCH   SOPP_CBRANCH_SCC1, .scored                     ; s_cbranch_scc1 .Lscored
    S_SOP2      SOP2_LSHL_B32, 23, 22, IK(2)                   ; s_lshl_b32 s23, s22, 2
    S_SOP2      SOP2_ADD_U32, 23, 23, IK(4)                    ; s_add_u32 s23, s23, 4
    S_LOAD_SO   SMEM_LOAD_DWORD, 23, 28, 23, 0x0               ; s_load_dword s23, s[28:29], s23
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(10)                  ; s_lshl_b32 s23, s23, 10
    V_VOP2      VOP2_ADD_NC_U32, 5, 23, 4                      ; v_add_nc_u32_e32 v5, s23, v4
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 5, 6, 0                ; global_load_dwordx4 v[8:11], v5, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 5, 6, 16              ; global_load_dwordx4 v[12:15], v5, s[6:7] offset:16
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 6, V(8), 20                      ; v_mul_f32_e32 v6, v8, v20
    V_VOP2      VOP2_FMAC_F32, 6, V(9), 21                     ; v_fmac_f32_e32 v6, v9, v21
    V_VOP2      VOP2_FMAC_F32, 6, V(10), 22                    ; v_fmac_f32_e32 v6, v10, v22
    V_VOP2      VOP2_FMAC_F32, 6, V(11), 23                    ; v_fmac_f32_e32 v6, v11, v23
    V_VOP2      VOP2_FMAC_F32, 6, V(12), 24                    ; v_fmac_f32_e32 v6, v12, v24
    V_VOP2      VOP2_FMAC_F32, 6, V(13), 25                    ; v_fmac_f32_e32 v6, v13, v25
    V_VOP2      VOP2_FMAC_F32, 6, V(14), 26                    ; v_fmac_f32_e32 v6, v14, v26
    V_VOP2      VOP2_FMAC_F32, 6, V(15), 27                    ; v_fmac_f32_e32 v6, v15, v27
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    V_VOP2      VOP2_MUL_F32, 6, 15, 6                         ; v_mul_f32_e32 v6, s15, v6
    S_SOP2      SOP2_LSHL_B32, 23, 22, IK(2)                   ; s_lshl_b32 s23, s22, 2
    V_VOP1      VOP1_MOV_B32, 7, 23                            ; v_mov_b32_e32 v7, s23
    DS_OP       DS_WRITE_B32, 0, 7, 6, 0, 0x400                ; ds_write_b32 v7, v6 offset:1024
    S_SOP2      SOP2_ADD_U32, 22, 22, IK(8)                    ; s_add_u32 s22, s22, 8
    S_CBRANCH   SOPP_BRANCH, .score                            ; s_branch .Lscore
.scored:
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 6, LIT                           ; v_mov_b32_e32 v6, 0xff800000
    dd          0xFF800000
    V_VOP1      VOP1_MOV_B32, 5, V(0)                          ; v_mov_b32_e32 v5, v0
.max:
    V_VOPC      VOPC_GT_U32, 19, 5                             ; v_cmp_gt_u32_e32 vcc_lo, s19, v5
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 7, IK(2), 5                  ; v_lshlrev_b32_e32 v7, 2, v5
    DS_OP       DS_READ_B32, 8, 7, 0, 0, 0x400                 ; ds_read_b32 v8, v7 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 8                       ; v_max_f32_e32 v6, v6, v8
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 5                     ; v_add_nc_u32_e32 v5, 0x100, v5
    dd          0x00000100
    V_VOPC      VOPC_GT_U32, 19, 5                             ; v_cmp_gt_u32_e32 vcc_lo, s19, v5
    S_CBRANCH   SOPP_CBRANCH_VCCNZ, .max                       ; s_cbranch_vccnz .Lmax
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(2), 2                  ; v_lshlrev_b32_e32 v9, 2, v2
    V_VOP2      VOP2_LSHLREV_B32, 10, IK(2), 0                 ; v_lshlrev_b32_e32 v10, 2, v0
    V_VOP2      VOP2_LSHRREV_B32, 10, IK(7), 10                ; v_lshrrev_b32_e32 v10, 7, v10
    V_VOP2      VOP2_LSHLREV_B32, 10, IK(2), 10                ; v_lshlrev_b32_e32 v10, 2, v10
    DS_OP       DS_WRITE_B32, 0, 10, 6, 0, 0x2500              ; ds_write_b32 v10, v6 offset:9472
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                        ; v_mov_b32_e32 v11, 0
    DS_OP       DS_READ_B128, 12, 11, 0, 0, 0x2500             ; ds_read_b128 v[12:15], v11 offset:9472
    DS_OP       DS_READ_B128, 16, 11, 0, 0, 0x2510             ; ds_read_b128 v[16:19], v11 offset:9488
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 13                    ; v_max_f32_e32 v12, v12, v13
    V_VOP2      VOP2_MAX_F32, 12, V(14), 12                    ; v_max_f32_e32 v12, v14, v12
    V_VOP2      VOP2_MAX_F32, 12, V(15), 12                    ; v_max_f32_e32 v12, v15, v12
    V_VOP2      VOP2_MAX_F32, 12, V(16), 12                    ; v_max_f32_e32 v12, v16, v12
    V_VOP2      VOP2_MAX_F32, 12, V(17), 12                    ; v_max_f32_e32 v12, v17, v12
    V_VOP2      VOP2_MAX_F32, 12, V(18), 12                    ; v_max_f32_e32 v12, v18, v12
    V_VOP2      VOP2_MAX_F32, 12, V(19), 12                    ; v_max_f32_e32 v12, v19, v12
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    V_VOP1      VOP1_MOV_B32, 5, V(0)                          ; v_mov_b32_e32 v5, v0
.exp:
    V_VOPC      VOPC_GT_U32, 19, 5                             ; v_cmp_gt_u32_e32 vcc_lo, s19, v5
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 7, IK(2), 5                  ; v_lshlrev_b32_e32 v7, 2, v5
    DS_OP       DS_READ_B32, 8, 7, 0, 0, 0x400                 ; ds_read_b32 v8, v7 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_F32, 8, V(8), 12                      ; v_sub_f32_e32 v8, v8, v12
    V_VOP2      VOP2_MUL_F32, 8, LIT, 8                        ; v_mul_f32_e32 v8, 0x3fb8aa3b, v8
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 8, V(8)                          ; v_exp_f32_e32 v8, v8
    V_VOP2      VOP2_ADD_F32, 6, V(6), 8                       ; v_add_f32_e32 v6, v6, v8
    DS_OP       DS_WRITE_B32, 0, 7, 8, 0, 0x400                ; ds_write_b32 v7, v8 offset:1024
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 5                     ; v_add_nc_u32_e32 v5, 0x100, v5
    dd          0x00000100
    V_VOPC      VOPC_GT_U32, 19, 5                             ; v_cmp_gt_u32_e32 vcc_lo, s19, v5
    S_CBRANCH   SOPP_CBRANCH_VCCNZ, .exp                       ; s_cbranch_vccnz .Lexp
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_WRITE_B32, 0, 10, 6, 0, 0x2520              ; ds_write_b32 v10, v6 offset:9504
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 12, 11, 0, 0, 0x2520             ; ds_read_b128 v[12:15], v11 offset:9504
    DS_OP       DS_READ_B128, 16, 11, 0, 0, 0x2530             ; ds_read_b128 v[16:19], v11 offset:9520
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 12, V(12), 13                    ; v_add_f32_e32 v12, v12, v13
    V_VOP2      VOP2_ADD_F32, 12, V(14), 12                    ; v_add_f32_e32 v12, v14, v12
    V_VOP2      VOP2_ADD_F32, 12, V(15), 12                    ; v_add_f32_e32 v12, v15, v12
    V_VOP2      VOP2_ADD_F32, 12, V(16), 12                    ; v_add_f32_e32 v12, v16, v12
    V_VOP2      VOP2_ADD_F32, 12, V(17), 12                    ; v_add_f32_e32 v12, v17, v12
    V_VOP2      VOP2_ADD_F32, 12, V(18), 12                    ; v_add_f32_e32 v12, v18, v12
    V_VOP2      VOP2_ADD_F32, 12, V(19), 12                    ; v_add_f32_e32 v12, v19, v12
    V_VOP1      VOP1_RCP_F32, 12, V(12)                        ; v_rcp_f32_e32 v12, v12
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    V_VOP1      VOP1_MOV_B32, 5, V(1)                          ; v_mov_b32_e32 v5, v1
    S_SOP1      SOP1_MOV_B32, 22, IK(0)                        ; s_mov_b32 s22, 0
    S_SOPK      SOPK_MOVK_I32, 23, 0x400                       ; s_movk_i32 s23, 0x400
.pv:
    S_SOP2      SOP2_LSHL_B32, 25, 22, IK(2)                   ; s_lshl_b32 s25, s22, 2
    S_SOP2      SOP2_ADD_U32, 26, 25, IK(4)                    ; s_add_u32 s26, s25, 4
    S_LOAD_SO   SMEM_LOAD_DWORD, 26, 28, 26, 0x0               ; s_load_dword s26, s[28:29], s26
    V_VOP1      VOP1_MOV_B32, 7, 25                            ; v_mov_b32_e32 v7, s25
    DS_OP       DS_READ_B32, 8, 7, 0, 0, 0x400                 ; ds_read_b32 v8, v7 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 26, 26, IK(10)                  ; s_lshl_b32 s26, s26, 10
    V_VOP2      VOP2_ADD_NC_U32, 5, 26, 1                      ; v_add_nc_u32_e32 v5, s26, v1
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 5, 8, 0                 ; global_load_dword v13, v5, s[8:9]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 6, V(8), 13                     ; v_fmac_f32_e32 v6, v8, v13
    S_SOP2      SOP2_ADD_U32, 22, 22, IK(1)                    ; s_add_u32 s22, s22, 1
    S_SOPC      SOPC_CMP_LT_U32, 22, 19                        ; s_cmp_lt_u32 s22, s19
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pv                         ; s_cbranch_scc1 .Lpv
    V_VOP2      VOP2_MUL_F32, 6, V(6), 12                      ; v_mul_f32_e32 v6, v6, v12
    S_SOP2      SOP2_LSHL_B32, 25, 2, IK(11)                   ; s_lshl_b32 s25, s2, 11
    S_SOP2      SOP2_ADD_U32, 16, 16, 25                       ; s_add_u32 s16, s16, s25
    S_SOP2      SOP2_ADDC_U32, 17, 17, IK(0)                   ; s_addc_u32 s17, s17, 0
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 1                     ; v_add_nc_u32_e32 v5, 0x400, v1
    dd          0x00000400
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 5, 16, 0                ; global_load_dword v13, v5, s[16:17]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 13, LIT, 13                      ; v_mul_f32_e32 v13, 0xbfb8aa3b, v13
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 13, V(13)                        ; v_exp_f32_e32 v13, v13
    V_VOP2      VOP2_ADD_F32, 13, 242, 13                      ; v_add_f32_e32 v13, 1.0, v13
    V_VOP1      VOP1_RCP_F32, 13, V(13)                        ; v_rcp_f32_e32 v13, v13
    V_VOP2      VOP2_MUL_F32, 6, V(6), 13                      ; v_mul_f32_e32 v6, v6, v13
    G_STOREX    GLOBAL_STORE_DWORD, 1, 6, 10, 0                ; global_store_dword v1, v6, s[10:11]
    S_ENDPGM                                                   ; s_endpgm
amd_attn256_code_end:
    S_CODE_END_PAD
amd_attn256_end:
%define AMD_ATTN256_SIZE (amd_attn256_end - amd_attn256_kd)
