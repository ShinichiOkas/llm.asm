; qsascore_kernel.inc - RDNA2 (gfx1032).
;   Qwen4 QSA indexer scores, persistent 112-WG grid (896 waves), f16 pooled keys:
;   score[b] = sum_h max(q_h . pooled[b], 0) for b < nv = (pos + 1) / 4.
;   Does nothing while nv <= ntop (every block is attended).
;   grid 112 * 256. kernarg +0 q [4][128] f32, +8 pooled keys [][128] f16, +16 P,
;           +24 scores f32 [max_seq / 4], +32 u32 ntop (blocks kept)
; Generated from qsascore_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_qsascore_kd, amd_qsascore_code, 40, 0, RSRC1_GFX10(36), RSRC2_KARG_TGIDX
amd_qsascore_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORD, 12, 0, 0x20                   ; s_load_dword s12, s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 13, V(1)               ; v_readfirstlane_b32 s13, v1
    V_VOP2      VOP2_AND_B32, 2, IK(31), 0                     ; v_and_b32_e32 v2, 31, v0
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 2                  ; v_lshlrev_b32_e32 v3, 4, v2
    V_VOP2      VOP2_LSHLREV_B32, 24, IK(3), 2                 ; v_lshlrev_b32_e32 v24, 3, v2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 14, 8, 0x4                    ; s_load_dword s14, s[8:9], 0x4
    S_SOP2      SOP2_LSHL_B32, 15, 2, IK(3)                    ; s_lshl_b32 s15, s2, 3
    S_SOP2      SOP2_ADD_U32, 15, 15, 13                       ; s_add_u32 s15, s15, s13
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 14, 14, IK(1)                    ; s_add_u32 s14, s14, 1
    S_SOP2      SOP2_LSHR_B32, 14, 14, IK(2)                   ; s_lshr_b32 s14, s14, 2
    S_SOPC      SOPC_CMP_LE_U32, 14, 12                        ; s_cmp_le_u32 s14, s12
    S_CBRANCH   SOPP_CBRANCH_SCC1, .end                        ; s_cbranch_scc1 .Lend
    S_SOPC      SOPC_CMP_GE_U32, 15, 14                        ; s_cmp_ge_u32 s15, s14
    S_CBRANCH   SOPP_CBRANCH_SCC1, .end                        ; s_cbranch_scc1 .Lend
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 3, 4, 0                ; global_load_dwordx4 v[8:11], v3, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 3, 4, 512             ; global_load_dwordx4 v[12:15], v3, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 3, 4, 1024            ; global_load_dwordx4 v[16:19], v3, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 3, 4, 1536            ; global_load_dwordx4 v[20:23], v3, s[4:5] offset:1536
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
.blk:
    S_SOP2      SOP2_LSHL_B32, 16, 15, IK(8)                   ; s_lshl_b32 s16, s15, 8
    S_SOP2      SOP2_ADD_U32, 20, 6, 16                        ; s_add_u32 s20, s6, s16
    S_SOP2      SOP2_ADDC_U32, 21, 7, IK(0)                    ; s_addc_u32 s21, s7, 0
    G_LOADX     GLOBAL_LOAD_DWORDX2, 4, 24, 20, 0              ; global_load_dwordx2 v[4:5], v24, s[20:21]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_LSHRREV_B32, 7, IK(16), 5                 ; v_lshrrev_b32_e32 v7, 16, v5
    V_VOP1      VOP1_CVT_F32_F16, 6, V(5)                      ; v_cvt_f32_f16_e32 v6, v5
    V_VOP1      VOP1_CVT_F32_F16, 7, V(7)                      ; v_cvt_f32_f16_e32 v7, v7
    V_VOP2      VOP2_LSHRREV_B32, 5, IK(16), 4                 ; v_lshrrev_b32_e32 v5, 16, v4
    V_VOP1      VOP1_CVT_F32_F16, 4, V(4)                      ; v_cvt_f32_f16_e32 v4, v4
    V_VOP1      VOP1_CVT_F32_F16, 5, V(5)                      ; v_cvt_f32_f16_e32 v5, v5
    V_VOP2      VOP2_MUL_F32, 25, V(8), 4                      ; v_mul_f32_e32 v25, v8, v4
    V_VOP2      VOP2_FMAC_F32, 25, V(9), 5                     ; v_fmac_f32_e32 v25, v9, v5
    V_VOP2      VOP2_FMAC_F32, 25, V(10), 6                    ; v_fmac_f32_e32 v25, v10, v6
    V_VOP2      VOP2_FMAC_F32, 25, V(11), 7                    ; v_fmac_f32_e32 v25, v11, v7
    V_VOP2      VOP2_MUL_F32, 26, V(12), 4                     ; v_mul_f32_e32 v26, v12, v4
    V_VOP2      VOP2_FMAC_F32, 26, V(13), 5                    ; v_fmac_f32_e32 v26, v13, v5
    V_VOP2      VOP2_FMAC_F32, 26, V(14), 6                    ; v_fmac_f32_e32 v26, v14, v6
    V_VOP2      VOP2_FMAC_F32, 26, V(15), 7                    ; v_fmac_f32_e32 v26, v15, v7
    V_VOP2      VOP2_MUL_F32, 27, V(16), 4                     ; v_mul_f32_e32 v27, v16, v4
    V_VOP2      VOP2_FMAC_F32, 27, V(17), 5                    ; v_fmac_f32_e32 v27, v17, v5
    V_VOP2      VOP2_FMAC_F32, 27, V(18), 6                    ; v_fmac_f32_e32 v27, v18, v6
    V_VOP2      VOP2_FMAC_F32, 27, V(19), 7                    ; v_fmac_f32_e32 v27, v19, v7
    V_VOP2      VOP2_MUL_F32, 28, V(20), 4                     ; v_mul_f32_e32 v28, v20, v4
    V_VOP2      VOP2_FMAC_F32, 28, V(21), 5                    ; v_fmac_f32_e32 v28, v21, v5
    V_VOP2      VOP2_FMAC_F32, 28, V(22), 6                    ; v_fmac_f32_e32 v28, v22, v6
    V_VOP2      VOP2_FMAC_F32, 28, V(23), 7                    ; v_fmac_f32_e32 v28, v23, v7
    DS_OP       DS_SWIZZLE_B32, 29, 25, 0, 0, 0x401f           ; ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 30, 26, 0, 0, 0x401f           ; ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 31, 27, 0, 0, 0x401f           ; ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 32, 28, 0, 0, 0x401f           ; ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 25, V(25), 29                    ; v_add_f32_e32 v25, v25, v29
    V_VOP2      VOP2_ADD_F32, 26, V(26), 30                    ; v_add_f32_e32 v26, v26, v30
    V_VOP2      VOP2_ADD_F32, 27, V(27), 31                    ; v_add_f32_e32 v27, v27, v31
    V_VOP2      VOP2_ADD_F32, 28, V(28), 32                    ; v_add_f32_e32 v28, v28, v32
    DS_OP       DS_SWIZZLE_B32, 29, 25, 0, 0, 0x201f           ; ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 30, 26, 0, 0, 0x201f           ; ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 31, 27, 0, 0, 0x201f           ; ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 32, 28, 0, 0, 0x201f           ; ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 25, V(25), 29                    ; v_add_f32_e32 v25, v25, v29
    V_VOP2      VOP2_ADD_F32, 26, V(26), 30                    ; v_add_f32_e32 v26, v26, v30
    V_VOP2      VOP2_ADD_F32, 27, V(27), 31                    ; v_add_f32_e32 v27, v27, v31
    V_VOP2      VOP2_ADD_F32, 28, V(28), 32                    ; v_add_f32_e32 v28, v28, v32
    DS_OP       DS_SWIZZLE_B32, 29, 25, 0, 0, 0x101f           ; ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 30, 26, 0, 0, 0x101f           ; ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 31, 27, 0, 0, 0x101f           ; ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 32, 28, 0, 0, 0x101f           ; ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 25, V(25), 29                    ; v_add_f32_e32 v25, v25, v29
    V_VOP2      VOP2_ADD_F32, 26, V(26), 30                    ; v_add_f32_e32 v26, v26, v30
    V_VOP2      VOP2_ADD_F32, 27, V(27), 31                    ; v_add_f32_e32 v27, v27, v31
    V_VOP2      VOP2_ADD_F32, 28, V(28), 32                    ; v_add_f32_e32 v28, v28, v32
    DS_OP       DS_SWIZZLE_B32, 29, 25, 0, 0, 0x81f            ; ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 30, 26, 0, 0, 0x81f            ; ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 31, 27, 0, 0, 0x81f            ; ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 32, 28, 0, 0, 0x81f            ; ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 25, V(25), 29                    ; v_add_f32_e32 v25, v25, v29
    V_VOP2      VOP2_ADD_F32, 26, V(26), 30                    ; v_add_f32_e32 v26, v26, v30
    V_VOP2      VOP2_ADD_F32, 27, V(27), 31                    ; v_add_f32_e32 v27, v27, v31
    V_VOP2      VOP2_ADD_F32, 28, V(28), 32                    ; v_add_f32_e32 v28, v28, v32
    DS_OP       DS_SWIZZLE_B32, 29, 25, 0, 0, 0x41f            ; ds_swizzle_b32 v29, v25 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 30, 26, 0, 0, 0x41f            ; ds_swizzle_b32 v30, v26 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 31, 27, 0, 0, 0x41f            ; ds_swizzle_b32 v31, v27 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 32, 28, 0, 0, 0x41f            ; ds_swizzle_b32 v32, v28 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 25, V(25), 29                    ; v_add_f32_e32 v25, v25, v29
    V_VOP2      VOP2_ADD_F32, 26, V(26), 30                    ; v_add_f32_e32 v26, v26, v30
    V_VOP2      VOP2_ADD_F32, 27, V(27), 31                    ; v_add_f32_e32 v27, v27, v31
    V_VOP2      VOP2_ADD_F32, 28, V(28), 32                    ; v_add_f32_e32 v28, v28, v32
    V_VOP2      VOP2_MAX_F32, 25, IK(0), 25                    ; v_max_f32_e32 v25, 0, v25
    V_VOP2      VOP2_MAX_F32, 26, IK(0), 26                    ; v_max_f32_e32 v26, 0, v26
    V_VOP2      VOP2_MAX_F32, 27, IK(0), 27                    ; v_max_f32_e32 v27, 0, v27
    V_VOP2      VOP2_MAX_F32, 28, IK(0), 28                    ; v_max_f32_e32 v28, 0, v28
    V_VOP2      VOP2_ADD_F32, 25, V(25), 26                    ; v_add_f32_e32 v25, v25, v26
    V_VOP2      VOP2_ADD_F32, 27, V(27), 28                    ; v_add_f32_e32 v27, v27, v28
    V_VOP2      VOP2_ADD_F32, 25, V(25), 27                    ; v_add_f32_e32 v25, v25, v27
    V_VOPC      VOPC_EQ_U32, IK(0), 2                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v2
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 17, R_VCC_LO            ; s_and_saveexec_b32 s17, vcc_lo
    S_SOP2      SOP2_LSHL_B32, 16, 15, IK(2)                   ; s_lshl_b32 s16, s15, 2
    V_VOP1      VOP1_MOV_B32, 29, 16                           ; v_mov_b32_e32 v29, s16
    G_STOREX    GLOBAL_STORE_DWORD, 29, 25, 10, 0              ; global_store_dword v29, v25, s[10:11]
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 17                    ; s_mov_b32 exec_lo, s17
    S_SOP2      SOP2_ADD_U32, 15, 15, LIT                      ; s_add_u32 s15, s15, 0x380
    dd          0x00000380
    S_SOPC      SOPC_CMP_LT_U32, 15, 14                        ; s_cmp_lt_u32 s15, s14
    S_CBRANCH   SOPP_CBRANCH_SCC1, .blk                        ; s_cbranch_scc1 .Lblk
.end:
    S_ENDPGM                                                   ; s_endpgm
amd_qsascore_code_end:
    S_CODE_END_PAD
amd_qsascore_end:
%define AMD_QSASCORE_SIZE (amd_qsascore_end - amd_qsascore_kd)
