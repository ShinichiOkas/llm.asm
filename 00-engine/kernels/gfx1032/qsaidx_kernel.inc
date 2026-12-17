; qsaidx_kernel.inc - RDNA2 (gfx1032).
;   Qwen4 QSA indexer input (5 groups of 128 threads). Groups 0..3: query head h:
;   RMSNorm (q_norm) and RoPE on dims 0..63 at pos -> q out [4][128]. Group 4: the raw
;   key goes to the raw cache at pos; when pos % 4 == 3 the block of cells pos-3..pos is
;   pooled: mean of the 4 raw keys, RMSNorm (k_norm), RoPE at pos - 3 -> pooled[pos / 4].
;   kernarg +0 qk in (q [4][128] | k [128] at +2048), +8 q_norm, +16 k_norm,
;           +24 P (u32 pos at +4, cos/sin at +64/+192, of pos - 3 at +320/+448),
;           +32 raw key ring [4][128] (cell pos at pos % 4), +40 pooled keys [max_seq / 4][128] f16,
;           +48 q out [4][128], +56 f32 eps
; Generated from qsaidx_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_qsaidx_kd, amd_qsaidx_code, 64, 1024, RSRC1_GFX10(16), RSRC2_KARG_TGIDX
amd_qsaidx_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX8, 12, 0, 0x20                 ; s_load_dwordx8 s[12:19], s[0:1], 0x20
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 20, 10, 0x4                   ; s_load_dword s20, s[10:11], 0x4
    S_SOPC      SOPC_CMP_LT_U32, 2, IK(4)                      ; s_cmp_lt_u32 s2, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .k                          ; s_cbranch_scc0 .Lk
    S_SOP2      SOP2_LSHL_B32, 21, 2, IK(9)                    ; s_lshl_b32 s21, s2, 9
    S_SOP2      SOP2_ADD_U32, 4, 4, 21                         ; s_add_u32 s4, s4, s21
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    G_LOADX     GLOBAL_LOAD_DWORD, 2, 1, 4, 0                  ; global_load_dword v2, v1, s[4:5]
    S_SOP1      SOP1_MOV_B32, 24, 6                            ; s_mov_b32 s24, s6
    S_SOP1      SOP1_MOV_B32, 25, 7                            ; s_mov_b32 s25, s7
    S_SOPK      SOPK_MOVK_I32, 26, 0x40                        ; s_movk_i32 s26, 0x40
    S_SOP2      SOP2_ADD_U32, 28, 16, 21                       ; s_add_u32 s28, s16, s21
    S_SOP2      SOP2_ADDC_U32, 29, 17, IK(0)                   ; s_addc_u32 s29, s17, 0
    S_CBRANCH   SOPP_BRANCH, .norm                             ; s_branch .Lnorm
.k:
    S_SOP2      SOP2_ADD_U32, 4, 4, LIT                        ; s_add_u32 s4, s4, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    G_LOADX     GLOBAL_LOAD_DWORD, 2, 1, 4, 0                  ; global_load_dword v2, v1, s[4:5]
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_AND_B32, 21, 20, IK(3)                    ; s_and_b32 s21, s20, 3
    S_SOP2      SOP2_LSHL_B32, 21, 21, IK(9)                   ; s_lshl_b32 s21, s21, 9
    S_SOP2      SOP2_ADD_U32, 22, 12, 21                       ; s_add_u32 s22, s12, s21
    S_SOP2      SOP2_ADDC_U32, 23, 13, IK(0)                   ; s_addc_u32 s23, s13, 0
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    G_STOREX    GLOBAL_STORE_DWORD, 1, 2, 22, 0                ; global_store_dword v1, v2, s[22:23]
    S_SOP2      SOP2_AND_B32, 21, 20, IK(3)                    ; s_and_b32 s21, s20, 3
    S_SOPC      SOPC_CMP_EQ_U32, 21, IK(3)                     ; s_cmp_eq_u32 s21, 3
    S_CBRANCH   SOPP_CBRANCH_SCC0, .end                        ; s_cbranch_scc0 .Lend
    S_SOP2      SOP2_SUB_U32, 22, 22, LIT                      ; s_sub_u32 s22, s22, 0x600
    dd          0x00000600
    S_SOP2      SOP2_SUBB_U32, 23, 23, IK(0)                   ; s_subb_u32 s23, s23, 0
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 22, 0                 ; global_load_dword v3, v1, s[22:23]
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 1, 22, 512               ; global_load_dword v4, v1, s[22:23] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 1, 22, 1024              ; global_load_dword v5, v1, s[22:23] offset:1024
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_ADD_F32, 3, V(3), 4                       ; v_add_f32_e32 v3, v3, v4
    V_VOP2      VOP2_ADD_F32, 3, V(3), 5                       ; v_add_f32_e32 v3, v3, v5
    V_VOP2      VOP2_ADD_F32, 2, V(3), 2                       ; v_add_f32_e32 v2, v3, v2
    V_VOP2      VOP2_MUL_F32, 2, LIT, 2                        ; v_mul_f32_e32 v2, 0x3e800000, v2
    dd          0x3E800000
    S_SOP1      SOP1_MOV_B32, 24, 8                            ; s_mov_b32 s24, s8
    S_SOP1      SOP1_MOV_B32, 25, 9                            ; s_mov_b32 s25, s9
    S_SOPK      SOPK_MOVK_I32, 26, 0x140                       ; s_movk_i32 s26, 0x140
    S_SOP2      SOP2_LSHR_B32, 21, 20, IK(2)                   ; s_lshr_b32 s21, s20, 2
    S_SOP2      SOP2_LSHL_B32, 21, 21, IK(8)                   ; s_lshl_b32 s21, s21, 8
    S_SOP2      SOP2_ADD_U32, 28, 14, 21                       ; s_add_u32 s28, s14, s21
    S_SOP2      SOP2_ADDC_U32, 29, 15, IK(0)                   ; s_addc_u32 s29, s15, 0
.norm:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 24, 0                 ; global_load_dword v3, v1, s[24:25]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 4, V(2), 2                       ; v_mul_f32_e32 v4, v2, v2
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x401f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x201f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x101f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x81f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x41f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    V_VOP2      VOP2_LSHRREV_B32, 6, IK(5), 0                  ; v_lshrrev_b32_e32 v6, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(2), 6                  ; v_lshlrev_b32_e32 v6, 2, v6
    DS_OP       DS_WRITE_B32, 0, 6, 4, 0, 0x0                  ; ds_write_b32 v6, v4
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    DS_OP       DS_READ_B128, 8, 6, 0, 0, 0x0                  ; ds_read_b128 v[8:11], v6
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 8, V(8), 9                       ; v_add_f32_e32 v8, v8, v9
    V_VOP2      VOP2_ADD_F32, 8, V(8), 10                      ; v_add_f32_e32 v8, v8, v10
    V_VOP2      VOP2_ADD_F32, 8, V(8), 11                      ; v_add_f32_e32 v8, v8, v11
    V_VOP2      VOP2_MUL_F32, 8, LIT, 8                        ; v_mul_f32_e32 v8, 0x3c000000, v8
    dd          0x3C000000
    V_VOP2      VOP2_ADD_F32, 8, 18, 8                         ; v_add_f32_e32 v8, s18, v8
    V_VOP1      VOP1_RSQ_F32, 8, V(8)                          ; v_rsq_f32_e32 v8, v8
    V_VOP2      VOP2_MUL_F32, 2, V(2), 8                       ; v_mul_f32_e32 v2, v2, v8
    V_VOP2      VOP2_MUL_F32, 2, V(2), 3                       ; v_mul_f32_e32 v2, v2, v3
    DS_OP       DS_WRITE_B32, 0, 1, 2, 0, 0x40                 ; ds_write_b32 v1, v2 offset:64
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_GT_U32, IK(64), 0                         ; v_cmp_gt_u32_e32 vcc_lo, 64, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 30, R_VCC_LO            ; s_and_saveexec_b32 s30, vcc_lo
    V_VOP2      VOP2_XOR_B32, 4, LIT, 1                        ; v_xor_b32_e32 v4, 0x80, v1
    dd          0x00000080
    DS_OP       DS_READ_B32, 4, 4, 0, 0, 0x40                  ; ds_read_b32 v4, v4 offset:64
    V_VOP2      VOP2_AND_B32, 5, LIT, 1                        ; v_and_b32_e32 v5, 0x7c, v1
    dd          0x0000007C
    V_VOP2      VOP2_ADD_NC_U32, 5, 26, 5                      ; v_add_nc_u32_e32 v5, s26, v5
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 5, 10, 0                 ; global_load_dword v6, v5, s[10:11]
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 5, 10, 128               ; global_load_dword v7, v5, s[10:11] offset:128
    S_WAITCNT   0, 7, 0                                        ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_XOR_B32, 8, LIT, 7                        ; v_xor_b32_e32 v8, 0x80000000, v7
    dd          0x80000000
    V_VOPC      VOPC_GT_U32, IK(32), 0                         ; v_cmp_gt_u32_e32 vcc_lo, 32, v0
    V_VOP2      VOP2_CNDMASK_B32, 7, V(7), 8                   ; v_cndmask_b32_e32 v7, v7, v8, vcc_lo
    V_VOP2      VOP2_MUL_F32, 2, V(2), 6                       ; v_mul_f32_e32 v2, v2, v6
    V_VOP2      VOP2_FMAC_F32, 2, V(4), 7                      ; v_fmac_f32_e32 v2, v4, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 30                    ; s_mov_b32 exec_lo, s30
    S_SOPC      SOPC_CMP_LT_U32, 2, IK(4)                      ; s_cmp_lt_u32 s2, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .store_kp                   ; s_cbranch_scc0 .Lstore_kp
    G_STOREX    GLOBAL_STORE_DWORD, 1, 2, 28, 0                ; global_store_dword v1, v2, s[28:29]
    S_ENDPGM                                                   ; s_endpgm
.store_kp:
    V_VOP1      VOP1_CVT_F16_F32, 2, V(2)                      ; v_cvt_f16_f32_e32 v2, v2
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(1), 1                  ; v_lshrrev_b32_e32 v1, 1, v1
    G_STOREX    GLOBAL_STORE_SHORT, 1, 2, 28, 0                ; global_store_short v1, v2, s[28:29]
.end:
    S_ENDPGM                                                   ; s_endpgm
amd_qsaidx_code_end:
    S_CODE_END_PAD
amd_qsaidx_end:
%define AMD_QSAIDX_SIZE (amd_qsaidx_end - amd_qsaidx_kd)
