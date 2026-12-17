; qkrope_kernel.inc - Qwen3 per-head QK-RMSNorm + NeoX RoPE + KV-cache append. RDNA2 (gfx1032).
;   kernarg +0 qkv (f32: nq q heads | nkv k heads | nkv v heads, 128 each)
;           +8 q_norm w[128], +16 k_norm w[128], +24 P (+4 u32 pos, +64 cos[64], +320 sin[64])
;           +32 K cache, +40 V cache (layer base; [kv head][max_seq][128] f32)
;           +48 u32 nq, +52 u32 nkv, +56 f32 eps, +60 u32 max_seq
; Launch: nq + 2*nkv workgroups of 128 (head_dim 128 only). Group g < nq: q head,
; normalized and rotated in place. Next nkv: k head -> K cache row pos. Last nkv:
; v head copied to V cache row pos. LDS: 16 B reduce + 512 B rotation exchange.
; Generated from qkrope_kernel.s by the s2inc translator; verify_isa.sh checks the bytes.

AMD_KD amd_qkrope_kd, amd_qkrope_code, 64, 528, RSRC1_GFX10(16), RSRC2_KARG_TGIDX
amd_qkrope_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0                      ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX8, 12, 0, 32                    ; s_load_dwordx8 s[12:19], s[0:1], 0x20
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                   ; v_lshlrev_b32 v1, 2, v0
    S_SOP2      SOP2_LSHL_B32, 21, 2, IK(9)                     ; s_lshl_b32 s21, s2, 9
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 20, 10, 4                      ; s_load_dword s20, s[10:11], 0x4
    S_SOP2      SOP2_ADD_U32, 22, 4, 21                         ; s_add_u32 s22, s4, s21
    S_SOP2      SOP2_ADDC_U32, 23, 5, IK(0)                     ; s_addc_u32 s23, s5, 0
    G_LOADX     GLOBAL_LOAD_DWORD, 2, 1, 22, 0                  ; global_load_dword v2, v1, s[22:23]
    S_SOP2      SOP2_LSHL_B32, 25, 19, IK(9)                    ; s_lshl_b32 s25, s19, 9
    S_SOP2      SOP2_ADD_U32, 26, 16, 17                        ; s_add_u32 s26, s16, s17
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 24, 20, IK(9)                    ; s_lshl_b32 s24, s20, 9
    S_SOPC      SOPC_CMP_LT_U32, 2, 26                          ; s_cmp_lt_u32 s2, s26
    S_CBRANCH   SOPP_CBRANCH_SCC1, .norm                        ; s_cbranch_scc1 .Lnorm
    S_SOP2      SOP2_SUB_U32, 27, 2, 26                         ; s_sub_u32 s27, s2, s26
    S_SOP2      SOP2_MUL_I32, 27, 27, 25                        ; s_mul_i32 s27, s27, s25
    S_SOP2      SOP2_ADD_U32, 27, 27, 24                        ; s_add_u32 s27, s27, s24
    S_SOP2      SOP2_ADD_U32, 28, 14, 27                        ; s_add_u32 s28, s14, s27
    S_SOP2      SOP2_ADDC_U32, 29, 15, IK(0)                    ; s_addc_u32 s29, s15, 0
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    G_STOREX    GLOBAL_STORE_DWORD, 1, 2, 28, 0                 ; global_store_dword v1, v2, s[28:29]
    S_ENDPGM                                                    ; s_endpgm
.norm:
    S_SOPC      SOPC_CMP_LT_U32, 2, 16                          ; s_cmp_lt_u32 s2, s16
    S_SOP2      SOP2_CSELECT_B64, 28, 6, 8                      ; s_cselect_b64 s[28:29], s[6:7], s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 28, 0                  ; global_load_dword v3, v1, s[28:29]
    V_VOP2      VOP2_AND_B32, 4, IK(63), 0                      ; v_and_b32 v4, 63, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 4                   ; v_lshlrev_b32 v4, 2, v4
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 4, 10, 64                 ; global_load_dword v5, v4, s[10:11] offset:64
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 4, 10, 320                ; global_load_dword v6, v4, s[10:11] offset:320
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 7, V(2), 2                        ; v_mul_f32 v7, v2, v2
    DS_SWIZZLE  8, 7, SWZ_XOR(16)                               ; ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,16)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 7, V(7), 8                        ; v_add_f32 v7, v7, v8
    DS_SWIZZLE  8, 7, SWZ_XOR(8)                                ; ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,8)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 7, V(7), 8                        ; v_add_f32 v7, v7, v8
    DS_SWIZZLE  8, 7, SWZ_XOR(4)                                ; ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,4)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 7, V(7), 8                        ; v_add_f32 v7, v7, v8
    DS_SWIZZLE  8, 7, SWZ_XOR(2)                                ; ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,2)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 7, V(7), 8                        ; v_add_f32 v7, v7, v8
    DS_SWIZZLE  8, 7, SWZ_XOR(1)                                ; ds_swizzle_b32 v8, v7 offset:swizzle(SWAP,1)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 7, V(7), 8                        ; v_add_f32 v7, v7, v8
    V_VOP2      VOP2_LSHRREV_B32, 8, IK(5), 0                   ; v_lshrrev_b32 v8, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 8, IK(2), 8                   ; v_lshlrev_b32 v8, 2, v8
    DS_WRITE    DS_WRITE_B32, 8, 7, 0                           ; ds_write_b32 v8, v7
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    V_VOP1      VOP1_MOV_B32, 9, IK(0)                          ; v_mov_b32 v9, 0
    DS_READ     DS_READ_B128, 10, 9, 0                          ; ds_read_b128 v[10:13], v9
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 10, V(10), 11                     ; v_add_f32 v10, v10, v11
    V_VOP2      VOP2_ADD_F32, 10, V(12), 10                     ; v_add_f32 v10, v12, v10
    V_VOP2      VOP2_ADD_F32, 10, V(13), 10                     ; v_add_f32 v10, v13, v10
    V_VOP2      VOP2_MUL_F32, 10, LIT, 10                       ; v_mul_f32 v10, 0x3c000000, v10
    dd          0x3C000000
    V_VOP2      VOP2_ADD_F32, 10, 18, 10                        ; v_add_f32 v10, s18, v10
    V_VOP1      VOP1_RSQ_F32, 10, V(10)                         ; v_rsq_f32 v10, v10
    V_VOP2      VOP2_MUL_F32, 2, V(2), 10                       ; v_mul_f32 v2, v2, v10
    V_VOP2      VOP2_MUL_F32, 2, V(2), 3                        ; v_mul_f32 v2, v2, v3
    DS_WRITE    DS_WRITE_B32, 1, 2, 16                          ; ds_write_b32 v1, v2 offset:16
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    V_VOP2      VOP2_XOR_B32, 11, LIT, 1                        ; v_xor_b32 v11, 0x100, v1
    dd          0x00000100
    DS_READ     DS_READ_B32, 12, 11, 16                         ; ds_read_b32 v12, v11 offset:16
    V_VOP2      VOP2_LSHRREV_B32, 13, IK(6), 0                  ; v_lshrrev_b32 v13, 6, v0
    V_VOP2      VOP2_XOR_B32, 13, IK(1), 13                     ; v_xor_b32 v13, 1, v13
    V_VOP2      VOP2_LSHLREV_B32, 13, IK(31), 13                ; v_lshlrev_b32 v13, 31, v13
    V_VOP2      VOP2_XOR_B32, 6, V(13), 6                       ; v_xor_b32 v6, v13, v6
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MUL_F32, 2, V(2), 5                        ; v_mul_f32 v2, v2, v5
    V_VOP2      VOP2_FMAC_F32, 2, V(12), 6                      ; v_fmac_f32 v2, v12, v6
    S_SOPC      SOPC_CMP_LT_U32, 2, 16                          ; s_cmp_lt_u32 s2, s16
    S_CBRANCH   SOPP_CBRANCH_SCC0, .k                           ; s_cbranch_scc0 .Lk
    G_STOREX    GLOBAL_STORE_DWORD, 1, 2, 22, 0                 ; global_store_dword v1, v2, s[22:23]
    S_ENDPGM                                                    ; s_endpgm
.k:
    S_SOP2      SOP2_SUB_U32, 27, 2, 16                         ; s_sub_u32 s27, s2, s16
    S_SOP2      SOP2_MUL_I32, 27, 27, 25                        ; s_mul_i32 s27, s27, s25
    S_SOP2      SOP2_ADD_U32, 27, 27, 24                        ; s_add_u32 s27, s27, s24
    S_SOP2      SOP2_ADD_U32, 28, 12, 27                        ; s_add_u32 s28, s12, s27
    S_SOP2      SOP2_ADDC_U32, 29, 13, IK(0)                    ; s_addc_u32 s29, s13, 0
    G_STOREX    GLOBAL_STORE_DWORD, 1, 2, 28, 0                 ; global_store_dword v1, v2, s[28:29]
    S_ENDPGM                                                    ; s_endpgm
amd_qkrope_code_end:
    S_CODE_END_PAD
amd_qkrope_end:
%define AMD_QKROPE_SIZE (amd_qkrope_end - amd_qkrope_kd)
