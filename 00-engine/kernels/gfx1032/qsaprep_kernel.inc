; qsaprep_kernel.inc - RDNA2 (gfx1032).
;   Qwen4 QSA layer input: per head RMSNorm (head_dim 256), RoPE on dims 0..63 (NeoX
;   pairs i, i + 32, cos/sin of 32 frequencies in P), K and V quantized to Q8_0 (272 B
;   per cell: 256 i8 + 8 f16 scales per 32 dims) and appended to the cache.
;   grid 18 * 256: groups 0..15 q heads (q at qkv[h*512], gate follows), 16..17 kv heads.
;   kernarg +0 qkv (q|gate [16][512], k [2][256], v [2][256]), +8 q_norm, +16 k_norm,
;           +24 P (u32 pos at +4, cos[32] at +64, sin[32] at +192), +32 K cache, +40 V cache
;           ([kvh][max_seq] Q8_0 cells of 272 B), +48 q out [16][256], +56 u32 max_seq, +60 f32 eps
; Generated from qsaprep_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_qsaprep_kd, amd_qsaprep_code, 64, 1088, RSRC1_GFX10(16), RSRC2_KARG_TGIDX
amd_qsaprep_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX8, 12, 0, 0x20                 ; s_load_dwordx8 s[12:19], s[0:1], 0x20
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 20, 10, 0x4                   ; s_load_dword s20, s[10:11], 0x4
    S_SOPC      SOPC_CMP_LT_U32, 2, IK(16)                     ; s_cmp_lt_u32 s2, 16
    S_CBRANCH   SOPP_CBRANCH_SCC0, .kv                         ; s_cbranch_scc0 .Lkv
    S_SOP2      SOP2_LSHL_B32, 21, 2, IK(11)                   ; s_lshl_b32 s21, s2, 11
    S_SOP2      SOP2_ADD_U32, 4, 4, 21                         ; s_add_u32 s4, s4, s21
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_LSHL_B32, 21, 2, IK(10)                   ; s_lshl_b32 s21, s2, 10
    S_SOP2      SOP2_ADD_U32, 16, 16, 21                       ; s_add_u32 s16, s16, s21
    S_SOP2      SOP2_ADDC_U32, 17, 17, IK(0)                   ; s_addc_u32 s17, s17, 0
    S_CBRANCH   SOPP_BRANCH, .go                               ; s_branch .Lgo
.kv:
    S_SOP2      SOP2_SUB_U32, 22, 2, IK(16)                    ; s_sub_u32 s22, s2, 16
    S_SOP2      SOP2_LSHL_B32, 21, 22, IK(10)                  ; s_lshl_b32 s21, s22, 10
    S_SOP2      SOP2_ADD_U32, 21, 21, LIT                      ; s_add_u32 s21, s21, 0x8000
    dd          0x00008000
    S_SOP2      SOP2_ADD_U32, 4, 4, 21                         ; s_add_u32 s4, s4, s21
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP1      SOP1_MOV_B32, 6, 8                             ; s_mov_b32 s6, s8
    S_SOP1      SOP1_MOV_B32, 7, 9                             ; s_mov_b32 s7, s9
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_MUL_I32, 23, 22, 18                       ; s_mul_i32 s23, s22, s18
    S_SOP2      SOP2_ADD_U32, 23, 23, 20                       ; s_add_u32 s23, s23, s20
    S_SOP2      SOP2_LSHL_B32, 24, 23, IK(8)                   ; s_lshl_b32 s24, s23, 8
    S_SOP2      SOP2_LSHL_B32, 26, 18, IK(9)                   ; s_lshl_b32 s26, s18, 9
    S_SOP2      SOP2_LSHL_B32, 27, 23, IK(4)                   ; s_lshl_b32 s27, s23, 4
    S_SOP2      SOP2_ADD_U32, 26, 26, 27                       ; s_add_u32 s26, s26, s27
    S_SOP2      SOP2_ADD_U32, 28, 14, 26                       ; s_add_u32 s28, s14, s26
    S_SOP2      SOP2_ADDC_U32, 29, 15, IK(0)                   ; s_addc_u32 s29, s15, 0
    S_SOP2      SOP2_ADD_U32, 26, 12, 26                       ; s_add_u32 s26, s12, s26
    S_SOP2      SOP2_ADDC_U32, 27, 13, IK(0)                   ; s_addc_u32 s27, s13, 0
    S_SOP2      SOP2_ADD_U32, 16, 12, 24                       ; s_add_u32 s16, s12, s24
    S_SOP2      SOP2_ADDC_U32, 17, 13, IK(0)                   ; s_addc_u32 s17, s13, 0
    S_SOP2      SOP2_ADD_U32, 14, 14, 24                       ; s_add_u32 s14, s14, s24
    S_SOP2      SOP2_ADDC_U32, 15, 15, IK(0)                   ; s_addc_u32 s15, s15, 0
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 1                     ; v_add_nc_u32_e32 v3, 0x800, v1
    dd          0x00000800
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 3, 4, 0                  ; global_load_dword v3, v3, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_AND_B32, 4, LIT, 3                        ; v_and_b32_e32 v4, 0x7fffffff, v3
    dd          0x7FFFFFFF
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x401f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x201f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x101f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x81f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x41f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    V_VOP2      VOP2_MUL_F32, 6, LIT, 4                        ; v_mul_f32_e32 v6, 0x3c010204, v4
    dd          0x3C010204
    V_VOP1      VOP1_CVT_F16_F32, 5, V(6)                      ; v_cvt_f16_f32_e32 v5, v6
    V_VOP1      VOP1_CVT_F32_F16, 6, V(5)                      ; v_cvt_f32_f16_e32 v6, v5
    V_VOPC      VOPC_LT_F32, IK(0), 6                          ; v_cmp_lt_f32_e32 vcc_lo, 0, v6
    V_VOP1      VOP1_RCP_F32, 7, V(6)                          ; v_rcp_f32_e32 v7, v6
    V_VOP2      VOP2_CNDMASK_B32, 7, IK(0), 7                  ; v_cndmask_b32_e32 v7, 0, v7, vcc_lo
    V_VOP2      VOP2_MUL_F32, 8, V(3), 7                       ; v_mul_f32_e32 v8, v3, v7
    V_VOP2      VOP2_MIN_F32, 8, LIT, 8                        ; v_min_f32_e32 v8, 0x42fe0000, v8
    dd          0x42FE0000
    V_VOP2      VOP2_MAX_F32, 8, LIT, 8                        ; v_max_f32_e32 v8, 0xc2fe0000, v8
    dd          0xC2FE0000
    V_VOP1      VOP1_RNDNE_F32, 8, V(8)                        ; v_rndne_f32_e32 v8, v8
    V_VOP1      VOP1_CVT_I32_F32, 8, V(8)                      ; v_cvt_i32_f32_e32 v8, v8
    G_STOREX    GLOBAL_STORE_BYTE, 0, 8, 14, 0                 ; global_store_byte v0, v8, s[14:15]
    V_VOP2      VOP2_AND_B32, 9, IK(31), 0                     ; v_and_b32_e32 v9, 31, v0
    V_VOPC      VOPC_EQ_U32, IK(0), 9                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v9
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 25, R_VCC_LO            ; s_and_saveexec_b32 s25, vcc_lo
    V_VOP2      VOP2_LSHRREV_B32, 9, IK(5), 0                  ; v_lshrrev_b32_e32 v9, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(1), 9                  ; v_lshlrev_b32_e32 v9, 1, v9
    G_STOREX    GLOBAL_STORE_SHORT, 9, 5, 28, 0                ; global_store_short v9, v5, s[28:29]
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 25                    ; s_mov_b32 exec_lo, s25
.go:
    G_LOADX     GLOBAL_LOAD_DWORD, 2, 1, 4, 0                  ; global_load_dword v2, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 6, 0                  ; global_load_dword v3, v1, s[6:7]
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
    DS_OP       DS_READ_B128, 12, 6, 0, 0, 0x10                ; ds_read_b128 v[12:15], v6 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 8, V(8), 9                       ; v_add_f32_e32 v8, v8, v9
    V_VOP2      VOP2_ADD_F32, 8, V(10), 8                      ; v_add_f32_e32 v8, v10, v8
    V_VOP2      VOP2_ADD_F32, 8, V(11), 8                      ; v_add_f32_e32 v8, v11, v8
    V_VOP2      VOP2_ADD_F32, 8, V(12), 8                      ; v_add_f32_e32 v8, v12, v8
    V_VOP2      VOP2_ADD_F32, 8, V(13), 8                      ; v_add_f32_e32 v8, v13, v8
    V_VOP2      VOP2_ADD_F32, 8, V(14), 8                      ; v_add_f32_e32 v8, v14, v8
    V_VOP2      VOP2_ADD_F32, 8, V(15), 8                      ; v_add_f32_e32 v8, v15, v8
    V_VOP2      VOP2_MUL_F32, 8, LIT, 8                        ; v_mul_f32_e32 v8, 0x3b800000, v8
    dd          0x3B800000
    V_VOP2      VOP2_ADD_F32, 8, 19, 8                         ; v_add_f32_e32 v8, s19, v8
    V_VOP1      VOP1_RSQ_F32, 8, V(8)                          ; v_rsq_f32_e32 v8, v8
    V_VOP2      VOP2_MUL_F32, 2, V(2), 8                       ; v_mul_f32_e32 v2, v2, v8
    V_VOP2      VOP2_MUL_F32, 2, V(2), 3                       ; v_mul_f32_e32 v2, v2, v3
    DS_OP       DS_WRITE_B32, 0, 1, 2, 0, 0x40                 ; ds_write_b32 v1, v2 offset:64
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_GT_U32, IK(64), 0                         ; v_cmp_gt_u32_e32 vcc_lo, 64, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .store                     ; s_cbranch_execz .Lstore
    V_VOP2      VOP2_XOR_B32, 9, LIT, 1                        ; v_xor_b32_e32 v9, 0x80, v1
    dd          0x00000080
    DS_OP       DS_READ_B32, 10, 9, 0, 0, 0x40                 ; ds_read_b32 v10, v9 offset:64
    V_VOP2      VOP2_AND_B32, 11, LIT, 1                       ; v_and_b32_e32 v11, 0x7c, v1
    dd          0x0000007C
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 11, 10, 64              ; global_load_dword v12, v11, s[10:11] offset:64
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 11, 10, 192             ; global_load_dword v13, v11, s[10:11] offset:192
    V_VOPC      VOPC_GT_U32, IK(32), 0                         ; v_cmp_gt_u32_e32 vcc_lo, 32, v0
    V_VOP3      VOP3_CNDMASK_B32, 14, 242, 243, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v14, 1.0, -1.0, vcc_lo
    S_WAITCNT   0, 7, 0                                        ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_MUL_F32, 10, V(10), 14                    ; v_mul_f32_e32 v10, v10, v14
    V_VOP2      VOP2_MUL_F32, 10, V(10), 13                    ; v_mul_f32_e32 v10, v10, v13
    V_VOP2      VOP2_FMAC_F32, 10, V(2), 12                    ; v_fmac_f32_e32 v10, v2, v12
    V_VOP1      VOP1_MOV_B32, 2, V(10)                         ; v_mov_b32_e32 v2, v10
.store:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 193                   ; s_mov_b32 exec_lo, -1
    S_SOPC      SOPC_CMP_LT_U32, 2, IK(16)                     ; s_cmp_lt_u32 s2, 16
    S_CBRANCH   SOPP_CBRANCH_SCC1, .q                          ; s_cbranch_scc1 .Lq
    V_VOP2      VOP2_AND_B32, 4, LIT, 2                        ; v_and_b32_e32 v4, 0x7fffffff, v2
    dd          0x7FFFFFFF
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x401f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x201f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x101f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x81f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x41f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 5                       ; v_max_f32_e32 v4, v4, v5
    V_VOP2      VOP2_MUL_F32, 6, LIT, 4                        ; v_mul_f32_e32 v6, 0x3c010204, v4
    dd          0x3C010204
    V_VOP1      VOP1_CVT_F16_F32, 5, V(6)                      ; v_cvt_f16_f32_e32 v5, v6
    V_VOP1      VOP1_CVT_F32_F16, 6, V(5)                      ; v_cvt_f32_f16_e32 v6, v5
    V_VOPC      VOPC_LT_F32, IK(0), 6                          ; v_cmp_lt_f32_e32 vcc_lo, 0, v6
    V_VOP1      VOP1_RCP_F32, 7, V(6)                          ; v_rcp_f32_e32 v7, v6
    V_VOP2      VOP2_CNDMASK_B32, 7, IK(0), 7                  ; v_cndmask_b32_e32 v7, 0, v7, vcc_lo
    V_VOP2      VOP2_MUL_F32, 8, V(2), 7                       ; v_mul_f32_e32 v8, v2, v7
    V_VOP2      VOP2_MIN_F32, 8, LIT, 8                        ; v_min_f32_e32 v8, 0x42fe0000, v8
    dd          0x42FE0000
    V_VOP2      VOP2_MAX_F32, 8, LIT, 8                        ; v_max_f32_e32 v8, 0xc2fe0000, v8
    dd          0xC2FE0000
    V_VOP1      VOP1_RNDNE_F32, 8, V(8)                        ; v_rndne_f32_e32 v8, v8
    V_VOP1      VOP1_CVT_I32_F32, 8, V(8)                      ; v_cvt_i32_f32_e32 v8, v8
    G_STOREX    GLOBAL_STORE_BYTE, 0, 8, 16, 0                 ; global_store_byte v0, v8, s[16:17]
    V_VOP2      VOP2_AND_B32, 9, IK(31), 0                     ; v_and_b32_e32 v9, 31, v0
    V_VOPC      VOPC_EQ_U32, IK(0), 9                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v9
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 25, R_VCC_LO            ; s_and_saveexec_b32 s25, vcc_lo
    V_VOP2      VOP2_LSHRREV_B32, 9, IK(5), 0                  ; v_lshrrev_b32_e32 v9, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(1), 9                  ; v_lshlrev_b32_e32 v9, 1, v9
    G_STOREX    GLOBAL_STORE_SHORT, 9, 5, 26, 0                ; global_store_short v9, v5, s[26:27]
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 25                    ; s_mov_b32 exec_lo, s25
    S_ENDPGM                                                   ; s_endpgm
.q:
    G_STOREX    GLOBAL_STORE_DWORD, 1, 2, 16, 0                ; global_store_dword v1, v2, s[16:17]
    S_ENDPGM                                                   ; s_endpgm
amd_qsaprep_code_end:
    S_CODE_END_PAD
amd_qsaprep_end:
%define AMD_QSAPREP_SIZE (amd_qsaprep_end - amd_qsaprep_kd)
