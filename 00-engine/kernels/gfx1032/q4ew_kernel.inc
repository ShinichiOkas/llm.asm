; q4ew_kernel.inc - RDNA2 (gfx1032).
;   Qwen4 element-wise ops, one work-item per element i < n, workgroup 256.
;   kernarg +0 a, +8 b, +16 c, +24 out, +32 u32 n, +36 u32 mode, +40 f32 s, +48 d, +56 u32* pos
;   mode 0 SILU    out[i] = silu(s * a[i])
;   mode 1 HCMIX   out[i] = s * sum_t a[t*n+i] * sigmoid(b[t*n+i]), t < 4
;   mode 2 HCCOMB  out[t*n+i] += 2 * sigmoid(s * c[t]) * a[i], t < 4
;   mode 3 SWIGLU8 out[i] = silu(a[(i>>9)*1024 + (i&511)]) * a[(i>>9)*1024 + 512 + (i&511)]
;   mode 4 MOECOMB out[i] = sum_k c[k] * a[k*n+i] + c[8] * b[i] (+ d[i] if d), k < 8
;   mode 5 BCAST4  out[t*n+i] = a[i], t < 4
;   mode 6 GDNCONV x = a[i], st = b[3][n], w = c[i][4]: out[i] = silu(w.(st0,st1,st2,x)); st shifts
;   mode 7 PLECONV x = a[i], ring b[9][n], w = c[i][4], gated = d: taps at pos-9, -6, -3, 0;
;                  ring[pos%9] = x; out[i] += d[i] + silu(conv)
;   mode 8 ZERO    out[i] = 0
;   mode 9 ADDSG   out[i] = a[i] + c[8] * b[i]   (CPU routed experts + gated shared expert)
; Generated from q4ew_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_q4ew_kd, amd_q4ew_code, 64, 0, RSRC1_GFX10(24), RSRC2_KARG_TGIDX
amd_q4ew_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX4, 16, 0, 0x30                 ; s_load_dwordx4 s[16:19], s[0:1], 0x30
    S_SOP2      SOP2_LSHL_B32, 20, 2, IK(8)                    ; s_lshl_b32 s20, s2, 8
    V_VOP2      VOP2_ADD_NC_U32, 1, 20, 0                      ; v_add_nc_u32_e32 v1, s20, v0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_GT_U32, 12, 1                             ; v_cmp_gt_u32_e32 vcc_lo, s12, v1
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 21, R_VCC_LO            ; s_and_saveexec_b32 s21, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .end                       ; s_cbranch_execz .Lend
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 1                  ; v_lshlrev_b32_e32 v2, 2, v1
    S_SOP2      SOP2_LSHL_B32, 22, 12, IK(2)                   ; s_lshl_b32 s22, s12, 2
    S_SOP1      SOP1_MOV_B32, 23, LIT                          ; s_mov_b32 s23, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(0)                     ; s_cmp_eq_u32 s13, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .silu                       ; s_cbranch_scc1 .Lsilu
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(1)                     ; s_cmp_eq_u32 s13, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .hcmix                      ; s_cbranch_scc1 .Lhcmix
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(2)                     ; s_cmp_eq_u32 s13, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .hccomb                     ; s_cbranch_scc1 .Lhccomb
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(3)                     ; s_cmp_eq_u32 s13, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .swiglu                     ; s_cbranch_scc1 .Lswiglu
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(4)                     ; s_cmp_eq_u32 s13, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .moecomb                    ; s_cbranch_scc1 .Lmoecomb
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(5)                     ; s_cmp_eq_u32 s13, 5
    S_CBRANCH   SOPP_CBRANCH_SCC1, .bcast                      ; s_cbranch_scc1 .Lbcast
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(6)                     ; s_cmp_eq_u32 s13, 6
    S_CBRANCH   SOPP_CBRANCH_SCC1, .gdnconv                    ; s_cbranch_scc1 .Lgdnconv
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(7)                     ; s_cmp_eq_u32 s13, 7
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pleconv                    ; s_cbranch_scc1 .Lpleconv
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(8)                     ; s_cmp_eq_u32 s13, 8
    S_CBRANCH   SOPP_CBRANCH_SCC1, .zero                       ; s_cbranch_scc1 .Lzero
    S_SOPC      SOPC_CMP_EQ_U32, 13, IK(9)                     ; s_cmp_eq_u32 s13, 9
    S_CBRANCH   SOPP_CBRANCH_SCC1, .addsg                      ; s_cbranch_scc1 .Laddsg
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.addsg:
    S_LOAD      SMEM_LOAD_DWORD, 32, 8, 0x20                   ; s_load_dword s32, s[8:9], 0x20
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 6, 0                  ; global_load_dword v3, v2, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 2, 4, 0                  ; global_load_dword v4, v2, s[4:5]
    S_WAITCNT   0, 7, 0                                        ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 4, 32, 3                        ; v_fmac_f32_e32 v4, s32, v3
    G_STOREX    GLOBAL_STORE_DWORD, 2, 4, 10, 0                ; global_store_dword v2, v4, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.zero:
    V_VOP1      VOP1_MOV_B32, 3, IK(0)                         ; v_mov_b32_e32 v3, 0
    G_STOREX    GLOBAL_STORE_DWORD, 2, 3, 10, 0                ; global_store_dword v2, v3, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.silu:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                  ; global_load_dword v3, v2, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 3, 14, 3                         ; v_mul_f32_e32 v3, s14, v3
    V_VOP2      VOP2_MUL_F32, 4, 23, 3                         ; v_mul_f32_e32 v4, s23, v3
    V_VOP1      VOP1_EXP_F32, 4, V(4)                          ; v_exp_f32_e32 v4, v4
    V_VOP2      VOP2_ADD_F32, 4, 242, 4                        ; v_add_f32_e32 v4, 1.0, v4
    V_VOP1      VOP1_RCP_F32, 4, V(4)                          ; v_rcp_f32_e32 v4, v4
    V_VOP2      VOP2_MUL_F32, 3, V(3), 4                       ; v_mul_f32_e32 v3, v3, v4
    G_STOREX    GLOBAL_STORE_DWORD, 2, 3, 10, 0                ; global_store_dword v2, v3, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.hcmix:
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 2                      ; v_add_nc_u32_e32 v6, s22, v2
    V_VOP2      VOP2_ADD_NC_U32, 7, 22, 6                      ; v_add_nc_u32_e32 v7, s22, v6
    V_VOP2      VOP2_ADD_NC_U32, 8, 22, 7                      ; v_add_nc_u32_e32 v8, s22, v7
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 2, 4, 0                 ; global_load_dword v10, v2, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 6, 4, 0                 ; global_load_dword v11, v6, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 7, 4, 0                 ; global_load_dword v12, v7, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 8, 4, 0                 ; global_load_dword v13, v8, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 14, 2, 6, 0                 ; global_load_dword v14, v2, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 15, 6, 6, 0                 ; global_load_dword v15, v6, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 16, 7, 6, 0                 ; global_load_dword v16, v7, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 17, 8, 6, 0                 ; global_load_dword v17, v8, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 14, 23, 14                       ; v_mul_f32_e32 v14, s23, v14
    V_VOP1      VOP1_EXP_F32, 14, V(14)                        ; v_exp_f32_e32 v14, v14
    V_VOP2      VOP2_ADD_F32, 14, 242, 14                      ; v_add_f32_e32 v14, 1.0, v14
    V_VOP1      VOP1_RCP_F32, 14, V(14)                        ; v_rcp_f32_e32 v14, v14
    V_VOP2      VOP2_MUL_F32, 15, 23, 15                       ; v_mul_f32_e32 v15, s23, v15
    V_VOP1      VOP1_EXP_F32, 15, V(15)                        ; v_exp_f32_e32 v15, v15
    V_VOP2      VOP2_ADD_F32, 15, 242, 15                      ; v_add_f32_e32 v15, 1.0, v15
    V_VOP1      VOP1_RCP_F32, 15, V(15)                        ; v_rcp_f32_e32 v15, v15
    V_VOP2      VOP2_MUL_F32, 16, 23, 16                       ; v_mul_f32_e32 v16, s23, v16
    V_VOP1      VOP1_EXP_F32, 16, V(16)                        ; v_exp_f32_e32 v16, v16
    V_VOP2      VOP2_ADD_F32, 16, 242, 16                      ; v_add_f32_e32 v16, 1.0, v16
    V_VOP1      VOP1_RCP_F32, 16, V(16)                        ; v_rcp_f32_e32 v16, v16
    V_VOP2      VOP2_MUL_F32, 17, 23, 17                       ; v_mul_f32_e32 v17, s23, v17
    V_VOP1      VOP1_EXP_F32, 17, V(17)                        ; v_exp_f32_e32 v17, v17
    V_VOP2      VOP2_ADD_F32, 17, 242, 17                      ; v_add_f32_e32 v17, 1.0, v17
    V_VOP1      VOP1_RCP_F32, 17, V(17)                        ; v_rcp_f32_e32 v17, v17
    V_VOP2      VOP2_MUL_F32, 5, V(10), 14                     ; v_mul_f32_e32 v5, v10, v14
    V_VOP2      VOP2_FMAC_F32, 5, V(11), 15                    ; v_fmac_f32_e32 v5, v11, v15
    V_VOP2      VOP2_FMAC_F32, 5, V(12), 16                    ; v_fmac_f32_e32 v5, v12, v16
    V_VOP2      VOP2_FMAC_F32, 5, V(13), 17                    ; v_fmac_f32_e32 v5, v13, v17
    V_VOP2      VOP2_MUL_F32, 5, 14, 5                         ; v_mul_f32_e32 v5, s14, v5
    G_STOREX    GLOBAL_STORE_DWORD, 2, 5, 10, 0                ; global_store_dword v2, v5, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.hccomb:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                  ; global_load_dword v3, v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 2                      ; v_add_nc_u32_e32 v6, s22, v2
    V_VOP2      VOP2_ADD_NC_U32, 7, 22, 6                      ; v_add_nc_u32_e32 v7, s22, v6
    V_VOP2      VOP2_ADD_NC_U32, 8, 22, 7                      ; v_add_nc_u32_e32 v8, s22, v7
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 2, 10, 0                ; global_load_dword v10, v2, s[10:11]
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 6, 10, 0                ; global_load_dword v11, v6, s[10:11]
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 7, 10, 0                ; global_load_dword v12, v7, s[10:11]
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 8, 10, 0                ; global_load_dword v13, v8, s[10:11]
    S_LOAD      SMEM_LOAD_DWORDX4, 24, 8, 0x0                  ; s_load_dwordx4 s[24:27], s[8:9], 0x0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_MUL_F32, 14, 24, 14, IK(0), 0x0, 0x0      ; v_mul_f32_e64 v14, s24, s14
    V_VOP2      VOP2_MUL_F32, 14, 23, 14                       ; v_mul_f32_e32 v14, s23, v14
    V_VOP1      VOP1_EXP_F32, 14, V(14)                        ; v_exp_f32_e32 v14, v14
    V_VOP2      VOP2_ADD_F32, 14, 242, 14                      ; v_add_f32_e32 v14, 1.0, v14
    V_VOP1      VOP1_RCP_F32, 14, V(14)                        ; v_rcp_f32_e32 v14, v14
    V_VOP2      VOP2_ADD_F32, 14, V(14), 14                    ; v_add_f32_e32 v14, v14, v14
    V_VOP3      VOP3_MUL_F32, 15, 25, 14, IK(0), 0x0, 0x0      ; v_mul_f32_e64 v15, s25, s14
    V_VOP2      VOP2_MUL_F32, 15, 23, 15                       ; v_mul_f32_e32 v15, s23, v15
    V_VOP1      VOP1_EXP_F32, 15, V(15)                        ; v_exp_f32_e32 v15, v15
    V_VOP2      VOP2_ADD_F32, 15, 242, 15                      ; v_add_f32_e32 v15, 1.0, v15
    V_VOP1      VOP1_RCP_F32, 15, V(15)                        ; v_rcp_f32_e32 v15, v15
    V_VOP2      VOP2_ADD_F32, 15, V(15), 15                    ; v_add_f32_e32 v15, v15, v15
    V_VOP3      VOP3_MUL_F32, 16, 26, 14, IK(0), 0x0, 0x0      ; v_mul_f32_e64 v16, s26, s14
    V_VOP2      VOP2_MUL_F32, 16, 23, 16                       ; v_mul_f32_e32 v16, s23, v16
    V_VOP1      VOP1_EXP_F32, 16, V(16)                        ; v_exp_f32_e32 v16, v16
    V_VOP2      VOP2_ADD_F32, 16, 242, 16                      ; v_add_f32_e32 v16, 1.0, v16
    V_VOP1      VOP1_RCP_F32, 16, V(16)                        ; v_rcp_f32_e32 v16, v16
    V_VOP2      VOP2_ADD_F32, 16, V(16), 16                    ; v_add_f32_e32 v16, v16, v16
    V_VOP3      VOP3_MUL_F32, 17, 27, 14, IK(0), 0x0, 0x0      ; v_mul_f32_e64 v17, s27, s14
    V_VOP2      VOP2_MUL_F32, 17, 23, 17                       ; v_mul_f32_e32 v17, s23, v17
    V_VOP1      VOP1_EXP_F32, 17, V(17)                        ; v_exp_f32_e32 v17, v17
    V_VOP2      VOP2_ADD_F32, 17, 242, 17                      ; v_add_f32_e32 v17, 1.0, v17
    V_VOP1      VOP1_RCP_F32, 17, V(17)                        ; v_rcp_f32_e32 v17, v17
    V_VOP2      VOP2_ADD_F32, 17, V(17), 17                    ; v_add_f32_e32 v17, v17, v17
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 10, V(14), 3                    ; v_fmac_f32_e32 v10, v14, v3
    G_STOREX    GLOBAL_STORE_DWORD, 2, 10, 10, 0               ; global_store_dword v2, v10, s[10:11]
    V_VOP2      VOP2_FMAC_F32, 11, V(15), 3                    ; v_fmac_f32_e32 v11, v15, v3
    G_STOREX    GLOBAL_STORE_DWORD, 6, 11, 10, 0               ; global_store_dword v6, v11, s[10:11]
    V_VOP2      VOP2_FMAC_F32, 12, V(16), 3                    ; v_fmac_f32_e32 v12, v16, v3
    G_STOREX    GLOBAL_STORE_DWORD, 7, 12, 10, 0               ; global_store_dword v7, v12, s[10:11]
    V_VOP2      VOP2_FMAC_F32, 13, V(17), 3                    ; v_fmac_f32_e32 v13, v17, v3
    G_STOREX    GLOBAL_STORE_DWORD, 8, 13, 10, 0               ; global_store_dword v8, v13, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.swiglu:
    V_VOP2      VOP2_LSHRREV_B32, 3, IK(9), 1                  ; v_lshrrev_b32_e32 v3, 9, v1
    V_VOP2      VOP2_AND_B32, 4, LIT, 1                        ; v_and_b32_e32 v4, 0x1ff, v1
    dd          0x000001FF
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(10), 3                 ; v_lshlrev_b32_e32 v3, 10, v3
    V_VOP2      VOP2_ADD_NC_U32, 3, V(3), 4                    ; v_add_nc_u32_e32 v3, v3, v4
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(2), 3                  ; v_lshlrev_b32_e32 v3, 2, v3
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 3, 4, 0                  ; global_load_dword v4, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 7, LIT, 3                     ; v_add_nc_u32_e32 v7, 0x800, v3
    dd          0x00000800
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 7, 4, 0                  ; global_load_dword v5, v7, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 6, 23, 4                         ; v_mul_f32_e32 v6, s23, v4
    V_VOP1      VOP1_EXP_F32, 6, V(6)                          ; v_exp_f32_e32 v6, v6
    V_VOP2      VOP2_ADD_F32, 6, 242, 6                        ; v_add_f32_e32 v6, 1.0, v6
    V_VOP1      VOP1_RCP_F32, 6, V(6)                          ; v_rcp_f32_e32 v6, v6
    V_VOP2      VOP2_MUL_F32, 4, V(4), 6                       ; v_mul_f32_e32 v4, v4, v6
    V_VOP2      VOP2_MUL_F32, 4, V(4), 5                       ; v_mul_f32_e32 v4, v4, v5
    G_STOREX    GLOBAL_STORE_DWORD, 2, 4, 10, 0                ; global_store_dword v2, v4, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.moecomb:
    S_LOAD      SMEM_LOAD_DWORDX8, 24, 8, 0x0                  ; s_load_dwordx8 s[24:31], s[8:9], 0x0
    S_LOAD      SMEM_LOAD_DWORD, 32, 8, 0x20                   ; s_load_dword s32, s[8:9], 0x20
    V_VOP1      VOP1_MOV_B32, 15, IK(0)                        ; v_mov_b32_e32 v15, 0
    S_SOPC      SOPC_CMP_EQ_U64, 16, IK(0)                     ; s_cmp_eq_u64 s[16:17], 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .mc_load8                   ; s_cbranch_scc1 .Lmc_load8
    S_SOP2      SOP2_ADD_U32, 34, 16, LIT                      ; s_add_u32 s34, s16, 0x2000
    dd          0x00002000
    S_SOP2      SOP2_ADDC_U32, 35, 17, IK(0)                   ; s_addc_u32 s35, s17, 0
    V_VOP1      VOP1_MOV_B32, 16, IK(0)                        ; v_mov_b32_e32 v16, 0
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 15, 16, 34, 0               ; global_load_dword v15, v16, s[34:35] glc
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 33, V(15)              ; v_readfirstlane_b32 s33, v15
    S_SOPC      SOPC_CMP_EQ_U32, 33, IK(0)                     ; s_cmp_eq_u32 s33, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .mc_zero_d                  ; s_cbranch_scc1 .Lmc_zero_d
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 15, 2, 16, 0                ; global_load_dword v15, v2, s[16:17] glc
    S_CBRANCH   SOPP_BRANCH, .mc_load8                         ; s_branch .Lmc_load8
.mc_zero_d:
    V_VOP1      VOP1_MOV_B32, 15, IK(0)                        ; v_mov_b32_e32 v15, 0
.mc_load8:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 6, 0                  ; global_load_dword v3, v2, s[6:7]
    V_VOP1      VOP1_MOV_B32, 6, V(2)                          ; v_mov_b32_e32 v6, v2
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 6, 4, 0                  ; global_load_dword v7, v6, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 6, 4, 0                  ; global_load_dword v8, v6, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_LOADX     GLOBAL_LOAD_DWORD, 9, 6, 4, 0                  ; global_load_dword v9, v6, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 6, 4, 0                 ; global_load_dword v10, v6, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 6, 4, 0                 ; global_load_dword v11, v6, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 6, 4, 0                 ; global_load_dword v12, v6, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 6, 4, 0                 ; global_load_dword v13, v6, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_LOADX     GLOBAL_LOAD_DWORD, 14, 6, 4, 0                 ; global_load_dword v14, v6, s[4:5]
    S_WAITCNT   0, 7, 0                                        ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_MUL_F32, 5, 32, 3                         ; v_mul_f32_e32 v5, s32, v3
    V_VOP2      VOP2_FMAC_F32, 5, 24, 7                        ; v_fmac_f32_e32 v5, s24, v7
    V_VOP2      VOP2_FMAC_F32, 5, 25, 8                        ; v_fmac_f32_e32 v5, s25, v8
    V_VOP2      VOP2_FMAC_F32, 5, 26, 9                        ; v_fmac_f32_e32 v5, s26, v9
    V_VOP2      VOP2_FMAC_F32, 5, 27, 10                       ; v_fmac_f32_e32 v5, s27, v10
    V_VOP2      VOP2_FMAC_F32, 5, 28, 11                       ; v_fmac_f32_e32 v5, s28, v11
    V_VOP2      VOP2_FMAC_F32, 5, 29, 12                       ; v_fmac_f32_e32 v5, s29, v12
    V_VOP2      VOP2_FMAC_F32, 5, 30, 13                       ; v_fmac_f32_e32 v5, s30, v13
    V_VOP2      VOP2_FMAC_F32, 5, 31, 14                       ; v_fmac_f32_e32 v5, s31, v14
    V_VOP2      VOP2_ADD_F32, 5, V(5), 15                      ; v_add_f32_e32 v5, v5, v15
    G_STOREX    GLOBAL_STORE_DWORD, 2, 5, 10, 0                ; global_store_dword v2, v5, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.bcast:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                  ; global_load_dword v3, v2, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 6, V(2)                          ; v_mov_b32_e32 v6, v2
    G_STOREX    GLOBAL_STORE_DWORD, 6, 3, 10, 0                ; global_store_dword v6, v3, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_STOREX    GLOBAL_STORE_DWORD, 6, 3, 10, 0                ; global_store_dword v6, v3, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_STOREX    GLOBAL_STORE_DWORD, 6, 3, 10, 0                ; global_store_dword v6, v3, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 6, 22, 6                      ; v_add_nc_u32_e32 v6, s22, v6
    G_STOREX    GLOBAL_STORE_DWORD, 6, 3, 10, 0                ; global_store_dword v6, v3, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.gdnconv:
    V_VOP2      VOP2_LSHLREV_B32, 7, IK(4), 1                  ; v_lshlrev_b32_e32 v7, 4, v1
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 7, 8, 0                ; global_load_dwordx4 v[8:11], v7, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                  ; global_load_dword v3, v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 12, 22, 2                     ; v_add_nc_u32_e32 v12, s22, v2
    V_VOP2      VOP2_ADD_NC_U32, 13, 22, 12                    ; v_add_nc_u32_e32 v13, s22, v12
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 2, 6, 0                  ; global_load_dword v4, v2, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 12, 6, 0                 ; global_load_dword v5, v12, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 13, 6, 0                 ; global_load_dword v6, v13, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 14, V(8), 4                      ; v_mul_f32_e32 v14, v8, v4
    V_VOP2      VOP2_FMAC_F32, 14, V(9), 5                     ; v_fmac_f32_e32 v14, v9, v5
    V_VOP2      VOP2_FMAC_F32, 14, V(10), 6                    ; v_fmac_f32_e32 v14, v10, v6
    V_VOP2      VOP2_FMAC_F32, 14, V(11), 3                    ; v_fmac_f32_e32 v14, v11, v3
    G_STOREX    GLOBAL_STORE_DWORD, 2, 5, 6, 0                 ; global_store_dword v2, v5, s[6:7]
    G_STOREX    GLOBAL_STORE_DWORD, 12, 6, 6, 0                ; global_store_dword v12, v6, s[6:7]
    G_STOREX    GLOBAL_STORE_DWORD, 13, 3, 6, 0                ; global_store_dword v13, v3, s[6:7]
    V_VOP2      VOP2_MUL_F32, 15, 23, 14                       ; v_mul_f32_e32 v15, s23, v14
    V_VOP1      VOP1_EXP_F32, 15, V(15)                        ; v_exp_f32_e32 v15, v15
    V_VOP2      VOP2_ADD_F32, 15, 242, 15                      ; v_add_f32_e32 v15, 1.0, v15
    V_VOP1      VOP1_RCP_F32, 15, V(15)                        ; v_rcp_f32_e32 v15, v15
    V_VOP2      VOP2_MUL_F32, 14, V(14), 15                    ; v_mul_f32_e32 v14, v14, v15
    G_STOREX    GLOBAL_STORE_DWORD, 2, 14, 10, 0               ; global_store_dword v2, v14, s[10:11]
    S_CBRANCH   SOPP_BRANCH, .end                              ; s_branch .Lend
.pleconv:
    S_LOAD      SMEM_LOAD_DWORD, 24, 18, 0x0                   ; s_load_dword s24, s[18:19], 0x0
    V_VOP2      VOP2_LSHLREV_B32, 7, IK(4), 1                  ; v_lshlrev_b32_e32 v7, 4, v1
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 7, 8, 0                ; global_load_dwordx4 v[8:11], v7, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                  ; global_load_dword v3, v2, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 2, 16, 0                ; global_load_dword v12, v2, s[16:17]
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 2, 10, 0                ; global_load_dword v13, v2, s[10:11]
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_MUL_HI_U32, 25, 24, LIT                   ; s_mul_hi_u32 s25, s24, 0x38e38e39
    dd          0x38E38E39
    S_SOP2      SOP2_LSHR_B32, 25, 25, IK(1)                   ; s_lshr_b32 s25, s25, 1
    S_SOP2      SOP2_MUL_I32, 25, 25, IK(9)                    ; s_mul_i32 s25, s25, 9
    S_SOP2      SOP2_SUB_U32, 25, 24, 25                       ; s_sub_u32 s25, s24, s25
    S_SOP2      SOP2_ADD_U32, 26, 25, IK(3)                    ; s_add_u32 s26, s25, 3
    S_SOPC      SOPC_CMP_GE_U32, 26, IK(9)                     ; s_cmp_ge_u32 s26, 9
    S_SOP2      SOP2_CSELECT_B32, 27, IK(9), IK(0)             ; s_cselect_b32 s27, 9, 0
    S_SOP2      SOP2_SUB_U32, 26, 26, 27                       ; s_sub_u32 s26, s26, s27
    S_SOP2      SOP2_ADD_U32, 27, 25, IK(6)                    ; s_add_u32 s27, s25, 6
    S_SOPC      SOPC_CMP_GE_U32, 27, IK(9)                     ; s_cmp_ge_u32 s27, 9
    S_SOP2      SOP2_CSELECT_B32, 28, IK(9), IK(0)             ; s_cselect_b32 s28, 9, 0
    S_SOP2      SOP2_SUB_U32, 27, 27, 28                       ; s_sub_u32 s27, s27, s28
    S_SOP2      SOP2_MUL_I32, 25, 25, 22                       ; s_mul_i32 s25, s25, s22
    S_SOP2      SOP2_MUL_I32, 26, 26, 22                       ; s_mul_i32 s26, s26, s22
    S_SOP2      SOP2_MUL_I32, 27, 27, 22                       ; s_mul_i32 s27, s27, s22
    V_VOP2      VOP2_ADD_NC_U32, 14, 25, 2                     ; v_add_nc_u32_e32 v14, s25, v2
    V_VOP2      VOP2_ADD_NC_U32, 15, 26, 2                     ; v_add_nc_u32_e32 v15, s26, v2
    V_VOP2      VOP2_ADD_NC_U32, 16, 27, 2                     ; v_add_nc_u32_e32 v16, s27, v2
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 14, 6, 0                 ; global_load_dword v4, v14, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 15, 6, 0                 ; global_load_dword v5, v15, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 16, 6, 0                 ; global_load_dword v6, v16, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 17, V(8), 4                      ; v_mul_f32_e32 v17, v8, v4
    V_VOP2      VOP2_FMAC_F32, 17, V(9), 5                     ; v_fmac_f32_e32 v17, v9, v5
    V_VOP2      VOP2_FMAC_F32, 17, V(10), 6                    ; v_fmac_f32_e32 v17, v10, v6
    V_VOP2      VOP2_FMAC_F32, 17, V(11), 3                    ; v_fmac_f32_e32 v17, v11, v3
    G_STOREX    GLOBAL_STORE_DWORD, 14, 3, 6, 0                ; global_store_dword v14, v3, s[6:7]
    V_VOP2      VOP2_MUL_F32, 18, 23, 17                       ; v_mul_f32_e32 v18, s23, v17
    V_VOP1      VOP1_EXP_F32, 18, V(18)                        ; v_exp_f32_e32 v18, v18
    V_VOP2      VOP2_ADD_F32, 18, 242, 18                      ; v_add_f32_e32 v18, 1.0, v18
    V_VOP1      VOP1_RCP_F32, 18, V(18)                        ; v_rcp_f32_e32 v18, v18
    V_VOP2      VOP2_MUL_F32, 17, V(17), 18                    ; v_mul_f32_e32 v17, v17, v18
    V_VOP2      VOP2_ADD_F32, 13, V(13), 12                    ; v_add_f32_e32 v13, v13, v12
    V_VOP2      VOP2_ADD_F32, 13, V(13), 17                    ; v_add_f32_e32 v13, v13, v17
    G_STOREX    GLOBAL_STORE_DWORD, 2, 13, 10, 0               ; global_store_dword v2, v13, s[10:11]
.end:
    S_ENDPGM                                                   ; s_endpgm
amd_q4ew_code_end:
    S_CODE_END_PAD
amd_q4ew_end:
%define AMD_Q4EW_SIZE (amd_q4ew_end - amd_q4ew_kd)
