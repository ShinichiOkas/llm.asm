; rmsrows_kernel.inc - RDNA2 (gfx1032).
;   RMSNorm of one row per 128-thread workgroup: out = x * rsqrt(mean(x^2) + eps) * w
;   (* sigmoid(z) when flags & 1). Row r = workgroup id; n % 128 == 0.
;   kernarg +0 x, +8 w, +16 out, +24 z, +32 u32 n, +36 f32 eps, +40 u32 x_stride,
;           +44 u32 w_stride, +48 u32 out_stride, +52 u32 z_stride, +56 u32 flags (strides in floats)
;   flags & 2 (n = 2048, no gate): first x[r] += 2 sigmoid(s * c[r]) * a, stored back (the
;           hyper-connection combine, as q4ew HCCOMB); then +24 a [n], +48 c [rows],
;           +60 f32 s, and out_stride = x_stride
; Generated from rmsrows_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_rmsrows_kd, amd_rmsrows_code, 64, 16, RSRC1_GFX10(44), RSRC2_KARG_TGIDX
amd_rmsrows_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX8, 12, 0, 0x20                 ; s_load_dwordx8 s[12:19], s[0:1], 0x20
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOPC      SOPC_BITCMP1_B32, 18, IK(1)                    ; s_bitcmp1_b32 s18, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .nof2                       ; s_cbranch_scc0 .Lnof2
    S_SOP1      SOP1_MOV_B64, 28, 16                           ; s_mov_b64 s[28:29], s[16:17]
    S_SOP1      SOP1_MOV_B32, 16, 14                           ; s_mov_b32 s16, s14
    S_SOP1      SOP1_MOV_B32, 17, IK(0)                        ; s_mov_b32 s17, 0
.nof2:
    S_SOP2      SOP2_MUL_I32, 20, 2, 14                        ; s_mul_i32 s20, s2, s14
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(2)                   ; s_lshl_b32 s20, s20, 2
    S_SOP2      SOP2_ADD_U32, 4, 4, 20                         ; s_add_u32 s4, s4, s20
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_MUL_I32, 20, 2, 15                        ; s_mul_i32 s20, s2, s15
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(2)                   ; s_lshl_b32 s20, s20, 2
    S_SOP2      SOP2_ADD_U32, 6, 6, 20                         ; s_add_u32 s6, s6, s20
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_MUL_I32, 20, 2, 16                        ; s_mul_i32 s20, s2, s16
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(2)                   ; s_lshl_b32 s20, s20, 2
    S_SOP2      SOP2_ADD_U32, 8, 8, 20                         ; s_add_u32 s8, s8, s20
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_MUL_I32, 20, 2, 17                        ; s_mul_i32 s20, s2, s17
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(2)                   ; s_lshl_b32 s20, s20, 2
    S_SOP2      SOP2_ADD_U32, 10, 10, 20                       ; s_add_u32 s10, s10, s20
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                   ; s_addc_u32 s11, s11, 0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOP2      SOP2_LSHR_B32, 21, 12, IK(7)                   ; s_lshr_b32 s21, s12, 7
    S_SOP1      SOP1_MOV_B32, 22, 21                           ; s_mov_b32 s22, s21
    S_SOP2      SOP2_AND_B32, 24, 21, IK(3)                    ; s_and_b32 s24, s21, 3
    S_SOPC      SOPC_BITCMP1_B32, 18, IK(1)                    ; s_bitcmp1_b32 s18, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pre                        ; s_cbranch_scc1 .Lpre
    S_SOPC      SOPC_CMP_EQ_U32, 24, IK(0)                     ; s_cmp_eq_u32 s24, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sq                         ; s_cbranch_scc0 .Lsq
.sq4:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 1, 4, 512                ; global_load_dword v6, v1, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 1, 4, 1024               ; global_load_dword v7, v1, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 1, 4, 1536               ; global_load_dword v8, v1, s[4:5] offset:1536
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 2, V(3), 3                      ; v_fmac_f32_e32 v2, v3, v3
    V_VOP2      VOP2_FMAC_F32, 2, V(6), 6                      ; v_fmac_f32_e32 v2, v6, v6
    V_VOP2      VOP2_FMAC_F32, 2, V(7), 7                      ; v_fmac_f32_e32 v2, v7, v7
    V_VOP2      VOP2_FMAC_F32, 2, V(8), 8                      ; v_fmac_f32_e32 v2, v8, v8
    V_VOP2      VOP2_ADD_NC_U32, 1, LIT, 1                     ; v_add_nc_u32_e32 v1, 0x800, v1
    dd          0x00000800
    S_SOP2      SOP2_SUB_U32, 22, 22, IK(4)                    ; s_sub_u32 s22, s22, 4
    S_SOPC      SOPC_CMP_LG_U32, 22, IK(0)                     ; s_cmp_lg_u32 s22, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sq4                        ; s_cbranch_scc1 .Lsq4
    S_CBRANCH   SOPP_BRANCH, .sqdone                           ; s_branch .Lsqdone
.sq:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 2, V(3), 3                      ; v_fmac_f32_e32 v2, v3, v3
    V_VOP2      VOP2_ADD_NC_U32, 1, LIT, 1                     ; v_add_nc_u32_e32 v1, 0x200, v1
    dd          0x00000200
    S_SOP2      SOP2_SUB_U32, 22, 22, IK(1)                    ; s_sub_u32 s22, s22, 1
    S_SOPC      SOPC_CMP_LG_U32, 22, IK(0)                     ; s_cmp_lg_u32 s22, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sq                         ; s_cbranch_scc1 .Lsq
.sqdone:
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x401f             ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x201f             ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x101f             ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x81f              ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x41f              ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    V_VOP2      VOP2_LSHRREV_B32, 4, IK(5), 0                  ; v_lshrrev_b32_e32 v4, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 4                  ; v_lshlrev_b32_e32 v4, 2, v4
    DS_OP       DS_WRITE_B32, 0, 4, 2, 0, 0x0                  ; ds_write_b32 v4, v2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                         ; v_mov_b32_e32 v4, 0
    DS_OP       DS_READ_B128, 5, 4, 0, 0, 0x0                  ; ds_read_b128 v[5:8], v4
    V_VOP1      VOP1_CVT_F32_U32, 9, 12                        ; v_cvt_f32_u32_e32 v9, s12
    V_VOP1      VOP1_RCP_F32, 9, V(9)                          ; v_rcp_f32_e32 v9, v9
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 5, V(5), 6                       ; v_add_f32_e32 v5, v5, v6
    V_VOP2      VOP2_ADD_F32, 5, V(7), 5                       ; v_add_f32_e32 v5, v7, v5
    V_VOP2      VOP2_ADD_F32, 5, V(8), 5                       ; v_add_f32_e32 v5, v8, v5
    V_VOP2      VOP2_MUL_F32, 5, V(5), 9                       ; v_mul_f32_e32 v5, v5, v9
    V_VOP2      VOP2_ADD_F32, 5, 13, 5                         ; v_add_f32_e32 v5, s13, v5
    V_VOP1      VOP1_RSQ_F32, 5, V(5)                          ; v_rsq_f32_e32 v5, v5
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    S_SOP1      SOP1_MOV_B32, 22, 21                           ; s_mov_b32 s22, s21
    S_SOP1      SOP1_MOV_B32, 23, LIT                          ; s_mov_b32 s23, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_SOPC      SOPC_BITCMP1_B32, 18, IK(1)                    ; s_bitcmp1_b32 s18, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .post                       ; s_cbranch_scc1 .Lpost
    S_SOPC      SOPC_BITCMP1_B32, 18, IK(0)                    ; s_bitcmp1_b32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .out                        ; s_cbranch_scc1 .Lout
    S_SOPC      SOPC_CMP_EQ_U32, 24, IK(0)                     ; s_cmp_eq_u32 s24, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .out                        ; s_cbranch_scc0 .Lout
.out4:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 1, 4, 512                ; global_load_dword v4, v1, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 1, 4, 1024               ; global_load_dword v7, v1, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 1, 4, 1536               ; global_load_dword v8, v1, s[4:5] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 1, 6, 0                  ; global_load_dword v6, v1, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 9, 1, 6, 512                ; global_load_dword v9, v1, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 1, 6, 1024              ; global_load_dword v10, v1, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 1, 6, 1536              ; global_load_dword v11, v1, s[6:7] offset:1536
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 3, V(3), 5                       ; v_mul_f32_e32 v3, v3, v5
    V_VOP2      VOP2_MUL_F32, 3, V(3), 6                       ; v_mul_f32_e32 v3, v3, v6
    V_VOP2      VOP2_MUL_F32, 4, V(4), 5                       ; v_mul_f32_e32 v4, v4, v5
    V_VOP2      VOP2_MUL_F32, 4, V(4), 9                       ; v_mul_f32_e32 v4, v4, v9
    V_VOP2      VOP2_MUL_F32, 7, V(7), 5                       ; v_mul_f32_e32 v7, v7, v5
    V_VOP2      VOP2_MUL_F32, 7, V(7), 10                      ; v_mul_f32_e32 v7, v7, v10
    V_VOP2      VOP2_MUL_F32, 8, V(8), 5                       ; v_mul_f32_e32 v8, v8, v5
    V_VOP2      VOP2_MUL_F32, 8, V(8), 11                      ; v_mul_f32_e32 v8, v8, v11
    G_STOREX    GLOBAL_STORE_DWORD, 1, 3, 8, 0                 ; global_store_dword v1, v3, s[8:9]
    G_STOREX    GLOBAL_STORE_DWORD, 1, 4, 8, 512               ; global_store_dword v1, v4, s[8:9] offset:512
    G_STOREX    GLOBAL_STORE_DWORD, 1, 7, 8, 1024              ; global_store_dword v1, v7, s[8:9] offset:1024
    G_STOREX    GLOBAL_STORE_DWORD, 1, 8, 8, 1536              ; global_store_dword v1, v8, s[8:9] offset:1536
    V_VOP2      VOP2_ADD_NC_U32, 1, LIT, 1                     ; v_add_nc_u32_e32 v1, 0x800, v1
    dd          0x00000800
    S_SOP2      SOP2_SUB_U32, 22, 22, IK(4)                    ; s_sub_u32 s22, s22, 4
    S_SOPC      SOPC_CMP_LG_U32, 22, IK(0)                     ; s_cmp_lg_u32 s22, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .out4                       ; s_cbranch_scc1 .Lout4
    S_ENDPGM                                                   ; s_endpgm
.out:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 1, 6, 0                  ; global_load_dword v6, v1, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 3, V(3), 5                       ; v_mul_f32_e32 v3, v3, v5
    V_VOP2      VOP2_MUL_F32, 3, V(3), 6                       ; v_mul_f32_e32 v3, v3, v6
    S_SOPC      SOPC_BITCMP1_B32, 18, IK(0)                    ; s_bitcmp1_b32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .nogate                     ; s_cbranch_scc0 .Lnogate
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 1, 10, 0                 ; global_load_dword v7, v1, s[10:11]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 7, 23, 7                         ; v_mul_f32_e32 v7, s23, v7
    V_VOP1      VOP1_EXP_F32, 7, V(7)                          ; v_exp_f32_e32 v7, v7
    V_VOP2      VOP2_ADD_F32, 7, 242, 7                        ; v_add_f32_e32 v7, 1.0, v7
    V_VOP1      VOP1_RCP_F32, 7, V(7)                          ; v_rcp_f32_e32 v7, v7
    V_VOP2      VOP2_MUL_F32, 3, V(3), 7                       ; v_mul_f32_e32 v3, v3, v7
.nogate:
    G_STOREX    GLOBAL_STORE_DWORD, 1, 3, 8, 0                 ; global_store_dword v1, v3, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 1, LIT, 1                     ; v_add_nc_u32_e32 v1, 0x200, v1
    dd          0x00000200
    S_SOP2      SOP2_SUB_U32, 22, 22, IK(1)                    ; s_sub_u32 s22, s22, 1
    S_SOPC      SOPC_CMP_LG_U32, 22, IK(0)                     ; s_cmp_lg_u32 s22, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .out                        ; s_cbranch_scc1 .Lout
    S_ENDPGM                                                   ; s_endpgm
.pre:
    V_VOP2      VOP2_ADD_NC_U32, 6, LIT, 1                     ; v_add_nc_u32_e32 v6, 0x800, v1
    dd          0x00000800
    V_VOP2      VOP2_ADD_NC_U32, 7, LIT, 1                     ; v_add_nc_u32_e32 v7, 0x1000, v1
    dd          0x00001000
    V_VOP2      VOP2_ADD_NC_U32, 8, LIT, 1                     ; v_add_nc_u32_e32 v8, 0x1800, v1
    dd          0x00001800
    S_SOP2      SOP2_LSHL_B32, 20, 2, IK(2)                    ; s_lshl_b32 s20, s2, 2
    S_SOP2      SOP2_ADD_U32, 28, 28, 20                       ; s_add_u32 s28, s28, s20
    S_SOP2      SOP2_ADDC_U32, 29, 29, IK(0)                   ; s_addc_u32 s29, s29, 0
    S_LOAD      SMEM_LOAD_DWORD, 27, 28, 0x0                   ; s_load_dword s27, s[28:29], 0x0
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 1, 4, 0                 ; global_load_dword v12, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 1, 4, 512               ; global_load_dword v13, v1, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 14, 1, 4, 1024              ; global_load_dword v14, v1, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 15, 1, 4, 1536              ; global_load_dword v15, v1, s[4:5] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 16, 6, 4, 0                 ; global_load_dword v16, v6, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 17, 6, 4, 512               ; global_load_dword v17, v6, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 18, 6, 4, 1024              ; global_load_dword v18, v6, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 19, 6, 4, 1536              ; global_load_dword v19, v6, s[4:5] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 20, 7, 4, 0                 ; global_load_dword v20, v7, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 21, 7, 4, 512               ; global_load_dword v21, v7, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 22, 7, 4, 1024              ; global_load_dword v22, v7, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 23, 7, 4, 1536              ; global_load_dword v23, v7, s[4:5] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 24, 8, 4, 0                 ; global_load_dword v24, v8, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 25, 8, 4, 512               ; global_load_dword v25, v8, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 26, 8, 4, 1024              ; global_load_dword v26, v8, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 27, 8, 4, 1536              ; global_load_dword v27, v8, s[4:5] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 28, 1, 10, 0                ; global_load_dword v28, v1, s[10:11]
    G_LOADX     GLOBAL_LOAD_DWORD, 29, 1, 10, 512              ; global_load_dword v29, v1, s[10:11] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 30, 1, 10, 1024             ; global_load_dword v30, v1, s[10:11] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 31, 1, 10, 1536             ; global_load_dword v31, v1, s[10:11] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 32, 6, 10, 0                ; global_load_dword v32, v6, s[10:11]
    G_LOADX     GLOBAL_LOAD_DWORD, 33, 6, 10, 512              ; global_load_dword v33, v6, s[10:11] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 34, 6, 10, 1024             ; global_load_dword v34, v6, s[10:11] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 35, 6, 10, 1536             ; global_load_dword v35, v6, s[10:11] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 36, 7, 10, 0                ; global_load_dword v36, v7, s[10:11]
    G_LOADX     GLOBAL_LOAD_DWORD, 37, 7, 10, 512              ; global_load_dword v37, v7, s[10:11] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 38, 7, 10, 1024             ; global_load_dword v38, v7, s[10:11] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 39, 7, 10, 1536             ; global_load_dword v39, v7, s[10:11] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 40, 8, 10, 0                ; global_load_dword v40, v8, s[10:11]
    G_LOADX     GLOBAL_LOAD_DWORD, 41, 8, 10, 512              ; global_load_dword v41, v8, s[10:11] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 42, 8, 10, 1024             ; global_load_dword v42, v8, s[10:11] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 43, 8, 10, 1536             ; global_load_dword v43, v8, s[10:11] offset:1536
    S_SOP1      SOP1_MOV_B32, 23, LIT                          ; s_mov_b32 s23, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_MUL_F32, 9, 27, 19, IK(0), 0x0, 0x0       ; v_mul_f32_e64 v9, s27, s19
    V_VOP2      VOP2_MUL_F32, 9, 23, 9                         ; v_mul_f32_e32 v9, s23, v9
    V_VOP1      VOP1_EXP_F32, 9, V(9)                          ; v_exp_f32_e32 v9, v9
    V_VOP2      VOP2_ADD_F32, 9, 242, 9                        ; v_add_f32_e32 v9, 1.0, v9
    V_VOP1      VOP1_RCP_F32, 9, V(9)                          ; v_rcp_f32_e32 v9, v9
    V_VOP2      VOP2_ADD_F32, 9, V(9), 9                       ; v_add_f32_e32 v9, v9, v9
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 12, V(9), 28                    ; v_fmac_f32_e32 v12, v9, v28
    G_STOREX    GLOBAL_STORE_DWORD, 1, 12, 4, 0                ; global_store_dword v1, v12, s[4:5]
    V_VOP2      VOP2_FMAC_F32, 13, V(9), 29                    ; v_fmac_f32_e32 v13, v9, v29
    G_STOREX    GLOBAL_STORE_DWORD, 1, 13, 4, 512              ; global_store_dword v1, v13, s[4:5] offset:512
    V_VOP2      VOP2_FMAC_F32, 14, V(9), 30                    ; v_fmac_f32_e32 v14, v9, v30
    G_STOREX    GLOBAL_STORE_DWORD, 1, 14, 4, 1024             ; global_store_dword v1, v14, s[4:5] offset:1024
    V_VOP2      VOP2_FMAC_F32, 15, V(9), 31                    ; v_fmac_f32_e32 v15, v9, v31
    G_STOREX    GLOBAL_STORE_DWORD, 1, 15, 4, 1536             ; global_store_dword v1, v15, s[4:5] offset:1536
    V_VOP2      VOP2_FMAC_F32, 16, V(9), 32                    ; v_fmac_f32_e32 v16, v9, v32
    G_STOREX    GLOBAL_STORE_DWORD, 6, 16, 4, 0                ; global_store_dword v6, v16, s[4:5]
    V_VOP2      VOP2_FMAC_F32, 17, V(9), 33                    ; v_fmac_f32_e32 v17, v9, v33
    G_STOREX    GLOBAL_STORE_DWORD, 6, 17, 4, 512              ; global_store_dword v6, v17, s[4:5] offset:512
    V_VOP2      VOP2_FMAC_F32, 18, V(9), 34                    ; v_fmac_f32_e32 v18, v9, v34
    G_STOREX    GLOBAL_STORE_DWORD, 6, 18, 4, 1024             ; global_store_dword v6, v18, s[4:5] offset:1024
    V_VOP2      VOP2_FMAC_F32, 19, V(9), 35                    ; v_fmac_f32_e32 v19, v9, v35
    G_STOREX    GLOBAL_STORE_DWORD, 6, 19, 4, 1536             ; global_store_dword v6, v19, s[4:5] offset:1536
    V_VOP2      VOP2_FMAC_F32, 20, V(9), 36                    ; v_fmac_f32_e32 v20, v9, v36
    G_STOREX    GLOBAL_STORE_DWORD, 7, 20, 4, 0                ; global_store_dword v7, v20, s[4:5]
    V_VOP2      VOP2_FMAC_F32, 21, V(9), 37                    ; v_fmac_f32_e32 v21, v9, v37
    G_STOREX    GLOBAL_STORE_DWORD, 7, 21, 4, 512              ; global_store_dword v7, v21, s[4:5] offset:512
    V_VOP2      VOP2_FMAC_F32, 22, V(9), 38                    ; v_fmac_f32_e32 v22, v9, v38
    G_STOREX    GLOBAL_STORE_DWORD, 7, 22, 4, 1024             ; global_store_dword v7, v22, s[4:5] offset:1024
    V_VOP2      VOP2_FMAC_F32, 23, V(9), 39                    ; v_fmac_f32_e32 v23, v9, v39
    G_STOREX    GLOBAL_STORE_DWORD, 7, 23, 4, 1536             ; global_store_dword v7, v23, s[4:5] offset:1536
    V_VOP2      VOP2_FMAC_F32, 24, V(9), 40                    ; v_fmac_f32_e32 v24, v9, v40
    G_STOREX    GLOBAL_STORE_DWORD, 8, 24, 4, 0                ; global_store_dword v8, v24, s[4:5]
    V_VOP2      VOP2_FMAC_F32, 25, V(9), 41                    ; v_fmac_f32_e32 v25, v9, v41
    G_STOREX    GLOBAL_STORE_DWORD, 8, 25, 4, 512              ; global_store_dword v8, v25, s[4:5] offset:512
    V_VOP2      VOP2_FMAC_F32, 26, V(9), 42                    ; v_fmac_f32_e32 v26, v9, v42
    G_STOREX    GLOBAL_STORE_DWORD, 8, 26, 4, 1024             ; global_store_dword v8, v26, s[4:5] offset:1024
    V_VOP2      VOP2_FMAC_F32, 27, V(9), 43                    ; v_fmac_f32_e32 v27, v9, v43
    G_STOREX    GLOBAL_STORE_DWORD, 8, 27, 4, 1536             ; global_store_dword v8, v27, s[4:5] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 28, 1, 6, 0                 ; global_load_dword v28, v1, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 29, 1, 6, 512               ; global_load_dword v29, v1, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 30, 1, 6, 1024              ; global_load_dword v30, v1, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 31, 1, 6, 1536              ; global_load_dword v31, v1, s[6:7] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 32, 6, 6, 0                 ; global_load_dword v32, v6, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 33, 6, 6, 512               ; global_load_dword v33, v6, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 34, 6, 6, 1024              ; global_load_dword v34, v6, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 35, 6, 6, 1536              ; global_load_dword v35, v6, s[6:7] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 36, 7, 6, 0                 ; global_load_dword v36, v7, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 37, 7, 6, 512               ; global_load_dword v37, v7, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 38, 7, 6, 1024              ; global_load_dword v38, v7, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 39, 7, 6, 1536              ; global_load_dword v39, v7, s[6:7] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 40, 8, 6, 0                 ; global_load_dword v40, v8, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 41, 8, 6, 512               ; global_load_dword v41, v8, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 42, 8, 6, 1024              ; global_load_dword v42, v8, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 43, 8, 6, 1536              ; global_load_dword v43, v8, s[6:7] offset:1536
    V_VOP2      VOP2_FMAC_F32, 2, V(12), 12                    ; v_fmac_f32_e32 v2, v12, v12
    V_VOP2      VOP2_FMAC_F32, 2, V(13), 13                    ; v_fmac_f32_e32 v2, v13, v13
    V_VOP2      VOP2_FMAC_F32, 2, V(14), 14                    ; v_fmac_f32_e32 v2, v14, v14
    V_VOP2      VOP2_FMAC_F32, 2, V(15), 15                    ; v_fmac_f32_e32 v2, v15, v15
    V_VOP2      VOP2_FMAC_F32, 2, V(16), 16                    ; v_fmac_f32_e32 v2, v16, v16
    V_VOP2      VOP2_FMAC_F32, 2, V(17), 17                    ; v_fmac_f32_e32 v2, v17, v17
    V_VOP2      VOP2_FMAC_F32, 2, V(18), 18                    ; v_fmac_f32_e32 v2, v18, v18
    V_VOP2      VOP2_FMAC_F32, 2, V(19), 19                    ; v_fmac_f32_e32 v2, v19, v19
    V_VOP2      VOP2_FMAC_F32, 2, V(20), 20                    ; v_fmac_f32_e32 v2, v20, v20
    V_VOP2      VOP2_FMAC_F32, 2, V(21), 21                    ; v_fmac_f32_e32 v2, v21, v21
    V_VOP2      VOP2_FMAC_F32, 2, V(22), 22                    ; v_fmac_f32_e32 v2, v22, v22
    V_VOP2      VOP2_FMAC_F32, 2, V(23), 23                    ; v_fmac_f32_e32 v2, v23, v23
    V_VOP2      VOP2_FMAC_F32, 2, V(24), 24                    ; v_fmac_f32_e32 v2, v24, v24
    V_VOP2      VOP2_FMAC_F32, 2, V(25), 25                    ; v_fmac_f32_e32 v2, v25, v25
    V_VOP2      VOP2_FMAC_F32, 2, V(26), 26                    ; v_fmac_f32_e32 v2, v26, v26
    V_VOP2      VOP2_FMAC_F32, 2, V(27), 27                    ; v_fmac_f32_e32 v2, v27, v27
    S_CBRANCH   SOPP_BRANCH, .sqdone                           ; s_branch .Lsqdone
.post:
    V_VOP2      VOP2_ADD_NC_U32, 6, LIT, 1                     ; v_add_nc_u32_e32 v6, 0x800, v1
    dd          0x00000800
    V_VOP2      VOP2_ADD_NC_U32, 7, LIT, 1                     ; v_add_nc_u32_e32 v7, 0x1000, v1
    dd          0x00001000
    V_VOP2      VOP2_ADD_NC_U32, 8, LIT, 1                     ; v_add_nc_u32_e32 v8, 0x1800, v1
    dd          0x00001800
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 12, V(12), 5                     ; v_mul_f32_e32 v12, v12, v5
    V_VOP2      VOP2_MUL_F32, 12, V(12), 28                    ; v_mul_f32_e32 v12, v12, v28
    G_STOREX    GLOBAL_STORE_DWORD, 1, 12, 8, 0                ; global_store_dword v1, v12, s[8:9]
    V_VOP2      VOP2_MUL_F32, 13, V(13), 5                     ; v_mul_f32_e32 v13, v13, v5
    V_VOP2      VOP2_MUL_F32, 13, V(13), 29                    ; v_mul_f32_e32 v13, v13, v29
    G_STOREX    GLOBAL_STORE_DWORD, 1, 13, 8, 512              ; global_store_dword v1, v13, s[8:9] offset:512
    V_VOP2      VOP2_MUL_F32, 14, V(14), 5                     ; v_mul_f32_e32 v14, v14, v5
    V_VOP2      VOP2_MUL_F32, 14, V(14), 30                    ; v_mul_f32_e32 v14, v14, v30
    G_STOREX    GLOBAL_STORE_DWORD, 1, 14, 8, 1024             ; global_store_dword v1, v14, s[8:9] offset:1024
    V_VOP2      VOP2_MUL_F32, 15, V(15), 5                     ; v_mul_f32_e32 v15, v15, v5
    V_VOP2      VOP2_MUL_F32, 15, V(15), 31                    ; v_mul_f32_e32 v15, v15, v31
    G_STOREX    GLOBAL_STORE_DWORD, 1, 15, 8, 1536             ; global_store_dword v1, v15, s[8:9] offset:1536
    V_VOP2      VOP2_MUL_F32, 16, V(16), 5                     ; v_mul_f32_e32 v16, v16, v5
    V_VOP2      VOP2_MUL_F32, 16, V(16), 32                    ; v_mul_f32_e32 v16, v16, v32
    G_STOREX    GLOBAL_STORE_DWORD, 6, 16, 8, 0                ; global_store_dword v6, v16, s[8:9]
    V_VOP2      VOP2_MUL_F32, 17, V(17), 5                     ; v_mul_f32_e32 v17, v17, v5
    V_VOP2      VOP2_MUL_F32, 17, V(17), 33                    ; v_mul_f32_e32 v17, v17, v33
    G_STOREX    GLOBAL_STORE_DWORD, 6, 17, 8, 512              ; global_store_dword v6, v17, s[8:9] offset:512
    V_VOP2      VOP2_MUL_F32, 18, V(18), 5                     ; v_mul_f32_e32 v18, v18, v5
    V_VOP2      VOP2_MUL_F32, 18, V(18), 34                    ; v_mul_f32_e32 v18, v18, v34
    G_STOREX    GLOBAL_STORE_DWORD, 6, 18, 8, 1024             ; global_store_dword v6, v18, s[8:9] offset:1024
    V_VOP2      VOP2_MUL_F32, 19, V(19), 5                     ; v_mul_f32_e32 v19, v19, v5
    V_VOP2      VOP2_MUL_F32, 19, V(19), 35                    ; v_mul_f32_e32 v19, v19, v35
    G_STOREX    GLOBAL_STORE_DWORD, 6, 19, 8, 1536             ; global_store_dword v6, v19, s[8:9] offset:1536
    V_VOP2      VOP2_MUL_F32, 20, V(20), 5                     ; v_mul_f32_e32 v20, v20, v5
    V_VOP2      VOP2_MUL_F32, 20, V(20), 36                    ; v_mul_f32_e32 v20, v20, v36
    G_STOREX    GLOBAL_STORE_DWORD, 7, 20, 8, 0                ; global_store_dword v7, v20, s[8:9]
    V_VOP2      VOP2_MUL_F32, 21, V(21), 5                     ; v_mul_f32_e32 v21, v21, v5
    V_VOP2      VOP2_MUL_F32, 21, V(21), 37                    ; v_mul_f32_e32 v21, v21, v37
    G_STOREX    GLOBAL_STORE_DWORD, 7, 21, 8, 512              ; global_store_dword v7, v21, s[8:9] offset:512
    V_VOP2      VOP2_MUL_F32, 22, V(22), 5                     ; v_mul_f32_e32 v22, v22, v5
    V_VOP2      VOP2_MUL_F32, 22, V(22), 38                    ; v_mul_f32_e32 v22, v22, v38
    G_STOREX    GLOBAL_STORE_DWORD, 7, 22, 8, 1024             ; global_store_dword v7, v22, s[8:9] offset:1024
    V_VOP2      VOP2_MUL_F32, 23, V(23), 5                     ; v_mul_f32_e32 v23, v23, v5
    V_VOP2      VOP2_MUL_F32, 23, V(23), 39                    ; v_mul_f32_e32 v23, v23, v39
    G_STOREX    GLOBAL_STORE_DWORD, 7, 23, 8, 1536             ; global_store_dword v7, v23, s[8:9] offset:1536
    V_VOP2      VOP2_MUL_F32, 24, V(24), 5                     ; v_mul_f32_e32 v24, v24, v5
    V_VOP2      VOP2_MUL_F32, 24, V(24), 40                    ; v_mul_f32_e32 v24, v24, v40
    G_STOREX    GLOBAL_STORE_DWORD, 8, 24, 8, 0                ; global_store_dword v8, v24, s[8:9]
    V_VOP2      VOP2_MUL_F32, 25, V(25), 5                     ; v_mul_f32_e32 v25, v25, v5
    V_VOP2      VOP2_MUL_F32, 25, V(25), 41                    ; v_mul_f32_e32 v25, v25, v41
    G_STOREX    GLOBAL_STORE_DWORD, 8, 25, 8, 512              ; global_store_dword v8, v25, s[8:9] offset:512
    V_VOP2      VOP2_MUL_F32, 26, V(26), 5                     ; v_mul_f32_e32 v26, v26, v5
    V_VOP2      VOP2_MUL_F32, 26, V(26), 42                    ; v_mul_f32_e32 v26, v26, v42
    G_STOREX    GLOBAL_STORE_DWORD, 8, 26, 8, 1024             ; global_store_dword v8, v26, s[8:9] offset:1024
    V_VOP2      VOP2_MUL_F32, 27, V(27), 5                     ; v_mul_f32_e32 v27, v27, v5
    V_VOP2      VOP2_MUL_F32, 27, V(27), 43                    ; v_mul_f32_e32 v27, v27, v43
    G_STOREX    GLOBAL_STORE_DWORD, 8, 27, 8, 1536             ; global_store_dword v8, v27, s[8:9] offset:1536
    S_ENDPGM                                                   ; s_endpgm
amd_rmsrows_code_end:
    S_CODE_END_PAD
amd_rmsrows_end:
%define AMD_RMSROWS_SIZE (amd_rmsrows_end - amd_rmsrows_kd)
