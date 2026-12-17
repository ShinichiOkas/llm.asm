; attncomb_kernel.inc - RDNA2 (gfx1032).
;   see attn256s_kernel.s (tools/gen_attn.py)
; Generated from attncomb_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_attncomb_kd, amd_attncomb_code, 32, 0, RSRC1_GFX10(48), RSRC2_KARG_TGIDX
amd_attncomb_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    V_VOP2      VOP2_AND_B32, 2, IK(31), 0                     ; v_and_b32_e32 v2, 31, v0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 19, 10, 0x0                   ; s_load_dword s19, s[10:11], 0x0
    S_SOP2      SOP2_MUL_I32, 20, 2, LIT                       ; s_mul_i32 s20, s2, 0x4510
    dd          0x00004510
    S_SOP2      SOP2_ADD_U32, 4, 4, 20                         ; s_add_u32 s4, s4, s20
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_LSHL_B32, 21, 2, IK(10)                   ; s_lshl_b32 s21, s2, 10
    S_SOP2      SOP2_ADD_U32, 6, 6, 21                         ; s_add_u32 s6, s6, s21
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_LSHL_B32, 21, 2, IK(11)                   ; s_lshl_b32 s21, s2, 11
    S_SOP2      SOP2_ADD_U32, 8, 8, 21                         ; s_add_u32 s8, s8, s21
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 1                     ; v_add_nc_u32_e32 v5, 0x400, v1
    dd          0x00000400
    G_LOADX     GLOBAL_LOAD_DWORD, 40, 5, 8, 0                 ; global_load_dword v40, v5, s[8:9]
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 19, 19, LIT                      ; s_add_u32 s19, s19, 0x7f
    dd          0x0000007F
    S_SOP2      SOP2_LSHR_B32, 19, 19, IK(7)                   ; s_lshr_b32 s19, s19, 7
    V_VOP1      VOP1_MOV_B32, 10, LIT                          ; v_mov_b32_e32 v10, 0xf149f2ca
    dd          0xF149F2CA
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                        ; v_mov_b32_e32 v11, 0
    V_VOPC      VOPC_GT_U32, 19, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s19, v2
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    V_VOP2      VOP2_MUL_U32_U24, 3, LIT, 2                    ; v_mul_u32_u24_e32 v3, 0x410, v2
    dd          0x00000410
    G_LOADX     GLOBAL_LOAD_DWORDX2, 10, 3, 4, 1024            ; global_load_dwordx2 v[10:11], v3, s[4:5] offset:1024
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    V_VOP1      VOP1_MOV_B32, 12, V(10)                        ; v_mov_b32_e32 v12, v10
    DS_OP       DS_SWIZZLE_B32, 7, 12, 0, 0, 0x401f            ; ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 7                     ; v_max_f32_e32 v12, v12, v7
    DS_OP       DS_SWIZZLE_B32, 7, 12, 0, 0, 0x201f            ; ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 7                     ; v_max_f32_e32 v12, v12, v7
    DS_OP       DS_SWIZZLE_B32, 7, 12, 0, 0, 0x101f            ; ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 7                     ; v_max_f32_e32 v12, v12, v7
    DS_OP       DS_SWIZZLE_B32, 7, 12, 0, 0, 0x81f             ; ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 7                     ; v_max_f32_e32 v12, v12, v7
    DS_OP       DS_SWIZZLE_B32, 7, 12, 0, 0, 0x41f             ; ds_swizzle_b32 v7, v12 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 7                     ; v_max_f32_e32 v12, v12, v7
    V_VOP2      VOP2_SUB_F32, 13, V(10), 12                    ; v_sub_f32_e32 v13, v10, v12
    V_VOP2      VOP2_MUL_F32, 13, LIT, 13                      ; v_mul_f32_e32 v13, 0x3fb8aa3b, v13
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 13, V(13)                        ; v_exp_f32_e32 v13, v13
    V_VOP2      VOP2_MUL_F32, 14, V(13), 11                    ; v_mul_f32_e32 v14, v13, v11
    DS_OP       DS_SWIZZLE_B32, 7, 14, 0, 0, 0x401f            ; ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 14, V(14), 7                     ; v_add_f32_e32 v14, v14, v7
    DS_OP       DS_SWIZZLE_B32, 7, 14, 0, 0, 0x201f            ; ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 14, V(14), 7                     ; v_add_f32_e32 v14, v14, v7
    DS_OP       DS_SWIZZLE_B32, 7, 14, 0, 0, 0x101f            ; ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 14, V(14), 7                     ; v_add_f32_e32 v14, v14, v7
    DS_OP       DS_SWIZZLE_B32, 7, 14, 0, 0, 0x81f             ; ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 14, V(14), 7                     ; v_add_f32_e32 v14, v14, v7
    DS_OP       DS_SWIZZLE_B32, 7, 14, 0, 0, 0x41f             ; ds_swizzle_b32 v7, v14 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 14, V(14), 7                     ; v_add_f32_e32 v14, v14, v7
    V_VOP1      VOP1_MOV_B32, 3, V(1)                          ; v_mov_b32_e32 v3, v1
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(0)                     ; s_cmp_le_u32 s19, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 20, 3, 4, 0                 ; global_load_dword v20, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(1)                     ; s_cmp_le_u32 s19, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 21, 3, 4, 0                 ; global_load_dword v21, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(2)                     ; s_cmp_le_u32 s19, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 22, 3, 4, 0                 ; global_load_dword v22, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(3)                     ; s_cmp_le_u32 s19, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 23, 3, 4, 0                 ; global_load_dword v23, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(4)                     ; s_cmp_le_u32 s19, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 24, 3, 4, 0                 ; global_load_dword v24, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(5)                     ; s_cmp_le_u32 s19, 5
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 25, 3, 4, 0                 ; global_load_dword v25, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(6)                     ; s_cmp_le_u32 s19, 6
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 26, 3, 4, 0                 ; global_load_dword v26, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(7)                     ; s_cmp_le_u32 s19, 7
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 27, 3, 4, 0                 ; global_load_dword v27, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(8)                     ; s_cmp_le_u32 s19, 8
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 28, 3, 4, 0                 ; global_load_dword v28, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(9)                     ; s_cmp_le_u32 s19, 9
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 29, 3, 4, 0                 ; global_load_dword v29, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(10)                    ; s_cmp_le_u32 s19, 10
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 30, 3, 4, 0                 ; global_load_dword v30, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(11)                    ; s_cmp_le_u32 s19, 11
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 31, 3, 4, 0                 ; global_load_dword v31, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(12)                    ; s_cmp_le_u32 s19, 12
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 32, 3, 4, 0                 ; global_load_dword v32, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(13)                    ; s_cmp_le_u32 s19, 13
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 33, 3, 4, 0                 ; global_load_dword v33, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(14)                    ; s_cmp_le_u32 s19, 14
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 34, 3, 4, 0                 ; global_load_dword v34, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(15)                    ; s_cmp_le_u32 s19, 15
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 35, 3, 4, 0                 ; global_load_dword v35, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(16)                    ; s_cmp_le_u32 s19, 16
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX     GLOBAL_LOAD_DWORD, 36, 3, 4, 0                 ; global_load_dword v36, v3, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
.w:
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(0)                     ; s_cmp_le_u32 s19, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(0), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 0
    V_VOP2      VOP2_FMAC_F32, 6, 30, 20                       ; v_fmac_f32_e32 v6, s30, v20
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(1)                     ; s_cmp_le_u32 s19, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(1), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 1
    V_VOP2      VOP2_FMAC_F32, 6, 30, 21                       ; v_fmac_f32_e32 v6, s30, v21
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(2)                     ; s_cmp_le_u32 s19, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(2), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 2
    V_VOP2      VOP2_FMAC_F32, 6, 30, 22                       ; v_fmac_f32_e32 v6, s30, v22
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(3)                     ; s_cmp_le_u32 s19, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(3), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 3
    V_VOP2      VOP2_FMAC_F32, 6, 30, 23                       ; v_fmac_f32_e32 v6, s30, v23
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(4)                     ; s_cmp_le_u32 s19, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(4), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 4
    V_VOP2      VOP2_FMAC_F32, 6, 30, 24                       ; v_fmac_f32_e32 v6, s30, v24
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(5)                     ; s_cmp_le_u32 s19, 5
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(5), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 5
    V_VOP2      VOP2_FMAC_F32, 6, 30, 25                       ; v_fmac_f32_e32 v6, s30, v25
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(6)                     ; s_cmp_le_u32 s19, 6
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(6), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 6
    V_VOP2      VOP2_FMAC_F32, 6, 30, 26                       ; v_fmac_f32_e32 v6, s30, v26
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(7)                     ; s_cmp_le_u32 s19, 7
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(7), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 7
    V_VOP2      VOP2_FMAC_F32, 6, 30, 27                       ; v_fmac_f32_e32 v6, s30, v27
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(8)                     ; s_cmp_le_u32 s19, 8
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(8), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 8
    V_VOP2      VOP2_FMAC_F32, 6, 30, 28                       ; v_fmac_f32_e32 v6, s30, v28
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(9)                     ; s_cmp_le_u32 s19, 9
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(9), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 9
    V_VOP2      VOP2_FMAC_F32, 6, 30, 29                       ; v_fmac_f32_e32 v6, s30, v29
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(10)                    ; s_cmp_le_u32 s19, 10
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(10), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 10
    V_VOP2      VOP2_FMAC_F32, 6, 30, 30                       ; v_fmac_f32_e32 v6, s30, v30
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(11)                    ; s_cmp_le_u32 s19, 11
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(11), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 11
    V_VOP2      VOP2_FMAC_F32, 6, 30, 31                       ; v_fmac_f32_e32 v6, s30, v31
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(12)                    ; s_cmp_le_u32 s19, 12
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(12), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 12
    V_VOP2      VOP2_FMAC_F32, 6, 30, 32                       ; v_fmac_f32_e32 v6, s30, v32
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(13)                    ; s_cmp_le_u32 s19, 13
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(13), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 13
    V_VOP2      VOP2_FMAC_F32, 6, 30, 33                       ; v_fmac_f32_e32 v6, s30, v33
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(14)                    ; s_cmp_le_u32 s19, 14
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(14), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 14
    V_VOP2      VOP2_FMAC_F32, 6, 30, 34                       ; v_fmac_f32_e32 v6, s30, v34
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(15)                    ; s_cmp_le_u32 s19, 15
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(15), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 15
    V_VOP2      VOP2_FMAC_F32, 6, 30, 35                       ; v_fmac_f32_e32 v6, s30, v35
    S_SOPC      SOPC_CMP_LE_U32, 19, IK(16)                    ; s_cmp_le_u32 s19, 16
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(16), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 16
    V_VOP2      VOP2_FMAC_F32, 6, 30, 36                       ; v_fmac_f32_e32 v6, s30, v36
.d:
    V_VOP1      VOP1_RCP_F32, 14, V(14)                        ; v_rcp_f32_e32 v14, v14
    V_VOP2      VOP2_MUL_F32, 6, V(6), 14                      ; v_mul_f32_e32 v6, v6, v14
    V_VOP2      VOP2_MUL_F32, 40, LIT, 40                      ; v_mul_f32_e32 v40, 0xbfb8aa3b, v40
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 40, V(40)                        ; v_exp_f32_e32 v40, v40
    V_VOP2      VOP2_ADD_F32, 40, 242, 40                      ; v_add_f32_e32 v40, 1.0, v40
    V_VOP1      VOP1_RCP_F32, 40, V(40)                        ; v_rcp_f32_e32 v40, v40
    V_VOP2      VOP2_MUL_F32, 6, V(6), 40                      ; v_mul_f32_e32 v6, v6, v40
    G_STOREX    GLOBAL_STORE_DWORD, 1, 6, 6, 0                 ; global_store_dword v1, v6, s[6:7]
    S_ENDPGM                                                   ; s_endpgm
amd_attncomb_code_end:
    S_CODE_END_PAD
amd_attncomb_end:
%define AMD_ATTNCOMB_SIZE (amd_attncomb_end - amd_attncomb_kd)
