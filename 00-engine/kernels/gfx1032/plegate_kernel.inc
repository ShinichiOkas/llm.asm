; plegate_kernel.inc - RDNA2 (gfx1032).
;   Qwen4 PLE gate, one 256-thread group per hyper-connection stream s (grid 4 * 256):
;   sc = (key[s] . query[s]) / sqrt(2048); g = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6)));
;   gated[s*2048 + i] = val[i] * g. n_embd = 2048.
;   kernarg +0 key (normed) [4][2048], +8 query (normed) [4][2048], +16 val [2048], +24 gated out
; Generated from plegate_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_plegate_kd, amd_plegate_code, 32, 32, RSRC1_GFX10(24), RSRC2_KARG_TGIDX
amd_plegate_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    S_SOP2      SOP2_LSHL_B32, 12, 2, IK(13)                   ; s_lshl_b32 s12, s2, 13
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 4, 4, 12                         ; s_add_u32 s4, s4, s12
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_ADD_U32, 6, 6, 12                         ; s_add_u32 s6, s6, s12
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_ADD_U32, 10, 10, 12                       ; s_add_u32 s10, s10, s12
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                   ; s_addc_u32 s11, s11, 0
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    V_VOP1      VOP1_MOV_B32, 3, V(1)                          ; v_mov_b32_e32 v3, v1
    S_SOP1      SOP1_MOV_B32, 13, IK(8)                        ; s_mov_b32 s13, 8
.dot:
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 3, 4, 0                  ; global_load_dword v4, v3, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 3, 6, 0                  ; global_load_dword v5, v3, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 2, V(4), 5                      ; v_fmac_f32_e32 v2, v4, v5
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x400, v3
    dd          0x00000400
    S_SOP2      SOP2_SUB_U32, 13, 13, IK(1)                    ; s_sub_u32 s13, s13, 1
    S_SOPC      SOPC_CMP_LG_U32, 13, IK(0)                     ; s_cmp_lg_u32 s13, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .dot                        ; s_cbranch_scc1 .Ldot
    DS_OP       DS_SWIZZLE_B32, 4, 2, 0, 0, 0x401f             ; ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 4                       ; v_add_f32_e32 v2, v2, v4
    DS_OP       DS_SWIZZLE_B32, 4, 2, 0, 0, 0x201f             ; ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 4                       ; v_add_f32_e32 v2, v2, v4
    DS_OP       DS_SWIZZLE_B32, 4, 2, 0, 0, 0x101f             ; ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 4                       ; v_add_f32_e32 v2, v2, v4
    DS_OP       DS_SWIZZLE_B32, 4, 2, 0, 0, 0x81f              ; ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 4                       ; v_add_f32_e32 v2, v2, v4
    DS_OP       DS_SWIZZLE_B32, 4, 2, 0, 0, 0x41f              ; ds_swizzle_b32 v4, v2 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 4                       ; v_add_f32_e32 v2, v2, v4
    V_VOP2      VOP2_LSHRREV_B32, 4, IK(5), 0                  ; v_lshrrev_b32_e32 v4, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 4                  ; v_lshlrev_b32_e32 v4, 2, v4
    DS_OP       DS_WRITE_B32, 0, 4, 2, 0, 0x0                  ; ds_write_b32 v4, v2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                         ; v_mov_b32_e32 v4, 0
    DS_OP       DS_READ_B128, 8, 4, 0, 0, 0x0                  ; ds_read_b128 v[8:11], v4
    DS_OP       DS_READ_B128, 12, 4, 0, 0, 0x10                ; ds_read_b128 v[12:15], v4 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 8, V(8), 9                       ; v_add_f32_e32 v8, v8, v9
    V_VOP2      VOP2_ADD_F32, 8, V(10), 8                      ; v_add_f32_e32 v8, v10, v8
    V_VOP2      VOP2_ADD_F32, 8, V(11), 8                      ; v_add_f32_e32 v8, v11, v8
    V_VOP2      VOP2_ADD_F32, 8, V(12), 8                      ; v_add_f32_e32 v8, v12, v8
    V_VOP2      VOP2_ADD_F32, 8, V(13), 8                      ; v_add_f32_e32 v8, v13, v8
    V_VOP2      VOP2_ADD_F32, 8, V(14), 8                      ; v_add_f32_e32 v8, v14, v8
    V_VOP2      VOP2_ADD_F32, 8, V(15), 8                      ; v_add_f32_e32 v8, v15, v8
    V_VOP2      VOP2_MUL_F32, 8, LIT, 8                        ; v_mul_f32_e32 v8, 0x3cb504f3, v8
    dd          0x3CB504F3
    V_VOP2      VOP2_AND_B32, 9, LIT, 8                        ; v_and_b32_e32 v9, 0x7fffffff, v8
    dd          0x7FFFFFFF
    V_VOP2      VOP2_MAX_F32, 9, LIT, 9                        ; v_max_f32_e32 v9, 0x358637bd, v9
    dd          0x358637BD
    V_VOP1      VOP1_SQRT_F32, 9, V(9)                         ; v_sqrt_f32_e32 v9, v9
    V_VOP2      VOP2_XOR_B32, 10, LIT, 9                       ; v_xor_b32_e32 v10, 0x80000000, v9
    dd          0x80000000
    V_VOPC      VOPC_GT_F32, IK(0), 8                          ; v_cmp_gt_f32_e32 vcc_lo, 0, v8
    V_VOP2      VOP2_CNDMASK_B32, 9, V(9), 10                  ; v_cndmask_b32_e32 v9, v9, v10, vcc_lo
    V_VOPC      VOPC_EQ_F32, IK(0), 8                          ; v_cmp_eq_f32_e32 vcc_lo, 0, v8
    V_VOP3      VOP3_CNDMASK_B32, 9, V(9), IK(0), R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v9, v9, 0, vcc_lo
    V_VOP2      VOP2_MUL_F32, 9, LIT, 9                        ; v_mul_f32_e32 v9, 0xbfb8aa3b, v9
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 9, V(9)                          ; v_exp_f32_e32 v9, v9
    V_VOP2      VOP2_ADD_F32, 9, 242, 9                        ; v_add_f32_e32 v9, 1.0, v9
    V_VOP1      VOP1_RCP_F32, 9, V(9)                          ; v_rcp_f32_e32 v9, v9
    V_VOP1      VOP1_MOV_B32, 3, V(1)                          ; v_mov_b32_e32 v3, v1
    S_SOP1      SOP1_MOV_B32, 13, IK(8)                        ; s_mov_b32 s13, 8
.out:
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 3, 8, 0                  ; global_load_dword v4, v3, s[8:9]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 4, V(4), 9                       ; v_mul_f32_e32 v4, v4, v9
    G_STOREX    GLOBAL_STORE_DWORD, 3, 4, 10, 0                ; global_store_dword v3, v4, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x400, v3
    dd          0x00000400
    S_SOP2      SOP2_SUB_U32, 13, 13, IK(1)                    ; s_sub_u32 s13, s13, 1
    S_SOPC      SOPC_CMP_LG_U32, 13, IK(0)                     ; s_cmp_lg_u32 s13, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .out                        ; s_cbranch_scc1 .Lout
    S_ENDPGM                                                   ; s_endpgm
amd_plegate_code_end:
    S_CODE_END_PAD
amd_plegate_end:
%define AMD_PLEGATE_SIZE (amd_plegate_end - amd_plegate_kd)
