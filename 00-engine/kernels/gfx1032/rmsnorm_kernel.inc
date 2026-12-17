; rmsnorm_kernel.inc - out = x * rsqrt(mean(x^2) + eps) * w. RDNA2 (gfx1032).
;   kernarg +0 x, +8 w, +16 out (f32), +24 u32 n (multiple of 256), +28 f32 eps
; Launch: exactly one workgroup of 256 (8 waves); LDS 32 bytes for the cross-wave sum.
; Generated from rmsnorm_kernel.s by the s2inc translator; verify_isa.sh checks the bytes.

AMD_KD amd_rmsnorm_kd, amd_rmsnorm_code, 32, 32, RSRC1_GFX10(16), RSRC2_KARG_TGIDX
amd_rmsnorm_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0                      ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                   ; v_lshlrev_b32 v1, 2, v0
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                          ; v_mov_b32 v2, 0
    S_MOVK      13, 1024                                        ; s_movk_i32 s13, 0x400
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHR_B32, 12, 10, IK(8)                    ; s_lshr_b32 s12, s10, 8
.sq:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                   ; global_load_dword v3, v1, s[4:5]
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 2, V(3), 3                       ; v_fmac_f32 v2, v3, v3
    V_VOP2      VOP2_ADD_NC_U32, 1, 13, 1                       ; v_add_nc_u32 v1, s13, v1
    S_SOP2      SOP2_SUB_U32, 12, 12, IK(1)                     ; s_sub_u32 s12, s12, 1
    S_SOPC      SOPC_CMP_LG_U32, 12, IK(0)                      ; s_cmp_lg_u32 s12, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sq                          ; s_cbranch_scc1 .Lsq
    DS_SWIZZLE  3, 2, SWZ_XOR(16)                               ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,16)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                        ; v_add_f32 v2, v2, v3
    DS_SWIZZLE  3, 2, SWZ_XOR(8)                                ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,8)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                        ; v_add_f32 v2, v2, v3
    DS_SWIZZLE  3, 2, SWZ_XOR(4)                                ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,4)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                        ; v_add_f32 v2, v2, v3
    DS_SWIZZLE  3, 2, SWZ_XOR(2)                                ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,2)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                        ; v_add_f32 v2, v2, v3
    DS_SWIZZLE  3, 2, SWZ_XOR(1)                                ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,1)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                        ; v_add_f32 v2, v2, v3
    V_VOP2      VOP2_LSHRREV_B32, 4, IK(5), 0                   ; v_lshrrev_b32 v4, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 4                   ; v_lshlrev_b32 v4, 2, v4
    DS_WRITE    DS_WRITE_B32, 4, 2, 0                           ; ds_write_b32 v4, v2
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                          ; v_mov_b32 v4, 0
    DS_READ     DS_READ_B128, 5, 4, 0                           ; ds_read_b128 v[5:8], v4
    DS_READ     DS_READ_B128, 9, 4, 16                          ; ds_read_b128 v[9:12], v4 offset:16
    V_VOP1      VOP1_CVT_F32_U32, 13, 10                        ; v_cvt_f32_u32 v13, s10
    V_VOP1      VOP1_RCP_F32, 13, V(13)                         ; v_rcp_f32 v13, v13
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 5, V(5), 6                        ; v_add_f32 v5, v5, v6
    V_VOP2      VOP2_ADD_F32, 5, V(7), 5                        ; v_add_f32 v5, v7, v5
    V_VOP2      VOP2_ADD_F32, 5, V(8), 5                        ; v_add_f32 v5, v8, v5
    V_VOP2      VOP2_ADD_F32, 5, V(9), 5                        ; v_add_f32 v5, v9, v5
    V_VOP2      VOP2_ADD_F32, 5, V(10), 5                       ; v_add_f32 v5, v10, v5
    V_VOP2      VOP2_ADD_F32, 5, V(11), 5                       ; v_add_f32 v5, v11, v5
    V_VOP2      VOP2_ADD_F32, 5, V(12), 5                       ; v_add_f32 v5, v12, v5
    V_VOP2      VOP2_MUL_F32, 5, V(5), 13                       ; v_mul_f32 v5, v5, v13
    V_VOP2      VOP2_ADD_F32, 5, 11, 5                          ; v_add_f32 v5, s11, v5
    V_VOP1      VOP1_RSQ_F32, 5, V(5)                           ; v_rsq_f32 v5, v5
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                   ; v_lshlrev_b32 v1, 2, v0
    S_SOP2      SOP2_LSHR_B32, 12, 10, IK(8)                    ; s_lshr_b32 s12, s10, 8
.out:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                   ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 14, 1, 6, 0                  ; global_load_dword v14, v1, s[6:7]
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 3, V(3), 5                        ; v_mul_f32 v3, v3, v5
    V_VOP2      VOP2_MUL_F32, 3, V(3), 14                       ; v_mul_f32 v3, v3, v14
    G_STOREX    GLOBAL_STORE_DWORD, 1, 3, 8, 0                  ; global_store_dword v1, v3, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 1, 13, 1                       ; v_add_nc_u32 v1, s13, v1
    S_SOP2      SOP2_SUB_U32, 12, 12, IK(1)                     ; s_sub_u32 s12, s12, 1
    S_SOPC      SOPC_CMP_LG_U32, 12, IK(0)                      ; s_cmp_lg_u32 s12, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .out                         ; s_cbranch_scc1 .Lout
    S_ENDPGM                                                    ; s_endpgm
amd_rmsnorm_code_end:
    S_CODE_END_PAD
amd_rmsnorm_end:
%define AMD_RMSNORM_SIZE (amd_rmsnorm_end - amd_rmsnorm_kd)
