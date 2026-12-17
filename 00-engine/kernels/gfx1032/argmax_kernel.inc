; argmax_kernel.inc - per-workgroup (value, index) argmax, ties to the lowest index. RDNA2 (gfx1032).
;   kernarg +0 vin (f32), +8 iin (u32 indices, or 0: index = position), +16 vout, +24 iout,
;           +32 u32 n, +36 u32 stride = total work-items of the launch
; Launch: groups of 256; group g writes vout[g], iout[g]. Run twice: logits -> G partials -> 1.
; LDS 64 bytes: one (value, index) pair per wave.
; Generated from argmax_kernel.s by the s2inc translator; verify_isa.sh checks the bytes.

AMD_KD amd_argmax_kd, amd_argmax_code, 40, 64, RSRC1_GFX10(28), RSRC2_KARG_TGIDX
amd_argmax_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0                      ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 12, 0, 32                    ; s_load_dwordx2 s[12:13], s[0:1], 0x20
    S_SOP2      SOP2_LSHL_B32, 14, 2, IK(8)                     ; s_lshl_b32 s14, s2, 8
    V_VOP2      VOP2_ADD_NC_U32, 1, 14, 0                       ; v_add_nc_u32 v1, s14, v0
    V_VOP1      VOP1_MOV_B32, 2, LIT                            ; v_mov_b32 v2, 0xff800000
    dd          0xFF800000
    V_VOP1      VOP1_MOV_B32, 3, IK(0)                          ; v_mov_b32 v3, 0
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_SOPC      SOPC_CMP_LG_U64, 6, IK(0)                       ; s_cmp_lg_u64 s[6:7], 0
    S_SOP2      SOP2_CSELECT_B32, 16, IK(1), IK(0)              ; s_cselect_b32 s16, 1, 0
.scan:
    V_VOPC      VOPC_GT_U32, 12, 1                              ; v_cmp_gt_u32 vcc_lo, s12, v1
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 17, R_VCC_LO             ; s_and_saveexec_b32 s17, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(2), 1                   ; v_lshlrev_b32 v5, 2, v1
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 5, 4, 0                   ; global_load_dword v6, v5, s[4:5]
    V_VOP1      VOP1_MOV_B32, 7, V(1)                           ; v_mov_b32 v7, v1
    S_SOPC      SOPC_CMP_EQ_U32, 16, IK(0)                      ; s_cmp_eq_u32 s16, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .noidx                       ; s_cbranch_scc1 .Lnoidx
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 5, 6, 0                   ; global_load_dword v7, v5, s[6:7]
.noidx:
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    V_VOPC      VOPC_GT_F32, V(6), 2                            ; v_cmp_gt_f32 vcc_lo, v6, v2
    V_VOP2      VOP2_CNDMASK_B32, 2, V(2), 6                    ; v_cndmask_b32 v2, v2, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 3, V(3), 7                    ; v_cndmask_b32 v3, v3, v7, vcc_lo
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 17                     ; s_mov_b32 exec_lo, s17
    V_VOP2      VOP2_ADD_NC_U32, 1, 13, 1                       ; v_add_nc_u32 v1, s13, v1
    V_VOPC      VOPC_GT_U32, 12, 1                              ; v_cmp_gt_u32 vcc_lo, s12, v1
    S_CBRANCH   SOPP_CBRANCH_VCCNZ, .scan                       ; s_cbranch_vccnz .Lscan
    DS_SWIZZLE  8, 2, SWZ_XOR(16)                               ; ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,16)
    DS_SWIZZLE  9, 3, SWZ_XOR(16)                               ; ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,16)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_F32, V(8), 2                            ; v_cmp_eq_f32 vcc_lo, v8, v2
    V_CMP_E64   VOPC_LT_U32, 18, V(9), V(3)                     ; v_cmp_lt_u32_e64 s18, v9, v3
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(8), 2                            ; v_cmp_gt_f32 vcc_lo, v8, v2
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 2, V(2), 8                    ; v_cndmask_b32 v2, v2, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 3, V(3), 9                    ; v_cndmask_b32 v3, v3, v9, vcc_lo
    DS_SWIZZLE  8, 2, SWZ_XOR(8)                                ; ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,8)
    DS_SWIZZLE  9, 3, SWZ_XOR(8)                                ; ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,8)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_F32, V(8), 2                            ; v_cmp_eq_f32 vcc_lo, v8, v2
    V_CMP_E64   VOPC_LT_U32, 18, V(9), V(3)                     ; v_cmp_lt_u32_e64 s18, v9, v3
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(8), 2                            ; v_cmp_gt_f32 vcc_lo, v8, v2
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 2, V(2), 8                    ; v_cndmask_b32 v2, v2, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 3, V(3), 9                    ; v_cndmask_b32 v3, v3, v9, vcc_lo
    DS_SWIZZLE  8, 2, SWZ_XOR(4)                                ; ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,4)
    DS_SWIZZLE  9, 3, SWZ_XOR(4)                                ; ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,4)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_F32, V(8), 2                            ; v_cmp_eq_f32 vcc_lo, v8, v2
    V_CMP_E64   VOPC_LT_U32, 18, V(9), V(3)                     ; v_cmp_lt_u32_e64 s18, v9, v3
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(8), 2                            ; v_cmp_gt_f32 vcc_lo, v8, v2
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 2, V(2), 8                    ; v_cndmask_b32 v2, v2, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 3, V(3), 9                    ; v_cndmask_b32 v3, v3, v9, vcc_lo
    DS_SWIZZLE  8, 2, SWZ_XOR(2)                                ; ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,2)
    DS_SWIZZLE  9, 3, SWZ_XOR(2)                                ; ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,2)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_F32, V(8), 2                            ; v_cmp_eq_f32 vcc_lo, v8, v2
    V_CMP_E64   VOPC_LT_U32, 18, V(9), V(3)                     ; v_cmp_lt_u32_e64 s18, v9, v3
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(8), 2                            ; v_cmp_gt_f32 vcc_lo, v8, v2
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 2, V(2), 8                    ; v_cndmask_b32 v2, v2, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 3, V(3), 9                    ; v_cndmask_b32 v3, v3, v9, vcc_lo
    DS_SWIZZLE  8, 2, SWZ_XOR(1)                                ; ds_swizzle_b32 v8, v2 offset:swizzle(SWAP,1)
    DS_SWIZZLE  9, 3, SWZ_XOR(1)                                ; ds_swizzle_b32 v9, v3 offset:swizzle(SWAP,1)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_F32, V(8), 2                            ; v_cmp_eq_f32 vcc_lo, v8, v2
    V_CMP_E64   VOPC_LT_U32, 18, V(9), V(3)                     ; v_cmp_lt_u32_e64 s18, v9, v3
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(8), 2                            ; v_cmp_gt_f32 vcc_lo, v8, v2
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 2, V(2), 8                    ; v_cndmask_b32 v2, v2, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 3, V(3), 9                    ; v_cndmask_b32 v3, v3, v9, vcc_lo
    V_VOP2      VOP2_LSHRREV_B32, 10, IK(5), 0                  ; v_lshrrev_b32 v10, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 10, IK(3), 10                 ; v_lshlrev_b32 v10, 3, v10
    DS_WRITE    DS_WRITE_B64, 10, 2, 0                          ; ds_write_b64 v10, v[2:3]
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                         ; v_mov_b32 v11, 0
    DS_READ     DS_READ_B128, 12, 11, 0                         ; ds_read_b128 v[12:15], v11
    DS_READ     DS_READ_B128, 16, 11, 16                        ; ds_read_b128 v[16:19], v11 offset:16
    DS_READ     DS_READ_B128, 20, 11, 32                        ; ds_read_b128 v[20:23], v11 offset:32
    DS_READ     DS_READ_B128, 24, 11, 48                        ; ds_read_b128 v[24:27], v11 offset:48
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_F32, V(14), 12                          ; v_cmp_eq_f32 vcc_lo, v14, v12
    V_CMP_E64   VOPC_LT_U32, 18, V(15), V(13)                   ; v_cmp_lt_u32_e64 s18, v15, v13
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(14), 12                          ; v_cmp_gt_f32 vcc_lo, v14, v12
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 12, V(12), 14                 ; v_cndmask_b32 v12, v12, v14, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 13, V(13), 15                 ; v_cndmask_b32 v13, v13, v15, vcc_lo
    V_VOPC      VOPC_EQ_F32, V(16), 12                          ; v_cmp_eq_f32 vcc_lo, v16, v12
    V_CMP_E64   VOPC_LT_U32, 18, V(17), V(13)                   ; v_cmp_lt_u32_e64 s18, v17, v13
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(16), 12                          ; v_cmp_gt_f32 vcc_lo, v16, v12
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 12, V(12), 16                 ; v_cndmask_b32 v12, v12, v16, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 13, V(13), 17                 ; v_cndmask_b32 v13, v13, v17, vcc_lo
    V_VOPC      VOPC_EQ_F32, V(18), 12                          ; v_cmp_eq_f32 vcc_lo, v18, v12
    V_CMP_E64   VOPC_LT_U32, 18, V(19), V(13)                   ; v_cmp_lt_u32_e64 s18, v19, v13
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(18), 12                          ; v_cmp_gt_f32 vcc_lo, v18, v12
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 12, V(12), 18                 ; v_cndmask_b32 v12, v12, v18, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 13, V(13), 19                 ; v_cndmask_b32 v13, v13, v19, vcc_lo
    V_VOPC      VOPC_EQ_F32, V(20), 12                          ; v_cmp_eq_f32 vcc_lo, v20, v12
    V_CMP_E64   VOPC_LT_U32, 18, V(21), V(13)                   ; v_cmp_lt_u32_e64 s18, v21, v13
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(20), 12                          ; v_cmp_gt_f32 vcc_lo, v20, v12
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 12, V(12), 20                 ; v_cndmask_b32 v12, v12, v20, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 13, V(13), 21                 ; v_cndmask_b32 v13, v13, v21, vcc_lo
    V_VOPC      VOPC_EQ_F32, V(22), 12                          ; v_cmp_eq_f32 vcc_lo, v22, v12
    V_CMP_E64   VOPC_LT_U32, 18, V(23), V(13)                   ; v_cmp_lt_u32_e64 s18, v23, v13
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(22), 12                          ; v_cmp_gt_f32 vcc_lo, v22, v12
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 12, V(12), 22                 ; v_cndmask_b32 v12, v12, v22, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 13, V(13), 23                 ; v_cndmask_b32 v13, v13, v23, vcc_lo
    V_VOPC      VOPC_EQ_F32, V(24), 12                          ; v_cmp_eq_f32 vcc_lo, v24, v12
    V_CMP_E64   VOPC_LT_U32, 18, V(25), V(13)                   ; v_cmp_lt_u32_e64 s18, v25, v13
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(24), 12                          ; v_cmp_gt_f32 vcc_lo, v24, v12
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 12, V(12), 24                 ; v_cndmask_b32 v12, v12, v24, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 13, V(13), 25                 ; v_cndmask_b32 v13, v13, v25, vcc_lo
    V_VOPC      VOPC_EQ_F32, V(26), 12                          ; v_cmp_eq_f32 vcc_lo, v26, v12
    V_CMP_E64   VOPC_LT_U32, 18, V(27), V(13)                   ; v_cmp_lt_u32_e64 s18, v27, v13
    S_SOP2      SOP2_AND_B32, 18, R_VCC_LO, 18                  ; s_and_b32 s18, vcc_lo, s18
    V_VOPC      VOPC_GT_F32, V(26), 12                          ; v_cmp_gt_f32 vcc_lo, v26, v12
    S_SOP2      SOP2_OR_B32, R_VCC_LO, R_VCC_LO, 18             ; s_or_b32 vcc_lo, vcc_lo, s18
    V_VOP2      VOP2_CNDMASK_B32, 12, V(12), 26                 ; v_cndmask_b32 v12, v12, v26, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 13, V(13), 27                 ; v_cndmask_b32 v13, v13, v27, vcc_lo
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                  ; s_mov_b32 exec_lo, 1
    S_SOP2      SOP2_LSHL_B32, 19, 2, IK(2)                     ; s_lshl_b32 s19, s2, 2
    V_VOP1      VOP1_MOV_B32, 1, 19                             ; v_mov_b32 v1, s19
    G_STOREX    GLOBAL_STORE_DWORD, 1, 12, 8, 0                 ; global_store_dword v1, v12, s[8:9]
    G_STOREX    GLOBAL_STORE_DWORD, 1, 13, 10, 0                ; global_store_dword v1, v13, s[10:11]
    S_ENDPGM                                                    ; s_endpgm
amd_argmax_code_end:
    S_CODE_END_PAD
amd_argmax_end:
%define AMD_ARGMAX_SIZE (amd_argmax_end - amd_argmax_kd)
