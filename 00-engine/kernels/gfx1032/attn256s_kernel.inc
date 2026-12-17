; attn256s_kernel.inc - RDNA2 (gfx1032).
;   attn256s: group g = split * 16 + h (grid 16 * 17 * 256): q head h (dim 256, kv head h / 8)
;   against cells [split * 128, min(count, split * 128 + 128)) of the list (count at +0, cells
;   follow). Writes part[h * 17 + split] (1040 bytes): unnormalised softmax(q K^T scale) V (256
;   f32) relative to its max, then max and sum. Groups past the count exit at once.
;   attncomb: group h: combines the ceil(count / 128) parts, * sigmoid(gate),
;   gate = qg[h * 512 + 256 + t].
;   attn256s kernarg: +0 q [16][256], +8 K cache, +16 V cache ([kvh][max_seq][256] f16), +24 part,
;     +32 P, +40 u32 max_seq, +44 f32 scale, +48 qg, +56 cell list (same as attn256's).
;   attncomb kernarg: +0 part, +8 out [16][256], +16 qg, +24 cell list
; Generated from attn256s_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_attn256s_kd, amd_attn256s_code, 64, 1664, RSRC1_GFX10(72), RSRC2_KARG_TGIDX
amd_attn256s_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX4, 16, 0, 0x30                 ; s_load_dwordx4 s[16:19], s[0:1], 0x30
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    V_VOP2      VOP2_LSHRREV_B32, 2, IK(5), 0                  ; v_lshrrev_b32_e32 v2, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 27, V(2)               ; v_readfirstlane_b32 s27, v2
    V_VOP2      VOP2_AND_B32, 2, IK(31), 0                     ; v_and_b32_e32 v2, 31, v0
    S_SOP2      SOP2_AND_B32, 30, 2, IK(15)                    ; s_and_b32 s30, s2, 15
    S_SOP2      SOP2_LSHR_B32, 31, 2, IK(4)                    ; s_lshr_b32 s31, s2, 4
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B64, 36, 10                           ; s_mov_b64 s[36:37], s[10:11]
    S_SOP1      SOP1_MOV_B32, 28, 18                           ; s_mov_b32 s28, s18
    S_SOP1      SOP1_MOV_B32, 29, 19                           ; s_mov_b32 s29, s19
    S_LOAD      SMEM_LOAD_DWORD, 19, 28, 0x0                   ; s_load_dword s19, s[28:29], 0x0
    S_SOP2      SOP2_MUL_I32, 33, 31, LIT                      ; s_mul_i32 s33, s31, 0x80
    dd          0x00000080
    S_SOP2      SOP2_LSHR_B32, 20, 30, IK(3)                   ; s_lshr_b32 s20, s30, 3
    S_SOP2      SOP2_MUL_I32, 20, 20, 14                       ; s_mul_i32 s20, s20, s14
    S_SOP2      SOP2_LSHL_B32, 21, 20, IK(8)                   ; s_lshl_b32 s21, s20, 8
    S_SOP2      SOP2_LSHL_B32, 26, 14, IK(9)                   ; s_lshl_b32 s26, s14, 9
    S_SOP2      SOP2_LSHL_B32, 25, 20, IK(4)                   ; s_lshl_b32 s25, s20, 4
    S_SOP2      SOP2_ADD_U32, 26, 26, 25                       ; s_add_u32 s26, s26, s25
    S_SOP2      SOP2_ADD_U32, 48, 6, 26                        ; s_add_u32 s48, s6, s26
    S_SOP2      SOP2_ADDC_U32, 49, 7, IK(0)                    ; s_addc_u32 s49, s7, 0
    S_SOP2      SOP2_ADD_U32, 50, 8, 26                        ; s_add_u32 s50, s8, s26
    S_SOP2      SOP2_ADDC_U32, 51, 9, IK(0)                    ; s_addc_u32 s51, s9, 0
    S_SOP2      SOP2_ADD_U32, 6, 6, 21                         ; s_add_u32 s6, s6, s21
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_ADD_U32, 8, 8, 21                         ; s_add_u32 s8, s8, s21
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_LSHL_B32, 21, 30, IK(10)                  ; s_lshl_b32 s21, s30, 10
    S_SOP2      SOP2_ADD_U32, 4, 4, 21                         ; s_add_u32 s4, s4, s21
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOPC      SOPC_CMP_GE_U32, 33, 19                        ; s_cmp_ge_u32 s33, s19
    S_CBRANCH   SOPP_CBRANCH_SCC1, .end                        ; s_cbranch_scc1 .Lend
    S_SOP2      SOP2_SUB_U32, 34, 19, 33                       ; s_sub_u32 s34, s19, s33
    S_SOP2      SOP2_MIN_U32, 34, 34, LIT                      ; s_min_u32 s34, s34, 0x80
    dd          0x00000080
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 1, 3, 0, 0x0                  ; ds_write_b32 v1, v3
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(5), 2                  ; v_lshlrev_b32_e32 v4, 5, v2
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(3), 2                  ; v_lshlrev_b32_e32 v9, 3, v2
    V_VOP2      VOP2_LSHRREV_B32, 68, IK(2), 2                 ; v_lshrrev_b32_e32 v68, 2, v2
    V_VOP2      VOP2_LSHLREV_B32, 68, IK(1), 68                ; v_lshlrev_b32_e32 v68, 1, v68
    V_VOP1      VOP1_MOV_B32, 70, V(0)                         ; v_mov_b32_e32 v70, v0
    S_SOP2      SOP2_LSHL_B32, 26, 27, IK(1)                   ; s_lshl_b32 s26, s27, 1
    V_VOP1      VOP1_MOV_B32, 71, 26                           ; v_mov_b32_e32 v71, s26
    DS_OP       DS_READ_B128, 20, 4, 0, 0, 0x0                 ; ds_read_b128 v[20:23], v4
    DS_OP       DS_READ_B128, 24, 4, 0, 0, 0x10                ; ds_read_b128 v[24:27], v4 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 22, 27, IK(2)                   ; s_lshl_b32 s22, s27, 2
.score:
    S_SOPC      SOPC_CMP_GE_U32, 22, 34                        ; s_cmp_ge_u32 s22, s34
    S_CBRANCH   SOPP_CBRANCH_SCC1, .scored                     ; s_cbranch_scc1 .Lscored
    S_SOP2      SOP2_ADD_U32, 23, 22, 33                       ; s_add_u32 s23, s22, s33
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(2)                   ; s_lshl_b32 s23, s23, 2
    S_SOP2      SOP2_ADD_U32, 23, 23, IK(4)                    ; s_add_u32 s23, s23, 4
    S_LOAD_SO   SMEM_LOAD_DWORDX4, 40, 28, 23, 0x0             ; s_load_dwordx4 s[40:43], s[28:29], s23
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(0)                    ; s_add_u32 s24, s22, 0
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 40, 40, IK(0)                ; s_cselect_b32 s40, s40, 0
    S_SOP2      SOP2_LSHL_B32, 44, 40, IK(4)                   ; s_lshl_b32 s44, s40, 4
    S_SOP2      SOP2_LSHL_B32, 40, 40, IK(8)                   ; s_lshl_b32 s40, s40, 8
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(1)                    ; s_add_u32 s24, s22, 1
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 41, 41, IK(0)                ; s_cselect_b32 s41, s41, 0
    S_SOP2      SOP2_LSHL_B32, 45, 41, IK(4)                   ; s_lshl_b32 s45, s41, 4
    S_SOP2      SOP2_LSHL_B32, 41, 41, IK(8)                   ; s_lshl_b32 s41, s41, 8
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(2)                    ; s_add_u32 s24, s22, 2
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 42, 42, IK(0)                ; s_cselect_b32 s42, s42, 0
    S_SOP2      SOP2_LSHL_B32, 46, 42, IK(4)                   ; s_lshl_b32 s46, s42, 4
    S_SOP2      SOP2_LSHL_B32, 42, 42, IK(8)                   ; s_lshl_b32 s42, s42, 8
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(3)                    ; s_add_u32 s24, s22, 3
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 43, 43, IK(0)                ; s_cselect_b32 s43, s43, 0
    S_SOP2      SOP2_LSHL_B32, 47, 43, IK(4)                   ; s_lshl_b32 s47, s43, 4
    S_SOP2      SOP2_LSHL_B32, 43, 43, IK(8)                   ; s_lshl_b32 s43, s43, 8
    V_VOP2      VOP2_ADD_NC_U32, 5, 40, 9                      ; v_add_nc_u32_e32 v5, s40, v9
    G_LOADX     GLOBAL_LOAD_DWORDX2, 32, 5, 6, 0               ; global_load_dwordx2 v[32:33], v5, s[6:7]
    V_VOP2      VOP2_ADD_NC_U32, 5, 44, 68                     ; v_add_nc_u32_e32 v5, s44, v68
    G_LOADX     GLOBAL_LOAD_USHORT, 40, 5, 48, 0               ; global_load_ushort v40, v5, s[48:49]
    V_VOP2      VOP2_ADD_NC_U32, 5, 41, 9                      ; v_add_nc_u32_e32 v5, s41, v9
    G_LOADX     GLOBAL_LOAD_DWORDX2, 34, 5, 6, 0               ; global_load_dwordx2 v[34:35], v5, s[6:7]
    V_VOP2      VOP2_ADD_NC_U32, 5, 45, 68                     ; v_add_nc_u32_e32 v5, s45, v68
    G_LOADX     GLOBAL_LOAD_USHORT, 41, 5, 48, 0               ; global_load_ushort v41, v5, s[48:49]
    V_VOP2      VOP2_ADD_NC_U32, 5, 42, 9                      ; v_add_nc_u32_e32 v5, s42, v9
    G_LOADX     GLOBAL_LOAD_DWORDX2, 36, 5, 6, 0               ; global_load_dwordx2 v[36:37], v5, s[6:7]
    V_VOP2      VOP2_ADD_NC_U32, 5, 46, 68                     ; v_add_nc_u32_e32 v5, s46, v68
    G_LOADX     GLOBAL_LOAD_USHORT, 42, 5, 48, 0               ; global_load_ushort v42, v5, s[48:49]
    V_VOP2      VOP2_ADD_NC_U32, 5, 43, 9                      ; v_add_nc_u32_e32 v5, s43, v9
    G_LOADX     GLOBAL_LOAD_DWORDX2, 38, 5, 6, 0               ; global_load_dwordx2 v[38:39], v5, s[6:7]
    V_VOP2      VOP2_ADD_NC_U32, 5, 47, 68                     ; v_add_nc_u32_e32 v5, s47, v68
    G_LOADX     GLOBAL_LOAD_USHORT, 43, 5, 48, 0               ; global_load_ushort v43, v5, s[48:49]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_CVT_F32_F16, 40, V(40)                    ; v_cvt_f32_f16_e32 v40, v40
    V_VOP3      VOP3_BFE_I32, 44, V(32), IK(0), IK(8), 0x0, 0x0 ; v_bfe_i32 v44, v32, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP3      VOP3_BFE_I32, 45, V(32), IK(8), IK(8), 0x0, 0x0 ; v_bfe_i32 v45, v32, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP3      VOP3_BFE_I32, 46, V(32), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v46, v32, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP3      VOP3_BFE_I32, 47, V(32), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v47, v32, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP2      VOP2_MUL_F32, 60, V(44), 20                    ; v_mul_f32_e32 v60, v44, v20
    V_VOP2      VOP2_FMAC_F32, 60, V(45), 21                   ; v_fmac_f32_e32 v60, v45, v21
    V_VOP2      VOP2_FMAC_F32, 60, V(46), 22                   ; v_fmac_f32_e32 v60, v46, v22
    V_VOP2      VOP2_FMAC_F32, 60, V(47), 23                   ; v_fmac_f32_e32 v60, v47, v23
    V_VOP3      VOP3_BFE_I32, 44, V(33), IK(0), IK(8), 0x0, 0x0 ; v_bfe_i32 v44, v33, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP3      VOP3_BFE_I32, 45, V(33), IK(8), IK(8), 0x0, 0x0 ; v_bfe_i32 v45, v33, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP3      VOP3_BFE_I32, 46, V(33), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v46, v33, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP3      VOP3_BFE_I32, 47, V(33), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v47, v33, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP2      VOP2_FMAC_F32, 60, V(44), 24                   ; v_fmac_f32_e32 v60, v44, v24
    V_VOP2      VOP2_FMAC_F32, 60, V(45), 25                   ; v_fmac_f32_e32 v60, v45, v25
    V_VOP2      VOP2_FMAC_F32, 60, V(46), 26                   ; v_fmac_f32_e32 v60, v46, v26
    V_VOP2      VOP2_FMAC_F32, 60, V(47), 27                   ; v_fmac_f32_e32 v60, v47, v27
    V_VOP2      VOP2_MUL_F32, 60, V(60), 40                    ; v_mul_f32_e32 v60, v60, v40
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP3      VOP3_BFE_I32, 44, V(34), IK(0), IK(8), 0x0, 0x0 ; v_bfe_i32 v44, v34, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP3      VOP3_BFE_I32, 45, V(34), IK(8), IK(8), 0x0, 0x0 ; v_bfe_i32 v45, v34, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP3      VOP3_BFE_I32, 46, V(34), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v46, v34, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP3      VOP3_BFE_I32, 47, V(34), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v47, v34, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP2      VOP2_MUL_F32, 61, V(44), 20                    ; v_mul_f32_e32 v61, v44, v20
    V_VOP2      VOP2_FMAC_F32, 61, V(45), 21                   ; v_fmac_f32_e32 v61, v45, v21
    V_VOP2      VOP2_FMAC_F32, 61, V(46), 22                   ; v_fmac_f32_e32 v61, v46, v22
    V_VOP2      VOP2_FMAC_F32, 61, V(47), 23                   ; v_fmac_f32_e32 v61, v47, v23
    V_VOP3      VOP3_BFE_I32, 44, V(35), IK(0), IK(8), 0x0, 0x0 ; v_bfe_i32 v44, v35, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP3      VOP3_BFE_I32, 45, V(35), IK(8), IK(8), 0x0, 0x0 ; v_bfe_i32 v45, v35, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP3      VOP3_BFE_I32, 46, V(35), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v46, v35, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP3      VOP3_BFE_I32, 47, V(35), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v47, v35, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP2      VOP2_FMAC_F32, 61, V(44), 24                   ; v_fmac_f32_e32 v61, v44, v24
    V_VOP2      VOP2_FMAC_F32, 61, V(45), 25                   ; v_fmac_f32_e32 v61, v45, v25
    V_VOP2      VOP2_FMAC_F32, 61, V(46), 26                   ; v_fmac_f32_e32 v61, v46, v26
    V_VOP2      VOP2_FMAC_F32, 61, V(47), 27                   ; v_fmac_f32_e32 v61, v47, v27
    V_VOP2      VOP2_MUL_F32, 61, V(61), 41                    ; v_mul_f32_e32 v61, v61, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(42)                    ; v_cvt_f32_f16_e32 v42, v42
    V_VOP3      VOP3_BFE_I32, 44, V(36), IK(0), IK(8), 0x0, 0x0 ; v_bfe_i32 v44, v36, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP3      VOP3_BFE_I32, 45, V(36), IK(8), IK(8), 0x0, 0x0 ; v_bfe_i32 v45, v36, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP3      VOP3_BFE_I32, 46, V(36), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v46, v36, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP3      VOP3_BFE_I32, 47, V(36), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v47, v36, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP2      VOP2_MUL_F32, 62, V(44), 20                    ; v_mul_f32_e32 v62, v44, v20
    V_VOP2      VOP2_FMAC_F32, 62, V(45), 21                   ; v_fmac_f32_e32 v62, v45, v21
    V_VOP2      VOP2_FMAC_F32, 62, V(46), 22                   ; v_fmac_f32_e32 v62, v46, v22
    V_VOP2      VOP2_FMAC_F32, 62, V(47), 23                   ; v_fmac_f32_e32 v62, v47, v23
    V_VOP3      VOP3_BFE_I32, 44, V(37), IK(0), IK(8), 0x0, 0x0 ; v_bfe_i32 v44, v37, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP3      VOP3_BFE_I32, 45, V(37), IK(8), IK(8), 0x0, 0x0 ; v_bfe_i32 v45, v37, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP3      VOP3_BFE_I32, 46, V(37), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v46, v37, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP3      VOP3_BFE_I32, 47, V(37), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v47, v37, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP2      VOP2_FMAC_F32, 62, V(44), 24                   ; v_fmac_f32_e32 v62, v44, v24
    V_VOP2      VOP2_FMAC_F32, 62, V(45), 25                   ; v_fmac_f32_e32 v62, v45, v25
    V_VOP2      VOP2_FMAC_F32, 62, V(46), 26                   ; v_fmac_f32_e32 v62, v46, v26
    V_VOP2      VOP2_FMAC_F32, 62, V(47), 27                   ; v_fmac_f32_e32 v62, v47, v27
    V_VOP2      VOP2_MUL_F32, 62, V(62), 42                    ; v_mul_f32_e32 v62, v62, v42
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP3      VOP3_BFE_I32, 44, V(38), IK(0), IK(8), 0x0, 0x0 ; v_bfe_i32 v44, v38, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP3      VOP3_BFE_I32, 45, V(38), IK(8), IK(8), 0x0, 0x0 ; v_bfe_i32 v45, v38, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP3      VOP3_BFE_I32, 46, V(38), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v46, v38, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP3      VOP3_BFE_I32, 47, V(38), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v47, v38, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP2      VOP2_MUL_F32, 63, V(44), 20                    ; v_mul_f32_e32 v63, v44, v20
    V_VOP2      VOP2_FMAC_F32, 63, V(45), 21                   ; v_fmac_f32_e32 v63, v45, v21
    V_VOP2      VOP2_FMAC_F32, 63, V(46), 22                   ; v_fmac_f32_e32 v63, v46, v22
    V_VOP2      VOP2_FMAC_F32, 63, V(47), 23                   ; v_fmac_f32_e32 v63, v47, v23
    V_VOP3      VOP3_BFE_I32, 44, V(39), IK(0), IK(8), 0x0, 0x0 ; v_bfe_i32 v44, v39, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP3      VOP3_BFE_I32, 45, V(39), IK(8), IK(8), 0x0, 0x0 ; v_bfe_i32 v45, v39, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP3      VOP3_BFE_I32, 46, V(39), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v46, v39, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP3      VOP3_BFE_I32, 47, V(39), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v47, v39, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP2      VOP2_FMAC_F32, 63, V(44), 24                   ; v_fmac_f32_e32 v63, v44, v24
    V_VOP2      VOP2_FMAC_F32, 63, V(45), 25                   ; v_fmac_f32_e32 v63, v45, v25
    V_VOP2      VOP2_FMAC_F32, 63, V(46), 26                   ; v_fmac_f32_e32 v63, v46, v26
    V_VOP2      VOP2_FMAC_F32, 63, V(47), 27                   ; v_fmac_f32_e32 v63, v47, v27
    V_VOP2      VOP2_MUL_F32, 63, V(63), 43                    ; v_mul_f32_e32 v63, v63, v43
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x401f           ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x401f           ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x401f           ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x401f           ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x201f           ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x201f           ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x201f           ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x201f           ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x101f           ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x101f           ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x101f           ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x101f           ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x81f            ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x81f            ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x81f            ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x81f            ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x41f            ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x41f            ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x41f            ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x41f            ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    S_SOP2      SOP2_LSHL_B32, 23, 22, IK(2)                   ; s_lshl_b32 s23, s22, 2
    V_VOP1      VOP1_MOV_B32, 7, 23                            ; v_mov_b32_e32 v7, s23
    V_VOP2      VOP2_MUL_F32, 60, 15, 60                       ; v_mul_f32_e32 v60, s15, v60
    DS_OP       DS_WRITE_B32, 0, 7, 60, 0, 0x400               ; ds_write_b32 v7, v60 offset:1024
    V_VOP2      VOP2_MUL_F32, 61, 15, 61                       ; v_mul_f32_e32 v61, s15, v61
    DS_OP       DS_WRITE_B32, 0, 7, 61, 0, 0x404               ; ds_write_b32 v7, v61 offset:1028
    V_VOP2      VOP2_MUL_F32, 62, 15, 62                       ; v_mul_f32_e32 v62, s15, v62
    DS_OP       DS_WRITE_B32, 0, 7, 62, 0, 0x408               ; ds_write_b32 v7, v62 offset:1032
    V_VOP2      VOP2_MUL_F32, 63, 15, 63                       ; v_mul_f32_e32 v63, s15, v63
    DS_OP       DS_WRITE_B32, 0, 7, 63, 0, 0x40c               ; ds_write_b32 v7, v63 offset:1036
    S_SOP2      SOP2_ADD_U32, 22, 22, IK(32)                   ; s_add_u32 s22, s22, 32
    S_CBRANCH   SOPP_BRANCH, .score                            ; s_branch .Lscore
.scored:
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 6, LIT                           ; v_mov_b32_e32 v6, 0xff800000
    dd          0xFF800000
    V_VOPC      VOPC_GT_U32, 34, 0                             ; v_cmp_gt_u32_e32 vcc_lo, s34, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    DS_OP       DS_READ_B32, 6, 1, 0, 0, 0x400                 ; ds_read_b32 v6, v1 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    V_VOP2      VOP2_LSHRREV_B32, 10, IK(5), 0                 ; v_lshrrev_b32_e32 v10, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 10, IK(2), 10                ; v_lshlrev_b32_e32 v10, 2, v10
    DS_OP       DS_WRITE_B32, 0, 10, 6, 0, 0x640               ; ds_write_b32 v10, v6 offset:1600
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                        ; v_mov_b32_e32 v11, 0
    DS_OP       DS_READ_B128, 12, 11, 0, 0, 0x640              ; ds_read_b128 v[12:15], v11 offset:1600
    DS_OP       DS_READ_B128, 16, 11, 0, 0, 0x650              ; ds_read_b128 v[16:19], v11 offset:1616
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 13                    ; v_max_f32_e32 v12, v12, v13
    V_VOP2      VOP2_MAX_F32, 12, V(14), 12                    ; v_max_f32_e32 v12, v14, v12
    V_VOP2      VOP2_MAX_F32, 12, V(15), 12                    ; v_max_f32_e32 v12, v15, v12
    V_VOP2      VOP2_MAX_F32, 12, V(16), 12                    ; v_max_f32_e32 v12, v16, v12
    V_VOP2      VOP2_MAX_F32, 12, V(17), 12                    ; v_max_f32_e32 v12, v17, v12
    V_VOP2      VOP2_MAX_F32, 12, V(18), 12                    ; v_max_f32_e32 v12, v18, v12
    V_VOP2      VOP2_MAX_F32, 12, V(19), 12                    ; v_max_f32_e32 v12, v19, v12
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    V_VOPC      VOPC_GT_U32, 34, 0                             ; v_cmp_gt_u32_e32 vcc_lo, s34, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    DS_OP       DS_READ_B32, 8, 1, 0, 0, 0x400                 ; ds_read_b32 v8, v1 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_F32, 8, V(8), 12                      ; v_sub_f32_e32 v8, v8, v12
    V_VOP2      VOP2_MUL_F32, 8, LIT, 8                        ; v_mul_f32_e32 v8, 0x3fb8aa3b, v8
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 8, V(8)                          ; v_exp_f32_e32 v8, v8
    V_VOP1      VOP1_MOV_B32, 6, V(8)                          ; v_mov_b32_e32 v6, v8
    DS_OP       DS_WRITE_B32, 0, 1, 8, 0, 0x400                ; ds_write_b32 v1, v8 offset:1024
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    V_VOPC      VOPC_GT_U32, IK(8), 0                          ; v_cmp_gt_u32_e32 vcc_lo, 8, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    S_SOP2      SOP2_LSHL_B32, 23, 34, IK(2)                   ; s_lshl_b32 s23, s34, 2
    V_VOP2      VOP2_ADD_NC_U32, 9, 23, 1                      ; v_add_nc_u32_e32 v9, s23, v1
    V_VOP1      VOP1_MOV_B32, 8, IK(0)                         ; v_mov_b32_e32 v8, 0
    DS_OP       DS_WRITE_B32, 0, 9, 8, 0, 0x400                ; ds_write_b32 v9, v8 offset:1024
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_WRITE_B32, 0, 10, 6, 0, 0x660               ; ds_write_b32 v10, v6 offset:1632
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 16, 11, 0, 0, 0x660              ; ds_read_b128 v[16:19], v11 offset:1632
    DS_OP       DS_READ_B128, 60, 11, 0, 0, 0x670              ; ds_read_b128 v[60:63], v11 offset:1648
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 13, V(16), 17                    ; v_add_f32_e32 v13, v16, v17
    V_VOP2      VOP2_ADD_F32, 13, V(18), 13                    ; v_add_f32_e32 v13, v18, v13
    V_VOP2      VOP2_ADD_F32, 13, V(19), 13                    ; v_add_f32_e32 v13, v19, v13
    V_VOP2      VOP2_ADD_F32, 13, V(60), 13                    ; v_add_f32_e32 v13, v60, v13
    V_VOP2      VOP2_ADD_F32, 13, V(61), 13                    ; v_add_f32_e32 v13, v61, v13
    V_VOP2      VOP2_ADD_F32, 13, V(62), 13                    ; v_add_f32_e32 v13, v62, v13
    V_VOP2      VOP2_ADD_F32, 13, V(63), 13                    ; v_add_f32_e32 v13, v63, v13
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    S_SOP1      SOP1_MOV_B32, 22, IK(0)                        ; s_mov_b32 s22, 0
.pv:
    S_SOP2      SOP2_ADD_U32, 23, 22, 33                       ; s_add_u32 s23, s22, s33
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(2)                   ; s_lshl_b32 s23, s23, 2
    S_SOP2      SOP2_ADD_U32, 23, 23, IK(4)                    ; s_add_u32 s23, s23, 4
    S_LOAD_SO   SMEM_LOAD_DWORDX8, 40, 28, 23, 0x0             ; s_load_dwordx8 s[40:47], s[28:29], s23
    S_SOP2      SOP2_LSHL_B32, 25, 22, IK(2)                   ; s_lshl_b32 s25, s22, 2
    V_VOP1      VOP1_MOV_B32, 7, 25                            ; v_mov_b32_e32 v7, s25
    DS_OP       DS_READ_B128, 50, 7, 0, 0, 0x400               ; ds_read_b128 v[50:53], v7 offset:1024
    DS_OP       DS_READ_B128, 54, 7, 0, 0, 0x410               ; ds_read_b128 v[54:57], v7 offset:1040
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(0)                    ; s_add_u32 s24, s22, 0
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 40, 40, IK(0)                ; s_cselect_b32 s40, s40, 0
    S_SOP2      SOP2_LSHL_B32, 40, 40, IK(4)                   ; s_lshl_b32 s40, s40, 4
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(1)                    ; s_add_u32 s24, s22, 1
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 41, 41, IK(0)                ; s_cselect_b32 s41, s41, 0
    S_SOP2      SOP2_LSHL_B32, 41, 41, IK(4)                   ; s_lshl_b32 s41, s41, 4
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(2)                    ; s_add_u32 s24, s22, 2
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 42, 42, IK(0)                ; s_cselect_b32 s42, s42, 0
    S_SOP2      SOP2_LSHL_B32, 42, 42, IK(4)                   ; s_lshl_b32 s42, s42, 4
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(3)                    ; s_add_u32 s24, s22, 3
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 43, 43, IK(0)                ; s_cselect_b32 s43, s43, 0
    S_SOP2      SOP2_LSHL_B32, 43, 43, IK(4)                   ; s_lshl_b32 s43, s43, 4
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(4)                    ; s_add_u32 s24, s22, 4
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 44, 44, IK(0)                ; s_cselect_b32 s44, s44, 0
    S_SOP2      SOP2_LSHL_B32, 44, 44, IK(4)                   ; s_lshl_b32 s44, s44, 4
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(5)                    ; s_add_u32 s24, s22, 5
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 45, 45, IK(0)                ; s_cselect_b32 s45, s45, 0
    S_SOP2      SOP2_LSHL_B32, 45, 45, IK(4)                   ; s_lshl_b32 s45, s45, 4
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(6)                    ; s_add_u32 s24, s22, 6
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 46, 46, IK(0)                ; s_cselect_b32 s46, s46, 0
    S_SOP2      SOP2_LSHL_B32, 46, 46, IK(4)                   ; s_lshl_b32 s46, s46, 4
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(7)                    ; s_add_u32 s24, s22, 7
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 47, 47, IK(0)                ; s_cselect_b32 s47, s47, 0
    S_SOP2      SOP2_LSHL_B32, 47, 47, IK(4)                   ; s_lshl_b32 s47, s47, 4
    V_VOP3      VOP3_LSHL_ADD_U32, 30, 40, IK(4), V(70), 0x0, 0x0 ; v_lshl_add_u32 v30, s40, 4, v70
    G_LOADX     GLOBAL_LOAD_SBYTE, 40, 30, 8, 0                ; global_load_sbyte v40, v30, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 30, 40, 71                    ; v_add_nc_u32_e32 v30, s40, v71
    G_LOADX     GLOBAL_LOAD_USHORT, 20, 30, 50, 0              ; global_load_ushort v20, v30, s[50:51]
    V_VOP3      VOP3_LSHL_ADD_U32, 31, 41, IK(4), V(70), 0x0, 0x0 ; v_lshl_add_u32 v31, s41, 4, v70
    G_LOADX     GLOBAL_LOAD_SBYTE, 41, 31, 8, 0                ; global_load_sbyte v41, v31, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 31, 41, 71                    ; v_add_nc_u32_e32 v31, s41, v71
    G_LOADX     GLOBAL_LOAD_USHORT, 21, 31, 50, 0              ; global_load_ushort v21, v31, s[50:51]
    V_VOP3      VOP3_LSHL_ADD_U32, 32, 42, IK(4), V(70), 0x0, 0x0 ; v_lshl_add_u32 v32, s42, 4, v70
    G_LOADX     GLOBAL_LOAD_SBYTE, 42, 32, 8, 0                ; global_load_sbyte v42, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 32, 42, 71                    ; v_add_nc_u32_e32 v32, s42, v71
    G_LOADX     GLOBAL_LOAD_USHORT, 22, 32, 50, 0              ; global_load_ushort v22, v32, s[50:51]
    V_VOP3      VOP3_LSHL_ADD_U32, 33, 43, IK(4), V(70), 0x0, 0x0 ; v_lshl_add_u32 v33, s43, 4, v70
    G_LOADX     GLOBAL_LOAD_SBYTE, 43, 33, 8, 0                ; global_load_sbyte v43, v33, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 33, 43, 71                    ; v_add_nc_u32_e32 v33, s43, v71
    G_LOADX     GLOBAL_LOAD_USHORT, 23, 33, 50, 0              ; global_load_ushort v23, v33, s[50:51]
    V_VOP3      VOP3_LSHL_ADD_U32, 34, 44, IK(4), V(70), 0x0, 0x0 ; v_lshl_add_u32 v34, s44, 4, v70
    G_LOADX     GLOBAL_LOAD_SBYTE, 44, 34, 8, 0                ; global_load_sbyte v44, v34, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 34, 44, 71                    ; v_add_nc_u32_e32 v34, s44, v71
    G_LOADX     GLOBAL_LOAD_USHORT, 24, 34, 50, 0              ; global_load_ushort v24, v34, s[50:51]
    V_VOP3      VOP3_LSHL_ADD_U32, 35, 45, IK(4), V(70), 0x0, 0x0 ; v_lshl_add_u32 v35, s45, 4, v70
    G_LOADX     GLOBAL_LOAD_SBYTE, 45, 35, 8, 0                ; global_load_sbyte v45, v35, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 35, 45, 71                    ; v_add_nc_u32_e32 v35, s45, v71
    G_LOADX     GLOBAL_LOAD_USHORT, 25, 35, 50, 0              ; global_load_ushort v25, v35, s[50:51]
    V_VOP3      VOP3_LSHL_ADD_U32, 36, 46, IK(4), V(70), 0x0, 0x0 ; v_lshl_add_u32 v36, s46, 4, v70
    G_LOADX     GLOBAL_LOAD_SBYTE, 46, 36, 8, 0                ; global_load_sbyte v46, v36, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 36, 46, 71                    ; v_add_nc_u32_e32 v36, s46, v71
    G_LOADX     GLOBAL_LOAD_USHORT, 26, 36, 50, 0              ; global_load_ushort v26, v36, s[50:51]
    V_VOP3      VOP3_LSHL_ADD_U32, 37, 47, IK(4), V(70), 0x0, 0x0 ; v_lshl_add_u32 v37, s47, 4, v70
    G_LOADX     GLOBAL_LOAD_SBYTE, 47, 37, 8, 0                ; global_load_sbyte v47, v37, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 37, 47, 71                    ; v_add_nc_u32_e32 v37, s47, v71
    G_LOADX     GLOBAL_LOAD_USHORT, 27, 37, 50, 0              ; global_load_ushort v27, v37, s[50:51]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_CVT_F32_I32, 40, V(40)                    ; v_cvt_f32_i32_e32 v40, v40
    V_VOP1      VOP1_CVT_F32_F16, 20, V(20)                    ; v_cvt_f32_f16_e32 v20, v20
    V_VOP2      VOP2_MUL_F32, 20, V(50), 20                    ; v_mul_f32_e32 v20, v50, v20
    V_VOP2      VOP2_FMAC_F32, 6, V(20), 40                    ; v_fmac_f32_e32 v6, v20, v40
    V_VOP1      VOP1_CVT_F32_I32, 41, V(41)                    ; v_cvt_f32_i32_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 21, V(21)                    ; v_cvt_f32_f16_e32 v21, v21
    V_VOP2      VOP2_MUL_F32, 21, V(51), 21                    ; v_mul_f32_e32 v21, v51, v21
    V_VOP2      VOP2_FMAC_F32, 6, V(21), 41                    ; v_fmac_f32_e32 v6, v21, v41
    V_VOP1      VOP1_CVT_F32_I32, 42, V(42)                    ; v_cvt_f32_i32_e32 v42, v42
    V_VOP1      VOP1_CVT_F32_F16, 22, V(22)                    ; v_cvt_f32_f16_e32 v22, v22
    V_VOP2      VOP2_MUL_F32, 22, V(52), 22                    ; v_mul_f32_e32 v22, v52, v22
    V_VOP2      VOP2_FMAC_F32, 6, V(22), 42                    ; v_fmac_f32_e32 v6, v22, v42
    V_VOP1      VOP1_CVT_F32_I32, 43, V(43)                    ; v_cvt_f32_i32_e32 v43, v43
    V_VOP1      VOP1_CVT_F32_F16, 23, V(23)                    ; v_cvt_f32_f16_e32 v23, v23
    V_VOP2      VOP2_MUL_F32, 23, V(53), 23                    ; v_mul_f32_e32 v23, v53, v23
    V_VOP2      VOP2_FMAC_F32, 6, V(23), 43                    ; v_fmac_f32_e32 v6, v23, v43
    V_VOP1      VOP1_CVT_F32_I32, 44, V(44)                    ; v_cvt_f32_i32_e32 v44, v44
    V_VOP1      VOP1_CVT_F32_F16, 24, V(24)                    ; v_cvt_f32_f16_e32 v24, v24
    V_VOP2      VOP2_MUL_F32, 24, V(54), 24                    ; v_mul_f32_e32 v24, v54, v24
    V_VOP2      VOP2_FMAC_F32, 6, V(24), 44                    ; v_fmac_f32_e32 v6, v24, v44
    V_VOP1      VOP1_CVT_F32_I32, 45, V(45)                    ; v_cvt_f32_i32_e32 v45, v45
    V_VOP1      VOP1_CVT_F32_F16, 25, V(25)                    ; v_cvt_f32_f16_e32 v25, v25
    V_VOP2      VOP2_MUL_F32, 25, V(55), 25                    ; v_mul_f32_e32 v25, v55, v25
    V_VOP2      VOP2_FMAC_F32, 6, V(25), 45                    ; v_fmac_f32_e32 v6, v25, v45
    V_VOP1      VOP1_CVT_F32_I32, 46, V(46)                    ; v_cvt_f32_i32_e32 v46, v46
    V_VOP1      VOP1_CVT_F32_F16, 26, V(26)                    ; v_cvt_f32_f16_e32 v26, v26
    V_VOP2      VOP2_MUL_F32, 26, V(56), 26                    ; v_mul_f32_e32 v26, v56, v26
    V_VOP2      VOP2_FMAC_F32, 6, V(26), 46                    ; v_fmac_f32_e32 v6, v26, v46
    V_VOP1      VOP1_CVT_F32_I32, 47, V(47)                    ; v_cvt_f32_i32_e32 v47, v47
    V_VOP1      VOP1_CVT_F32_F16, 27, V(27)                    ; v_cvt_f32_f16_e32 v27, v27
    V_VOP2      VOP2_MUL_F32, 27, V(57), 27                    ; v_mul_f32_e32 v27, v57, v27
    V_VOP2      VOP2_FMAC_F32, 6, V(27), 47                    ; v_fmac_f32_e32 v6, v27, v47
    S_SOP2      SOP2_ADD_U32, 22, 22, IK(8)                    ; s_add_u32 s22, s22, 8
    S_SOPC      SOPC_CMP_LT_U32, 22, 34                        ; s_cmp_lt_u32 s22, s34
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pv                         ; s_cbranch_scc1 .Lpv
    S_SOP2      SOP2_ADD_U32, 35, 19, LIT                      ; s_add_u32 s35, s19, 0x7f
    dd          0x0000007F
    S_SOP2      SOP2_LSHR_B32, 35, 35, IK(7)                   ; s_lshr_b32 s35, s35, 7
    S_SOPC      SOPC_CMP_EQ_U32, 35, IK(1)                     ; s_cmp_eq_u32 s35, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .multi                      ; s_cbranch_scc0 .Lmulti
    S_SOP2      SOP2_LSHL_B32, 21, 30, IK(10)                  ; s_lshl_b32 s21, s30, 10
    S_SOP2      SOP2_ADD_U32, 6, 12, 21                        ; s_add_u32 s6, s12, s21
    S_SOP2      SOP2_ADDC_U32, 7, 13, IK(0)                    ; s_addc_u32 s7, s13, 0
    S_SOP2      SOP2_LSHL_B32, 21, 30, IK(11)                  ; s_lshl_b32 s21, s30, 11
    S_SOP2      SOP2_ADD_U32, 8, 16, 21                        ; s_add_u32 s8, s16, s21
    S_SOP2      SOP2_ADDC_U32, 9, 17, IK(0)                    ; s_addc_u32 s9, s17, 0
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 1                     ; v_add_nc_u32_e32 v5, 0x400, v1
    dd          0x00000400
    G_LOADX     GLOBAL_LOAD_DWORD, 40, 5, 8, 0                 ; global_load_dword v40, v5, s[8:9]
    V_VOP1      VOP1_RCP_F32, 14, V(13)                        ; v_rcp_f32_e32 v14, v13
    V_VOP2      VOP2_MUL_F32, 6, V(6), 14                      ; v_mul_f32_e32 v6, v6, v14
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 40, LIT, 40                      ; v_mul_f32_e32 v40, 0xbfb8aa3b, v40
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 40, V(40)                        ; v_exp_f32_e32 v40, v40
    V_VOP2      VOP2_ADD_F32, 40, 242, 40                      ; v_add_f32_e32 v40, 1.0, v40
    V_VOP1      VOP1_RCP_F32, 40, V(40)                        ; v_rcp_f32_e32 v40, v40
    V_VOP2      VOP2_MUL_F32, 6, V(6), 40                      ; v_mul_f32_e32 v6, v6, v40
    G_STOREX    GLOBAL_STORE_DWORD, 1, 6, 6, 0                 ; global_store_dword v1, v6, s[6:7]
    S_ENDPGM                                                   ; s_endpgm
.multi:
    S_SOP2      SOP2_MUL_I32, 23, 30, LIT                      ; s_mul_i32 s23, s30, 0x4510
    dd          0x00004510
    S_SOP2      SOP2_ADD_U32, 4, 36, 23                        ; s_add_u32 s4, s36, s23
    S_SOP2      SOP2_ADDC_U32, 5, 37, IK(0)                    ; s_addc_u32 s5, s37, 0
    S_SOP2      SOP2_MUL_I32, 25, 31, LIT                      ; s_mul_i32 s25, s31, 0x410
    dd          0x00000410
    S_SOP2      SOP2_ADD_U32, 10, 4, 25                        ; s_add_u32 s10, s4, s25
    S_SOP2      SOP2_ADDC_U32, 11, 5, IK(0)                    ; s_addc_u32 s11, s5, 0
    G_STOREX_GLC GLOBAL_STORE_DWORD, 1, 6, 10, 0                ; global_store_dword v1, v6, s[10:11] glc
    V_VOPC      VOPC_EQ_U32, IK(0), 0                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    V_VOP1      VOP1_MOV_B32, 14, IK(0)                        ; v_mov_b32_e32 v14, 0
    G_STOREX_GLC GLOBAL_STORE_DWORDX2, 14, 12, 10, 1024         ; global_store_dwordx2 v14, v[12:13], s[10:11] offset:1024 glc
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    S_SOPK      SOPK_WAITCNT_VSCNT, R_NULL, 0x0                ; s_waitcnt_vscnt null, 0x0
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_EQ_U32, IK(0), 0                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .skip_atom                 ; s_cbranch_execz .Lskip_atom
    S_SOP2      SOP2_LSHL_B32, 38, 30, IK(2)                   ; s_lshl_b32 s38, s30, 2
    S_SOP2      SOP2_ADD_U32, 38, 38, LIT                      ; s_add_u32 s38, s38, 0x45100
    dd          0x00045100
    V_VOP1      VOP1_MOV_B32, 14, 38                           ; v_mov_b32_e32 v14, s38
    V_VOP1      VOP1_MOV_B32, 16, IK(1)                        ; v_mov_b32_e32 v16, 1
    G_ATOMIC_GLC GLOBAL_ATOMIC_ADD, 15, 14, 16, 36, 0           ; global_atomic_add v15, v14, v16, s[36:37] glc
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 38, V(15)              ; v_readfirstlane_b32 s38, v15
    S_SOP2      SOP2_SUB_U32, 39, 35, IK(1)                    ; s_sub_u32 s39, s35, 1
    S_SOPC      SOPC_CMP_EQ_U32, 38, 39                        ; s_cmp_eq_u32 s38, s39
    S_SOP2      SOP2_CSELECT_B32, 38, IK(1), IK(0)             ; s_cselect_b32 s38, 1, 0
    V_VOP1      VOP1_MOV_B32, 15, 38                           ; v_mov_b32_e32 v15, s38
    DS_OP       DS_WRITE_B32, 0, 11, 15, 0, 0x0                ; ds_write_b32 v11, v15
    S_SOPC      SOPC_CMP_EQ_U32, 38, IK(0)                     ; s_cmp_eq_u32 s38, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .skip_atom                  ; s_cbranch_scc1 .Lskip_atom
    V_VOP1      VOP1_MOV_B32, 16, IK(0)                        ; v_mov_b32_e32 v16, 0
    G_STOREX_GLC GLOBAL_STORE_DWORD, 14, 16, 36, 0              ; global_store_dword v14, v16, s[36:37] glc
.skip_atom:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B32, 15, 11, 0, 0, 0x0                 ; ds_read_b32 v15, v11
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 38, V(15)              ; v_readfirstlane_b32 s38, v15
    S_SOPC      SOPC_CMP_EQ_U32, 38, IK(0)                     ; s_cmp_eq_u32 s38, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .end                        ; s_cbranch_scc1 .Lend
    S_SOP2      SOP2_LSHL_B32, 21, 30, IK(10)                  ; s_lshl_b32 s21, s30, 10
    S_SOP2      SOP2_ADD_U32, 6, 12, 21                        ; s_add_u32 s6, s12, s21
    S_SOP2      SOP2_ADDC_U32, 7, 13, IK(0)                    ; s_addc_u32 s7, s13, 0
    S_SOP2      SOP2_LSHL_B32, 21, 30, IK(11)                  ; s_lshl_b32 s21, s30, 11
    S_SOP2      SOP2_ADD_U32, 8, 16, 21                        ; s_add_u32 s8, s16, s21
    S_SOP2      SOP2_ADDC_U32, 9, 17, IK(0)                    ; s_addc_u32 s9, s17, 0
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 1                     ; v_add_nc_u32_e32 v5, 0x400, v1
    dd          0x00000400
    G_LOADX     GLOBAL_LOAD_DWORD, 40, 5, 8, 0                 ; global_load_dword v40, v5, s[8:9]
    V_VOP1      VOP1_MOV_B32, 10, LIT                          ; v_mov_b32_e32 v10, 0xf149f2ca
    dd          0xF149F2CA
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                        ; v_mov_b32_e32 v11, 0
    V_VOPC      VOPC_GT_U32, 35, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s35, v2
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    V_VOP2      VOP2_MUL_U32_U24, 3, LIT, 2                    ; v_mul_u32_u24_e32 v3, 0x410, v2
    dd          0x00000410
    G_LOADX_GLC GLOBAL_LOAD_DWORDX2, 10, 3, 4, 1024            ; global_load_dwordx2 v[10:11], v3, s[4:5] offset:1024 glc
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
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(0)                     ; s_cmp_le_u32 s35, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 20, 3, 4, 0                 ; global_load_dword v20, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(1)                     ; s_cmp_le_u32 s35, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 21, 3, 4, 0                 ; global_load_dword v21, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(2)                     ; s_cmp_le_u32 s35, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 22, 3, 4, 0                 ; global_load_dword v22, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(3)                     ; s_cmp_le_u32 s35, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 23, 3, 4, 0                 ; global_load_dword v23, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(4)                     ; s_cmp_le_u32 s35, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 24, 3, 4, 0                 ; global_load_dword v24, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(5)                     ; s_cmp_le_u32 s35, 5
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 25, 3, 4, 0                 ; global_load_dword v25, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(6)                     ; s_cmp_le_u32 s35, 6
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 26, 3, 4, 0                 ; global_load_dword v26, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(7)                     ; s_cmp_le_u32 s35, 7
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 27, 3, 4, 0                 ; global_load_dword v27, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(8)                     ; s_cmp_le_u32 s35, 8
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 28, 3, 4, 0                 ; global_load_dword v28, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(9)                     ; s_cmp_le_u32 s35, 9
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 29, 3, 4, 0                 ; global_load_dword v29, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(10)                    ; s_cmp_le_u32 s35, 10
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 30, 3, 4, 0                 ; global_load_dword v30, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(11)                    ; s_cmp_le_u32 s35, 11
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 31, 3, 4, 0                 ; global_load_dword v31, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(12)                    ; s_cmp_le_u32 s35, 12
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 32, 3, 4, 0                 ; global_load_dword v32, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(13)                    ; s_cmp_le_u32 s35, 13
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 33, 3, 4, 0                 ; global_load_dword v33, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(14)                    ; s_cmp_le_u32 s35, 14
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 34, 3, 4, 0                 ; global_load_dword v34, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(15)                    ; s_cmp_le_u32 s35, 15
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 35, 3, 4, 0                 ; global_load_dword v35, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(16)                    ; s_cmp_le_u32 s35, 16
    S_CBRANCH   SOPP_CBRANCH_SCC1, .w                          ; s_cbranch_scc1 .Lw
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 36, 3, 4, 0                 ; global_load_dword v36, v3, s[4:5] glc
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x410, v3
    dd          0x00000410
.w:
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(0)                     ; s_cmp_le_u32 s35, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(0), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 0
    V_VOP2      VOP2_FMAC_F32, 6, 30, 20                       ; v_fmac_f32_e32 v6, s30, v20
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(1)                     ; s_cmp_le_u32 s35, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(1), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 1
    V_VOP2      VOP2_FMAC_F32, 6, 30, 21                       ; v_fmac_f32_e32 v6, s30, v21
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(2)                     ; s_cmp_le_u32 s35, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(2), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 2
    V_VOP2      VOP2_FMAC_F32, 6, 30, 22                       ; v_fmac_f32_e32 v6, s30, v22
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(3)                     ; s_cmp_le_u32 s35, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(3), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 3
    V_VOP2      VOP2_FMAC_F32, 6, 30, 23                       ; v_fmac_f32_e32 v6, s30, v23
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(4)                     ; s_cmp_le_u32 s35, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(4), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 4
    V_VOP2      VOP2_FMAC_F32, 6, 30, 24                       ; v_fmac_f32_e32 v6, s30, v24
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(5)                     ; s_cmp_le_u32 s35, 5
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(5), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 5
    V_VOP2      VOP2_FMAC_F32, 6, 30, 25                       ; v_fmac_f32_e32 v6, s30, v25
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(6)                     ; s_cmp_le_u32 s35, 6
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(6), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 6
    V_VOP2      VOP2_FMAC_F32, 6, 30, 26                       ; v_fmac_f32_e32 v6, s30, v26
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(7)                     ; s_cmp_le_u32 s35, 7
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(7), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 7
    V_VOP2      VOP2_FMAC_F32, 6, 30, 27                       ; v_fmac_f32_e32 v6, s30, v27
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(8)                     ; s_cmp_le_u32 s35, 8
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(8), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 8
    V_VOP2      VOP2_FMAC_F32, 6, 30, 28                       ; v_fmac_f32_e32 v6, s30, v28
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(9)                     ; s_cmp_le_u32 s35, 9
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(9), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 9
    V_VOP2      VOP2_FMAC_F32, 6, 30, 29                       ; v_fmac_f32_e32 v6, s30, v29
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(10)                    ; s_cmp_le_u32 s35, 10
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(10), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 10
    V_VOP2      VOP2_FMAC_F32, 6, 30, 30                       ; v_fmac_f32_e32 v6, s30, v30
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(11)                    ; s_cmp_le_u32 s35, 11
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(11), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 11
    V_VOP2      VOP2_FMAC_F32, 6, 30, 31                       ; v_fmac_f32_e32 v6, s30, v31
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(12)                    ; s_cmp_le_u32 s35, 12
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(12), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 12
    V_VOP2      VOP2_FMAC_F32, 6, 30, 32                       ; v_fmac_f32_e32 v6, s30, v32
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(13)                    ; s_cmp_le_u32 s35, 13
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(13), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 13
    V_VOP2      VOP2_FMAC_F32, 6, 30, 33                       ; v_fmac_f32_e32 v6, s30, v33
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(14)                    ; s_cmp_le_u32 s35, 14
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(14), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 14
    V_VOP2      VOP2_FMAC_F32, 6, 30, 34                       ; v_fmac_f32_e32 v6, s30, v34
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(15)                    ; s_cmp_le_u32 s35, 15
    S_CBRANCH   SOPP_CBRANCH_SCC1, .d                          ; s_cbranch_scc1 .Ld
    V_VOP3      VOP3_READLANE_B32, 30, V(13), IK(15), IK(0), 0x0, 0x0 ; v_readlane_b32 s30, v13, 15
    V_VOP2      VOP2_FMAC_F32, 6, 30, 35                       ; v_fmac_f32_e32 v6, s30, v35
    S_SOPC      SOPC_CMP_LE_U32, 35, IK(16)                    ; s_cmp_le_u32 s35, 16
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
.end:
    S_ENDPGM                                                   ; s_endpgm
amd_attn256s_code_end:
    S_CODE_END_PAD
amd_attn256s_end:
%define AMD_ATTN256S_SIZE (amd_attn256s_end - amd_attn256s_kd)
