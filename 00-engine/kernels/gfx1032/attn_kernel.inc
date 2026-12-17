; attn_kernel.inc - decode attention, one q head per workgroup. RDNA2 (gfx1032).
;   kernarg +0 q (f32 heads of 128), +8 K cache, +16 V cache (layer base, [kvh][max_seq][128]),
;           +24 out (f32 heads of 128), +32 P (+8 u32 n = pos + 1),
;           +40 u32 max_seq (multiple of 8), +44 u32 log2(nq / nkv), +48 f32 1/sqrt(128)
; Launch: nq workgroups of 256; dispatch LDS = 576 + 4 * max_seq bytes
;   LDS: +0 max partials, +32 sum partials, +64 q (later: second-half partial o), +576 scores.
; Phase 1: thread t scores rows t, t+256, ... (rows n..n8-1 get -inf). Phase 2: p = exp(s - max).
; Phase 3: thread (half, d) sums p[t] V[t][d] over t = half, half+2, ...; row index clamped
; to n-1 so unwritten cache rows never feed NaN into 0 * V.
; While more than 64 rows are left, .pv32 issues 32 V loads per wave before it waits (those rows are
; all < n, so it needs no clamp); .pv sums the last 1..64 rows. Both add in row order.
; Generated from attn_kernel.s by the s2inc translator; verify_isa.sh checks the bytes.

AMD_KD amd_attn_kd, amd_attn_code, 52, 0, RSRC1_GFX10(96), RSRC2_KARG_TGIDX
amd_attn_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0                      ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 32                    ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORD, 16, 0, 48                      ; s_load_dword s16, s[0:1], 0x30
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 17, 12, 8                      ; s_load_dword s17, s[12:13], 0x8
    S_SOP2      SOP2_LSHR_B32, 18, 2, 15                        ; s_lshr_b32 s18, s2, s15
    S_SOP2      SOP2_LSHL_B32, 19, 14, IK(9)                    ; s_lshl_b32 s19, s14, 9
    S_SOP2      SOP2_MUL_I32, 18, 18, 19                        ; s_mul_i32 s18, s18, s19
    S_SOP2      SOP2_ADD_U32, 6, 6, 18                          ; s_add_u32 s6, s6, s18
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                      ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_ADD_U32, 8, 8, 18                          ; s_add_u32 s8, s8, s18
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                      ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_LSHL_B32, 19, 2, IK(9)                     ; s_lshl_b32 s19, s2, 9
    S_SOP2      SOP2_ADD_U32, 4, 4, 19                          ; s_add_u32 s4, s4, s19
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                      ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_ADD_U32, 10, 10, 19                        ; s_add_u32 s10, s10, s19
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                    ; s_addc_u32 s11, s11, 0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                   ; v_lshlrev_b32 v1, 2, v0
    V_VOP2      VOP2_AND_B32, 2, LIT, 1                         ; v_and_b32 v2, 0x1fc, v1
    dd          0x000001FC
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                   ; global_load_dword v3, v2, s[4:5]
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    DS_WRITE    DS_WRITE_B32, 2, 3, 64                          ; ds_write_b32 v2, v3 offset:64
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 20, 17, IK(7)                     ; s_add_u32 s20, s17, 7
    S_SOP2      SOP2_AND_B32, 20, 20, (192 + 8)                 ; s_and_b32 s20, s20, -8
    S_SOP2      SOP2_ADD_U32, 21, 20, LIT                       ; s_add_u32 s21, s20, 0xff
    dd          0x000000FF
    S_SOP2      SOP2_LSHR_B32, 21, 21, IK(8)                    ; s_lshr_b32 s21, s21, 8
    V_VOP1      VOP1_MOV_B32, 4, LIT                            ; v_mov_b32 v4, 0xff800000
    dd          0xFF800000
    V_VOP1      VOP1_MOV_B32, 5, V(0)                           ; v_mov_b32 v5, v0
.score:
    V_VOPC      VOPC_GT_U32, 20, 5                              ; v_cmp_gt_u32 vcc_lo, s20, v5
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 22, R_VCC_LO             ; s_and_saveexec_b32 s22, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(9), 5                   ; v_lshlrev_b32 v6, 9, v5
    V_VOP1      VOP1_MOV_B32, 7, IK(0)                          ; v_mov_b32 v7, 0
    V_VOP1      VOP1_MOV_B32, 8, IK(64)                         ; v_mov_b32 v8, 64
    S_SOP1      SOP1_MOV_B32, 23, IK(4)                         ; s_mov_b32 s23, 4
.chunk:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 6, 6, 0                ; global_load_dwordx4 v[16:19], v6, s[6:7] offset:0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 6, 6, 16               ; global_load_dwordx4 v[20:23], v6, s[6:7] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 6, 6, 32               ; global_load_dwordx4 v[24:27], v6, s[6:7] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 6, 6, 48               ; global_load_dwordx4 v[28:31], v6, s[6:7] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 6, 6, 64               ; global_load_dwordx4 v[32:35], v6, s[6:7] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 6, 6, 80               ; global_load_dwordx4 v[36:39], v6, s[6:7] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 6, 6, 96               ; global_load_dwordx4 v[40:43], v6, s[6:7] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 6, 6, 112              ; global_load_dwordx4 v[44:47], v6, s[6:7] offset:112
    DS_READ     DS_READ_B128, 48, 8, 0                          ; ds_read_b128 v[48:51], v8 offset:0
    DS_READ     DS_READ_B128, 52, 8, 16                         ; ds_read_b128 v[52:55], v8 offset:16
    DS_READ     DS_READ_B128, 56, 8, 32                         ; ds_read_b128 v[56:59], v8 offset:32
    DS_READ     DS_READ_B128, 60, 8, 48                         ; ds_read_b128 v[60:63], v8 offset:48
    DS_READ     DS_READ_B128, 64, 8, 64                         ; ds_read_b128 v[64:67], v8 offset:64
    DS_READ     DS_READ_B128, 68, 8, 80                         ; ds_read_b128 v[68:71], v8 offset:80
    DS_READ     DS_READ_B128, 72, 8, 96                         ; ds_read_b128 v[72:75], v8 offset:96
    DS_READ     DS_READ_B128, 76, 8, 112                        ; ds_read_b128 v[76:79], v8 offset:112
    S_WAITCNT   0, WAIT_NONE_EXP, 0                             ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 7, V(16), 48                     ; v_fmac_f32 v7, v16, v48
    V_VOP2      VOP2_FMAC_F32, 7, V(17), 49                     ; v_fmac_f32 v7, v17, v49
    V_VOP2      VOP2_FMAC_F32, 7, V(18), 50                     ; v_fmac_f32 v7, v18, v50
    V_VOP2      VOP2_FMAC_F32, 7, V(19), 51                     ; v_fmac_f32 v7, v19, v51
    V_VOP2      VOP2_FMAC_F32, 7, V(20), 52                     ; v_fmac_f32 v7, v20, v52
    V_VOP2      VOP2_FMAC_F32, 7, V(21), 53                     ; v_fmac_f32 v7, v21, v53
    V_VOP2      VOP2_FMAC_F32, 7, V(22), 54                     ; v_fmac_f32 v7, v22, v54
    V_VOP2      VOP2_FMAC_F32, 7, V(23), 55                     ; v_fmac_f32 v7, v23, v55
    V_VOP2      VOP2_FMAC_F32, 7, V(24), 56                     ; v_fmac_f32 v7, v24, v56
    V_VOP2      VOP2_FMAC_F32, 7, V(25), 57                     ; v_fmac_f32 v7, v25, v57
    V_VOP2      VOP2_FMAC_F32, 7, V(26), 58                     ; v_fmac_f32 v7, v26, v58
    V_VOP2      VOP2_FMAC_F32, 7, V(27), 59                     ; v_fmac_f32 v7, v27, v59
    V_VOP2      VOP2_FMAC_F32, 7, V(28), 60                     ; v_fmac_f32 v7, v28, v60
    V_VOP2      VOP2_FMAC_F32, 7, V(29), 61                     ; v_fmac_f32 v7, v29, v61
    V_VOP2      VOP2_FMAC_F32, 7, V(30), 62                     ; v_fmac_f32 v7, v30, v62
    V_VOP2      VOP2_FMAC_F32, 7, V(31), 63                     ; v_fmac_f32 v7, v31, v63
    V_VOP2      VOP2_FMAC_F32, 7, V(32), 64                     ; v_fmac_f32 v7, v32, v64
    V_VOP2      VOP2_FMAC_F32, 7, V(33), 65                     ; v_fmac_f32 v7, v33, v65
    V_VOP2      VOP2_FMAC_F32, 7, V(34), 66                     ; v_fmac_f32 v7, v34, v66
    V_VOP2      VOP2_FMAC_F32, 7, V(35), 67                     ; v_fmac_f32 v7, v35, v67
    V_VOP2      VOP2_FMAC_F32, 7, V(36), 68                     ; v_fmac_f32 v7, v36, v68
    V_VOP2      VOP2_FMAC_F32, 7, V(37), 69                     ; v_fmac_f32 v7, v37, v69
    V_VOP2      VOP2_FMAC_F32, 7, V(38), 70                     ; v_fmac_f32 v7, v38, v70
    V_VOP2      VOP2_FMAC_F32, 7, V(39), 71                     ; v_fmac_f32 v7, v39, v71
    V_VOP2      VOP2_FMAC_F32, 7, V(40), 72                     ; v_fmac_f32 v7, v40, v72
    V_VOP2      VOP2_FMAC_F32, 7, V(41), 73                     ; v_fmac_f32 v7, v41, v73
    V_VOP2      VOP2_FMAC_F32, 7, V(42), 74                     ; v_fmac_f32 v7, v42, v74
    V_VOP2      VOP2_FMAC_F32, 7, V(43), 75                     ; v_fmac_f32 v7, v43, v75
    V_VOP2      VOP2_FMAC_F32, 7, V(44), 76                     ; v_fmac_f32 v7, v44, v76
    V_VOP2      VOP2_FMAC_F32, 7, V(45), 77                     ; v_fmac_f32 v7, v45, v77
    V_VOP2      VOP2_FMAC_F32, 7, V(46), 78                     ; v_fmac_f32 v7, v46, v78
    V_VOP2      VOP2_FMAC_F32, 7, V(47), 79                     ; v_fmac_f32 v7, v47, v79
    V_VOP2      VOP2_ADD_NC_U32, 6, LIT, 6                      ; v_add_nc_u32 v6, 0x80, v6
    dd          0x00000080
    V_VOP2      VOP2_ADD_NC_U32, 8, LIT, 8                      ; v_add_nc_u32 v8, 0x80, v8
    dd          0x00000080
    S_SOP2      SOP2_SUB_U32, 23, 23, IK(1)                     ; s_sub_u32 s23, s23, 1
    S_SOPC      SOPC_CMP_LG_U32, 23, IK(0)                      ; s_cmp_lg_u32 s23, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .chunk                       ; s_cbranch_scc1 .Lchunk
    V_VOP2      VOP2_MUL_F32, 7, 16, 7                          ; v_mul_f32 v7, s16, v7
    V_VOPC      VOPC_GT_U32, 17, 5                              ; v_cmp_gt_u32 vcc_lo, s17, v5
    V_VOP2      VOP2_CNDMASK_B32, 7, LIT, 7                     ; v_cndmask_b32 v7, 0xff800000, v7, vcc_lo
    dd          0xFF800000
    V_VOP2      VOP2_MAX_F32, 4, V(4), 7                        ; v_max_f32 v4, v4, v7
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(2), 5                   ; v_lshlrev_b32 v9, 2, v5
    DS_WRITE    DS_WRITE_B32, 9, 7, 576                         ; ds_write_b32 v9, v7 offset:576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 22                     ; s_mov_b32 exec_lo, s22
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 5                      ; v_add_nc_u32 v5, 0x100, v5
    dd          0x00000100
    S_SOP2      SOP2_SUB_U32, 21, 21, IK(1)                     ; s_sub_u32 s21, s21, 1
    S_SOPC      SOPC_CMP_LG_U32, 21, IK(0)                      ; s_cmp_lg_u32 s21, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .score                       ; s_cbranch_scc1 .Lscore
    DS_SWIZZLE  9, 4, SWZ_XOR(16)                               ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,16)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(8)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,8)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(4)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,4)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(2)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,2)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(1)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,1)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 4, V(4), 9                        ; v_max_f32 v4, v4, v9
    V_VOP2      VOP2_LSHRREV_B32, 10, IK(5), 0                  ; v_lshrrev_b32 v10, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 10, IK(2), 10                 ; v_lshlrev_b32 v10, 2, v10
    DS_WRITE    DS_WRITE_B32, 10, 4, 0                          ; ds_write_b32 v10, v4
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                         ; v_mov_b32 v11, 0
    DS_READ     DS_READ_B128, 12, 11, 0                         ; ds_read_b128 v[12:15], v11
    DS_READ     DS_READ_B128, 16, 11, 16                        ; ds_read_b128 v[16:19], v11 offset:16
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 13                     ; v_max_f32 v12, v12, v13
    V_VOP2      VOP2_MAX_F32, 12, V(14), 12                     ; v_max_f32 v12, v14, v12
    V_VOP2      VOP2_MAX_F32, 12, V(15), 12                     ; v_max_f32 v12, v15, v12
    V_VOP2      VOP2_MAX_F32, 12, V(16), 12                     ; v_max_f32 v12, v16, v12
    V_VOP2      VOP2_MAX_F32, 12, V(17), 12                     ; v_max_f32 v12, v17, v12
    V_VOP2      VOP2_MAX_F32, 12, V(18), 12                     ; v_max_f32 v12, v18, v12
    V_VOP2      VOP2_MAX_F32, 12, V(19), 12                     ; v_max_f32 v12, v19, v12
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                          ; v_mov_b32 v4, 0
    V_VOP1      VOP1_MOV_B32, 5, V(0)                           ; v_mov_b32 v5, v0
    S_SOP2      SOP2_ADD_U32, 21, 20, LIT                       ; s_add_u32 s21, s20, 0xff
    dd          0x000000FF
    S_SOP2      SOP2_LSHR_B32, 21, 21, IK(8)                    ; s_lshr_b32 s21, s21, 8
.exp:
    V_VOPC      VOPC_GT_U32, 20, 5                              ; v_cmp_gt_u32 vcc_lo, s20, v5
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 22, R_VCC_LO             ; s_and_saveexec_b32 s22, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(2), 5                   ; v_lshlrev_b32 v9, 2, v5
    DS_READ     DS_READ_B32, 7, 9, 576                          ; ds_read_b32 v7, v9 offset:576
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_F32, 7, V(7), 12                       ; v_sub_f32 v7, v7, v12
    V_VOP2      VOP2_MUL_F32, 7, LIT, 7                         ; v_mul_f32 v7, 0x3fb8aa3b, v7
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 7, V(7)                           ; v_exp_f32 v7, v7
    V_VOP2      VOP2_ADD_F32, 4, V(4), 7                        ; v_add_f32 v4, v4, v7
    DS_WRITE    DS_WRITE_B32, 9, 7, 576                         ; ds_write_b32 v9, v7 offset:576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 22                     ; s_mov_b32 exec_lo, s22
    V_VOP2      VOP2_ADD_NC_U32, 5, LIT, 5                      ; v_add_nc_u32 v5, 0x100, v5
    dd          0x00000100
    S_SOP2      SOP2_SUB_U32, 21, 21, IK(1)                     ; s_sub_u32 s21, s21, 1
    S_SOPC      SOPC_CMP_LG_U32, 21, IK(0)                      ; s_cmp_lg_u32 s21, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .exp                         ; s_cbranch_scc1 .Lexp
    DS_SWIZZLE  9, 4, SWZ_XOR(16)                               ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,16)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(8)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,8)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(4)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,4)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(2)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,2)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_SWIZZLE  9, 4, SWZ_XOR(1)                                ; ds_swizzle_b32 v9, v4 offset:swizzle(SWAP,1)
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 9                        ; v_add_f32 v4, v4, v9
    DS_WRITE    DS_WRITE_B32, 10, 4, 32                         ; ds_write_b32 v10, v4 offset:32
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    DS_READ     DS_READ_B128, 12, 11, 32                        ; ds_read_b128 v[12:15], v11 offset:32
    DS_READ     DS_READ_B128, 16, 11, 48                        ; ds_read_b128 v[16:19], v11 offset:48
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 12, V(12), 13                     ; v_add_f32 v12, v12, v13
    V_VOP2      VOP2_ADD_F32, 12, V(14), 12                     ; v_add_f32 v12, v14, v12
    V_VOP2      VOP2_ADD_F32, 12, V(15), 12                     ; v_add_f32 v12, v15, v12
    V_VOP2      VOP2_ADD_F32, 12, V(16), 12                     ; v_add_f32 v12, v16, v12
    V_VOP2      VOP2_ADD_F32, 12, V(17), 12                     ; v_add_f32 v12, v17, v12
    V_VOP2      VOP2_ADD_F32, 12, V(18), 12                     ; v_add_f32 v12, v18, v12
    V_VOP2      VOP2_ADD_F32, 12, V(19), 12                     ; v_add_f32 v12, v19, v12
    V_VOP1      VOP1_RCP_F32, 12, V(12)                         ; v_rcp_f32 v12, v12
    V_VOP2      VOP2_AND_B32, 13, LIT, 1                        ; v_and_b32 v13, 0x1fc, v1
    dd          0x000001FC
    V_VOP2      VOP2_LSHRREV_B32, 14, IK(7), 0                  ; v_lshrrev_b32 v14, 7, v0
    S_SOP2      SOP2_SUB_U32, 24, 17, IK(1)                     ; s_sub_u32 s24, s17, 1
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                          ; v_mov_b32 v4, 0
    S_SOP2      SOP2_LSHR_B32, 21, 20, IK(3)                    ; s_lshr_b32 s21, s20, 3
    S_SOPC      SOPC_CMP_GT_U32, 21, IK(8)                      ; s_cmp_gt_u32 s21, 8
    S_CBRANCH   SOPP_CBRANCH_SCC0, .pv                          ; s_cbranch_scc0 .Lpv
.pv32:
    V_VOP2      VOP2_LSHLREV_B32, 20, IK(9), 14                 ; v_lshlrev_b32 v20, 9, v14
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 13                  ; v_add_nc_u32 v20, v20, v13
    V_VOP2      VOP2_ADD_NC_U32, 20, LIT, 20                    ; v_add_nc_u32 v20, 0x800, v20
    dd          0x00000800
    V_VOP2      VOP2_ADD_NC_U32, 21, LIT, 20                    ; v_add_nc_u32 v21, 0x1000, v20
    dd          0x00001000
    V_VOP2      VOP2_ADD_NC_U32, 22, LIT, 21                    ; v_add_nc_u32 v22, 0x1000, v21
    dd          0x00001000
    V_VOP2      VOP2_ADD_NC_U32, 23, LIT, 22                    ; v_add_nc_u32 v23, 0x1000, v22
    dd          0x00001000
    V_VOP2      VOP2_ADD_NC_U32, 24, LIT, 23                    ; v_add_nc_u32 v24, 0x1000, v23
    dd          0x00001000
    V_VOP2      VOP2_ADD_NC_U32, 25, LIT, 24                    ; v_add_nc_u32 v25, 0x1000, v24
    dd          0x00001000
    V_VOP2      VOP2_ADD_NC_U32, 26, LIT, 25                    ; v_add_nc_u32 v26, 0x1000, v25
    dd          0x00001000
    V_VOP2      VOP2_ADD_NC_U32, 27, LIT, 26                    ; v_add_nc_u32 v27, 0x1000, v26
    dd          0x00001000
    V_VOP2      VOP2_LSHLREV_B32, 28, IK(2), 14                 ; v_lshlrev_b32 v28, 2, v14
    G_LOADX     GLOBAL_LOAD_DWORD, 32, 20, 8, -2048             ; global_load_dword v32, v20, s[8:9] offset:-2048
    G_LOADX     GLOBAL_LOAD_DWORD, 33, 20, 8, -1024             ; global_load_dword v33, v20, s[8:9] offset:-1024
    G_LOADX     GLOBAL_LOAD_DWORD, 34, 20, 8, 0                 ; global_load_dword v34, v20, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 35, 20, 8, 1024              ; global_load_dword v35, v20, s[8:9] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 36, 21, 8, -2048             ; global_load_dword v36, v21, s[8:9] offset:-2048
    G_LOADX     GLOBAL_LOAD_DWORD, 37, 21, 8, -1024             ; global_load_dword v37, v21, s[8:9] offset:-1024
    G_LOADX     GLOBAL_LOAD_DWORD, 38, 21, 8, 0                 ; global_load_dword v38, v21, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 39, 21, 8, 1024              ; global_load_dword v39, v21, s[8:9] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 40, 22, 8, -2048             ; global_load_dword v40, v22, s[8:9] offset:-2048
    G_LOADX     GLOBAL_LOAD_DWORD, 41, 22, 8, -1024             ; global_load_dword v41, v22, s[8:9] offset:-1024
    G_LOADX     GLOBAL_LOAD_DWORD, 42, 22, 8, 0                 ; global_load_dword v42, v22, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 43, 22, 8, 1024              ; global_load_dword v43, v22, s[8:9] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 44, 23, 8, -2048             ; global_load_dword v44, v23, s[8:9] offset:-2048
    G_LOADX     GLOBAL_LOAD_DWORD, 45, 23, 8, -1024             ; global_load_dword v45, v23, s[8:9] offset:-1024
    G_LOADX     GLOBAL_LOAD_DWORD, 46, 23, 8, 0                 ; global_load_dword v46, v23, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 47, 23, 8, 1024              ; global_load_dword v47, v23, s[8:9] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 48, 24, 8, -2048             ; global_load_dword v48, v24, s[8:9] offset:-2048
    G_LOADX     GLOBAL_LOAD_DWORD, 49, 24, 8, -1024             ; global_load_dword v49, v24, s[8:9] offset:-1024
    G_LOADX     GLOBAL_LOAD_DWORD, 50, 24, 8, 0                 ; global_load_dword v50, v24, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 51, 24, 8, 1024              ; global_load_dword v51, v24, s[8:9] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 52, 25, 8, -2048             ; global_load_dword v52, v25, s[8:9] offset:-2048
    G_LOADX     GLOBAL_LOAD_DWORD, 53, 25, 8, -1024             ; global_load_dword v53, v25, s[8:9] offset:-1024
    G_LOADX     GLOBAL_LOAD_DWORD, 54, 25, 8, 0                 ; global_load_dword v54, v25, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 55, 25, 8, 1024              ; global_load_dword v55, v25, s[8:9] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 56, 26, 8, -2048             ; global_load_dword v56, v26, s[8:9] offset:-2048
    G_LOADX     GLOBAL_LOAD_DWORD, 57, 26, 8, -1024             ; global_load_dword v57, v26, s[8:9] offset:-1024
    G_LOADX     GLOBAL_LOAD_DWORD, 58, 26, 8, 0                 ; global_load_dword v58, v26, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 59, 26, 8, 1024              ; global_load_dword v59, v26, s[8:9] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 60, 27, 8, -2048             ; global_load_dword v60, v27, s[8:9] offset:-2048
    G_LOADX     GLOBAL_LOAD_DWORD, 61, 27, 8, -1024             ; global_load_dword v61, v27, s[8:9] offset:-1024
    G_LOADX     GLOBAL_LOAD_DWORD, 62, 27, 8, 0                 ; global_load_dword v62, v27, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 63, 27, 8, 1024              ; global_load_dword v63, v27, s[8:9] offset:1024
    DS_READ     DS_READ_B32, 64, 28, 576                        ; ds_read_b32 v64, v28 offset:576
    DS_READ     DS_READ_B32, 65, 28, 584                        ; ds_read_b32 v65, v28 offset:584
    DS_READ     DS_READ_B32, 66, 28, 592                        ; ds_read_b32 v66, v28 offset:592
    DS_READ     DS_READ_B32, 67, 28, 600                        ; ds_read_b32 v67, v28 offset:600
    DS_READ     DS_READ_B32, 68, 28, 608                        ; ds_read_b32 v68, v28 offset:608
    DS_READ     DS_READ_B32, 69, 28, 616                        ; ds_read_b32 v69, v28 offset:616
    DS_READ     DS_READ_B32, 70, 28, 624                        ; ds_read_b32 v70, v28 offset:624
    DS_READ     DS_READ_B32, 71, 28, 632                        ; ds_read_b32 v71, v28 offset:632
    DS_READ     DS_READ_B32, 72, 28, 640                        ; ds_read_b32 v72, v28 offset:640
    DS_READ     DS_READ_B32, 73, 28, 648                        ; ds_read_b32 v73, v28 offset:648
    DS_READ     DS_READ_B32, 74, 28, 656                        ; ds_read_b32 v74, v28 offset:656
    DS_READ     DS_READ_B32, 75, 28, 664                        ; ds_read_b32 v75, v28 offset:664
    DS_READ     DS_READ_B32, 76, 28, 672                        ; ds_read_b32 v76, v28 offset:672
    DS_READ     DS_READ_B32, 77, 28, 680                        ; ds_read_b32 v77, v28 offset:680
    DS_READ     DS_READ_B32, 78, 28, 688                        ; ds_read_b32 v78, v28 offset:688
    DS_READ     DS_READ_B32, 79, 28, 696                        ; ds_read_b32 v79, v28 offset:696
    DS_READ     DS_READ_B32, 80, 28, 704                        ; ds_read_b32 v80, v28 offset:704
    DS_READ     DS_READ_B32, 81, 28, 712                        ; ds_read_b32 v81, v28 offset:712
    DS_READ     DS_READ_B32, 82, 28, 720                        ; ds_read_b32 v82, v28 offset:720
    DS_READ     DS_READ_B32, 83, 28, 728                        ; ds_read_b32 v83, v28 offset:728
    DS_READ     DS_READ_B32, 84, 28, 736                        ; ds_read_b32 v84, v28 offset:736
    DS_READ     DS_READ_B32, 85, 28, 744                        ; ds_read_b32 v85, v28 offset:744
    DS_READ     DS_READ_B32, 86, 28, 752                        ; ds_read_b32 v86, v28 offset:752
    DS_READ     DS_READ_B32, 87, 28, 760                        ; ds_read_b32 v87, v28 offset:760
    DS_READ     DS_READ_B32, 88, 28, 768                        ; ds_read_b32 v88, v28 offset:768
    DS_READ     DS_READ_B32, 89, 28, 776                        ; ds_read_b32 v89, v28 offset:776
    DS_READ     DS_READ_B32, 90, 28, 784                        ; ds_read_b32 v90, v28 offset:784
    DS_READ     DS_READ_B32, 91, 28, 792                        ; ds_read_b32 v91, v28 offset:792
    DS_READ     DS_READ_B32, 92, 28, 800                        ; ds_read_b32 v92, v28 offset:800
    DS_READ     DS_READ_B32, 93, 28, 808                        ; ds_read_b32 v93, v28 offset:808
    DS_READ     DS_READ_B32, 94, 28, 816                        ; ds_read_b32 v94, v28 offset:816
    DS_READ     DS_READ_B32, 95, 28, 824                        ; ds_read_b32 v95, v28 offset:824
    S_WAITCNT   0, WAIT_NONE_EXP, 0                             ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 4, V(32), 64                     ; v_fmac_f32 v4, v32, v64
    V_VOP2      VOP2_FMAC_F32, 4, V(33), 65                     ; v_fmac_f32 v4, v33, v65
    V_VOP2      VOP2_FMAC_F32, 4, V(34), 66                     ; v_fmac_f32 v4, v34, v66
    V_VOP2      VOP2_FMAC_F32, 4, V(35), 67                     ; v_fmac_f32 v4, v35, v67
    V_VOP2      VOP2_FMAC_F32, 4, V(36), 68                     ; v_fmac_f32 v4, v36, v68
    V_VOP2      VOP2_FMAC_F32, 4, V(37), 69                     ; v_fmac_f32 v4, v37, v69
    V_VOP2      VOP2_FMAC_F32, 4, V(38), 70                     ; v_fmac_f32 v4, v38, v70
    V_VOP2      VOP2_FMAC_F32, 4, V(39), 71                     ; v_fmac_f32 v4, v39, v71
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 72                     ; v_fmac_f32 v4, v40, v72
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 73                     ; v_fmac_f32 v4, v41, v73
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 74                     ; v_fmac_f32 v4, v42, v74
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 75                     ; v_fmac_f32 v4, v43, v75
    V_VOP2      VOP2_FMAC_F32, 4, V(44), 76                     ; v_fmac_f32 v4, v44, v76
    V_VOP2      VOP2_FMAC_F32, 4, V(45), 77                     ; v_fmac_f32 v4, v45, v77
    V_VOP2      VOP2_FMAC_F32, 4, V(46), 78                     ; v_fmac_f32 v4, v46, v78
    V_VOP2      VOP2_FMAC_F32, 4, V(47), 79                     ; v_fmac_f32 v4, v47, v79
    V_VOP2      VOP2_FMAC_F32, 4, V(48), 80                     ; v_fmac_f32 v4, v48, v80
    V_VOP2      VOP2_FMAC_F32, 4, V(49), 81                     ; v_fmac_f32 v4, v49, v81
    V_VOP2      VOP2_FMAC_F32, 4, V(50), 82                     ; v_fmac_f32 v4, v50, v82
    V_VOP2      VOP2_FMAC_F32, 4, V(51), 83                     ; v_fmac_f32 v4, v51, v83
    V_VOP2      VOP2_FMAC_F32, 4, V(52), 84                     ; v_fmac_f32 v4, v52, v84
    V_VOP2      VOP2_FMAC_F32, 4, V(53), 85                     ; v_fmac_f32 v4, v53, v85
    V_VOP2      VOP2_FMAC_F32, 4, V(54), 86                     ; v_fmac_f32 v4, v54, v86
    V_VOP2      VOP2_FMAC_F32, 4, V(55), 87                     ; v_fmac_f32 v4, v55, v87
    V_VOP2      VOP2_FMAC_F32, 4, V(56), 88                     ; v_fmac_f32 v4, v56, v88
    V_VOP2      VOP2_FMAC_F32, 4, V(57), 89                     ; v_fmac_f32 v4, v57, v89
    V_VOP2      VOP2_FMAC_F32, 4, V(58), 90                     ; v_fmac_f32 v4, v58, v90
    V_VOP2      VOP2_FMAC_F32, 4, V(59), 91                     ; v_fmac_f32 v4, v59, v91
    V_VOP2      VOP2_FMAC_F32, 4, V(60), 92                     ; v_fmac_f32 v4, v60, v92
    V_VOP2      VOP2_FMAC_F32, 4, V(61), 93                     ; v_fmac_f32 v4, v61, v93
    V_VOP2      VOP2_FMAC_F32, 4, V(62), 94                     ; v_fmac_f32 v4, v62, v94
    V_VOP2      VOP2_FMAC_F32, 4, V(63), 95                     ; v_fmac_f32 v4, v63, v95
    V_VOP2      VOP2_ADD_NC_U32, 14, IK(64), 14                 ; v_add_nc_u32 v14, 64, v14
    S_SOP2      SOP2_SUB_U32, 21, 21, IK(8)                     ; s_sub_u32 s21, s21, 8
    S_SOPC      SOPC_CMP_GT_U32, 21, IK(8)                      ; s_cmp_gt_u32 s21, 8
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pv32                        ; s_cbranch_scc1 .Lpv32
.pv:
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(0), 14                  ; v_add_nc_u32 v20, 0, v14
    V_VOP2      VOP2_LSHLREV_B32, 24, IK(2), 20                 ; v_lshlrev_b32 v24, 2, v20
    V_VOP2      VOP2_MIN_U32, 20, 24, 20                        ; v_min_u32 v20, s24, v20
    V_VOP2      VOP2_LSHLREV_B32, 20, IK(9), 20                 ; v_lshlrev_b32 v20, 9, v20
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 13                  ; v_add_nc_u32 v20, v20, v13
    V_VOP2      VOP2_ADD_NC_U32, 21, IK(2), 14                  ; v_add_nc_u32 v21, 2, v14
    V_VOP2      VOP2_LSHLREV_B32, 25, IK(2), 21                 ; v_lshlrev_b32 v25, 2, v21
    V_VOP2      VOP2_MIN_U32, 21, 24, 21                        ; v_min_u32 v21, s24, v21
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(9), 21                 ; v_lshlrev_b32 v21, 9, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(21), 13                  ; v_add_nc_u32 v21, v21, v13
    V_VOP2      VOP2_ADD_NC_U32, 22, IK(4), 14                  ; v_add_nc_u32 v22, 4, v14
    V_VOP2      VOP2_LSHLREV_B32, 26, IK(2), 22                 ; v_lshlrev_b32 v26, 2, v22
    V_VOP2      VOP2_MIN_U32, 22, 24, 22                        ; v_min_u32 v22, s24, v22
    V_VOP2      VOP2_LSHLREV_B32, 22, IK(9), 22                 ; v_lshlrev_b32 v22, 9, v22
    V_VOP2      VOP2_ADD_NC_U32, 22, V(22), 13                  ; v_add_nc_u32 v22, v22, v13
    V_VOP2      VOP2_ADD_NC_U32, 23, IK(6), 14                  ; v_add_nc_u32 v23, 6, v14
    V_VOP2      VOP2_LSHLREV_B32, 27, IK(2), 23                 ; v_lshlrev_b32 v27, 2, v23
    V_VOP2      VOP2_MIN_U32, 23, 24, 23                        ; v_min_u32 v23, s24, v23
    V_VOP2      VOP2_LSHLREV_B32, 23, IK(9), 23                 ; v_lshlrev_b32 v23, 9, v23
    V_VOP2      VOP2_ADD_NC_U32, 23, V(23), 13                  ; v_add_nc_u32 v23, v23, v13
    G_LOADX     GLOBAL_LOAD_DWORD, 28, 20, 8, 0                 ; global_load_dword v28, v20, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 29, 21, 8, 0                 ; global_load_dword v29, v21, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 30, 22, 8, 0                 ; global_load_dword v30, v22, s[8:9]
    G_LOADX     GLOBAL_LOAD_DWORD, 31, 23, 8, 0                 ; global_load_dword v31, v23, s[8:9]
    DS_READ     DS_READ_B32, 32, 24, 576                        ; ds_read_b32 v32, v24 offset:576
    DS_READ     DS_READ_B32, 33, 25, 576                        ; ds_read_b32 v33, v25 offset:576
    DS_READ     DS_READ_B32, 34, 26, 576                        ; ds_read_b32 v34, v26 offset:576
    DS_READ     DS_READ_B32, 35, 27, 576                        ; ds_read_b32 v35, v27 offset:576
    S_WAITCNT   0, WAIT_NONE_EXP, 0                             ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 4, V(28), 32                     ; v_fmac_f32 v4, v28, v32
    V_VOP2      VOP2_FMAC_F32, 4, V(29), 33                     ; v_fmac_f32 v4, v29, v33
    V_VOP2      VOP2_FMAC_F32, 4, V(30), 34                     ; v_fmac_f32 v4, v30, v34
    V_VOP2      VOP2_FMAC_F32, 4, V(31), 35                     ; v_fmac_f32 v4, v31, v35
    V_VOP2      VOP2_ADD_NC_U32, 14, IK(8), 14                  ; v_add_nc_u32 v14, 8, v14
    S_SOP2      SOP2_SUB_U32, 21, 21, IK(1)                     ; s_sub_u32 s21, s21, 1
    S_SOPC      SOPC_CMP_LG_U32, 21, IK(0)                      ; s_cmp_lg_u32 s21, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pv                          ; s_cbranch_scc1 .Lpv
    V_VOPC      VOPC_LT_U32, LIT, 0                             ; v_cmp_lt_u32 vcc_lo, 0x7f, v0
    dd          0x0000007F
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 22, R_VCC_LO             ; s_and_saveexec_b32 s22, vcc_lo
    DS_WRITE    DS_WRITE_B32, 13, 4, 64                         ; ds_write_b32 v13, v4 offset:64
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 22                     ; s_mov_b32 exec_lo, s22
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                   ; s_barrier
    V_VOPC      VOPC_GT_U32, LIT, 0                             ; v_cmp_gt_u32 vcc_lo, 0x80, v0
    dd          0x00000080
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 22, R_VCC_LO             ; s_and_saveexec_b32 s22, vcc_lo
    DS_READ     DS_READ_B32, 15, 13, 64                         ; ds_read_b32 v15, v13 offset:64
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 15                       ; v_add_f32 v4, v4, v15
    V_VOP2      VOP2_MUL_F32, 4, V(4), 12                       ; v_mul_f32 v4, v4, v12
    G_STOREX    GLOBAL_STORE_DWORD, 13, 4, 10, 0                ; global_store_dword v13, v4, s[10:11]
    S_ENDPGM                                                    ; s_endpgm
amd_attn_code_end:
    S_CODE_END_PAD
amd_attn_end:
%define AMD_ATTN_SIZE (amd_attn_end - amd_attn_kd)
