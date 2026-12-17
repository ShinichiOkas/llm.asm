; prefetch_kernel.inc - RDNA2 (gfx1032).
;   signal-aware persistent prefetch into L2 / Infinity Cache (112 WGs x 256 threads).
;   Checks CPU->GPU barrier signal (*sig_ptr) before each 16 KB chunk: exits immediately
;   when CPU is already done (hit layers or fast 1-miss layers), runs full IC warmup
;   only while CPU is busy computing missed experts.
;   kernarg +0..+24 ptr0..ptr3, +32 g0|(g1<<16), +36 g2|(gtot<<16), +40 sig_ptr,
;           +48 n0, +52 n1, +56 n2, +60 n3
; Generated from prefetch_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_prefetch_kd, amd_prefetch_code, 64, 4, RSRC1_GFX10(24), RSRC2_KARG_TGIDX
amd_prefetch_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX4, 16, 0, 0x30                 ; s_load_dwordx4 s[16:19], s[0:1], 0x30
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(11), 1                 ; v_lshlrev_b32_e32 v1, 11, v1
    V_VOP2      VOP2_AND_B32, 2, IK(31), 0                     ; v_and_b32_e32 v2, 31, v0
    V_VOP3      VOP3_LSHL_OR_B32, 1, V(2), IK(4), V(1), 0x0, 0x0 ; v_lshl_or_b32 v1, v2, 4, v1
    V_VOP1      VOP1_MOV_B32, 3, IK(0)                         ; v_mov_b32_e32 v3, 0
    S_SOP1      SOP1_MOV_B32, 22, R_EXEC_LO                    ; s_mov_b32 s22, exec_lo
    S_SOP1      SOP1_MOV_B32, 28, 2                            ; s_mov_b32 s28, s2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_AND_B32, 24, 12, LIT                      ; s_and_b32 s24, s12, 0xffff
    dd          0x0000FFFF
    S_SOP2      SOP2_LSHR_B32, 25, 12, IK(16)                  ; s_lshr_b32 s25, s12, 16
    S_SOP2      SOP2_AND_B32, 26, 13, LIT                      ; s_and_b32 s26, s13, 0xffff
    dd          0x0000FFFF
    S_SOP2      SOP2_LSHR_B32, 27, 13, IK(16)                  ; s_lshr_b32 s27, s13, 16
.loop:
    S_SOPC      SOPC_CMP_LT_U32, 28, 27                        ; s_cmp_lt_u32 s28, s27
    S_CBRANCH   SOPP_CBRANCH_SCC0, .end                        ; s_cbranch_scc0 .Lend
    V_VOPC      VOPC_EQ_U32, IK(0), 0                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 23, R_VCC_LO            ; s_and_saveexec_b32 s23, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .sksig                     ; s_cbranch_execz .Lsksig
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 4, 3, 14, 0                 ; global_load_dword v4, v3, s[14:15] glc
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 3, 4, 0, 0x0                  ; ds_write_b32 v3, v4
.sksig:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 23                    ; s_mov_b32 exec_lo, s23
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B32, 4, 3, 0, 0, 0x0                   ; ds_read_b32 v4, v3
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(4)               ; v_readfirstlane_b32 s23, v4
    S_SOPC      SOPC_CMP_EQ_U32, 23, IK(0)                     ; s_cmp_eq_u32 s23, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .end                        ; s_cbranch_scc1 .Lend
    S_SOP1      SOP1_MOV_B64, 20, 4                            ; s_mov_b64 s[20:21], s[4:5]
    S_SOP1      SOP1_MOV_B32, 29, 28                           ; s_mov_b32 s29, s28
    S_SOP1      SOP1_MOV_B32, 30, 16                           ; s_mov_b32 s30, s16
    S_SOPC      SOPC_CMP_LT_U32, 28, 24                        ; s_cmp_lt_u32 s28, s24
    S_CBRANCH   SOPP_CBRANCH_SCC1, .go                         ; s_cbranch_scc1 .Lgo
    S_SOP1      SOP1_MOV_B64, 20, 6                            ; s_mov_b64 s[20:21], s[6:7]
    S_SOP2      SOP2_SUB_U32, 29, 28, 24                       ; s_sub_u32 s29, s28, s24
    S_SOP1      SOP1_MOV_B32, 30, 17                           ; s_mov_b32 s30, s17
    S_SOPC      SOPC_CMP_LT_U32, 28, 25                        ; s_cmp_lt_u32 s28, s25
    S_CBRANCH   SOPP_CBRANCH_SCC1, .go                         ; s_cbranch_scc1 .Lgo
    S_SOP1      SOP1_MOV_B64, 20, 8                            ; s_mov_b64 s[20:21], s[8:9]
    S_SOP2      SOP2_SUB_U32, 29, 28, 25                       ; s_sub_u32 s29, s28, s25
    S_SOP1      SOP1_MOV_B32, 30, 18                           ; s_mov_b32 s30, s18
    S_SOPC      SOPC_CMP_LT_U32, 28, 26                        ; s_cmp_lt_u32 s28, s26
    S_CBRANCH   SOPP_CBRANCH_SCC1, .go                         ; s_cbranch_scc1 .Lgo
    S_SOP1      SOP1_MOV_B64, 20, 10                           ; s_mov_b64 s[20:21], s[10:11]
    S_SOP2      SOP2_SUB_U32, 29, 28, 26                       ; s_sub_u32 s29, s28, s26
    S_SOP1      SOP1_MOV_B32, 30, 19                           ; s_mov_b32 s30, s19
.go:
    S_SOP2      SOP2_LSHL_B32, 29, 29, IK(14)                  ; s_lshl_b32 s29, s29, 14
    V_VOP2      VOP2_ADD_NC_U32, 20, 29, 1                     ; v_add_nc_u32_e32 v20, s29, v1
    V_VOP2      VOP2_ADD_NC_U32, 2, IK(0), 20                  ; v_add_nc_u32_e32 v2, 0, v20
    V_VOPC      VOPC_GT_U32, 30, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s30, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 22, R_VCC_LO          ; s_and_b32 exec_lo, s22, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 4, 2, 20, 0               ; global_load_dwordx4 v[4:7], v2, s[20:21]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 20                    ; v_add_nc_u32_e32 v2, 0x200, v20
    dd          0x00000200
    V_VOPC      VOPC_GT_U32, 30, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s30, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 22, R_VCC_LO          ; s_and_b32 exec_lo, s22, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 20, 0               ; global_load_dwordx4 v[8:11], v2, s[20:21]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 20                    ; v_add_nc_u32_e32 v2, 0x400, v20
    dd          0x00000400
    V_VOPC      VOPC_GT_U32, 30, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s30, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 22, R_VCC_LO          ; s_and_b32 exec_lo, s22, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 2, 20, 0              ; global_load_dwordx4 v[12:15], v2, s[20:21]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 20                    ; v_add_nc_u32_e32 v2, 0x600, v20
    dd          0x00000600
    V_VOPC      VOPC_GT_U32, 30, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s30, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 22, R_VCC_LO          ; s_and_b32 exec_lo, s22, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 20, 0              ; global_load_dwordx4 v[16:19], v2, s[20:21]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 22                    ; s_mov_b32 exec_lo, s22
    S_SOP2      SOP2_ADD_U32, 28, 28, LIT                      ; s_add_u32 s28, s28, 0x70
    dd          0x00000070
    S_CBRANCH   SOPP_BRANCH, .loop                             ; s_branch .Lloop
.end:
    S_ENDPGM                                                   ; s_endpgm
amd_prefetch_code_end:
    S_CODE_END_PAD
amd_prefetch_end:
%define AMD_PREFETCH_SIZE (amd_prefetch_end - amd_prefetch_kd)
