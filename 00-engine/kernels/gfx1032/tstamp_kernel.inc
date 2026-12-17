; tstamp_kernel.inc - RDNA2 (gfx1032).
;   Profiling: one work-item stores the 100 MHz GPU clock (s_memrealtime) to buf[idx].
;   kernarg +0 buf u64[], +8 u32 idx
; Generated from tstamp_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_tstamp_kd, amd_tstamp_code, 16, 0, RSRC1_GFX10(8), RSRC2_KARG_TGIDX
amd_tstamp_code:
    S_LOAD      SMEM_LOAD_DWORDX2, 4, 0, 0x0                   ; s_load_dwordx2 s[4:5], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORD, 6, 0, 0x8                     ; s_load_dword s6, s[0:1], 0x8
    S_LOAD_SO   SMEM_MEMREALTIME, 8, 0, 0, 0x0                 ; s_memrealtime s[8:9]
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 6, 6, IK(3)                     ; s_lshl_b32 s6, s6, 3
    V_VOP1      VOP1_MOV_B32, 1, 6                             ; v_mov_b32_e32 v1, s6
    V_VOP1      VOP1_MOV_B32, 2, 8                             ; v_mov_b32_e32 v2, s8
    V_VOP1      VOP1_MOV_B32, 3, 9                             ; v_mov_b32_e32 v3, s9
    G_STOREX    GLOBAL_STORE_DWORDX2, 1, 2, 4, 0               ; global_store_dwordx2 v1, v[2:3], s[4:5]
    S_ENDPGM                                                   ; s_endpgm
amd_tstamp_code_end:
    S_CODE_END_PAD
amd_tstamp_end:
%define AMD_TSTAMP_SIZE (amd_tstamp_end - amd_tstamp_kd)
