; swiglu_kernel.inc - out[i] = g * sigmoid(g) * u with g = gu[i], u = gu[n + i]. RDNA2 (gfx1032).
;   kernarg +0 gu (f32[2n]: gate rows then up rows), +8 out (f32[n]), +16 u32 n
; Launch: grid n, workgroup 256. sigmoid via v_exp_f32 (2^x) and v_rcp_f32.
; Generated from swiglu_kernel.s by the s2inc translator; verify_isa.sh checks the bytes.

AMD_KD amd_swiglu_kd, amd_swiglu_code, 20, 0, RSRC1_GFX10(8), RSRC2_KARG_TGIDX
amd_swiglu_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0                      ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORD, 8, 0, 16                       ; s_load_dword s8, s[0:1], 0x10
    S_SOP2      SOP2_LSHL_B32, 9, 2, IK(8)                      ; s_lshl_b32 s9, s2, 8
    V_VOP2      VOP2_ADD_NC_U32, 1, 9, 0                        ; v_add_nc_u32 v1, s9, v0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 1                   ; v_lshlrev_b32 v1, 2, v1
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 10, 8, IK(2)                     ; s_lshl_b32 s10, s8, 2
    V_VOP2      VOP2_ADD_NC_U32, 2, 10, 1                       ; v_add_nc_u32 v2, s10, v1
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                   ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 2, 4, 0                   ; global_load_dword v4, v2, s[4:5]
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 5, LIT, 3                         ; v_mul_f32 v5, 0xbfb8aa3b, v3
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 5, V(5)                           ; v_exp_f32 v5, v5
    V_VOP2      VOP2_ADD_F32, 5, 242, 5                         ; v_add_f32 v5, 1.0, v5
    V_VOP1      VOP1_RCP_F32, 5, V(5)                           ; v_rcp_f32 v5, v5
    V_VOP2      VOP2_MUL_F32, 3, V(3), 4                        ; v_mul_f32 v3, v3, v4
    V_VOP2      VOP2_MUL_F32, 3, V(3), 5                        ; v_mul_f32 v3, v3, v5
    G_STOREX    GLOBAL_STORE_DWORD, 1, 3, 6, 0                  ; global_store_dword v1, v3, s[6:7]
    S_ENDPGM                                                    ; s_endpgm
amd_swiglu_code_end:
    S_CODE_END_PAD
amd_swiglu_end:
%define AMD_SWIGLU_SIZE (amd_swiglu_end - amd_swiglu_kd)
