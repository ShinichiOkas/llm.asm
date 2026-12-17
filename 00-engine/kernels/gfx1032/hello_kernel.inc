; hello_kernel.inc - proof-of-life RDNA2 (gfx1032) kernel, hand-assembled.
;   kernarg +0 : u64 out_ptr
;   kernarg +8 : u32 add_const
; For each work-item tid (wave32, one 256-wide workgroup per 256 items):
;   out_ptr[wg*256 + tid] = (wg*256 + tid) * 3 + add_const
; Needs rdna2.inc. Reference source: hello_kernel.s (checked by verify_isa.sh).

AMD_KD amd_hello_kd, amd_hello_code, 16, 0, RSRC1_GFX10(3), RSRC2_KARG_TGIDX
amd_hello_code:
    S_LOAD      SMEM_LOAD_DWORDX2, 4, 0, 0          ; s[4:5] = out_ptr
    S_LOAD      SMEM_LOAD_DWORD,   6, 0, 8          ; s6     = add_const
    S_SOP2      SOP2_LSHL_B32, 7, 2, IK(8)          ; s7 = wg_id_x << 8
    V_VOP2      VOP2_ADD_NC_U32, 0, 7, 0            ; v0 = s7 + tid (global id)
    V_VOP2      VOP2_MUL_U32_U24, 1, IK(3), 0       ; v1 = gid * 3
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 0       ; v2 = gid * 4 (byte offset)
    S_WAIT_LGKM0
    V_VOP2      VOP2_ADD_NC_U32, 1, 6, 1            ; v1 += add_const
    G_STORE     2, 1, 4, 0                          ; out_ptr[v2] = v1
    S_ENDPGM
amd_hello_code_end:
    S_CODE_END_PAD
amd_hello_end:
%define AMD_HELLO_SIZE (amd_hello_end - amd_hello_kd)
