; copy_kernel.inc - dword copy, hand-assembled RDNA2 (gfx1032).
;   kernarg +0 : u64 src,  +8 : u64 dst
;   dst[gid] = src[gid],  gid = wg_id_x * 256 + tid
; Reference source: copy_kernel.s (checked by verify_isa.sh).

AMD_KD amd_copy_kd, amd_copy_code, 16, 0, RSRC1_GFX10(4), RSRC2_KARG_TGIDX
amd_copy_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0          ; s[4:5] = src, s[6:7] = dst
    S_SOP2      SOP2_LSHL_B32, 8, 2, IK(8)          ; s8 = wg_id_x << 8
    V_VOP2      VOP2_ADD_NC_U32, 0, 8, 0            ; v0 = gid
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 0       ; v2 = gid * 4
    S_WAIT_LGKM0
    G_LOAD      3, 2, 4, 0                          ; v3 = src[v2]
    S_WAIT_VM0
    G_STORE     2, 3, 6, 0                          ; dst[v2] = v3
    S_ENDPGM
amd_copy_code_end:
    S_CODE_END_PAD
amd_copy_end:
%define AMD_COPY_SIZE (amd_copy_end - amd_copy_kd)
