; bw_kernel.inc - memory read bandwidth probe, hand-assembled RDNA2 (gfx1032).
;   kernarg +0 : u64 src, +8 : u64 dst, +16 : u32 iters, +20 : u32 stride (= grid * 16 B)
; Each work-item streams 4 x 16 B per iteration (coalesced across the grid)
; and folds the data with XOR into dst[gid] so the loads cannot be elided.
; Reference source: bw_kernel.s (checked by verify_isa.sh).

AMD_KD amd_bw_kd, amd_bw_code, 32, 0, RSRC1_GFX10(24), RSRC2_KARG_TGIDX
amd_bw_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0          ; s4:5 src, s6:7 dst, s8 iters, s9 stride
    S_SOP2      SOP2_LSHL_B32, 10, 2, IK(8)
    V_VOP2      VOP2_ADD_NC_U32, 0, 10, 0           ; v0 = gid
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(4), 0       ; v2 = gid * 16
    V_VOP1      VOP1_MOV_B32, 1, IK(0)
    S_WAIT_LGKM0
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 4, 0
    V_VOP2      VOP2_ADD_NC_U32, 3, 9, 2
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 3, 4, 0
    V_VOP2      VOP2_ADD_NC_U32, 2, 9, 3
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 4, 0
    V_VOP2      VOP2_ADD_NC_U32, 3, 9, 2
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 3, 4, 0
    V_VOP2      VOP2_ADD_NC_U32, 2, 9, 3
    S_WAIT_VM0
    V_VOP2      VOP2_XOR_B32, 1, V(8), 1
    V_VOP2      VOP2_XOR_B32, 1, V(12), 1
    V_VOP2      VOP2_XOR_B32, 1, V(16), 1
    V_VOP2      VOP2_XOR_B32, 1, V(20), 1
    S_SOP2      SOP2_SUB_U32, 8, 8, IK(1)
    S_SOPC      SOPC_CMP_LG_U32, 8, IK(0)
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 0
    G_STORE     2, 1, 6, 0
    S_ENDPGM
amd_bw_code_end:
    S_CODE_END_PAD
amd_bw_end:
%define AMD_BW_SIZE (amd_bw_end - amd_bw_kd)
