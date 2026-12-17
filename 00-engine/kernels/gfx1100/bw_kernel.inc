; bw_kernel.inc - memory read bandwidth probe, hand-assembled RDNA3 (gfx1100).
;   kernarg +0 : u64 src, +8 : u64 dst, +16 : u32 iters, +20 : u32 stride (= grid * 16 B)
; Each work-item streams 8 x 16 B per iteration (coalesced across the grid)
; and folds the data with XOR into dst[gid] so the loads cannot be elided.
; 8 loads per iteration (vs 4 in gfx1032) for higher memory-level parallelism
; on RX 7900 XTX (96 CU, 24 GB HBM2e).
; Address pattern alternates v2/v3 (never src1==dst in ADD_NC for encoding compat).
; Reference source: bw_kernel.s (checked by verify_isa.sh).

AMD_KD amd_bw_kd, amd_bw_code, 32, 0, RSRC1_GFX10(40), RSRC2_KARG_TGIDX
amd_bw_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0          ; s4:5 src, s6:7 dst, s8 iters, s9 stride
%ifdef RDNA4_INC
    %define BW_BASE 12                              ; outside the pending s[4:11] load
%else
    %define BW_BASE 10
%endif
    S_SOP2      SOP2_LSHL_B32, BW_BASE, 2, IK(8)
    V_VOP2      VOP2_ADD_NC_U32, 0, BW_BASE, 0      ; v0 = gid
    %undef BW_BASE
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(4), 0       ; v2 = gid * 16
    V_VOP1      VOP1_MOV_B32, 1, IK(0)
    S_WAIT_LGKM0
.loop:
    ; 8 b128 loads with alternating address registers (v2/v3) for encoding compat
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 4, 0     ; load 1 from v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 9, 2            ; v3 = v2 + stride
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 3, 4, 0    ; load 2 from v3
    V_VOP2      VOP2_ADD_NC_U32, 2, 9, 3            ; v2 = v3 + stride
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 4, 0    ; load 3 from v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 9, 2            ; v3 = v2 + stride
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 3, 4, 0    ; load 4 from v3
    V_VOP2      VOP2_ADD_NC_U32, 2, 9, 3            ; v2 = v3 + stride
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 4, 0    ; load 5 from v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 9, 2            ; v3 = v2 + stride
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 3, 4, 0    ; load 6 from v3
    V_VOP2      VOP2_ADD_NC_U32, 2, 9, 3            ; v2 = v3 + stride
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 4, 0    ; load 7 from v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 9, 2            ; v3 = v2 + stride
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 3, 4, 0    ; load 8 from v3
    V_VOP2      VOP2_ADD_NC_U32, 2, 9, 3            ; v2 = v3 + stride
    S_WAIT_VM0                                       ; wait for all 8 loads
    ; XOR fold all 8 loaded values
    V_VOP2      VOP2_XOR_B32, 1, V(8), 1
    V_VOP2      VOP2_XOR_B32, 1, V(12), 1
    V_VOP2      VOP2_XOR_B32, 1, V(16), 1
    V_VOP2      VOP2_XOR_B32, 1, V(20), 1
    V_VOP2      VOP2_XOR_B32, 1, V(24), 1
    V_VOP2      VOP2_XOR_B32, 1, V(28), 1
    V_VOP2      VOP2_XOR_B32, 1, V(32), 1
    V_VOP2      VOP2_XOR_B32, 1, V(36), 1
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
