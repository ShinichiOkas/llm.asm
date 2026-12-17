; moe_topk_kernel.inc - RDNA2 (gfx1032).
;   One wave (32 work-items, no LDS, no barriers). Lane l holds experts l + 32 j.
;   logits[0..255] are the router outputs, logits[256] the shared-expert gate.
;   Picks the 8 largest logits (ties: lower expert id, as a stable sort does),
;   weights w_k = exp(l_k - l_max) / sum over the 8 picks (softmax over all
;   experts renormalized to the picks), wts[8] = sigmoid(logits[256]).
;   kernarg: +0 logits f32[257], +8 ids u32[8] out, +16 wts f32[9] out,
;   +24 ids, +32 wts: second copies (host memory, for the CPU experts)
; Generated from moe_topk_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_moe_topk_kd, amd_moe_topk_code, 40, 0, RSRC1_GFX10(40), RSRC2_KARG_TGIDX
amd_moe_topk_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0x0                   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 8, 0, 0x10                  ; s_load_dwordx2 s[8:9], s[0:1], 0x10
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x18                 ; s_load_dwordx4 s[12:15], s[0:1], 0x18
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    S_SOP1      SOP1_MOV_B32, 33, LIT                          ; s_mov_b32 s33, 0xff800000
    dd          0xFF800000
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 1, 4, 128                ; global_load_dword v4, v1, s[4:5] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 1, 4, 256                ; global_load_dword v5, v1, s[4:5] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 1, 4, 384                ; global_load_dword v6, v1, s[4:5] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 1, 4, 512                ; global_load_dword v7, v1, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 1, 4, 640                ; global_load_dword v8, v1, s[4:5] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 9, 1, 4, 768                ; global_load_dword v9, v1, s[4:5] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 1, 4, 896               ; global_load_dword v10, v1, s[4:5] offset:896
    V_VOP2      VOP2_ADD_NC_U32, 11, IK(0), 0                  ; v_add_nc_u32_e32 v11, 0, v0
    V_VOP2      VOP2_ADD_NC_U32, 12, IK(32), 0                 ; v_add_nc_u32_e32 v12, 32, v0
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(64), 0                 ; v_add_nc_u32_e32 v13, 64, v0
    V_VOP2      VOP2_ADD_NC_U32, 14, LIT, 0                    ; v_add_nc_u32_e32 v14, 0x60, v0
    dd          0x00000060
    V_VOP2      VOP2_ADD_NC_U32, 15, LIT, 0                    ; v_add_nc_u32_e32 v15, 0x80, v0
    dd          0x00000080
    V_VOP2      VOP2_ADD_NC_U32, 16, LIT, 0                    ; v_add_nc_u32_e32 v16, 0xa0, v0
    dd          0x000000A0
    V_VOP2      VOP2_ADD_NC_U32, 17, LIT, 0                    ; v_add_nc_u32_e32 v17, 0xc0, v0
    dd          0x000000C0
    V_VOP2      VOP2_ADD_NC_U32, 18, LIT, 0                    ; v_add_nc_u32_e32 v18, 0xe0, v0
    dd          0x000000E0
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 19, V(3)                         ; v_mov_b32_e32 v19, v3
    V_VOP1      VOP1_MOV_B32, 20, V(11)                        ; v_mov_b32_e32 v20, v11
    V_VOPC      VOPC_GT_F32, V(4), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v4, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 4                 ; v_cndmask_b32_e32 v19, v19, v4, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 12                ; v_cndmask_b32_e32 v20, v20, v12, vcc_lo
    V_VOPC      VOPC_GT_F32, V(5), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v5, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 5                 ; v_cndmask_b32_e32 v19, v19, v5, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 13                ; v_cndmask_b32_e32 v20, v20, v13, vcc_lo
    V_VOPC      VOPC_GT_F32, V(6), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v6, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 6                 ; v_cndmask_b32_e32 v19, v19, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 14                ; v_cndmask_b32_e32 v20, v20, v14, vcc_lo
    V_VOPC      VOPC_GT_F32, V(7), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v7, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 7                 ; v_cndmask_b32_e32 v19, v19, v7, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 15                ; v_cndmask_b32_e32 v20, v20, v15, vcc_lo
    V_VOPC      VOPC_GT_F32, V(8), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v8, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 8                 ; v_cndmask_b32_e32 v19, v19, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 16                ; v_cndmask_b32_e32 v20, v20, v16, vcc_lo
    V_VOPC      VOPC_GT_F32, V(9), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v9, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 9                 ; v_cndmask_b32_e32 v19, v19, v9, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 17                ; v_cndmask_b32_e32 v20, v20, v17, vcc_lo
    V_VOPC      VOPC_GT_F32, V(10), 19                         ; v_cmp_gt_f32_e32 vcc_lo, v10, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 10                ; v_cndmask_b32_e32 v19, v19, v10, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 18                ; v_cndmask_b32_e32 v20, v20, v18, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    V_VOP1      VOP1_MOV_B32, 23, V(19)                        ; v_mov_b32_e32 v23, v19
    V_VOP1      VOP1_MOV_B32, 31, V(20)                        ; v_mov_b32_e32 v31, v20
    V_VOPC      VOPC_EQ_U32, V(20), 11                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v11
    V_VOP3      VOP3_CNDMASK_B32, 3, V(3), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v3, v3, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 12                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v12
    V_VOP3      VOP3_CNDMASK_B32, 4, V(4), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v4, v4, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 13                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v13
    V_VOP3      VOP3_CNDMASK_B32, 5, V(5), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v5, v5, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 14                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v14
    V_VOP3      VOP3_CNDMASK_B32, 6, V(6), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v6, v6, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 15                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v15
    V_VOP3      VOP3_CNDMASK_B32, 7, V(7), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v7, v7, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 16                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v16
    V_VOP3      VOP3_CNDMASK_B32, 8, V(8), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v8, v8, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 17                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v17
    V_VOP3      VOP3_CNDMASK_B32, 9, V(9), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v9, v9, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 18                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v18
    V_VOP3      VOP3_CNDMASK_B32, 10, V(10), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v10, v10, s33, vcc_lo
    V_VOP1      VOP1_MOV_B32, 19, V(3)                         ; v_mov_b32_e32 v19, v3
    V_VOP1      VOP1_MOV_B32, 20, V(11)                        ; v_mov_b32_e32 v20, v11
    V_VOPC      VOPC_GT_F32, V(4), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v4, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 4                 ; v_cndmask_b32_e32 v19, v19, v4, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 12                ; v_cndmask_b32_e32 v20, v20, v12, vcc_lo
    V_VOPC      VOPC_GT_F32, V(5), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v5, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 5                 ; v_cndmask_b32_e32 v19, v19, v5, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 13                ; v_cndmask_b32_e32 v20, v20, v13, vcc_lo
    V_VOPC      VOPC_GT_F32, V(6), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v6, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 6                 ; v_cndmask_b32_e32 v19, v19, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 14                ; v_cndmask_b32_e32 v20, v20, v14, vcc_lo
    V_VOPC      VOPC_GT_F32, V(7), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v7, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 7                 ; v_cndmask_b32_e32 v19, v19, v7, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 15                ; v_cndmask_b32_e32 v20, v20, v15, vcc_lo
    V_VOPC      VOPC_GT_F32, V(8), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v8, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 8                 ; v_cndmask_b32_e32 v19, v19, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 16                ; v_cndmask_b32_e32 v20, v20, v16, vcc_lo
    V_VOPC      VOPC_GT_F32, V(9), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v9, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 9                 ; v_cndmask_b32_e32 v19, v19, v9, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 17                ; v_cndmask_b32_e32 v20, v20, v17, vcc_lo
    V_VOPC      VOPC_GT_F32, V(10), 19                         ; v_cmp_gt_f32_e32 vcc_lo, v10, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 10                ; v_cndmask_b32_e32 v19, v19, v10, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 18                ; v_cndmask_b32_e32 v20, v20, v18, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    V_VOP1      VOP1_MOV_B32, 24, V(19)                        ; v_mov_b32_e32 v24, v19
    V_VOP1      VOP1_MOV_B32, 32, V(20)                        ; v_mov_b32_e32 v32, v20
    V_VOPC      VOPC_EQ_U32, V(20), 11                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v11
    V_VOP3      VOP3_CNDMASK_B32, 3, V(3), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v3, v3, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 12                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v12
    V_VOP3      VOP3_CNDMASK_B32, 4, V(4), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v4, v4, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 13                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v13
    V_VOP3      VOP3_CNDMASK_B32, 5, V(5), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v5, v5, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 14                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v14
    V_VOP3      VOP3_CNDMASK_B32, 6, V(6), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v6, v6, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 15                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v15
    V_VOP3      VOP3_CNDMASK_B32, 7, V(7), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v7, v7, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 16                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v16
    V_VOP3      VOP3_CNDMASK_B32, 8, V(8), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v8, v8, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 17                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v17
    V_VOP3      VOP3_CNDMASK_B32, 9, V(9), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v9, v9, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 18                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v18
    V_VOP3      VOP3_CNDMASK_B32, 10, V(10), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v10, v10, s33, vcc_lo
    V_VOP1      VOP1_MOV_B32, 19, V(3)                         ; v_mov_b32_e32 v19, v3
    V_VOP1      VOP1_MOV_B32, 20, V(11)                        ; v_mov_b32_e32 v20, v11
    V_VOPC      VOPC_GT_F32, V(4), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v4, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 4                 ; v_cndmask_b32_e32 v19, v19, v4, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 12                ; v_cndmask_b32_e32 v20, v20, v12, vcc_lo
    V_VOPC      VOPC_GT_F32, V(5), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v5, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 5                 ; v_cndmask_b32_e32 v19, v19, v5, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 13                ; v_cndmask_b32_e32 v20, v20, v13, vcc_lo
    V_VOPC      VOPC_GT_F32, V(6), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v6, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 6                 ; v_cndmask_b32_e32 v19, v19, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 14                ; v_cndmask_b32_e32 v20, v20, v14, vcc_lo
    V_VOPC      VOPC_GT_F32, V(7), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v7, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 7                 ; v_cndmask_b32_e32 v19, v19, v7, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 15                ; v_cndmask_b32_e32 v20, v20, v15, vcc_lo
    V_VOPC      VOPC_GT_F32, V(8), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v8, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 8                 ; v_cndmask_b32_e32 v19, v19, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 16                ; v_cndmask_b32_e32 v20, v20, v16, vcc_lo
    V_VOPC      VOPC_GT_F32, V(9), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v9, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 9                 ; v_cndmask_b32_e32 v19, v19, v9, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 17                ; v_cndmask_b32_e32 v20, v20, v17, vcc_lo
    V_VOPC      VOPC_GT_F32, V(10), 19                         ; v_cmp_gt_f32_e32 vcc_lo, v10, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 10                ; v_cndmask_b32_e32 v19, v19, v10, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 18                ; v_cndmask_b32_e32 v20, v20, v18, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    V_VOP1      VOP1_MOV_B32, 25, V(19)                        ; v_mov_b32_e32 v25, v19
    V_VOP1      VOP1_MOV_B32, 33, V(20)                        ; v_mov_b32_e32 v33, v20
    V_VOPC      VOPC_EQ_U32, V(20), 11                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v11
    V_VOP3      VOP3_CNDMASK_B32, 3, V(3), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v3, v3, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 12                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v12
    V_VOP3      VOP3_CNDMASK_B32, 4, V(4), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v4, v4, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 13                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v13
    V_VOP3      VOP3_CNDMASK_B32, 5, V(5), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v5, v5, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 14                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v14
    V_VOP3      VOP3_CNDMASK_B32, 6, V(6), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v6, v6, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 15                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v15
    V_VOP3      VOP3_CNDMASK_B32, 7, V(7), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v7, v7, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 16                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v16
    V_VOP3      VOP3_CNDMASK_B32, 8, V(8), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v8, v8, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 17                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v17
    V_VOP3      VOP3_CNDMASK_B32, 9, V(9), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v9, v9, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 18                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v18
    V_VOP3      VOP3_CNDMASK_B32, 10, V(10), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v10, v10, s33, vcc_lo
    V_VOP1      VOP1_MOV_B32, 19, V(3)                         ; v_mov_b32_e32 v19, v3
    V_VOP1      VOP1_MOV_B32, 20, V(11)                        ; v_mov_b32_e32 v20, v11
    V_VOPC      VOPC_GT_F32, V(4), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v4, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 4                 ; v_cndmask_b32_e32 v19, v19, v4, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 12                ; v_cndmask_b32_e32 v20, v20, v12, vcc_lo
    V_VOPC      VOPC_GT_F32, V(5), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v5, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 5                 ; v_cndmask_b32_e32 v19, v19, v5, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 13                ; v_cndmask_b32_e32 v20, v20, v13, vcc_lo
    V_VOPC      VOPC_GT_F32, V(6), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v6, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 6                 ; v_cndmask_b32_e32 v19, v19, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 14                ; v_cndmask_b32_e32 v20, v20, v14, vcc_lo
    V_VOPC      VOPC_GT_F32, V(7), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v7, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 7                 ; v_cndmask_b32_e32 v19, v19, v7, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 15                ; v_cndmask_b32_e32 v20, v20, v15, vcc_lo
    V_VOPC      VOPC_GT_F32, V(8), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v8, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 8                 ; v_cndmask_b32_e32 v19, v19, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 16                ; v_cndmask_b32_e32 v20, v20, v16, vcc_lo
    V_VOPC      VOPC_GT_F32, V(9), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v9, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 9                 ; v_cndmask_b32_e32 v19, v19, v9, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 17                ; v_cndmask_b32_e32 v20, v20, v17, vcc_lo
    V_VOPC      VOPC_GT_F32, V(10), 19                         ; v_cmp_gt_f32_e32 vcc_lo, v10, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 10                ; v_cndmask_b32_e32 v19, v19, v10, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 18                ; v_cndmask_b32_e32 v20, v20, v18, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    V_VOP1      VOP1_MOV_B32, 26, V(19)                        ; v_mov_b32_e32 v26, v19
    V_VOP1      VOP1_MOV_B32, 34, V(20)                        ; v_mov_b32_e32 v34, v20
    V_VOPC      VOPC_EQ_U32, V(20), 11                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v11
    V_VOP3      VOP3_CNDMASK_B32, 3, V(3), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v3, v3, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 12                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v12
    V_VOP3      VOP3_CNDMASK_B32, 4, V(4), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v4, v4, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 13                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v13
    V_VOP3      VOP3_CNDMASK_B32, 5, V(5), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v5, v5, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 14                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v14
    V_VOP3      VOP3_CNDMASK_B32, 6, V(6), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v6, v6, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 15                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v15
    V_VOP3      VOP3_CNDMASK_B32, 7, V(7), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v7, v7, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 16                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v16
    V_VOP3      VOP3_CNDMASK_B32, 8, V(8), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v8, v8, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 17                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v17
    V_VOP3      VOP3_CNDMASK_B32, 9, V(9), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v9, v9, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 18                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v18
    V_VOP3      VOP3_CNDMASK_B32, 10, V(10), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v10, v10, s33, vcc_lo
    V_VOP1      VOP1_MOV_B32, 19, V(3)                         ; v_mov_b32_e32 v19, v3
    V_VOP1      VOP1_MOV_B32, 20, V(11)                        ; v_mov_b32_e32 v20, v11
    V_VOPC      VOPC_GT_F32, V(4), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v4, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 4                 ; v_cndmask_b32_e32 v19, v19, v4, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 12                ; v_cndmask_b32_e32 v20, v20, v12, vcc_lo
    V_VOPC      VOPC_GT_F32, V(5), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v5, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 5                 ; v_cndmask_b32_e32 v19, v19, v5, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 13                ; v_cndmask_b32_e32 v20, v20, v13, vcc_lo
    V_VOPC      VOPC_GT_F32, V(6), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v6, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 6                 ; v_cndmask_b32_e32 v19, v19, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 14                ; v_cndmask_b32_e32 v20, v20, v14, vcc_lo
    V_VOPC      VOPC_GT_F32, V(7), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v7, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 7                 ; v_cndmask_b32_e32 v19, v19, v7, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 15                ; v_cndmask_b32_e32 v20, v20, v15, vcc_lo
    V_VOPC      VOPC_GT_F32, V(8), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v8, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 8                 ; v_cndmask_b32_e32 v19, v19, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 16                ; v_cndmask_b32_e32 v20, v20, v16, vcc_lo
    V_VOPC      VOPC_GT_F32, V(9), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v9, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 9                 ; v_cndmask_b32_e32 v19, v19, v9, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 17                ; v_cndmask_b32_e32 v20, v20, v17, vcc_lo
    V_VOPC      VOPC_GT_F32, V(10), 19                         ; v_cmp_gt_f32_e32 vcc_lo, v10, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 10                ; v_cndmask_b32_e32 v19, v19, v10, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 18                ; v_cndmask_b32_e32 v20, v20, v18, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    V_VOP1      VOP1_MOV_B32, 27, V(19)                        ; v_mov_b32_e32 v27, v19
    V_VOP1      VOP1_MOV_B32, 35, V(20)                        ; v_mov_b32_e32 v35, v20
    V_VOPC      VOPC_EQ_U32, V(20), 11                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v11
    V_VOP3      VOP3_CNDMASK_B32, 3, V(3), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v3, v3, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 12                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v12
    V_VOP3      VOP3_CNDMASK_B32, 4, V(4), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v4, v4, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 13                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v13
    V_VOP3      VOP3_CNDMASK_B32, 5, V(5), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v5, v5, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 14                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v14
    V_VOP3      VOP3_CNDMASK_B32, 6, V(6), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v6, v6, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 15                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v15
    V_VOP3      VOP3_CNDMASK_B32, 7, V(7), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v7, v7, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 16                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v16
    V_VOP3      VOP3_CNDMASK_B32, 8, V(8), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v8, v8, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 17                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v17
    V_VOP3      VOP3_CNDMASK_B32, 9, V(9), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v9, v9, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 18                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v18
    V_VOP3      VOP3_CNDMASK_B32, 10, V(10), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v10, v10, s33, vcc_lo
    V_VOP1      VOP1_MOV_B32, 19, V(3)                         ; v_mov_b32_e32 v19, v3
    V_VOP1      VOP1_MOV_B32, 20, V(11)                        ; v_mov_b32_e32 v20, v11
    V_VOPC      VOPC_GT_F32, V(4), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v4, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 4                 ; v_cndmask_b32_e32 v19, v19, v4, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 12                ; v_cndmask_b32_e32 v20, v20, v12, vcc_lo
    V_VOPC      VOPC_GT_F32, V(5), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v5, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 5                 ; v_cndmask_b32_e32 v19, v19, v5, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 13                ; v_cndmask_b32_e32 v20, v20, v13, vcc_lo
    V_VOPC      VOPC_GT_F32, V(6), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v6, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 6                 ; v_cndmask_b32_e32 v19, v19, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 14                ; v_cndmask_b32_e32 v20, v20, v14, vcc_lo
    V_VOPC      VOPC_GT_F32, V(7), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v7, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 7                 ; v_cndmask_b32_e32 v19, v19, v7, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 15                ; v_cndmask_b32_e32 v20, v20, v15, vcc_lo
    V_VOPC      VOPC_GT_F32, V(8), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v8, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 8                 ; v_cndmask_b32_e32 v19, v19, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 16                ; v_cndmask_b32_e32 v20, v20, v16, vcc_lo
    V_VOPC      VOPC_GT_F32, V(9), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v9, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 9                 ; v_cndmask_b32_e32 v19, v19, v9, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 17                ; v_cndmask_b32_e32 v20, v20, v17, vcc_lo
    V_VOPC      VOPC_GT_F32, V(10), 19                         ; v_cmp_gt_f32_e32 vcc_lo, v10, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 10                ; v_cndmask_b32_e32 v19, v19, v10, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 18                ; v_cndmask_b32_e32 v20, v20, v18, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    V_VOP1      VOP1_MOV_B32, 28, V(19)                        ; v_mov_b32_e32 v28, v19
    V_VOP1      VOP1_MOV_B32, 36, V(20)                        ; v_mov_b32_e32 v36, v20
    V_VOPC      VOPC_EQ_U32, V(20), 11                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v11
    V_VOP3      VOP3_CNDMASK_B32, 3, V(3), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v3, v3, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 12                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v12
    V_VOP3      VOP3_CNDMASK_B32, 4, V(4), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v4, v4, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 13                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v13
    V_VOP3      VOP3_CNDMASK_B32, 5, V(5), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v5, v5, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 14                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v14
    V_VOP3      VOP3_CNDMASK_B32, 6, V(6), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v6, v6, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 15                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v15
    V_VOP3      VOP3_CNDMASK_B32, 7, V(7), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v7, v7, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 16                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v16
    V_VOP3      VOP3_CNDMASK_B32, 8, V(8), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v8, v8, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 17                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v17
    V_VOP3      VOP3_CNDMASK_B32, 9, V(9), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v9, v9, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 18                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v18
    V_VOP3      VOP3_CNDMASK_B32, 10, V(10), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v10, v10, s33, vcc_lo
    V_VOP1      VOP1_MOV_B32, 19, V(3)                         ; v_mov_b32_e32 v19, v3
    V_VOP1      VOP1_MOV_B32, 20, V(11)                        ; v_mov_b32_e32 v20, v11
    V_VOPC      VOPC_GT_F32, V(4), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v4, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 4                 ; v_cndmask_b32_e32 v19, v19, v4, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 12                ; v_cndmask_b32_e32 v20, v20, v12, vcc_lo
    V_VOPC      VOPC_GT_F32, V(5), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v5, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 5                 ; v_cndmask_b32_e32 v19, v19, v5, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 13                ; v_cndmask_b32_e32 v20, v20, v13, vcc_lo
    V_VOPC      VOPC_GT_F32, V(6), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v6, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 6                 ; v_cndmask_b32_e32 v19, v19, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 14                ; v_cndmask_b32_e32 v20, v20, v14, vcc_lo
    V_VOPC      VOPC_GT_F32, V(7), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v7, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 7                 ; v_cndmask_b32_e32 v19, v19, v7, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 15                ; v_cndmask_b32_e32 v20, v20, v15, vcc_lo
    V_VOPC      VOPC_GT_F32, V(8), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v8, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 8                 ; v_cndmask_b32_e32 v19, v19, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 16                ; v_cndmask_b32_e32 v20, v20, v16, vcc_lo
    V_VOPC      VOPC_GT_F32, V(9), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v9, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 9                 ; v_cndmask_b32_e32 v19, v19, v9, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 17                ; v_cndmask_b32_e32 v20, v20, v17, vcc_lo
    V_VOPC      VOPC_GT_F32, V(10), 19                         ; v_cmp_gt_f32_e32 vcc_lo, v10, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 10                ; v_cndmask_b32_e32 v19, v19, v10, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 18                ; v_cndmask_b32_e32 v20, v20, v18, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    V_VOP1      VOP1_MOV_B32, 29, V(19)                        ; v_mov_b32_e32 v29, v19
    V_VOP1      VOP1_MOV_B32, 37, V(20)                        ; v_mov_b32_e32 v37, v20
    V_VOPC      VOPC_EQ_U32, V(20), 11                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v11
    V_VOP3      VOP3_CNDMASK_B32, 3, V(3), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v3, v3, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 12                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v12
    V_VOP3      VOP3_CNDMASK_B32, 4, V(4), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v4, v4, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 13                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v13
    V_VOP3      VOP3_CNDMASK_B32, 5, V(5), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v5, v5, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 14                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v14
    V_VOP3      VOP3_CNDMASK_B32, 6, V(6), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v6, v6, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 15                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v15
    V_VOP3      VOP3_CNDMASK_B32, 7, V(7), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v7, v7, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 16                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v16
    V_VOP3      VOP3_CNDMASK_B32, 8, V(8), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v8, v8, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 17                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v17
    V_VOP3      VOP3_CNDMASK_B32, 9, V(9), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v9, v9, s33, vcc_lo
    V_VOPC      VOPC_EQ_U32, V(20), 18                         ; v_cmp_eq_u32_e32 vcc_lo, v20, v18
    V_VOP3      VOP3_CNDMASK_B32, 10, V(10), 33, R_VCC_LO, 0x0, 0x0 ; v_cndmask_b32_e64 v10, v10, s33, vcc_lo
    V_VOP1      VOP1_MOV_B32, 19, V(3)                         ; v_mov_b32_e32 v19, v3
    V_VOP1      VOP1_MOV_B32, 20, V(11)                        ; v_mov_b32_e32 v20, v11
    V_VOPC      VOPC_GT_F32, V(4), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v4, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 4                 ; v_cndmask_b32_e32 v19, v19, v4, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 12                ; v_cndmask_b32_e32 v20, v20, v12, vcc_lo
    V_VOPC      VOPC_GT_F32, V(5), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v5, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 5                 ; v_cndmask_b32_e32 v19, v19, v5, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 13                ; v_cndmask_b32_e32 v20, v20, v13, vcc_lo
    V_VOPC      VOPC_GT_F32, V(6), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v6, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 6                 ; v_cndmask_b32_e32 v19, v19, v6, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 14                ; v_cndmask_b32_e32 v20, v20, v14, vcc_lo
    V_VOPC      VOPC_GT_F32, V(7), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v7, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 7                 ; v_cndmask_b32_e32 v19, v19, v7, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 15                ; v_cndmask_b32_e32 v20, v20, v15, vcc_lo
    V_VOPC      VOPC_GT_F32, V(8), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v8, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 8                 ; v_cndmask_b32_e32 v19, v19, v8, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 16                ; v_cndmask_b32_e32 v20, v20, v16, vcc_lo
    V_VOPC      VOPC_GT_F32, V(9), 19                          ; v_cmp_gt_f32_e32 vcc_lo, v9, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 9                 ; v_cndmask_b32_e32 v19, v19, v9, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 17                ; v_cndmask_b32_e32 v20, v20, v17, vcc_lo
    V_VOPC      VOPC_GT_F32, V(10), 19                         ; v_cmp_gt_f32_e32 vcc_lo, v10, v19
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 10                ; v_cndmask_b32_e32 v19, v19, v10, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 18                ; v_cndmask_b32_e32 v20, v20, v18, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_F32, 30, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_gt_f32_e64 s30, v21, v19
    V_VOP3      VOP3_CMP_EQ_F32, 31, V(21), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s31, v21, v19
    V_VOP3      VOP3_CMP_LT_U32, 32, V(22), V(20), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s32, v22, v20
    S_SOP2      SOP2_AND_B32, 31, 31, 32                       ; s_and_b32 s31, s31, s32
    S_SOP2      SOP2_OR_B32, R_VCC_LO, 30, 31                  ; s_or_b32 vcc_lo, s30, s31
    V_VOP2      VOP2_CNDMASK_B32, 19, V(19), 21                ; v_cndmask_b32_e32 v19, v19, v21, vcc_lo
    V_VOP2      VOP2_CNDMASK_B32, 20, V(20), 22                ; v_cndmask_b32_e32 v20, v20, v22, vcc_lo
    V_VOP1      VOP1_MOV_B32, 30, V(19)                        ; v_mov_b32_e32 v30, v19
    V_VOP1      VOP1_MOV_B32, 38, V(20)                        ; v_mov_b32_e32 v38, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 10, IK(0)                        ; v_mov_b32_e32 v10, 0
    V_VOP1      VOP1_MOV_B32, 13, V(23)                        ; v_mov_b32_e32 v13, v23
    V_VOP2      VOP2_SUB_F32, 23, V(23), 13                    ; v_sub_f32_e32 v23, v23, v13
    V_VOP2      VOP2_MUL_F32, 23, LIT, 23                      ; v_mul_f32_e32 v23, 0x3fb8aa3b, v23
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 23, V(23)                        ; v_exp_f32_e32 v23, v23
    V_VOP2      VOP2_ADD_F32, 10, V(10), 23                    ; v_add_f32_e32 v10, v10, v23
    V_VOP2      VOP2_SUB_F32, 24, V(24), 13                    ; v_sub_f32_e32 v24, v24, v13
    V_VOP2      VOP2_MUL_F32, 24, LIT, 24                      ; v_mul_f32_e32 v24, 0x3fb8aa3b, v24
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 24, V(24)                        ; v_exp_f32_e32 v24, v24
    V_VOP2      VOP2_ADD_F32, 10, V(10), 24                    ; v_add_f32_e32 v10, v10, v24
    V_VOP2      VOP2_SUB_F32, 25, V(25), 13                    ; v_sub_f32_e32 v25, v25, v13
    V_VOP2      VOP2_MUL_F32, 25, LIT, 25                      ; v_mul_f32_e32 v25, 0x3fb8aa3b, v25
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 25, V(25)                        ; v_exp_f32_e32 v25, v25
    V_VOP2      VOP2_ADD_F32, 10, V(10), 25                    ; v_add_f32_e32 v10, v10, v25
    V_VOP2      VOP2_SUB_F32, 26, V(26), 13                    ; v_sub_f32_e32 v26, v26, v13
    V_VOP2      VOP2_MUL_F32, 26, LIT, 26                      ; v_mul_f32_e32 v26, 0x3fb8aa3b, v26
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 26, V(26)                        ; v_exp_f32_e32 v26, v26
    V_VOP2      VOP2_ADD_F32, 10, V(10), 26                    ; v_add_f32_e32 v10, v10, v26
    V_VOP2      VOP2_SUB_F32, 27, V(27), 13                    ; v_sub_f32_e32 v27, v27, v13
    V_VOP2      VOP2_MUL_F32, 27, LIT, 27                      ; v_mul_f32_e32 v27, 0x3fb8aa3b, v27
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 27, V(27)                        ; v_exp_f32_e32 v27, v27
    V_VOP2      VOP2_ADD_F32, 10, V(10), 27                    ; v_add_f32_e32 v10, v10, v27
    V_VOP2      VOP2_SUB_F32, 28, V(28), 13                    ; v_sub_f32_e32 v28, v28, v13
    V_VOP2      VOP2_MUL_F32, 28, LIT, 28                      ; v_mul_f32_e32 v28, 0x3fb8aa3b, v28
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 28, V(28)                        ; v_exp_f32_e32 v28, v28
    V_VOP2      VOP2_ADD_F32, 10, V(10), 28                    ; v_add_f32_e32 v10, v10, v28
    V_VOP2      VOP2_SUB_F32, 29, V(29), 13                    ; v_sub_f32_e32 v29, v29, v13
    V_VOP2      VOP2_MUL_F32, 29, LIT, 29                      ; v_mul_f32_e32 v29, 0x3fb8aa3b, v29
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 29, V(29)                        ; v_exp_f32_e32 v29, v29
    V_VOP2      VOP2_ADD_F32, 10, V(10), 29                    ; v_add_f32_e32 v10, v10, v29
    V_VOP2      VOP2_SUB_F32, 30, V(30), 13                    ; v_sub_f32_e32 v30, v30, v13
    V_VOP2      VOP2_MUL_F32, 30, LIT, 30                      ; v_mul_f32_e32 v30, 0x3fb8aa3b, v30
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 30, V(30)                        ; v_exp_f32_e32 v30, v30
    V_VOP2      VOP2_ADD_F32, 10, V(10), 30                    ; v_add_f32_e32 v10, v10, v30
    V_VOP1      VOP1_RCP_F32, 10, V(10)                        ; v_rcp_f32_e32 v10, v10
    V_VOP2      VOP2_MUL_F32, 23, V(23), 10                    ; v_mul_f32_e32 v23, v23, v10
    V_VOP2      VOP2_MUL_F32, 24, V(24), 10                    ; v_mul_f32_e32 v24, v24, v10
    V_VOP2      VOP2_MUL_F32, 25, V(25), 10                    ; v_mul_f32_e32 v25, v25, v10
    V_VOP2      VOP2_MUL_F32, 26, V(26), 10                    ; v_mul_f32_e32 v26, v26, v10
    V_VOP2      VOP2_MUL_F32, 27, V(27), 10                    ; v_mul_f32_e32 v27, v27, v10
    V_VOP2      VOP2_MUL_F32, 28, V(28), 10                    ; v_mul_f32_e32 v28, v28, v10
    V_VOP2      VOP2_MUL_F32, 29, V(29), 10                    ; v_mul_f32_e32 v29, v29, v10
    V_VOP2      VOP2_MUL_F32, 30, V(30), 10                    ; v_mul_f32_e32 v30, v30, v10
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                        ; v_mov_b32_e32 v11, 0
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 11, 4, 1024             ; global_load_dword v12, v11, s[4:5] offset:1024
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 12, LIT, 12                      ; v_mul_f32_e32 v12, 0xbfb8aa3b, v12
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 12, V(12)                        ; v_exp_f32_e32 v12, v12
    V_VOP2      VOP2_ADD_F32, 12, 242, 12                      ; v_add_f32_e32 v12, 1.0, v12
    V_VOP1      VOP1_RCP_F32, 12, V(12)                        ; v_rcp_f32_e32 v12, v12
    G_STOREX    GLOBAL_STORE_DWORDX4, 11, 31, 6, 0             ; global_store_dwordx4 v11, v[31:34], s[6:7]
    G_STOREX    GLOBAL_STORE_DWORDX4, 11, 35, 6, 16            ; global_store_dwordx4 v11, v[35:38], s[6:7] offset:16
    G_STOREX    GLOBAL_STORE_DWORDX4, 11, 23, 8, 0             ; global_store_dwordx4 v11, v[23:26], s[8:9]
    G_STOREX    GLOBAL_STORE_DWORDX4, 11, 27, 8, 16            ; global_store_dwordx4 v11, v[27:30], s[8:9] offset:16
    G_STOREX    GLOBAL_STORE_DWORD, 11, 12, 8, 32              ; global_store_dword v11, v12, s[8:9] offset:32
    G_STOREX    GLOBAL_STORE_DWORDX4, 11, 31, 12, 0            ; global_store_dwordx4 v11, v[31:34], s[12:13]
    G_STOREX    GLOBAL_STORE_DWORDX4, 11, 35, 12, 16           ; global_store_dwordx4 v11, v[35:38], s[12:13] offset:16
    G_STOREX    GLOBAL_STORE_DWORDX4, 11, 23, 14, 0            ; global_store_dwordx4 v11, v[23:26], s[14:15]
    G_STOREX    GLOBAL_STORE_DWORDX4, 11, 27, 14, 16           ; global_store_dwordx4 v11, v[27:30], s[14:15] offset:16
    G_STOREX    GLOBAL_STORE_DWORD, 11, 12, 14, 32             ; global_store_dword v11, v12, s[14:15] offset:32
    S_ENDPGM                                                   ; s_endpgm
amd_moe_topk_code_end:
    S_CODE_END_PAD
amd_moe_topk_end:
%define AMD_MOE_TOPK_SIZE (amd_moe_topk_end - amd_moe_topk_kd)
