; moe_router_topk_kernel.inc - RDNA2 (gfx1032).
;   Fused MoE router GEMV (f16 257x2048) + coalesced dwordx4 A_X -> m_hx copy +
;   top-8 selection + shared gate sigmoid in a single 65x128 dispatch (4 waves/WG).
;   - Workgroups 0..3 (128 threads each) copy A_X[0..2047] -> host hx[0..2047] via
;     dwordx4 before the GEMV loop so PCIe writes overlap GEMV compute.
;   - All 65 workgroups (active rows r = wg*4 + wave < 257) compute rl[r] = W[r].x
;     (4 iters x 512 cols, double-buffered f16 W loads with pipelined vmcnt) and
;     store to rl[r] (glc).
;   - Lock-free atomic counter at rl + 1028; the 65th (last) workgroup resets it
;     and runs fast 1-swizzle v_max_f32 top-8 softmax + sigmoid(rl[256]) on wave 0.
;   // doc: kernarg: +0 W (f16[257][2048]), +8 x (f32[2048]), +16 rl (f32[257] | u32 ctr),
;            +24 ids (A_IDS; A_WTS = ids + 256), +32 hx (x | ids@+8192 | wts@+8448)
; Generated from moe_router_topk_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_moe_router_topk_kd, amd_moe_router_topk_code, 40, 0, RSRC1_GFX10(48), RSRC2_KARG_TGIDX
amd_moe_router_topk_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 12, 0, 0x20                 ; s_load_dwordx2 s[12:13], s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 14, V(1)               ; v_readfirstlane_b32 s14, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 15, 2, IK(2)                    ; s_lshl_b32 s15, s2, 2
    S_SOP2      SOP2_ADD_U32, 14, 15, 14                       ; s_add_u32 s14, s15, s14
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOPC      SOPC_CMP_GE_U32, 2, IK(4)                      ; s_cmp_ge_u32 s2, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .nocopy                     ; s_cbranch_scc1 .Lnocopy
    S_SOP2      SOP2_LSHL_B32, 15, 2, IK(11)                   ; s_lshl_b32 s15, s2, 11
    V_VOP2      VOP2_LSHLREV_B32, 40, IK(4), 0                 ; v_lshlrev_b32_e32 v40, 4, v0
    V_VOP2      VOP2_ADD_NC_U32, 40, 15, 40                    ; v_add_nc_u32_e32 v40, s15, v40
    G_LOADX     GLOBAL_LOAD_DWORDX4, 41, 40, 6, 0              ; global_load_dwordx4 v[41:44], v40, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 41, 12, 0            ; global_store_dwordx4 v40, v[41:44], s[12:13]
.nocopy:
    S_SOPC      SOPC_CMP_GE_U32, 14, LIT                       ; s_cmp_ge_u32 s14, 0x101
    dd          0x00000101
    S_CBRANCH   SOPP_CBRANCH_SCC1, .wg_sync                    ; s_cbranch_scc1 .Lwg_sync
    S_SOP2      SOP2_LSHL_B32, 15, 14, IK(12)                  ; s_lshl_b32 s15, s14, 12
    S_SOP2      SOP2_ADD_U32, 16, 4, 15                        ; s_add_u32 s16, s4, s15
    S_SOP2      SOP2_ADDC_U32, 17, 5, IK(0)                    ; s_addc_u32 s17, s5, 0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(3), 1                  ; v_lshlrev_b32_e32 v2, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 1                  ; v_lshlrev_b32_e32 v3, 4, v1
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                         ; v_mov_b32_e32 v4, 0
    G_LOADX     GLOBAL_LOAD_DWORDX2, 8, 2, 16, 0               ; global_load_dwordx2 v[8:9], v2, s[16:17]
    G_LOADX     GLOBAL_LOAD_DWORDX2, 10, 2, 16, 256            ; global_load_dwordx2 v[10:11], v2, s[16:17] offset:256
    G_LOADX     GLOBAL_LOAD_DWORDX2, 12, 2, 16, 512            ; global_load_dwordx2 v[12:13], v2, s[16:17] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX2, 14, 2, 16, 768            ; global_load_dwordx2 v[14:15], v2, s[16:17] offset:768
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 3, 6, 0               ; global_load_dwordx4 v[24:27], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 3, 6, 512             ; global_load_dwordx4 v[28:31], v3, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 3, 6, 1024            ; global_load_dwordx4 v[32:35], v3, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 3, 6, 1536            ; global_load_dwordx4 v[36:39], v3, s[6:7] offset:1536
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 2                     ; v_add_nc_u32_e32 v2, 0x400, v2
    dd          0x00000400
    G_LOADX     GLOBAL_LOAD_DWORDX2, 16, 2, 16, 0              ; global_load_dwordx2 v[16:17], v2, s[16:17]
    G_LOADX     GLOBAL_LOAD_DWORDX2, 18, 2, 16, 256            ; global_load_dwordx2 v[18:19], v2, s[16:17] offset:256
    G_LOADX     GLOBAL_LOAD_DWORDX2, 20, 2, 16, 512            ; global_load_dwordx2 v[20:21], v2, s[16:17] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX2, 22, 2, 16, 768            ; global_load_dwordx2 v[22:23], v2, s[16:17] offset:768
    S_WAITCNT   4, 7, 63                                       ; s_waitcnt vmcnt(4)
    V_VOP1      VOP1_CVT_F32_F16, 40, V(8)                     ; v_cvt_f32_f16_e32 v40, v8
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 8                ; v_lshrrev_b32_e32 v41, 16, v8
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(9)                     ; v_cvt_f32_f16_e32 v42, v9
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 9                ; v_lshrrev_b32_e32 v43, 16, v9
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 24                    ; v_fmac_f32_e32 v4, v40, v24
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 25                    ; v_fmac_f32_e32 v4, v41, v25
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 26                    ; v_fmac_f32_e32 v4, v42, v26
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 27                    ; v_fmac_f32_e32 v4, v43, v27
    V_VOP1      VOP1_CVT_F32_F16, 40, V(10)                    ; v_cvt_f32_f16_e32 v40, v10
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 10               ; v_lshrrev_b32_e32 v41, 16, v10
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(11)                    ; v_cvt_f32_f16_e32 v42, v11
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 11               ; v_lshrrev_b32_e32 v43, 16, v11
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 28                    ; v_fmac_f32_e32 v4, v40, v28
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 29                    ; v_fmac_f32_e32 v4, v41, v29
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 30                    ; v_fmac_f32_e32 v4, v42, v30
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 31                    ; v_fmac_f32_e32 v4, v43, v31
    V_VOP1      VOP1_CVT_F32_F16, 40, V(12)                    ; v_cvt_f32_f16_e32 v40, v12
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 12               ; v_lshrrev_b32_e32 v41, 16, v12
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(13)                    ; v_cvt_f32_f16_e32 v42, v13
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 13               ; v_lshrrev_b32_e32 v43, 16, v13
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 32                    ; v_fmac_f32_e32 v4, v40, v32
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 33                    ; v_fmac_f32_e32 v4, v41, v33
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 34                    ; v_fmac_f32_e32 v4, v42, v34
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 35                    ; v_fmac_f32_e32 v4, v43, v35
    V_VOP1      VOP1_CVT_F32_F16, 40, V(14)                    ; v_cvt_f32_f16_e32 v40, v14
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 14               ; v_lshrrev_b32_e32 v41, 16, v14
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(15)                    ; v_cvt_f32_f16_e32 v42, v15
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 15               ; v_lshrrev_b32_e32 v43, 16, v15
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 36                    ; v_fmac_f32_e32 v4, v40, v36
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 37                    ; v_fmac_f32_e32 v4, v41, v37
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 38                    ; v_fmac_f32_e32 v4, v42, v38
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 39                    ; v_fmac_f32_e32 v4, v43, v39
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x800, v3
    dd          0x00000800
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 3, 6, 0               ; global_load_dwordx4 v[24:27], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 3, 6, 512             ; global_load_dwordx4 v[28:31], v3, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 3, 6, 1024            ; global_load_dwordx4 v[32:35], v3, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 3, 6, 1536            ; global_load_dwordx4 v[36:39], v3, s[6:7] offset:1536
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 2                     ; v_add_nc_u32_e32 v2, 0x400, v2
    dd          0x00000400
    G_LOADX     GLOBAL_LOAD_DWORDX2, 8, 2, 16, 0               ; global_load_dwordx2 v[8:9], v2, s[16:17]
    G_LOADX     GLOBAL_LOAD_DWORDX2, 10, 2, 16, 256            ; global_load_dwordx2 v[10:11], v2, s[16:17] offset:256
    G_LOADX     GLOBAL_LOAD_DWORDX2, 12, 2, 16, 512            ; global_load_dwordx2 v[12:13], v2, s[16:17] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX2, 14, 2, 16, 768            ; global_load_dwordx2 v[14:15], v2, s[16:17] offset:768
    S_WAITCNT   4, 7, 63                                       ; s_waitcnt vmcnt(4)
    V_VOP1      VOP1_CVT_F32_F16, 40, V(16)                    ; v_cvt_f32_f16_e32 v40, v16
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 16               ; v_lshrrev_b32_e32 v41, 16, v16
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(17)                    ; v_cvt_f32_f16_e32 v42, v17
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 17               ; v_lshrrev_b32_e32 v43, 16, v17
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 24                    ; v_fmac_f32_e32 v4, v40, v24
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 25                    ; v_fmac_f32_e32 v4, v41, v25
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 26                    ; v_fmac_f32_e32 v4, v42, v26
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 27                    ; v_fmac_f32_e32 v4, v43, v27
    V_VOP1      VOP1_CVT_F32_F16, 40, V(18)                    ; v_cvt_f32_f16_e32 v40, v18
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 18               ; v_lshrrev_b32_e32 v41, 16, v18
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(19)                    ; v_cvt_f32_f16_e32 v42, v19
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 19               ; v_lshrrev_b32_e32 v43, 16, v19
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 28                    ; v_fmac_f32_e32 v4, v40, v28
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 29                    ; v_fmac_f32_e32 v4, v41, v29
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 30                    ; v_fmac_f32_e32 v4, v42, v30
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 31                    ; v_fmac_f32_e32 v4, v43, v31
    V_VOP1      VOP1_CVT_F32_F16, 40, V(20)                    ; v_cvt_f32_f16_e32 v40, v20
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 20               ; v_lshrrev_b32_e32 v41, 16, v20
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(21)                    ; v_cvt_f32_f16_e32 v42, v21
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 21               ; v_lshrrev_b32_e32 v43, 16, v21
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 32                    ; v_fmac_f32_e32 v4, v40, v32
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 33                    ; v_fmac_f32_e32 v4, v41, v33
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 34                    ; v_fmac_f32_e32 v4, v42, v34
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 35                    ; v_fmac_f32_e32 v4, v43, v35
    V_VOP1      VOP1_CVT_F32_F16, 40, V(22)                    ; v_cvt_f32_f16_e32 v40, v22
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 22               ; v_lshrrev_b32_e32 v41, 16, v22
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(23)                    ; v_cvt_f32_f16_e32 v42, v23
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 23               ; v_lshrrev_b32_e32 v43, 16, v23
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 36                    ; v_fmac_f32_e32 v4, v40, v36
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 37                    ; v_fmac_f32_e32 v4, v41, v37
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 38                    ; v_fmac_f32_e32 v4, v42, v38
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 39                    ; v_fmac_f32_e32 v4, v43, v39
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x800, v3
    dd          0x00000800
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 3, 6, 0               ; global_load_dwordx4 v[24:27], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 3, 6, 512             ; global_load_dwordx4 v[28:31], v3, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 3, 6, 1024            ; global_load_dwordx4 v[32:35], v3, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 3, 6, 1536            ; global_load_dwordx4 v[36:39], v3, s[6:7] offset:1536
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 2                     ; v_add_nc_u32_e32 v2, 0x400, v2
    dd          0x00000400
    G_LOADX     GLOBAL_LOAD_DWORDX2, 16, 2, 16, 0              ; global_load_dwordx2 v[16:17], v2, s[16:17]
    G_LOADX     GLOBAL_LOAD_DWORDX2, 18, 2, 16, 256            ; global_load_dwordx2 v[18:19], v2, s[16:17] offset:256
    G_LOADX     GLOBAL_LOAD_DWORDX2, 20, 2, 16, 512            ; global_load_dwordx2 v[20:21], v2, s[16:17] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX2, 22, 2, 16, 768            ; global_load_dwordx2 v[22:23], v2, s[16:17] offset:768
    S_WAITCNT   4, 7, 63                                       ; s_waitcnt vmcnt(4)
    V_VOP1      VOP1_CVT_F32_F16, 40, V(8)                     ; v_cvt_f32_f16_e32 v40, v8
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 8                ; v_lshrrev_b32_e32 v41, 16, v8
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(9)                     ; v_cvt_f32_f16_e32 v42, v9
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 9                ; v_lshrrev_b32_e32 v43, 16, v9
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 24                    ; v_fmac_f32_e32 v4, v40, v24
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 25                    ; v_fmac_f32_e32 v4, v41, v25
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 26                    ; v_fmac_f32_e32 v4, v42, v26
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 27                    ; v_fmac_f32_e32 v4, v43, v27
    V_VOP1      VOP1_CVT_F32_F16, 40, V(10)                    ; v_cvt_f32_f16_e32 v40, v10
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 10               ; v_lshrrev_b32_e32 v41, 16, v10
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(11)                    ; v_cvt_f32_f16_e32 v42, v11
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 11               ; v_lshrrev_b32_e32 v43, 16, v11
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 28                    ; v_fmac_f32_e32 v4, v40, v28
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 29                    ; v_fmac_f32_e32 v4, v41, v29
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 30                    ; v_fmac_f32_e32 v4, v42, v30
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 31                    ; v_fmac_f32_e32 v4, v43, v31
    V_VOP1      VOP1_CVT_F32_F16, 40, V(12)                    ; v_cvt_f32_f16_e32 v40, v12
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 12               ; v_lshrrev_b32_e32 v41, 16, v12
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(13)                    ; v_cvt_f32_f16_e32 v42, v13
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 13               ; v_lshrrev_b32_e32 v43, 16, v13
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 32                    ; v_fmac_f32_e32 v4, v40, v32
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 33                    ; v_fmac_f32_e32 v4, v41, v33
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 34                    ; v_fmac_f32_e32 v4, v42, v34
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 35                    ; v_fmac_f32_e32 v4, v43, v35
    V_VOP1      VOP1_CVT_F32_F16, 40, V(14)                    ; v_cvt_f32_f16_e32 v40, v14
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 14               ; v_lshrrev_b32_e32 v41, 16, v14
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(15)                    ; v_cvt_f32_f16_e32 v42, v15
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 15               ; v_lshrrev_b32_e32 v43, 16, v15
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 36                    ; v_fmac_f32_e32 v4, v40, v36
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 37                    ; v_fmac_f32_e32 v4, v41, v37
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 38                    ; v_fmac_f32_e32 v4, v42, v38
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 39                    ; v_fmac_f32_e32 v4, v43, v39
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x800, v3
    dd          0x00000800
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 3, 6, 0               ; global_load_dwordx4 v[24:27], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 3, 6, 512             ; global_load_dwordx4 v[28:31], v3, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 3, 6, 1024            ; global_load_dwordx4 v[32:35], v3, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 3, 6, 1536            ; global_load_dwordx4 v[36:39], v3, s[6:7] offset:1536
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_CVT_F32_F16, 40, V(16)                    ; v_cvt_f32_f16_e32 v40, v16
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 16               ; v_lshrrev_b32_e32 v41, 16, v16
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(17)                    ; v_cvt_f32_f16_e32 v42, v17
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 17               ; v_lshrrev_b32_e32 v43, 16, v17
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 24                    ; v_fmac_f32_e32 v4, v40, v24
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 25                    ; v_fmac_f32_e32 v4, v41, v25
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 26                    ; v_fmac_f32_e32 v4, v42, v26
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 27                    ; v_fmac_f32_e32 v4, v43, v27
    V_VOP1      VOP1_CVT_F32_F16, 40, V(18)                    ; v_cvt_f32_f16_e32 v40, v18
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 18               ; v_lshrrev_b32_e32 v41, 16, v18
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(19)                    ; v_cvt_f32_f16_e32 v42, v19
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 19               ; v_lshrrev_b32_e32 v43, 16, v19
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 28                    ; v_fmac_f32_e32 v4, v40, v28
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 29                    ; v_fmac_f32_e32 v4, v41, v29
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 30                    ; v_fmac_f32_e32 v4, v42, v30
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 31                    ; v_fmac_f32_e32 v4, v43, v31
    V_VOP1      VOP1_CVT_F32_F16, 40, V(20)                    ; v_cvt_f32_f16_e32 v40, v20
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 20               ; v_lshrrev_b32_e32 v41, 16, v20
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(21)                    ; v_cvt_f32_f16_e32 v42, v21
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 21               ; v_lshrrev_b32_e32 v43, 16, v21
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 32                    ; v_fmac_f32_e32 v4, v40, v32
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 33                    ; v_fmac_f32_e32 v4, v41, v33
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 34                    ; v_fmac_f32_e32 v4, v42, v34
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 35                    ; v_fmac_f32_e32 v4, v43, v35
    V_VOP1      VOP1_CVT_F32_F16, 40, V(22)                    ; v_cvt_f32_f16_e32 v40, v22
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 22               ; v_lshrrev_b32_e32 v41, 16, v22
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(23)                    ; v_cvt_f32_f16_e32 v42, v23
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 23               ; v_lshrrev_b32_e32 v43, 16, v23
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP2      VOP2_FMAC_F32, 4, V(40), 36                    ; v_fmac_f32_e32 v4, v40, v36
    V_VOP2      VOP2_FMAC_F32, 4, V(41), 37                    ; v_fmac_f32_e32 v4, v41, v37
    V_VOP2      VOP2_FMAC_F32, 4, V(42), 38                    ; v_fmac_f32_e32 v4, v42, v38
    V_VOP2      VOP2_FMAC_F32, 4, V(43), 39                    ; v_fmac_f32_e32 v4, v43, v39
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x401f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x201f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x101f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x81f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x41f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    S_SOP1      SOP1_MOV_B32, 20, R_EXEC_LO                    ; s_mov_b32 s20, exec_lo
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    S_SOP2      SOP2_LSHL_B32, 15, 14, IK(2)                   ; s_lshl_b32 s15, s14, 2
    V_VOP1      VOP1_MOV_B32, 2, 15                            ; v_mov_b32_e32 v2, s15
    G_STOREX_GLC GLOBAL_STORE_DWORD, 2, 4, 8, 0                 ; global_store_dword v2, v4, s[8:9] glc
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 20                    ; s_mov_b32 exec_lo, s20
.wg_sync:
    S_SOPK      SOPK_WAITCNT_VSCNT, R_NULL, 0x0                ; s_waitcnt_vscnt null, 0x0
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_EQ_U32, IK(0), 0                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 20, R_VCC_LO            ; s_and_saveexec_b32 s20, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .exit                      ; s_cbranch_execz .Lexit
    V_VOP1      VOP1_MOV_B32, 2, LIT                           ; v_mov_b32_e32 v2, 0x404
    dd          0x00000404
    V_VOP1      VOP1_MOV_B32, 3, IK(1)                         ; v_mov_b32_e32 v3, 1
    G_ATOMIC_GLC GLOBAL_ATOMIC_ADD, 5, 2, 3, 8, 0               ; global_atomic_add v5, v2, v3, s[8:9] glc
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 21, V(5)               ; v_readfirstlane_b32 s21, v5
    S_SOPC      SOPC_CMP_EQ_U32, 21, IK(64)                    ; s_cmp_eq_u32 s21, 64
    S_CBRANCH   SOPP_CBRANCH_SCC0, .exit                       ; s_cbranch_scc0 .Lexit
    V_VOP1      VOP1_MOV_B32, 3, IK(0)                         ; v_mov_b32_e32 v3, 0
    G_STOREX_GLC GLOBAL_STORE_DWORD, 2, 3, 8, 0                 ; global_store_dword v2, v3, s[8:9] glc
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 20                    ; s_mov_b32 exec_lo, s20
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    S_SOP1      SOP1_MOV_B32, 33, LIT                          ; s_mov_b32 s33, 0xff800000
    dd          0xFF800000
    V_VOP1      VOP1_MOV_B32, 40, IK(0)                        ; v_mov_b32_e32 v40, 0
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 41, 40, 8, 1024             ; global_load_dword v41, v40, s[8:9] offset:1024 glc
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 3, 1, 8, 0                  ; global_load_dword v3, v1, s[8:9] glc
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 4, 1, 8, 128                ; global_load_dword v4, v1, s[8:9] offset:128 glc
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 5, 1, 8, 256                ; global_load_dword v5, v1, s[8:9] offset:256 glc
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 6, 1, 8, 384                ; global_load_dword v6, v1, s[8:9] offset:384 glc
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 7, 1, 8, 512                ; global_load_dword v7, v1, s[8:9] offset:512 glc
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 8, 1, 8, 640                ; global_load_dword v8, v1, s[8:9] offset:640 glc
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 9, 1, 8, 768                ; global_load_dword v9, v1, s[8:9] offset:768 glc
    G_LOADX_GLC GLOBAL_LOAD_DWORD, 10, 1, 8, 896               ; global_load_dword v10, v1, s[8:9] offset:896 glc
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
    V_VOP1      VOP1_MOV_B32, 22, V(19)                        ; v_mov_b32_e32 v22, v19
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    V_VOP3      VOP3_CMP_EQ_F32, 30, V(22), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s30, v22, v19
    S_SOP1      SOP1_BCNT1_I32_B32, 31, 30                     ; s_bcnt1_i32_b32 s31, s30
    S_SOPC      SOPC_CMP_EQ_U32, 31, IK(1)                     ; s_cmp_eq_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .tie0                       ; s_cbranch_scc0 .Ltie0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 32, 30                  ; s_and_saveexec_b32 s32, s30
    V_VOP1      VOP1_READFIRSTLANE_B32, 31, V(20)              ; v_readfirstlane_b32 s31, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 32                    ; s_mov_b32 exec_lo, s32
    V_VOP1      VOP1_MOV_B32, 20, 31                           ; v_mov_b32_e32 v20, s31
    S_CBRANCH   SOPP_BRANCH, .got0                             ; s_branch .Lgot0
.tie0:
    V_VOP3      VOP3_CNDMASK_B32, 20, 193, V(20), 30, 0x0, 0x0 ; v_cndmask_b32_e64 v20, -1, v20, s30
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
.got0:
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
    V_VOP1      VOP1_MOV_B32, 22, V(19)                        ; v_mov_b32_e32 v22, v19
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    V_VOP3      VOP3_CMP_EQ_F32, 30, V(22), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s30, v22, v19
    S_SOP1      SOP1_BCNT1_I32_B32, 31, 30                     ; s_bcnt1_i32_b32 s31, s30
    S_SOPC      SOPC_CMP_EQ_U32, 31, IK(1)                     ; s_cmp_eq_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .tie1                       ; s_cbranch_scc0 .Ltie1
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 32, 30                  ; s_and_saveexec_b32 s32, s30
    V_VOP1      VOP1_READFIRSTLANE_B32, 31, V(20)              ; v_readfirstlane_b32 s31, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 32                    ; s_mov_b32 exec_lo, s32
    V_VOP1      VOP1_MOV_B32, 20, 31                           ; v_mov_b32_e32 v20, s31
    S_CBRANCH   SOPP_BRANCH, .got1                             ; s_branch .Lgot1
.tie1:
    V_VOP3      VOP3_CNDMASK_B32, 20, 193, V(20), 30, 0x0, 0x0 ; v_cndmask_b32_e64 v20, -1, v20, s30
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
.got1:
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
    V_VOP1      VOP1_MOV_B32, 22, V(19)                        ; v_mov_b32_e32 v22, v19
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    V_VOP3      VOP3_CMP_EQ_F32, 30, V(22), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s30, v22, v19
    S_SOP1      SOP1_BCNT1_I32_B32, 31, 30                     ; s_bcnt1_i32_b32 s31, s30
    S_SOPC      SOPC_CMP_EQ_U32, 31, IK(1)                     ; s_cmp_eq_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .tie2                       ; s_cbranch_scc0 .Ltie2
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 32, 30                  ; s_and_saveexec_b32 s32, s30
    V_VOP1      VOP1_READFIRSTLANE_B32, 31, V(20)              ; v_readfirstlane_b32 s31, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 32                    ; s_mov_b32 exec_lo, s32
    V_VOP1      VOP1_MOV_B32, 20, 31                           ; v_mov_b32_e32 v20, s31
    S_CBRANCH   SOPP_BRANCH, .got2                             ; s_branch .Lgot2
.tie2:
    V_VOP3      VOP3_CNDMASK_B32, 20, 193, V(20), 30, 0x0, 0x0 ; v_cndmask_b32_e64 v20, -1, v20, s30
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
.got2:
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
    V_VOP1      VOP1_MOV_B32, 22, V(19)                        ; v_mov_b32_e32 v22, v19
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    V_VOP3      VOP3_CMP_EQ_F32, 30, V(22), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s30, v22, v19
    S_SOP1      SOP1_BCNT1_I32_B32, 31, 30                     ; s_bcnt1_i32_b32 s31, s30
    S_SOPC      SOPC_CMP_EQ_U32, 31, IK(1)                     ; s_cmp_eq_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .tie3                       ; s_cbranch_scc0 .Ltie3
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 32, 30                  ; s_and_saveexec_b32 s32, s30
    V_VOP1      VOP1_READFIRSTLANE_B32, 31, V(20)              ; v_readfirstlane_b32 s31, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 32                    ; s_mov_b32 exec_lo, s32
    V_VOP1      VOP1_MOV_B32, 20, 31                           ; v_mov_b32_e32 v20, s31
    S_CBRANCH   SOPP_BRANCH, .got3                             ; s_branch .Lgot3
.tie3:
    V_VOP3      VOP3_CNDMASK_B32, 20, 193, V(20), 30, 0x0, 0x0 ; v_cndmask_b32_e64 v20, -1, v20, s30
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
.got3:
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
    V_VOP1      VOP1_MOV_B32, 22, V(19)                        ; v_mov_b32_e32 v22, v19
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    V_VOP3      VOP3_CMP_EQ_F32, 30, V(22), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s30, v22, v19
    S_SOP1      SOP1_BCNT1_I32_B32, 31, 30                     ; s_bcnt1_i32_b32 s31, s30
    S_SOPC      SOPC_CMP_EQ_U32, 31, IK(1)                     ; s_cmp_eq_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .tie4                       ; s_cbranch_scc0 .Ltie4
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 32, 30                  ; s_and_saveexec_b32 s32, s30
    V_VOP1      VOP1_READFIRSTLANE_B32, 31, V(20)              ; v_readfirstlane_b32 s31, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 32                    ; s_mov_b32 exec_lo, s32
    V_VOP1      VOP1_MOV_B32, 20, 31                           ; v_mov_b32_e32 v20, s31
    S_CBRANCH   SOPP_BRANCH, .got4                             ; s_branch .Lgot4
.tie4:
    V_VOP3      VOP3_CNDMASK_B32, 20, 193, V(20), 30, 0x0, 0x0 ; v_cndmask_b32_e64 v20, -1, v20, s30
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
.got4:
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
    V_VOP1      VOP1_MOV_B32, 22, V(19)                        ; v_mov_b32_e32 v22, v19
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    V_VOP3      VOP3_CMP_EQ_F32, 30, V(22), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s30, v22, v19
    S_SOP1      SOP1_BCNT1_I32_B32, 31, 30                     ; s_bcnt1_i32_b32 s31, s30
    S_SOPC      SOPC_CMP_EQ_U32, 31, IK(1)                     ; s_cmp_eq_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .tie5                       ; s_cbranch_scc0 .Ltie5
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 32, 30                  ; s_and_saveexec_b32 s32, s30
    V_VOP1      VOP1_READFIRSTLANE_B32, 31, V(20)              ; v_readfirstlane_b32 s31, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 32                    ; s_mov_b32 exec_lo, s32
    V_VOP1      VOP1_MOV_B32, 20, 31                           ; v_mov_b32_e32 v20, s31
    S_CBRANCH   SOPP_BRANCH, .got5                             ; s_branch .Lgot5
.tie5:
    V_VOP3      VOP3_CNDMASK_B32, 20, 193, V(20), 30, 0x0, 0x0 ; v_cndmask_b32_e64 v20, -1, v20, s30
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
.got5:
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
    V_VOP1      VOP1_MOV_B32, 22, V(19)                        ; v_mov_b32_e32 v22, v19
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    V_VOP3      VOP3_CMP_EQ_F32, 30, V(22), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s30, v22, v19
    S_SOP1      SOP1_BCNT1_I32_B32, 31, 30                     ; s_bcnt1_i32_b32 s31, s30
    S_SOPC      SOPC_CMP_EQ_U32, 31, IK(1)                     ; s_cmp_eq_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .tie6                       ; s_cbranch_scc0 .Ltie6
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 32, 30                  ; s_and_saveexec_b32 s32, s30
    V_VOP1      VOP1_READFIRSTLANE_B32, 31, V(20)              ; v_readfirstlane_b32 s31, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 32                    ; s_mov_b32 exec_lo, s32
    V_VOP1      VOP1_MOV_B32, 20, 31                           ; v_mov_b32_e32 v20, s31
    S_CBRANCH   SOPP_BRANCH, .got6                             ; s_branch .Lgot6
.tie6:
    V_VOP3      VOP3_CNDMASK_B32, 20, 193, V(20), 30, 0x0, 0x0 ; v_cndmask_b32_e64 v20, -1, v20, s30
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
.got6:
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
    V_VOP1      VOP1_MOV_B32, 22, V(19)                        ; v_mov_b32_e32 v22, v19
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    DS_OP       DS_SWIZZLE_B32, 21, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 19, V(19), 21                    ; v_max_f32_e32 v19, v19, v21
    V_VOP3      VOP3_CMP_EQ_F32, 30, V(22), V(19), IK(0), 0x0, 0x0 ; v_cmp_eq_f32_e64 s30, v22, v19
    S_SOP1      SOP1_BCNT1_I32_B32, 31, 30                     ; s_bcnt1_i32_b32 s31, s30
    S_SOPC      SOPC_CMP_EQ_U32, 31, IK(1)                     ; s_cmp_eq_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .tie7                       ; s_cbranch_scc0 .Ltie7
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 32, 30                  ; s_and_saveexec_b32 s32, s30
    V_VOP1      VOP1_READFIRSTLANE_B32, 31, V(20)              ; v_readfirstlane_b32 s31, v20
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 32                    ; s_mov_b32 exec_lo, s32
    V_VOP1      VOP1_MOV_B32, 20, 31                           ; v_mov_b32_e32 v20, s31
    S_CBRANCH   SOPP_BRANCH, .got7                             ; s_branch .Lgot7
.tie7:
    V_VOP3      VOP3_CNDMASK_B32, 20, 193, V(20), 30, 0x0, 0x0 ; v_cndmask_b32_e64 v20, -1, v20, s30
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
    DS_OP       DS_SWIZZLE_B32, 21, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MIN_U32, 20, V(20), 21                    ; v_min_u32_e32 v20, v20, v21
.got7:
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
    S_SOP2      SOP2_ADD_U32, 14, 10, LIT                      ; s_add_u32 s14, s10, 0x100
    dd          0x00000100
    S_SOP2      SOP2_ADDC_U32, 15, 11, IK(0)                   ; s_addc_u32 s15, s11, 0
    S_SOP2      SOP2_ADD_U32, 16, 12, LIT                      ; s_add_u32 s16, s12, 0x2000
    dd          0x00002000
    S_SOP2      SOP2_ADDC_U32, 17, 13, IK(0)                   ; s_addc_u32 s17, s13, 0
    S_SOP2      SOP2_ADD_U32, 18, 12, LIT                      ; s_add_u32 s18, s12, 0x2100
    dd          0x00002100
    S_SOP2      SOP2_ADDC_U32, 19, 13, IK(0)                   ; s_addc_u32 s19, s13, 0
    V_VOP2      VOP2_MUL_F32, 41, LIT, 41                      ; v_mul_f32_e32 v41, 0xbfb8aa3b, v41
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 41, V(41)                        ; v_exp_f32_e32 v41, v41
    V_VOP2      VOP2_ADD_F32, 41, 242, 41                      ; v_add_f32_e32 v41, 1.0, v41
    V_VOP1      VOP1_RCP_F32, 41, V(41)                        ; v_rcp_f32_e32 v41, v41
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 31, 10, 0            ; global_store_dwordx4 v40, v[31:34], s[10:11]
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 35, 10, 16           ; global_store_dwordx4 v40, v[35:38], s[10:11] offset:16
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 23, 14, 0            ; global_store_dwordx4 v40, v[23:26], s[14:15]
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 27, 14, 16           ; global_store_dwordx4 v40, v[27:30], s[14:15] offset:16
    G_STOREX    GLOBAL_STORE_DWORD, 40, 41, 14, 32             ; global_store_dword v40, v41, s[14:15] offset:32
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 31, 16, 0            ; global_store_dwordx4 v40, v[31:34], s[16:17]
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 35, 16, 16           ; global_store_dwordx4 v40, v[35:38], s[16:17] offset:16
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 23, 18, 0            ; global_store_dwordx4 v40, v[23:26], s[18:19]
    G_STOREX    GLOBAL_STORE_DWORDX4, 40, 27, 18, 16           ; global_store_dwordx4 v40, v[27:30], s[18:19] offset:16
    G_STOREX    GLOBAL_STORE_DWORD, 40, 41, 18, 32             ; global_store_dword v40, v41, s[18:19] offset:32
.exit:
    S_ENDPGM                                                   ; s_endpgm
amd_moe_router_topk_code_end:
    S_CODE_END_PAD
amd_moe_router_topk_end:
%define AMD_MOE_ROUTER_TOPK_SIZE (amd_moe_router_topk_end - amd_moe_router_topk_kd)
