; gemv_f16_mt_kernel.inc - RDNA2 (gfx1032).
;     tools/gen_gemv_dmt.py f32  > gemv_f32_mt_kernel.s   (also f16, bf16)
;   // doc: y_t[r] = sum_k W[r][k] x_t[k] for up to 4 tokens per launch. One wave = one
;   row (grid N * 32 work-items, any N; workgroups of 256 = 8 rows, the last one
;   may be partial). Lane l takes columns 4l..4l+3 of every 128-column step
;   (K % 256 == 0: two steps per loop iteration).
;   // doc: kernarg: +0 W [N][K], +16 x, +24 y, +32 u32 K, +36 u32 ntok (1..4),
;            +40 u32 x stride, +44 u32 y stride (bytes)
; Generated from gemv_f16_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_f16_mt_kd, amd_gemv_f16_mt_code, 48, 0, RSRC1_GFX10(96), RSRC2_KARG_TGIDX
amd_gemv_f16_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 16, V(1)               ; v_readfirstlane_b32 s16, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(3)                    ; s_lshl_b32 s17, s2, 3
    S_SOP2      SOP2_ADD_U32, 16, 17, 16                       ; s_add_u32 s16, s17, s16
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(4), 1                  ; v_lshlrev_b32_e32 v2, 4, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(3), 1                  ; v_lshlrev_b32_e32 v3, 3, v1
    V_VOP1      VOP1_MOV_B32, 64, IK(0)                        ; v_mov_b32_e32 v64, 0
    V_VOP1      VOP1_MOV_B32, 65, IK(0)                        ; v_mov_b32_e32 v65, 0
    V_VOP1      VOP1_MOV_B32, 66, IK(0)                        ; v_mov_b32_e32 v66, 0
    V_VOP1      VOP1_MOV_B32, 67, IK(0)                        ; v_mov_b32_e32 v67, 0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHR_B32, 18, 12, IK(8)                   ; s_lshr_b32 s18, s12, 8
    S_SOP2      SOP2_SUB_U32, 19, 13, IK(1)                    ; s_sub_u32 s19, s13, 1
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(0)                    ; s_min_u32 s17, s19, 0
    S_SOP2      SOP2_MUL_I32, 17, 17, 14                       ; s_mul_i32 s17, s17, s14
    S_SOP2      SOP2_ADD_U32, 48, 8, 17                        ; s_add_u32 s48, s8, s17
    S_SOP2      SOP2_ADDC_U32, 49, 9, IK(0)                    ; s_addc_u32 s49, s9, 0
    S_SOP2      SOP2_MUL_I32, 17, 15, IK(0)                    ; s_mul_i32 s17, s15, 0
    S_SOP2      SOP2_ADD_U32, 56, 10, 17                       ; s_add_u32 s56, s10, s17
    S_SOP2      SOP2_ADDC_U32, 57, 11, IK(0)                   ; s_addc_u32 s57, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(1)                    ; s_min_u32 s17, s19, 1
    S_SOP2      SOP2_MUL_I32, 17, 17, 14                       ; s_mul_i32 s17, s17, s14
    S_SOP2      SOP2_ADD_U32, 50, 8, 17                        ; s_add_u32 s50, s8, s17
    S_SOP2      SOP2_ADDC_U32, 51, 9, IK(0)                    ; s_addc_u32 s51, s9, 0
    S_SOP2      SOP2_MUL_I32, 17, 15, IK(1)                    ; s_mul_i32 s17, s15, 1
    S_SOP2      SOP2_ADD_U32, 58, 10, 17                       ; s_add_u32 s58, s10, s17
    S_SOP2      SOP2_ADDC_U32, 59, 11, IK(0)                   ; s_addc_u32 s59, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(2)                    ; s_min_u32 s17, s19, 2
    S_SOP2      SOP2_MUL_I32, 17, 17, 14                       ; s_mul_i32 s17, s17, s14
    S_SOP2      SOP2_ADD_U32, 52, 8, 17                        ; s_add_u32 s52, s8, s17
    S_SOP2      SOP2_ADDC_U32, 53, 9, IK(0)                    ; s_addc_u32 s53, s9, 0
    S_SOP2      SOP2_MUL_I32, 17, 15, IK(2)                    ; s_mul_i32 s17, s15, 2
    S_SOP2      SOP2_ADD_U32, 60, 10, 17                       ; s_add_u32 s60, s10, s17
    S_SOP2      SOP2_ADDC_U32, 61, 11, IK(0)                   ; s_addc_u32 s61, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(3)                    ; s_min_u32 s17, s19, 3
    S_SOP2      SOP2_MUL_I32, 17, 17, 14                       ; s_mul_i32 s17, s17, s14
    S_SOP2      SOP2_ADD_U32, 54, 8, 17                        ; s_add_u32 s54, s8, s17
    S_SOP2      SOP2_ADDC_U32, 55, 9, IK(0)                    ; s_addc_u32 s55, s9, 0
    S_SOP2      SOP2_MUL_I32, 17, 15, IK(3)                    ; s_mul_i32 s17, s15, 3
    S_SOP2      SOP2_ADD_U32, 62, 10, 17                       ; s_add_u32 s62, s10, s17
    S_SOP2      SOP2_ADDC_U32, 63, 11, IK(0)                   ; s_addc_u32 s63, s11, 0
    S_SOP2      SOP2_MUL_I32, 17, 16, 12                       ; s_mul_i32 s17, s16, s12
    S_SOP2      SOP2_LSHL_B32, 17, 17, IK(1)                   ; s_lshl_b32 s17, s17, 1
    S_SOP2      SOP2_ADD_U32, 20, 4, 17                        ; s_add_u32 s20, s4, s17
    S_SOP2      SOP2_ADDC_U32, 21, 5, IK(0)                    ; s_addc_u32 s21, s5, 0
    S_SOPK      SOPK_MOVK_I32, 22, 0x400                       ; s_movk_i32 s22, 0x400
    S_SOPK      SOPK_MOVK_I32, 23, 0x200                       ; s_movk_i32 s23, 0x200
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 48, 0              ; global_load_dwordx4 v[16:19], v2, s[48:49]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 2, 50, 0              ; global_load_dwordx4 v[20:23], v2, s[50:51]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 52, 0              ; global_load_dwordx4 v[24:27], v2, s[52:53]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 2, 54, 0              ; global_load_dwordx4 v[28:31], v2, s[54:55]
    G_LOADX     GLOBAL_LOAD_DWORDX2, 48, 3, 20, 0              ; global_load_dwordx2 v[48:49], v3, s[20:21]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 48, 512            ; global_load_dwordx4 v[32:35], v2, s[48:49] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 2, 50, 512            ; global_load_dwordx4 v[36:39], v2, s[50:51] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 2, 52, 512            ; global_load_dwordx4 v[40:43], v2, s[52:53] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 2, 54, 512            ; global_load_dwordx4 v[44:47], v2, s[54:55] offset:512
    G_LOADX     GLOBAL_LOAD_DWORDX2, 52, 3, 20, 256            ; global_load_dwordx2 v[52:53], v3, s[20:21] offset:256
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_CVT_F32_F16, 56, V(48)                    ; v_cvt_f32_f16_e32 v56, v48
    V_VOP2      VOP2_LSHRREV_B32, 57, IK(16), 48               ; v_lshrrev_b32_e32 v57, 16, v48
    V_VOP1      VOP1_CVT_F32_F16, 57, V(57)                    ; v_cvt_f32_f16_e32 v57, v57
    V_VOP1      VOP1_CVT_F32_F16, 58, V(49)                    ; v_cvt_f32_f16_e32 v58, v49
    V_VOP2      VOP2_LSHRREV_B32, 59, IK(16), 49               ; v_lshrrev_b32_e32 v59, 16, v49
    V_VOP1      VOP1_CVT_F32_F16, 59, V(59)                    ; v_cvt_f32_f16_e32 v59, v59
    V_VOP2      VOP2_FMAC_F32, 64, V(56), 16                   ; v_fmac_f32_e32 v64, v56, v16
    V_VOP2      VOP2_FMAC_F32, 64, V(57), 17                   ; v_fmac_f32_e32 v64, v57, v17
    V_VOP2      VOP2_FMAC_F32, 64, V(58), 18                   ; v_fmac_f32_e32 v64, v58, v18
    V_VOP2      VOP2_FMAC_F32, 64, V(59), 19                   ; v_fmac_f32_e32 v64, v59, v19
    V_VOP2      VOP2_FMAC_F32, 65, V(56), 20                   ; v_fmac_f32_e32 v65, v56, v20
    V_VOP2      VOP2_FMAC_F32, 65, V(57), 21                   ; v_fmac_f32_e32 v65, v57, v21
    V_VOP2      VOP2_FMAC_F32, 65, V(58), 22                   ; v_fmac_f32_e32 v65, v58, v22
    V_VOP2      VOP2_FMAC_F32, 65, V(59), 23                   ; v_fmac_f32_e32 v65, v59, v23
    V_VOP2      VOP2_FMAC_F32, 66, V(56), 24                   ; v_fmac_f32_e32 v66, v56, v24
    V_VOP2      VOP2_FMAC_F32, 66, V(57), 25                   ; v_fmac_f32_e32 v66, v57, v25
    V_VOP2      VOP2_FMAC_F32, 66, V(58), 26                   ; v_fmac_f32_e32 v66, v58, v26
    V_VOP2      VOP2_FMAC_F32, 66, V(59), 27                   ; v_fmac_f32_e32 v66, v59, v27
    V_VOP2      VOP2_FMAC_F32, 67, V(56), 28                   ; v_fmac_f32_e32 v67, v56, v28
    V_VOP2      VOP2_FMAC_F32, 67, V(57), 29                   ; v_fmac_f32_e32 v67, v57, v29
    V_VOP2      VOP2_FMAC_F32, 67, V(58), 30                   ; v_fmac_f32_e32 v67, v58, v30
    V_VOP2      VOP2_FMAC_F32, 67, V(59), 31                   ; v_fmac_f32_e32 v67, v59, v31
    V_VOP1      VOP1_CVT_F32_F16, 60, V(52)                    ; v_cvt_f32_f16_e32 v60, v52
    V_VOP2      VOP2_LSHRREV_B32, 61, IK(16), 52               ; v_lshrrev_b32_e32 v61, 16, v52
    V_VOP1      VOP1_CVT_F32_F16, 61, V(61)                    ; v_cvt_f32_f16_e32 v61, v61
    V_VOP1      VOP1_CVT_F32_F16, 62, V(53)                    ; v_cvt_f32_f16_e32 v62, v53
    V_VOP2      VOP2_LSHRREV_B32, 63, IK(16), 53               ; v_lshrrev_b32_e32 v63, 16, v53
    V_VOP1      VOP1_CVT_F32_F16, 63, V(63)                    ; v_cvt_f32_f16_e32 v63, v63
    V_VOP2      VOP2_FMAC_F32, 64, V(60), 32                   ; v_fmac_f32_e32 v64, v60, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(61), 33                   ; v_fmac_f32_e32 v64, v61, v33
    V_VOP2      VOP2_FMAC_F32, 64, V(62), 34                   ; v_fmac_f32_e32 v64, v62, v34
    V_VOP2      VOP2_FMAC_F32, 64, V(63), 35                   ; v_fmac_f32_e32 v64, v63, v35
    V_VOP2      VOP2_FMAC_F32, 65, V(60), 36                   ; v_fmac_f32_e32 v65, v60, v36
    V_VOP2      VOP2_FMAC_F32, 65, V(61), 37                   ; v_fmac_f32_e32 v65, v61, v37
    V_VOP2      VOP2_FMAC_F32, 65, V(62), 38                   ; v_fmac_f32_e32 v65, v62, v38
    V_VOP2      VOP2_FMAC_F32, 65, V(63), 39                   ; v_fmac_f32_e32 v65, v63, v39
    V_VOP2      VOP2_FMAC_F32, 66, V(60), 40                   ; v_fmac_f32_e32 v66, v60, v40
    V_VOP2      VOP2_FMAC_F32, 66, V(61), 41                   ; v_fmac_f32_e32 v66, v61, v41
    V_VOP2      VOP2_FMAC_F32, 66, V(62), 42                   ; v_fmac_f32_e32 v66, v62, v42
    V_VOP2      VOP2_FMAC_F32, 66, V(63), 43                   ; v_fmac_f32_e32 v66, v63, v43
    V_VOP2      VOP2_FMAC_F32, 67, V(60), 44                   ; v_fmac_f32_e32 v67, v60, v44
    V_VOP2      VOP2_FMAC_F32, 67, V(61), 45                   ; v_fmac_f32_e32 v67, v61, v45
    V_VOP2      VOP2_FMAC_F32, 67, V(62), 46                   ; v_fmac_f32_e32 v67, v62, v46
    V_VOP2      VOP2_FMAC_F32, 67, V(63), 47                   ; v_fmac_f32_e32 v67, v63, v47
    V_VOP2      VOP2_ADD_NC_U32, 2, 22, 2                      ; v_add_nc_u32_e32 v2, s22, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 23, 3                      ; v_add_nc_u32_e32 v3, s23, v3
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                    ; s_sub_u32 s18, s18, 1
    S_SOPC      SOPC_CMP_LG_U32, 18, IK(0)                     ; s_cmp_lg_u32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    DS_OP       DS_SWIZZLE_B32, 68, 64, 0, 0, 0x401f           ; ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 69, 65, 0, 0, 0x401f           ; ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 70, 66, 0, 0, 0x401f           ; ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 71, 67, 0, 0, 0x401f           ; ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 64, V(64), 68                    ; v_add_f32_e32 v64, v64, v68
    V_VOP2      VOP2_ADD_F32, 65, V(65), 69                    ; v_add_f32_e32 v65, v65, v69
    V_VOP2      VOP2_ADD_F32, 66, V(66), 70                    ; v_add_f32_e32 v66, v66, v70
    V_VOP2      VOP2_ADD_F32, 67, V(67), 71                    ; v_add_f32_e32 v67, v67, v71
    DS_OP       DS_SWIZZLE_B32, 68, 64, 0, 0, 0x201f           ; ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 69, 65, 0, 0, 0x201f           ; ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 70, 66, 0, 0, 0x201f           ; ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 71, 67, 0, 0, 0x201f           ; ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 64, V(64), 68                    ; v_add_f32_e32 v64, v64, v68
    V_VOP2      VOP2_ADD_F32, 65, V(65), 69                    ; v_add_f32_e32 v65, v65, v69
    V_VOP2      VOP2_ADD_F32, 66, V(66), 70                    ; v_add_f32_e32 v66, v66, v70
    V_VOP2      VOP2_ADD_F32, 67, V(67), 71                    ; v_add_f32_e32 v67, v67, v71
    DS_OP       DS_SWIZZLE_B32, 68, 64, 0, 0, 0x101f           ; ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 69, 65, 0, 0, 0x101f           ; ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 70, 66, 0, 0, 0x101f           ; ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 71, 67, 0, 0, 0x101f           ; ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 64, V(64), 68                    ; v_add_f32_e32 v64, v64, v68
    V_VOP2      VOP2_ADD_F32, 65, V(65), 69                    ; v_add_f32_e32 v65, v65, v69
    V_VOP2      VOP2_ADD_F32, 66, V(66), 70                    ; v_add_f32_e32 v66, v66, v70
    V_VOP2      VOP2_ADD_F32, 67, V(67), 71                    ; v_add_f32_e32 v67, v67, v71
    DS_OP       DS_SWIZZLE_B32, 68, 64, 0, 0, 0x81f            ; ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 69, 65, 0, 0, 0x81f            ; ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 70, 66, 0, 0, 0x81f            ; ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 71, 67, 0, 0, 0x81f            ; ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 64, V(64), 68                    ; v_add_f32_e32 v64, v64, v68
    V_VOP2      VOP2_ADD_F32, 65, V(65), 69                    ; v_add_f32_e32 v65, v65, v69
    V_VOP2      VOP2_ADD_F32, 66, V(66), 70                    ; v_add_f32_e32 v66, v66, v70
    V_VOP2      VOP2_ADD_F32, 67, V(67), 71                    ; v_add_f32_e32 v67, v67, v71
    DS_OP       DS_SWIZZLE_B32, 68, 64, 0, 0, 0x41f            ; ds_swizzle_b32 v68, v64 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 69, 65, 0, 0, 0x41f            ; ds_swizzle_b32 v69, v65 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 70, 66, 0, 0, 0x41f            ; ds_swizzle_b32 v70, v66 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 71, 67, 0, 0, 0x41f            ; ds_swizzle_b32 v71, v67 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 64, V(64), 68                    ; v_add_f32_e32 v64, v64, v68
    V_VOP2      VOP2_ADD_F32, 65, V(65), 69                    ; v_add_f32_e32 v65, v65, v69
    V_VOP2      VOP2_ADD_F32, 66, V(66), 70                    ; v_add_f32_e32 v66, v66, v70
    V_VOP2      VOP2_ADD_F32, 67, V(67), 71                    ; v_add_f32_e32 v67, v67, v71
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(2)                   ; s_lshl_b32 s17, s16, 2
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(0)                     ; s_cmp_le_u32 s13, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    S_SOP2      SOP2_ADD_U32, 24, 56, 17                       ; s_add_u32 s24, s56, s17
    S_SOP2      SOP2_ADDC_U32, 25, 57, IK(0)                   ; s_addc_u32 s25, s57, 0
    G_STOREX    GLOBAL_STORE_DWORD, 2, 64, 24, 0               ; global_store_dword v2, v64, s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(1)                     ; s_cmp_le_u32 s13, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    S_SOP2      SOP2_ADD_U32, 24, 58, 17                       ; s_add_u32 s24, s58, s17
    S_SOP2      SOP2_ADDC_U32, 25, 59, IK(0)                   ; s_addc_u32 s25, s59, 0
    G_STOREX    GLOBAL_STORE_DWORD, 2, 65, 24, 0               ; global_store_dword v2, v65, s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(2)                     ; s_cmp_le_u32 s13, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    S_SOP2      SOP2_ADD_U32, 24, 60, 17                       ; s_add_u32 s24, s60, s17
    S_SOP2      SOP2_ADDC_U32, 25, 61, IK(0)                   ; s_addc_u32 s25, s61, 0
    G_STOREX    GLOBAL_STORE_DWORD, 2, 66, 24, 0               ; global_store_dword v2, v66, s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 13, IK(3)                     ; s_cmp_le_u32 s13, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    S_SOP2      SOP2_ADD_U32, 24, 62, 17                       ; s_add_u32 s24, s62, s17
    S_SOP2      SOP2_ADDC_U32, 25, 63, IK(0)                   ; s_addc_u32 s25, s63, 0
    G_STOREX    GLOBAL_STORE_DWORD, 2, 67, 24, 0               ; global_store_dword v2, v67, s[24:25]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_f16_mt_code_end:
    S_CODE_END_PAD
amd_gemv_f16_mt_end:
%define AMD_GEMV_F16_MT_SIZE (amd_gemv_f16_mt_end - amd_gemv_f16_mt_kd)
