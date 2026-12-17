; hcup_mt_kernel.inc - RDNA2 (gfx1032).
;   One wave per output i < 2048 (grid 2048 * 32). Each Q6_K up row is decoded
;   once and used for all tokens:
;     h_t = silu(s_in * li_t), g_{t,s} = U[s * 2048 + i] . h_t (s < 4 streams)
;     out_t[i] = s_out * sum_s xn_t[s * 2048 + i] * sigmoid(g_{t,s})
;   kernarg: +0 U, +8 li, +16 xn, +24 out, +32 f32 s_in, +36 f32 s_out,
;            +40 u32 li stride, +44 u32 xn stride, +48 u32 out stride, +52 u32 ntok
; Generated from hcup_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_hcup_mt_kd, amd_hcup_mt_code, 56, 0, RSRC1_GFX10(120), RSRC2_KARG_TGIDX
amd_hcup_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX2, 16, 0, 0x30                 ; s_load_dwordx2 s[16:17], s[0:1], 0x30
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 18, V(1)               ; v_readfirstlane_b32 s18, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 1                  ; v_lshlrev_b32_e32 v2, 2, v1
    S_SOP2      SOP2_LSHL_B32, 19, 2, IK(3)                    ; s_lshl_b32 s19, s2, 3
    S_SOP2      SOP2_ADD_U32, 19, 19, 18                       ; s_add_u32 s19, s19, s18
    S_SOP2      SOP2_LSHL_B32, 21, 19, IK(2)                   ; s_lshl_b32 s21, s19, 2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_SUB_U32, 22, 17, IK(1)                    ; s_sub_u32 s22, s17, 1
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(0)                    ; s_min_u32 s20, s22, 0
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 26, 6, 23                        ; s_add_u32 s26, s6, s23
    S_SOP2      SOP2_ADDC_U32, 27, 7, IK(0)                    ; s_addc_u32 s27, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 34, 8, 23                        ; s_add_u32 s34, s8, s23
    S_SOP2      SOP2_ADDC_U32, 35, 9, IK(0)                    ; s_addc_u32 s35, s9, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(0)                    ; s_mul_i32 s23, s16, 0
    S_SOP2      SOP2_ADD_U32, 42, 10, 23                       ; s_add_u32 s42, s10, s23
    S_SOP2      SOP2_ADDC_U32, 43, 11, IK(0)                   ; s_addc_u32 s43, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(1)                    ; s_min_u32 s20, s22, 1
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 28, 6, 23                        ; s_add_u32 s28, s6, s23
    S_SOP2      SOP2_ADDC_U32, 29, 7, IK(0)                    ; s_addc_u32 s29, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 36, 8, 23                        ; s_add_u32 s36, s8, s23
    S_SOP2      SOP2_ADDC_U32, 37, 9, IK(0)                    ; s_addc_u32 s37, s9, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(1)                    ; s_mul_i32 s23, s16, 1
    S_SOP2      SOP2_ADD_U32, 44, 10, 23                       ; s_add_u32 s44, s10, s23
    S_SOP2      SOP2_ADDC_U32, 45, 11, IK(0)                   ; s_addc_u32 s45, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(2)                    ; s_min_u32 s20, s22, 2
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 30, 6, 23                        ; s_add_u32 s30, s6, s23
    S_SOP2      SOP2_ADDC_U32, 31, 7, IK(0)                    ; s_addc_u32 s31, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 38, 8, 23                        ; s_add_u32 s38, s8, s23
    S_SOP2      SOP2_ADDC_U32, 39, 9, IK(0)                    ; s_addc_u32 s39, s9, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(2)                    ; s_mul_i32 s23, s16, 2
    S_SOP2      SOP2_ADD_U32, 46, 10, 23                       ; s_add_u32 s46, s10, s23
    S_SOP2      SOP2_ADDC_U32, 47, 11, IK(0)                   ; s_addc_u32 s47, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(3)                    ; s_min_u32 s20, s22, 3
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 32, 6, 23                        ; s_add_u32 s32, s6, s23
    S_SOP2      SOP2_ADDC_U32, 33, 7, IK(0)                    ; s_addc_u32 s33, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 40, 8, 23                        ; s_add_u32 s40, s8, s23
    S_SOP2      SOP2_ADDC_U32, 41, 9, IK(0)                    ; s_addc_u32 s41, s9, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(3)                    ; s_mul_i32 s23, s16, 3
    S_SOP2      SOP2_ADD_U32, 48, 10, 23                       ; s_add_u32 s48, s10, s23
    S_SOP2      SOP2_ADDC_U32, 49, 11, IK(0)                   ; s_addc_u32 s49, s11, 0
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 2, 26, 0                 ; global_load_dword v8, v2, s[26:27]
    G_LOADX     GLOBAL_LOAD_DWORD, 9, 2, 26, 128               ; global_load_dword v9, v2, s[26:27] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 2, 26, 256              ; global_load_dword v10, v2, s[26:27] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 2, 26, 384              ; global_load_dword v11, v2, s[26:27] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 2, 26, 512              ; global_load_dword v12, v2, s[26:27] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 2, 26, 640              ; global_load_dword v13, v2, s[26:27] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 14, 2, 26, 768              ; global_load_dword v14, v2, s[26:27] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 15, 2, 26, 896              ; global_load_dword v15, v2, s[26:27] offset:896
    V_VOP1      VOP1_MOV_B32, 101, IK(0)                       ; v_mov_b32_e32 v101, 0
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 40, 101, 34, 0              ; global_load_dword v40, v101, s[34:35]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 41, 101, 34, 0              ; global_load_dword v41, v101, s[34:35]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 42, 101, 34, 0              ; global_load_dword v42, v101, s[34:35]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 43, 101, 34, 0              ; global_load_dword v43, v101, s[34:35]
    G_LOADX     GLOBAL_LOAD_DWORD, 16, 2, 28, 0                ; global_load_dword v16, v2, s[28:29]
    G_LOADX     GLOBAL_LOAD_DWORD, 17, 2, 28, 128              ; global_load_dword v17, v2, s[28:29] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 18, 2, 28, 256              ; global_load_dword v18, v2, s[28:29] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 19, 2, 28, 384              ; global_load_dword v19, v2, s[28:29] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 20, 2, 28, 512              ; global_load_dword v20, v2, s[28:29] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 21, 2, 28, 640              ; global_load_dword v21, v2, s[28:29] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 22, 2, 28, 768              ; global_load_dword v22, v2, s[28:29] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 23, 2, 28, 896              ; global_load_dword v23, v2, s[28:29] offset:896
    V_VOP1      VOP1_MOV_B32, 101, IK(0)                       ; v_mov_b32_e32 v101, 0
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 44, 101, 36, 0              ; global_load_dword v44, v101, s[36:37]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 45, 101, 36, 0              ; global_load_dword v45, v101, s[36:37]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 46, 101, 36, 0              ; global_load_dword v46, v101, s[36:37]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 47, 101, 36, 0              ; global_load_dword v47, v101, s[36:37]
    G_LOADX     GLOBAL_LOAD_DWORD, 24, 2, 30, 0                ; global_load_dword v24, v2, s[30:31]
    G_LOADX     GLOBAL_LOAD_DWORD, 25, 2, 30, 128              ; global_load_dword v25, v2, s[30:31] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 26, 2, 30, 256              ; global_load_dword v26, v2, s[30:31] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 27, 2, 30, 384              ; global_load_dword v27, v2, s[30:31] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 28, 2, 30, 512              ; global_load_dword v28, v2, s[30:31] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 29, 2, 30, 640              ; global_load_dword v29, v2, s[30:31] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 30, 2, 30, 768              ; global_load_dword v30, v2, s[30:31] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 31, 2, 30, 896              ; global_load_dword v31, v2, s[30:31] offset:896
    V_VOP1      VOP1_MOV_B32, 101, IK(0)                       ; v_mov_b32_e32 v101, 0
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 48, 101, 38, 0              ; global_load_dword v48, v101, s[38:39]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 49, 101, 38, 0              ; global_load_dword v49, v101, s[38:39]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 50, 101, 38, 0              ; global_load_dword v50, v101, s[38:39]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 51, 101, 38, 0              ; global_load_dword v51, v101, s[38:39]
    G_LOADX     GLOBAL_LOAD_DWORD, 32, 2, 32, 0                ; global_load_dword v32, v2, s[32:33]
    G_LOADX     GLOBAL_LOAD_DWORD, 33, 2, 32, 128              ; global_load_dword v33, v2, s[32:33] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 34, 2, 32, 256              ; global_load_dword v34, v2, s[32:33] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 35, 2, 32, 384              ; global_load_dword v35, v2, s[32:33] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 36, 2, 32, 512              ; global_load_dword v36, v2, s[32:33] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 37, 2, 32, 640              ; global_load_dword v37, v2, s[32:33] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 38, 2, 32, 768              ; global_load_dword v38, v2, s[32:33] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 39, 2, 32, 896              ; global_load_dword v39, v2, s[32:33] offset:896
    V_VOP1      VOP1_MOV_B32, 101, IK(0)                       ; v_mov_b32_e32 v101, 0
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 52, 101, 40, 0              ; global_load_dword v52, v101, s[40:41]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 53, 101, 40, 0              ; global_load_dword v53, v101, s[40:41]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 54, 101, 40, 0              ; global_load_dword v54, v101, s[40:41]
    V_VOP1      VOP1_MOV_B32, 101, LIT                         ; v_mov_b32_e32 v101, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 101, 21, 101                  ; v_add_nc_u32_e32 v101, s21, v101
    G_LOADX     GLOBAL_LOAD_DWORD, 55, 101, 40, 0              ; global_load_dword v55, v101, s[40:41]
    S_SOP2      SOP2_MUL_I32, 23, 19, LIT                      ; s_mul_i32 s23, s19, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 23, 23, IK(0)                    ; s_add_u32 s23, s23, 0
    S_SOP2      SOP2_ADD_U32, 50, 4, 23                        ; s_add_u32 s50, s4, s23
    S_SOP2      SOP2_ADDC_U32, 51, 5, IK(0)                    ; s_addc_u32 s51, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 60, 50, 0xc0                ; s_load_dwordx4 s[60:63], s[50:51], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 64, 50, 0xd0                  ; s_load_dword s64, s[50:51], 0xd0
    G_LOADX     GLOBAL_LOAD_UBYTE, 56, 1, 50, 0                ; global_load_ubyte v56, v1, s[50:51]
    G_LOADX     GLOBAL_LOAD_UBYTE, 57, 1, 50, 32               ; global_load_ubyte v57, v1, s[50:51] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 58, 1, 50, 128              ; global_load_ubyte v58, v1, s[50:51] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 59, 1, 50, 64               ; global_load_ubyte v59, v1, s[50:51] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 60, 1, 50, 96               ; global_load_ubyte v60, v1, s[50:51] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 61, 1, 50, 160              ; global_load_ubyte v61, v1, s[50:51] offset:160
    S_SOP2      SOP2_MUL_I32, 23, 19, LIT                      ; s_mul_i32 s23, s19, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 23, 23, LIT                      ; s_add_u32 s23, s23, 0x70000
    dd          0x00070000
    S_SOP2      SOP2_ADD_U32, 52, 4, 23                        ; s_add_u32 s52, s4, s23
    S_SOP2      SOP2_ADDC_U32, 53, 5, IK(0)                    ; s_addc_u32 s53, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 68, 52, 0xc0                ; s_load_dwordx4 s[68:71], s[52:53], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 72, 52, 0xd0                  ; s_load_dword s72, s[52:53], 0xd0
    G_LOADX     GLOBAL_LOAD_UBYTE, 62, 1, 52, 0                ; global_load_ubyte v62, v1, s[52:53]
    G_LOADX     GLOBAL_LOAD_UBYTE, 63, 1, 52, 32               ; global_load_ubyte v63, v1, s[52:53] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 64, 1, 52, 128              ; global_load_ubyte v64, v1, s[52:53] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 65, 1, 52, 64               ; global_load_ubyte v65, v1, s[52:53] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 66, 1, 52, 96               ; global_load_ubyte v66, v1, s[52:53] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 67, 1, 52, 160              ; global_load_ubyte v67, v1, s[52:53] offset:160
    S_SOP2      SOP2_MUL_I32, 23, 19, LIT                      ; s_mul_i32 s23, s19, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 23, 23, LIT                      ; s_add_u32 s23, s23, 0xe0000
    dd          0x000E0000
    S_SOP2      SOP2_ADD_U32, 54, 4, 23                        ; s_add_u32 s54, s4, s23
    S_SOP2      SOP2_ADDC_U32, 55, 5, IK(0)                    ; s_addc_u32 s55, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 76, 54, 0xc0                ; s_load_dwordx4 s[76:79], s[54:55], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 80, 54, 0xd0                  ; s_load_dword s80, s[54:55], 0xd0
    G_LOADX     GLOBAL_LOAD_UBYTE, 68, 1, 54, 0                ; global_load_ubyte v68, v1, s[54:55]
    G_LOADX     GLOBAL_LOAD_UBYTE, 69, 1, 54, 32               ; global_load_ubyte v69, v1, s[54:55] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 70, 1, 54, 128              ; global_load_ubyte v70, v1, s[54:55] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 71, 1, 54, 64               ; global_load_ubyte v71, v1, s[54:55] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 72, 1, 54, 96               ; global_load_ubyte v72, v1, s[54:55] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 73, 1, 54, 160              ; global_load_ubyte v73, v1, s[54:55] offset:160
    S_SOP2      SOP2_MUL_I32, 23, 19, LIT                      ; s_mul_i32 s23, s19, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 23, 23, LIT                      ; s_add_u32 s23, s23, 0x150000
    dd          0x00150000
    S_SOP2      SOP2_ADD_U32, 56, 4, 23                        ; s_add_u32 s56, s4, s23
    S_SOP2      SOP2_ADDC_U32, 57, 5, IK(0)                    ; s_addc_u32 s57, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 84, 56, 0xc0                ; s_load_dwordx4 s[84:87], s[56:57], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 88, 56, 0xd0                  ; s_load_dword s88, s[56:57], 0xd0
    G_LOADX     GLOBAL_LOAD_UBYTE, 74, 1, 56, 0                ; global_load_ubyte v74, v1, s[56:57]
    G_LOADX     GLOBAL_LOAD_UBYTE, 75, 1, 56, 32               ; global_load_ubyte v75, v1, s[56:57] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 76, 1, 56, 128              ; global_load_ubyte v76, v1, s[56:57] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 77, 1, 56, 64               ; global_load_ubyte v77, v1, s[56:57] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 78, 1, 56, 96               ; global_load_ubyte v78, v1, s[56:57] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 79, 1, 56, 160              ; global_load_ubyte v79, v1, s[56:57] offset:160
    V_VOP3      VOP3_CMP_LE_U32, 92, IK(16), V(1), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s92, 16, v1
    S_SOP1      SOP1_MOV_B32, 93, LIT                          ; s_mov_b32 s93, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_WAITCNT   0, 7, 0                                        ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_MUL_F32, 8, 12, 8                         ; v_mul_f32_e32 v8, s12, v8
    V_VOP2      VOP2_MUL_F32, 96, 93, 8                        ; v_mul_f32_e32 v96, s93, v8
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 8, V(8), 96                      ; v_mul_f32_e32 v8, v8, v96
    V_VOP2      VOP2_MUL_F32, 9, 12, 9                         ; v_mul_f32_e32 v9, s12, v9
    V_VOP2      VOP2_MUL_F32, 96, 93, 9                        ; v_mul_f32_e32 v96, s93, v9
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 9, V(9), 96                      ; v_mul_f32_e32 v9, v9, v96
    V_VOP2      VOP2_MUL_F32, 10, 12, 10                       ; v_mul_f32_e32 v10, s12, v10
    V_VOP2      VOP2_MUL_F32, 96, 93, 10                       ; v_mul_f32_e32 v96, s93, v10
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 10, V(10), 96                    ; v_mul_f32_e32 v10, v10, v96
    V_VOP2      VOP2_MUL_F32, 11, 12, 11                       ; v_mul_f32_e32 v11, s12, v11
    V_VOP2      VOP2_MUL_F32, 96, 93, 11                       ; v_mul_f32_e32 v96, s93, v11
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 11, V(11), 96                    ; v_mul_f32_e32 v11, v11, v96
    V_VOP2      VOP2_MUL_F32, 12, 12, 12                       ; v_mul_f32_e32 v12, s12, v12
    V_VOP2      VOP2_MUL_F32, 96, 93, 12                       ; v_mul_f32_e32 v96, s93, v12
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 12, V(12), 96                    ; v_mul_f32_e32 v12, v12, v96
    V_VOP2      VOP2_MUL_F32, 13, 12, 13                       ; v_mul_f32_e32 v13, s12, v13
    V_VOP2      VOP2_MUL_F32, 96, 93, 13                       ; v_mul_f32_e32 v96, s93, v13
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 13, V(13), 96                    ; v_mul_f32_e32 v13, v13, v96
    V_VOP2      VOP2_MUL_F32, 14, 12, 14                       ; v_mul_f32_e32 v14, s12, v14
    V_VOP2      VOP2_MUL_F32, 96, 93, 14                       ; v_mul_f32_e32 v96, s93, v14
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 14, V(14), 96                    ; v_mul_f32_e32 v14, v14, v96
    V_VOP2      VOP2_MUL_F32, 15, 12, 15                       ; v_mul_f32_e32 v15, s12, v15
    V_VOP2      VOP2_MUL_F32, 96, 93, 15                       ; v_mul_f32_e32 v96, s93, v15
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 15, V(15), 96                    ; v_mul_f32_e32 v15, v15, v96
    V_VOP2      VOP2_MUL_F32, 16, 12, 16                       ; v_mul_f32_e32 v16, s12, v16
    V_VOP2      VOP2_MUL_F32, 96, 93, 16                       ; v_mul_f32_e32 v96, s93, v16
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 16, V(16), 96                    ; v_mul_f32_e32 v16, v16, v96
    V_VOP2      VOP2_MUL_F32, 17, 12, 17                       ; v_mul_f32_e32 v17, s12, v17
    V_VOP2      VOP2_MUL_F32, 96, 93, 17                       ; v_mul_f32_e32 v96, s93, v17
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 17, V(17), 96                    ; v_mul_f32_e32 v17, v17, v96
    V_VOP2      VOP2_MUL_F32, 18, 12, 18                       ; v_mul_f32_e32 v18, s12, v18
    V_VOP2      VOP2_MUL_F32, 96, 93, 18                       ; v_mul_f32_e32 v96, s93, v18
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 18, V(18), 96                    ; v_mul_f32_e32 v18, v18, v96
    V_VOP2      VOP2_MUL_F32, 19, 12, 19                       ; v_mul_f32_e32 v19, s12, v19
    V_VOP2      VOP2_MUL_F32, 96, 93, 19                       ; v_mul_f32_e32 v96, s93, v19
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 19, V(19), 96                    ; v_mul_f32_e32 v19, v19, v96
    V_VOP2      VOP2_MUL_F32, 20, 12, 20                       ; v_mul_f32_e32 v20, s12, v20
    V_VOP2      VOP2_MUL_F32, 96, 93, 20                       ; v_mul_f32_e32 v96, s93, v20
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 20, V(20), 96                    ; v_mul_f32_e32 v20, v20, v96
    V_VOP2      VOP2_MUL_F32, 21, 12, 21                       ; v_mul_f32_e32 v21, s12, v21
    V_VOP2      VOP2_MUL_F32, 96, 93, 21                       ; v_mul_f32_e32 v96, s93, v21
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 21, V(21), 96                    ; v_mul_f32_e32 v21, v21, v96
    V_VOP2      VOP2_MUL_F32, 22, 12, 22                       ; v_mul_f32_e32 v22, s12, v22
    V_VOP2      VOP2_MUL_F32, 96, 93, 22                       ; v_mul_f32_e32 v96, s93, v22
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 22, V(22), 96                    ; v_mul_f32_e32 v22, v22, v96
    V_VOP2      VOP2_MUL_F32, 23, 12, 23                       ; v_mul_f32_e32 v23, s12, v23
    V_VOP2      VOP2_MUL_F32, 96, 93, 23                       ; v_mul_f32_e32 v96, s93, v23
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 23, V(23), 96                    ; v_mul_f32_e32 v23, v23, v96
    V_VOP2      VOP2_MUL_F32, 24, 12, 24                       ; v_mul_f32_e32 v24, s12, v24
    V_VOP2      VOP2_MUL_F32, 96, 93, 24                       ; v_mul_f32_e32 v96, s93, v24
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 24, V(24), 96                    ; v_mul_f32_e32 v24, v24, v96
    V_VOP2      VOP2_MUL_F32, 25, 12, 25                       ; v_mul_f32_e32 v25, s12, v25
    V_VOP2      VOP2_MUL_F32, 96, 93, 25                       ; v_mul_f32_e32 v96, s93, v25
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 25, V(25), 96                    ; v_mul_f32_e32 v25, v25, v96
    V_VOP2      VOP2_MUL_F32, 26, 12, 26                       ; v_mul_f32_e32 v26, s12, v26
    V_VOP2      VOP2_MUL_F32, 96, 93, 26                       ; v_mul_f32_e32 v96, s93, v26
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 26, V(26), 96                    ; v_mul_f32_e32 v26, v26, v96
    V_VOP2      VOP2_MUL_F32, 27, 12, 27                       ; v_mul_f32_e32 v27, s12, v27
    V_VOP2      VOP2_MUL_F32, 96, 93, 27                       ; v_mul_f32_e32 v96, s93, v27
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 27, V(27), 96                    ; v_mul_f32_e32 v27, v27, v96
    V_VOP2      VOP2_MUL_F32, 28, 12, 28                       ; v_mul_f32_e32 v28, s12, v28
    V_VOP2      VOP2_MUL_F32, 96, 93, 28                       ; v_mul_f32_e32 v96, s93, v28
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 28, V(28), 96                    ; v_mul_f32_e32 v28, v28, v96
    V_VOP2      VOP2_MUL_F32, 29, 12, 29                       ; v_mul_f32_e32 v29, s12, v29
    V_VOP2      VOP2_MUL_F32, 96, 93, 29                       ; v_mul_f32_e32 v96, s93, v29
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 29, V(29), 96                    ; v_mul_f32_e32 v29, v29, v96
    V_VOP2      VOP2_MUL_F32, 30, 12, 30                       ; v_mul_f32_e32 v30, s12, v30
    V_VOP2      VOP2_MUL_F32, 96, 93, 30                       ; v_mul_f32_e32 v96, s93, v30
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 30, V(30), 96                    ; v_mul_f32_e32 v30, v30, v96
    V_VOP2      VOP2_MUL_F32, 31, 12, 31                       ; v_mul_f32_e32 v31, s12, v31
    V_VOP2      VOP2_MUL_F32, 96, 93, 31                       ; v_mul_f32_e32 v96, s93, v31
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 31, V(31), 96                    ; v_mul_f32_e32 v31, v31, v96
    V_VOP2      VOP2_MUL_F32, 32, 12, 32                       ; v_mul_f32_e32 v32, s12, v32
    V_VOP2      VOP2_MUL_F32, 96, 93, 32                       ; v_mul_f32_e32 v96, s93, v32
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 32, V(32), 96                    ; v_mul_f32_e32 v32, v32, v96
    V_VOP2      VOP2_MUL_F32, 33, 12, 33                       ; v_mul_f32_e32 v33, s12, v33
    V_VOP2      VOP2_MUL_F32, 96, 93, 33                       ; v_mul_f32_e32 v96, s93, v33
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 33, V(33), 96                    ; v_mul_f32_e32 v33, v33, v96
    V_VOP2      VOP2_MUL_F32, 34, 12, 34                       ; v_mul_f32_e32 v34, s12, v34
    V_VOP2      VOP2_MUL_F32, 96, 93, 34                       ; v_mul_f32_e32 v96, s93, v34
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 34, V(34), 96                    ; v_mul_f32_e32 v34, v34, v96
    V_VOP2      VOP2_MUL_F32, 35, 12, 35                       ; v_mul_f32_e32 v35, s12, v35
    V_VOP2      VOP2_MUL_F32, 96, 93, 35                       ; v_mul_f32_e32 v96, s93, v35
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 35, V(35), 96                    ; v_mul_f32_e32 v35, v35, v96
    V_VOP2      VOP2_MUL_F32, 36, 12, 36                       ; v_mul_f32_e32 v36, s12, v36
    V_VOP2      VOP2_MUL_F32, 96, 93, 36                       ; v_mul_f32_e32 v96, s93, v36
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 36, V(36), 96                    ; v_mul_f32_e32 v36, v36, v96
    V_VOP2      VOP2_MUL_F32, 37, 12, 37                       ; v_mul_f32_e32 v37, s12, v37
    V_VOP2      VOP2_MUL_F32, 96, 93, 37                       ; v_mul_f32_e32 v96, s93, v37
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 37, V(37), 96                    ; v_mul_f32_e32 v37, v37, v96
    V_VOP2      VOP2_MUL_F32, 38, 12, 38                       ; v_mul_f32_e32 v38, s12, v38
    V_VOP2      VOP2_MUL_F32, 96, 93, 38                       ; v_mul_f32_e32 v96, s93, v38
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 38, V(38), 96                    ; v_mul_f32_e32 v38, v38, v96
    V_VOP2      VOP2_MUL_F32, 39, 12, 39                       ; v_mul_f32_e32 v39, s12, v39
    V_VOP2      VOP2_MUL_F32, 96, 93, 39                       ; v_mul_f32_e32 v96, s93, v39
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 39, V(39), 96                    ; v_mul_f32_e32 v39, v39, v96
    V_VOP1      VOP1_MOV_B32, 80, IK(0)                        ; v_mov_b32_e32 v80, 0
    V_VOP1      VOP1_MOV_B32, 81, IK(0)                        ; v_mov_b32_e32 v81, 0
    V_VOP1      VOP1_MOV_B32, 82, IK(0)                        ; v_mov_b32_e32 v82, 0
    V_VOP1      VOP1_MOV_B32, 83, IK(0)                        ; v_mov_b32_e32 v83, 0
    V_VOP3      VOP3_BFE_U32, 96, V(56), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v56, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(58), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v58, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 60, LIT                      ; s_bfe_i32 s23, s60, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 60, LIT                      ; s_bfe_i32 s23, s60, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 80, V(98), 8                    ; v_fmac_f32_e32 v80, v98, v8
    V_VOP2      VOP2_FMAC_F32, 81, V(98), 16                   ; v_fmac_f32_e32 v81, v98, v16
    V_VOP2      VOP2_FMAC_F32, 82, V(98), 24                   ; v_fmac_f32_e32 v82, v98, v24
    V_VOP2      VOP2_FMAC_F32, 83, V(98), 32                   ; v_fmac_f32_e32 v83, v98, v32
    V_VOP3      VOP3_BFE_U32, 96, V(57), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v57, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(58), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v58, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 60, LIT                      ; s_bfe_i32 s23, s60, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 60, LIT                      ; s_bfe_i32 s23, s60, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 80, V(98), 9                    ; v_fmac_f32_e32 v80, v98, v9
    V_VOP2      VOP2_FMAC_F32, 81, V(98), 17                   ; v_fmac_f32_e32 v81, v98, v17
    V_VOP2      VOP2_FMAC_F32, 82, V(98), 25                   ; v_fmac_f32_e32 v82, v98, v25
    V_VOP2      VOP2_FMAC_F32, 83, V(98), 33                   ; v_fmac_f32_e32 v83, v98, v33
    V_VOP3      VOP3_BFE_U32, 96, V(56), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v56, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(58), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v58, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 61, LIT                      ; s_bfe_i32 s23, s61, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 61, LIT                      ; s_bfe_i32 s23, s61, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 80, V(98), 10                   ; v_fmac_f32_e32 v80, v98, v10
    V_VOP2      VOP2_FMAC_F32, 81, V(98), 18                   ; v_fmac_f32_e32 v81, v98, v18
    V_VOP2      VOP2_FMAC_F32, 82, V(98), 26                   ; v_fmac_f32_e32 v82, v98, v26
    V_VOP2      VOP2_FMAC_F32, 83, V(98), 34                   ; v_fmac_f32_e32 v83, v98, v34
    V_VOP3      VOP3_BFE_U32, 96, V(57), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v57, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(58), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v58, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 61, LIT                      ; s_bfe_i32 s23, s61, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 61, LIT                      ; s_bfe_i32 s23, s61, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 80, V(98), 11                   ; v_fmac_f32_e32 v80, v98, v11
    V_VOP2      VOP2_FMAC_F32, 81, V(98), 19                   ; v_fmac_f32_e32 v81, v98, v19
    V_VOP2      VOP2_FMAC_F32, 82, V(98), 27                   ; v_fmac_f32_e32 v82, v98, v27
    V_VOP2      VOP2_FMAC_F32, 83, V(98), 35                   ; v_fmac_f32_e32 v83, v98, v35
    V_VOP3      VOP3_BFE_U32, 96, V(59), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v59, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(61), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v61, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 62, LIT                      ; s_bfe_i32 s23, s62, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 62, LIT                      ; s_bfe_i32 s23, s62, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 80, V(98), 12                   ; v_fmac_f32_e32 v80, v98, v12
    V_VOP2      VOP2_FMAC_F32, 81, V(98), 20                   ; v_fmac_f32_e32 v81, v98, v20
    V_VOP2      VOP2_FMAC_F32, 82, V(98), 28                   ; v_fmac_f32_e32 v82, v98, v28
    V_VOP2      VOP2_FMAC_F32, 83, V(98), 36                   ; v_fmac_f32_e32 v83, v98, v36
    V_VOP3      VOP3_BFE_U32, 96, V(60), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v60, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(61), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v61, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 62, LIT                      ; s_bfe_i32 s23, s62, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 62, LIT                      ; s_bfe_i32 s23, s62, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 80, V(98), 13                   ; v_fmac_f32_e32 v80, v98, v13
    V_VOP2      VOP2_FMAC_F32, 81, V(98), 21                   ; v_fmac_f32_e32 v81, v98, v21
    V_VOP2      VOP2_FMAC_F32, 82, V(98), 29                   ; v_fmac_f32_e32 v82, v98, v29
    V_VOP2      VOP2_FMAC_F32, 83, V(98), 37                   ; v_fmac_f32_e32 v83, v98, v37
    V_VOP3      VOP3_BFE_U32, 96, V(59), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v59, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(61), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v61, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 63, LIT                      ; s_bfe_i32 s23, s63, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 63, LIT                      ; s_bfe_i32 s23, s63, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 80, V(98), 14                   ; v_fmac_f32_e32 v80, v98, v14
    V_VOP2      VOP2_FMAC_F32, 81, V(98), 22                   ; v_fmac_f32_e32 v81, v98, v22
    V_VOP2      VOP2_FMAC_F32, 82, V(98), 30                   ; v_fmac_f32_e32 v82, v98, v30
    V_VOP2      VOP2_FMAC_F32, 83, V(98), 38                   ; v_fmac_f32_e32 v83, v98, v38
    V_VOP3      VOP3_BFE_U32, 96, V(60), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v60, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(61), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v61, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 63, LIT                      ; s_bfe_i32 s23, s63, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 63, LIT                      ; s_bfe_i32 s23, s63, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 80, V(98), 15                   ; v_fmac_f32_e32 v80, v98, v15
    V_VOP2      VOP2_FMAC_F32, 81, V(98), 23                   ; v_fmac_f32_e32 v81, v98, v23
    V_VOP2      VOP2_FMAC_F32, 82, V(98), 31                   ; v_fmac_f32_e32 v82, v98, v31
    V_VOP2      VOP2_FMAC_F32, 83, V(98), 39                   ; v_fmac_f32_e32 v83, v98, v39
    V_VOP1      VOP1_MOV_B32, 84, IK(0)                        ; v_mov_b32_e32 v84, 0
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP1      VOP1_MOV_B32, 86, IK(0)                        ; v_mov_b32_e32 v86, 0
    V_VOP1      VOP1_MOV_B32, 87, IK(0)                        ; v_mov_b32_e32 v87, 0
    V_VOP3      VOP3_BFE_U32, 96, V(62), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v62, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(64), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v64, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 68, LIT                      ; s_bfe_i32 s23, s68, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 68, LIT                      ; s_bfe_i32 s23, s68, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 84, V(98), 8                    ; v_fmac_f32_e32 v84, v98, v8
    V_VOP2      VOP2_FMAC_F32, 85, V(98), 16                   ; v_fmac_f32_e32 v85, v98, v16
    V_VOP2      VOP2_FMAC_F32, 86, V(98), 24                   ; v_fmac_f32_e32 v86, v98, v24
    V_VOP2      VOP2_FMAC_F32, 87, V(98), 32                   ; v_fmac_f32_e32 v87, v98, v32
    V_VOP3      VOP3_BFE_U32, 96, V(63), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v63, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(64), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v64, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 68, LIT                      ; s_bfe_i32 s23, s68, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 68, LIT                      ; s_bfe_i32 s23, s68, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 84, V(98), 9                    ; v_fmac_f32_e32 v84, v98, v9
    V_VOP2      VOP2_FMAC_F32, 85, V(98), 17                   ; v_fmac_f32_e32 v85, v98, v17
    V_VOP2      VOP2_FMAC_F32, 86, V(98), 25                   ; v_fmac_f32_e32 v86, v98, v25
    V_VOP2      VOP2_FMAC_F32, 87, V(98), 33                   ; v_fmac_f32_e32 v87, v98, v33
    V_VOP3      VOP3_BFE_U32, 96, V(62), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v62, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(64), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v64, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 69, LIT                      ; s_bfe_i32 s23, s69, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 69, LIT                      ; s_bfe_i32 s23, s69, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 84, V(98), 10                   ; v_fmac_f32_e32 v84, v98, v10
    V_VOP2      VOP2_FMAC_F32, 85, V(98), 18                   ; v_fmac_f32_e32 v85, v98, v18
    V_VOP2      VOP2_FMAC_F32, 86, V(98), 26                   ; v_fmac_f32_e32 v86, v98, v26
    V_VOP2      VOP2_FMAC_F32, 87, V(98), 34                   ; v_fmac_f32_e32 v87, v98, v34
    V_VOP3      VOP3_BFE_U32, 96, V(63), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v63, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(64), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v64, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 69, LIT                      ; s_bfe_i32 s23, s69, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 69, LIT                      ; s_bfe_i32 s23, s69, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 84, V(98), 11                   ; v_fmac_f32_e32 v84, v98, v11
    V_VOP2      VOP2_FMAC_F32, 85, V(98), 19                   ; v_fmac_f32_e32 v85, v98, v19
    V_VOP2      VOP2_FMAC_F32, 86, V(98), 27                   ; v_fmac_f32_e32 v86, v98, v27
    V_VOP2      VOP2_FMAC_F32, 87, V(98), 35                   ; v_fmac_f32_e32 v87, v98, v35
    V_VOP3      VOP3_BFE_U32, 96, V(65), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v65, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(67), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v67, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 70, LIT                      ; s_bfe_i32 s23, s70, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 70, LIT                      ; s_bfe_i32 s23, s70, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 84, V(98), 12                   ; v_fmac_f32_e32 v84, v98, v12
    V_VOP2      VOP2_FMAC_F32, 85, V(98), 20                   ; v_fmac_f32_e32 v85, v98, v20
    V_VOP2      VOP2_FMAC_F32, 86, V(98), 28                   ; v_fmac_f32_e32 v86, v98, v28
    V_VOP2      VOP2_FMAC_F32, 87, V(98), 36                   ; v_fmac_f32_e32 v87, v98, v36
    V_VOP3      VOP3_BFE_U32, 96, V(66), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v66, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(67), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v67, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 70, LIT                      ; s_bfe_i32 s23, s70, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 70, LIT                      ; s_bfe_i32 s23, s70, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 84, V(98), 13                   ; v_fmac_f32_e32 v84, v98, v13
    V_VOP2      VOP2_FMAC_F32, 85, V(98), 21                   ; v_fmac_f32_e32 v85, v98, v21
    V_VOP2      VOP2_FMAC_F32, 86, V(98), 29                   ; v_fmac_f32_e32 v86, v98, v29
    V_VOP2      VOP2_FMAC_F32, 87, V(98), 37                   ; v_fmac_f32_e32 v87, v98, v37
    V_VOP3      VOP3_BFE_U32, 96, V(65), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v65, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(67), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v67, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 71, LIT                      ; s_bfe_i32 s23, s71, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 71, LIT                      ; s_bfe_i32 s23, s71, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 84, V(98), 14                   ; v_fmac_f32_e32 v84, v98, v14
    V_VOP2      VOP2_FMAC_F32, 85, V(98), 22                   ; v_fmac_f32_e32 v85, v98, v22
    V_VOP2      VOP2_FMAC_F32, 86, V(98), 30                   ; v_fmac_f32_e32 v86, v98, v30
    V_VOP2      VOP2_FMAC_F32, 87, V(98), 38                   ; v_fmac_f32_e32 v87, v98, v38
    V_VOP3      VOP3_BFE_U32, 96, V(66), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v66, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(67), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v67, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 71, LIT                      ; s_bfe_i32 s23, s71, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 71, LIT                      ; s_bfe_i32 s23, s71, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 84, V(98), 15                   ; v_fmac_f32_e32 v84, v98, v15
    V_VOP2      VOP2_FMAC_F32, 85, V(98), 23                   ; v_fmac_f32_e32 v85, v98, v23
    V_VOP2      VOP2_FMAC_F32, 86, V(98), 31                   ; v_fmac_f32_e32 v86, v98, v31
    V_VOP2      VOP2_FMAC_F32, 87, V(98), 39                   ; v_fmac_f32_e32 v87, v98, v39
    V_VOP1      VOP1_MOV_B32, 88, IK(0)                        ; v_mov_b32_e32 v88, 0
    V_VOP1      VOP1_MOV_B32, 89, IK(0)                        ; v_mov_b32_e32 v89, 0
    V_VOP1      VOP1_MOV_B32, 90, IK(0)                        ; v_mov_b32_e32 v90, 0
    V_VOP1      VOP1_MOV_B32, 91, IK(0)                        ; v_mov_b32_e32 v91, 0
    V_VOP3      VOP3_BFE_U32, 96, V(68), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v68, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(70), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v70, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 76, LIT                      ; s_bfe_i32 s23, s76, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 76, LIT                      ; s_bfe_i32 s23, s76, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 88, V(98), 8                    ; v_fmac_f32_e32 v88, v98, v8
    V_VOP2      VOP2_FMAC_F32, 89, V(98), 16                   ; v_fmac_f32_e32 v89, v98, v16
    V_VOP2      VOP2_FMAC_F32, 90, V(98), 24                   ; v_fmac_f32_e32 v90, v98, v24
    V_VOP2      VOP2_FMAC_F32, 91, V(98), 32                   ; v_fmac_f32_e32 v91, v98, v32
    V_VOP3      VOP3_BFE_U32, 96, V(69), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v69, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(70), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v70, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 76, LIT                      ; s_bfe_i32 s23, s76, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 76, LIT                      ; s_bfe_i32 s23, s76, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 88, V(98), 9                    ; v_fmac_f32_e32 v88, v98, v9
    V_VOP2      VOP2_FMAC_F32, 89, V(98), 17                   ; v_fmac_f32_e32 v89, v98, v17
    V_VOP2      VOP2_FMAC_F32, 90, V(98), 25                   ; v_fmac_f32_e32 v90, v98, v25
    V_VOP2      VOP2_FMAC_F32, 91, V(98), 33                   ; v_fmac_f32_e32 v91, v98, v33
    V_VOP3      VOP3_BFE_U32, 96, V(68), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v68, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(70), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v70, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 77, LIT                      ; s_bfe_i32 s23, s77, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 77, LIT                      ; s_bfe_i32 s23, s77, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 88, V(98), 10                   ; v_fmac_f32_e32 v88, v98, v10
    V_VOP2      VOP2_FMAC_F32, 89, V(98), 18                   ; v_fmac_f32_e32 v89, v98, v18
    V_VOP2      VOP2_FMAC_F32, 90, V(98), 26                   ; v_fmac_f32_e32 v90, v98, v26
    V_VOP2      VOP2_FMAC_F32, 91, V(98), 34                   ; v_fmac_f32_e32 v91, v98, v34
    V_VOP3      VOP3_BFE_U32, 96, V(69), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v69, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(70), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v70, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 77, LIT                      ; s_bfe_i32 s23, s77, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 77, LIT                      ; s_bfe_i32 s23, s77, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 88, V(98), 11                   ; v_fmac_f32_e32 v88, v98, v11
    V_VOP2      VOP2_FMAC_F32, 89, V(98), 19                   ; v_fmac_f32_e32 v89, v98, v19
    V_VOP2      VOP2_FMAC_F32, 90, V(98), 27                   ; v_fmac_f32_e32 v90, v98, v27
    V_VOP2      VOP2_FMAC_F32, 91, V(98), 35                   ; v_fmac_f32_e32 v91, v98, v35
    V_VOP3      VOP3_BFE_U32, 96, V(71), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v71, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(73), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v73, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 78, LIT                      ; s_bfe_i32 s23, s78, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 78, LIT                      ; s_bfe_i32 s23, s78, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 88, V(98), 12                   ; v_fmac_f32_e32 v88, v98, v12
    V_VOP2      VOP2_FMAC_F32, 89, V(98), 20                   ; v_fmac_f32_e32 v89, v98, v20
    V_VOP2      VOP2_FMAC_F32, 90, V(98), 28                   ; v_fmac_f32_e32 v90, v98, v28
    V_VOP2      VOP2_FMAC_F32, 91, V(98), 36                   ; v_fmac_f32_e32 v91, v98, v36
    V_VOP3      VOP3_BFE_U32, 96, V(72), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v72, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(73), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v73, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 78, LIT                      ; s_bfe_i32 s23, s78, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 78, LIT                      ; s_bfe_i32 s23, s78, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 88, V(98), 13                   ; v_fmac_f32_e32 v88, v98, v13
    V_VOP2      VOP2_FMAC_F32, 89, V(98), 21                   ; v_fmac_f32_e32 v89, v98, v21
    V_VOP2      VOP2_FMAC_F32, 90, V(98), 29                   ; v_fmac_f32_e32 v90, v98, v29
    V_VOP2      VOP2_FMAC_F32, 91, V(98), 37                   ; v_fmac_f32_e32 v91, v98, v37
    V_VOP3      VOP3_BFE_U32, 96, V(71), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v71, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(73), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v73, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 79, LIT                      ; s_bfe_i32 s23, s79, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 79, LIT                      ; s_bfe_i32 s23, s79, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 88, V(98), 14                   ; v_fmac_f32_e32 v88, v98, v14
    V_VOP2      VOP2_FMAC_F32, 89, V(98), 22                   ; v_fmac_f32_e32 v89, v98, v22
    V_VOP2      VOP2_FMAC_F32, 90, V(98), 30                   ; v_fmac_f32_e32 v90, v98, v30
    V_VOP2      VOP2_FMAC_F32, 91, V(98), 38                   ; v_fmac_f32_e32 v91, v98, v38
    V_VOP3      VOP3_BFE_U32, 96, V(72), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v72, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(73), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v73, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 79, LIT                      ; s_bfe_i32 s23, s79, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 79, LIT                      ; s_bfe_i32 s23, s79, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 88, V(98), 15                   ; v_fmac_f32_e32 v88, v98, v15
    V_VOP2      VOP2_FMAC_F32, 89, V(98), 23                   ; v_fmac_f32_e32 v89, v98, v23
    V_VOP2      VOP2_FMAC_F32, 90, V(98), 31                   ; v_fmac_f32_e32 v90, v98, v31
    V_VOP2      VOP2_FMAC_F32, 91, V(98), 39                   ; v_fmac_f32_e32 v91, v98, v39
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    V_VOP3      VOP3_BFE_U32, 96, V(74), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v74, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(76), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v76, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 84, LIT                      ; s_bfe_i32 s23, s84, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 84, LIT                      ; s_bfe_i32 s23, s84, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 92, V(98), 8                    ; v_fmac_f32_e32 v92, v98, v8
    V_VOP2      VOP2_FMAC_F32, 93, V(98), 16                   ; v_fmac_f32_e32 v93, v98, v16
    V_VOP2      VOP2_FMAC_F32, 94, V(98), 24                   ; v_fmac_f32_e32 v94, v98, v24
    V_VOP2      VOP2_FMAC_F32, 95, V(98), 32                   ; v_fmac_f32_e32 v95, v98, v32
    V_VOP3      VOP3_BFE_U32, 96, V(75), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v75, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(76), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v76, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 84, LIT                      ; s_bfe_i32 s23, s84, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 84, LIT                      ; s_bfe_i32 s23, s84, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 92, V(98), 9                    ; v_fmac_f32_e32 v92, v98, v9
    V_VOP2      VOP2_FMAC_F32, 93, V(98), 17                   ; v_fmac_f32_e32 v93, v98, v17
    V_VOP2      VOP2_FMAC_F32, 94, V(98), 25                   ; v_fmac_f32_e32 v94, v98, v25
    V_VOP2      VOP2_FMAC_F32, 95, V(98), 33                   ; v_fmac_f32_e32 v95, v98, v33
    V_VOP3      VOP3_BFE_U32, 96, V(74), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v74, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(76), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v76, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 85, LIT                      ; s_bfe_i32 s23, s85, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 85, LIT                      ; s_bfe_i32 s23, s85, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 92, V(98), 10                   ; v_fmac_f32_e32 v92, v98, v10
    V_VOP2      VOP2_FMAC_F32, 93, V(98), 18                   ; v_fmac_f32_e32 v93, v98, v18
    V_VOP2      VOP2_FMAC_F32, 94, V(98), 26                   ; v_fmac_f32_e32 v94, v98, v26
    V_VOP2      VOP2_FMAC_F32, 95, V(98), 34                   ; v_fmac_f32_e32 v95, v98, v34
    V_VOP3      VOP3_BFE_U32, 96, V(75), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v75, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(76), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v76, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 85, LIT                      ; s_bfe_i32 s23, s85, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 85, LIT                      ; s_bfe_i32 s23, s85, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 92, V(98), 11                   ; v_fmac_f32_e32 v92, v98, v11
    V_VOP2      VOP2_FMAC_F32, 93, V(98), 19                   ; v_fmac_f32_e32 v93, v98, v19
    V_VOP2      VOP2_FMAC_F32, 94, V(98), 27                   ; v_fmac_f32_e32 v94, v98, v27
    V_VOP2      VOP2_FMAC_F32, 95, V(98), 35                   ; v_fmac_f32_e32 v95, v98, v35
    V_VOP3      VOP3_BFE_U32, 96, V(77), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v77, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(79), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v79, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 86, LIT                      ; s_bfe_i32 s23, s86, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 86, LIT                      ; s_bfe_i32 s23, s86, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 92, V(98), 12                   ; v_fmac_f32_e32 v92, v98, v12
    V_VOP2      VOP2_FMAC_F32, 93, V(98), 20                   ; v_fmac_f32_e32 v93, v98, v20
    V_VOP2      VOP2_FMAC_F32, 94, V(98), 28                   ; v_fmac_f32_e32 v94, v98, v28
    V_VOP2      VOP2_FMAC_F32, 95, V(98), 36                   ; v_fmac_f32_e32 v95, v98, v36
    V_VOP3      VOP3_BFE_U32, 96, V(78), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v78, 0, 4
    V_VOP3      VOP3_BFE_U32, 97, V(79), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v79, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 86, LIT                      ; s_bfe_i32 s23, s86, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 86, LIT                      ; s_bfe_i32 s23, s86, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 92, V(98), 13                   ; v_fmac_f32_e32 v92, v98, v13
    V_VOP2      VOP2_FMAC_F32, 93, V(98), 21                   ; v_fmac_f32_e32 v93, v98, v21
    V_VOP2      VOP2_FMAC_F32, 94, V(98), 29                   ; v_fmac_f32_e32 v94, v98, v29
    V_VOP2      VOP2_FMAC_F32, 95, V(98), 37                   ; v_fmac_f32_e32 v95, v98, v37
    V_VOP3      VOP3_BFE_U32, 96, V(77), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v77, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(79), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v79, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 87, LIT                      ; s_bfe_i32 s23, s87, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 87, LIT                      ; s_bfe_i32 s23, s87, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 92, V(98), 14                   ; v_fmac_f32_e32 v92, v98, v14
    V_VOP2      VOP2_FMAC_F32, 93, V(98), 22                   ; v_fmac_f32_e32 v93, v98, v22
    V_VOP2      VOP2_FMAC_F32, 94, V(98), 30                   ; v_fmac_f32_e32 v94, v98, v30
    V_VOP2      VOP2_FMAC_F32, 95, V(98), 38                   ; v_fmac_f32_e32 v95, v98, v38
    V_VOP3      VOP3_BFE_U32, 96, V(78), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v96, v78, 4, 4
    V_VOP3      VOP3_BFE_U32, 97, V(79), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v97, v79, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 96, V(97), IK(4), V(96), 0x0, 0x0 ; v_lshl_or_b32 v96, v97, 4, v96
    V_VOP2      VOP2_SUBREV_NC_U32, 96, IK(32), 96             ; v_subrev_nc_u32_e32 v96, 32, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(96)                    ; v_cvt_f32_i32_e32 v96, v96
    S_SOP2      SOP2_BFE_I32, 23, 87, LIT                      ; s_bfe_i32 s23, s87, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 99, 23                       ; v_cvt_f32_i32_e32 v99, s23
    S_SOP2      SOP2_BFE_I32, 23, 87, LIT                      ; s_bfe_i32 s23, s87, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 100, 23                      ; v_cvt_f32_i32_e32 v100, s23
    V_VOP3      VOP3_CNDMASK_B32, 99, V(99), V(100), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v99, v99, v100, s92
    V_VOP2      VOP2_MUL_F32, 98, V(96), 99                    ; v_mul_f32_e32 v98, v96, v99
    V_VOP2      VOP2_FMAC_F32, 92, V(98), 15                   ; v_fmac_f32_e32 v92, v98, v15
    V_VOP2      VOP2_FMAC_F32, 93, V(98), 23                   ; v_fmac_f32_e32 v93, v98, v23
    V_VOP2      VOP2_FMAC_F32, 94, V(98), 31                   ; v_fmac_f32_e32 v94, v98, v31
    V_VOP2      VOP2_FMAC_F32, 95, V(98), 39                   ; v_fmac_f32_e32 v95, v98, v39
    DS_OP       DS_SWIZZLE_B32, 104, 80, 0, 0, 0x401f          ; ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 105, 81, 0, 0, 0x401f          ; ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 106, 82, 0, 0, 0x401f          ; ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 107, 83, 0, 0, 0x401f          ; ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 108, 84, 0, 0, 0x401f          ; ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 109, 85, 0, 0, 0x401f          ; ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 110, 86, 0, 0, 0x401f          ; ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 111, 87, 0, 0, 0x401f          ; ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 112, 88, 0, 0, 0x401f          ; ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 113, 89, 0, 0, 0x401f          ; ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 114, 90, 0, 0, 0x401f          ; ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 115, 91, 0, 0, 0x401f          ; ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 116, 92, 0, 0, 0x401f          ; ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 117, 93, 0, 0, 0x401f          ; ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 118, 94, 0, 0, 0x401f          ; ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 119, 95, 0, 0, 0x401f          ; ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 104                   ; v_add_f32_e32 v80, v80, v104
    V_VOP2      VOP2_ADD_F32, 81, V(81), 105                   ; v_add_f32_e32 v81, v81, v105
    V_VOP2      VOP2_ADD_F32, 82, V(82), 106                   ; v_add_f32_e32 v82, v82, v106
    V_VOP2      VOP2_ADD_F32, 83, V(83), 107                   ; v_add_f32_e32 v83, v83, v107
    V_VOP2      VOP2_ADD_F32, 84, V(84), 108                   ; v_add_f32_e32 v84, v84, v108
    V_VOP2      VOP2_ADD_F32, 85, V(85), 109                   ; v_add_f32_e32 v85, v85, v109
    V_VOP2      VOP2_ADD_F32, 86, V(86), 110                   ; v_add_f32_e32 v86, v86, v110
    V_VOP2      VOP2_ADD_F32, 87, V(87), 111                   ; v_add_f32_e32 v87, v87, v111
    V_VOP2      VOP2_ADD_F32, 88, V(88), 112                   ; v_add_f32_e32 v88, v88, v112
    V_VOP2      VOP2_ADD_F32, 89, V(89), 113                   ; v_add_f32_e32 v89, v89, v113
    V_VOP2      VOP2_ADD_F32, 90, V(90), 114                   ; v_add_f32_e32 v90, v90, v114
    V_VOP2      VOP2_ADD_F32, 91, V(91), 115                   ; v_add_f32_e32 v91, v91, v115
    V_VOP2      VOP2_ADD_F32, 92, V(92), 116                   ; v_add_f32_e32 v92, v92, v116
    V_VOP2      VOP2_ADD_F32, 93, V(93), 117                   ; v_add_f32_e32 v93, v93, v117
    V_VOP2      VOP2_ADD_F32, 94, V(94), 118                   ; v_add_f32_e32 v94, v94, v118
    V_VOP2      VOP2_ADD_F32, 95, V(95), 119                   ; v_add_f32_e32 v95, v95, v119
    DS_OP       DS_SWIZZLE_B32, 104, 80, 0, 0, 0x201f          ; ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 105, 81, 0, 0, 0x201f          ; ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 106, 82, 0, 0, 0x201f          ; ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 107, 83, 0, 0, 0x201f          ; ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 108, 84, 0, 0, 0x201f          ; ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 109, 85, 0, 0, 0x201f          ; ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 110, 86, 0, 0, 0x201f          ; ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 111, 87, 0, 0, 0x201f          ; ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 112, 88, 0, 0, 0x201f          ; ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 113, 89, 0, 0, 0x201f          ; ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 114, 90, 0, 0, 0x201f          ; ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 115, 91, 0, 0, 0x201f          ; ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 116, 92, 0, 0, 0x201f          ; ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 117, 93, 0, 0, 0x201f          ; ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 118, 94, 0, 0, 0x201f          ; ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 119, 95, 0, 0, 0x201f          ; ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 104                   ; v_add_f32_e32 v80, v80, v104
    V_VOP2      VOP2_ADD_F32, 81, V(81), 105                   ; v_add_f32_e32 v81, v81, v105
    V_VOP2      VOP2_ADD_F32, 82, V(82), 106                   ; v_add_f32_e32 v82, v82, v106
    V_VOP2      VOP2_ADD_F32, 83, V(83), 107                   ; v_add_f32_e32 v83, v83, v107
    V_VOP2      VOP2_ADD_F32, 84, V(84), 108                   ; v_add_f32_e32 v84, v84, v108
    V_VOP2      VOP2_ADD_F32, 85, V(85), 109                   ; v_add_f32_e32 v85, v85, v109
    V_VOP2      VOP2_ADD_F32, 86, V(86), 110                   ; v_add_f32_e32 v86, v86, v110
    V_VOP2      VOP2_ADD_F32, 87, V(87), 111                   ; v_add_f32_e32 v87, v87, v111
    V_VOP2      VOP2_ADD_F32, 88, V(88), 112                   ; v_add_f32_e32 v88, v88, v112
    V_VOP2      VOP2_ADD_F32, 89, V(89), 113                   ; v_add_f32_e32 v89, v89, v113
    V_VOP2      VOP2_ADD_F32, 90, V(90), 114                   ; v_add_f32_e32 v90, v90, v114
    V_VOP2      VOP2_ADD_F32, 91, V(91), 115                   ; v_add_f32_e32 v91, v91, v115
    V_VOP2      VOP2_ADD_F32, 92, V(92), 116                   ; v_add_f32_e32 v92, v92, v116
    V_VOP2      VOP2_ADD_F32, 93, V(93), 117                   ; v_add_f32_e32 v93, v93, v117
    V_VOP2      VOP2_ADD_F32, 94, V(94), 118                   ; v_add_f32_e32 v94, v94, v118
    V_VOP2      VOP2_ADD_F32, 95, V(95), 119                   ; v_add_f32_e32 v95, v95, v119
    DS_OP       DS_SWIZZLE_B32, 104, 80, 0, 0, 0x101f          ; ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 105, 81, 0, 0, 0x101f          ; ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 106, 82, 0, 0, 0x101f          ; ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 107, 83, 0, 0, 0x101f          ; ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 108, 84, 0, 0, 0x101f          ; ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 109, 85, 0, 0, 0x101f          ; ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 110, 86, 0, 0, 0x101f          ; ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 111, 87, 0, 0, 0x101f          ; ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 112, 88, 0, 0, 0x101f          ; ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 113, 89, 0, 0, 0x101f          ; ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 114, 90, 0, 0, 0x101f          ; ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 115, 91, 0, 0, 0x101f          ; ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 116, 92, 0, 0, 0x101f          ; ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 117, 93, 0, 0, 0x101f          ; ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 118, 94, 0, 0, 0x101f          ; ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 119, 95, 0, 0, 0x101f          ; ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 104                   ; v_add_f32_e32 v80, v80, v104
    V_VOP2      VOP2_ADD_F32, 81, V(81), 105                   ; v_add_f32_e32 v81, v81, v105
    V_VOP2      VOP2_ADD_F32, 82, V(82), 106                   ; v_add_f32_e32 v82, v82, v106
    V_VOP2      VOP2_ADD_F32, 83, V(83), 107                   ; v_add_f32_e32 v83, v83, v107
    V_VOP2      VOP2_ADD_F32, 84, V(84), 108                   ; v_add_f32_e32 v84, v84, v108
    V_VOP2      VOP2_ADD_F32, 85, V(85), 109                   ; v_add_f32_e32 v85, v85, v109
    V_VOP2      VOP2_ADD_F32, 86, V(86), 110                   ; v_add_f32_e32 v86, v86, v110
    V_VOP2      VOP2_ADD_F32, 87, V(87), 111                   ; v_add_f32_e32 v87, v87, v111
    V_VOP2      VOP2_ADD_F32, 88, V(88), 112                   ; v_add_f32_e32 v88, v88, v112
    V_VOP2      VOP2_ADD_F32, 89, V(89), 113                   ; v_add_f32_e32 v89, v89, v113
    V_VOP2      VOP2_ADD_F32, 90, V(90), 114                   ; v_add_f32_e32 v90, v90, v114
    V_VOP2      VOP2_ADD_F32, 91, V(91), 115                   ; v_add_f32_e32 v91, v91, v115
    V_VOP2      VOP2_ADD_F32, 92, V(92), 116                   ; v_add_f32_e32 v92, v92, v116
    V_VOP2      VOP2_ADD_F32, 93, V(93), 117                   ; v_add_f32_e32 v93, v93, v117
    V_VOP2      VOP2_ADD_F32, 94, V(94), 118                   ; v_add_f32_e32 v94, v94, v118
    V_VOP2      VOP2_ADD_F32, 95, V(95), 119                   ; v_add_f32_e32 v95, v95, v119
    DS_OP       DS_SWIZZLE_B32, 104, 80, 0, 0, 0x81f           ; ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 105, 81, 0, 0, 0x81f           ; ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 106, 82, 0, 0, 0x81f           ; ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 107, 83, 0, 0, 0x81f           ; ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 108, 84, 0, 0, 0x81f           ; ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 109, 85, 0, 0, 0x81f           ; ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 110, 86, 0, 0, 0x81f           ; ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 111, 87, 0, 0, 0x81f           ; ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 112, 88, 0, 0, 0x81f           ; ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 113, 89, 0, 0, 0x81f           ; ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 114, 90, 0, 0, 0x81f           ; ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 115, 91, 0, 0, 0x81f           ; ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 116, 92, 0, 0, 0x81f           ; ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 117, 93, 0, 0, 0x81f           ; ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 118, 94, 0, 0, 0x81f           ; ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 119, 95, 0, 0, 0x81f           ; ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 104                   ; v_add_f32_e32 v80, v80, v104
    V_VOP2      VOP2_ADD_F32, 81, V(81), 105                   ; v_add_f32_e32 v81, v81, v105
    V_VOP2      VOP2_ADD_F32, 82, V(82), 106                   ; v_add_f32_e32 v82, v82, v106
    V_VOP2      VOP2_ADD_F32, 83, V(83), 107                   ; v_add_f32_e32 v83, v83, v107
    V_VOP2      VOP2_ADD_F32, 84, V(84), 108                   ; v_add_f32_e32 v84, v84, v108
    V_VOP2      VOP2_ADD_F32, 85, V(85), 109                   ; v_add_f32_e32 v85, v85, v109
    V_VOP2      VOP2_ADD_F32, 86, V(86), 110                   ; v_add_f32_e32 v86, v86, v110
    V_VOP2      VOP2_ADD_F32, 87, V(87), 111                   ; v_add_f32_e32 v87, v87, v111
    V_VOP2      VOP2_ADD_F32, 88, V(88), 112                   ; v_add_f32_e32 v88, v88, v112
    V_VOP2      VOP2_ADD_F32, 89, V(89), 113                   ; v_add_f32_e32 v89, v89, v113
    V_VOP2      VOP2_ADD_F32, 90, V(90), 114                   ; v_add_f32_e32 v90, v90, v114
    V_VOP2      VOP2_ADD_F32, 91, V(91), 115                   ; v_add_f32_e32 v91, v91, v115
    V_VOP2      VOP2_ADD_F32, 92, V(92), 116                   ; v_add_f32_e32 v92, v92, v116
    V_VOP2      VOP2_ADD_F32, 93, V(93), 117                   ; v_add_f32_e32 v93, v93, v117
    V_VOP2      VOP2_ADD_F32, 94, V(94), 118                   ; v_add_f32_e32 v94, v94, v118
    V_VOP2      VOP2_ADD_F32, 95, V(95), 119                   ; v_add_f32_e32 v95, v95, v119
    DS_OP       DS_SWIZZLE_B32, 104, 80, 0, 0, 0x41f           ; ds_swizzle_b32 v104, v80 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 105, 81, 0, 0, 0x41f           ; ds_swizzle_b32 v105, v81 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 106, 82, 0, 0, 0x41f           ; ds_swizzle_b32 v106, v82 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 107, 83, 0, 0, 0x41f           ; ds_swizzle_b32 v107, v83 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 108, 84, 0, 0, 0x41f           ; ds_swizzle_b32 v108, v84 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 109, 85, 0, 0, 0x41f           ; ds_swizzle_b32 v109, v85 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 110, 86, 0, 0, 0x41f           ; ds_swizzle_b32 v110, v86 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 111, 87, 0, 0, 0x41f           ; ds_swizzle_b32 v111, v87 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 112, 88, 0, 0, 0x41f           ; ds_swizzle_b32 v112, v88 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 113, 89, 0, 0, 0x41f           ; ds_swizzle_b32 v113, v89 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 114, 90, 0, 0, 0x41f           ; ds_swizzle_b32 v114, v90 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 115, 91, 0, 0, 0x41f           ; ds_swizzle_b32 v115, v91 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 116, 92, 0, 0, 0x41f           ; ds_swizzle_b32 v116, v92 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 117, 93, 0, 0, 0x41f           ; ds_swizzle_b32 v117, v93 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 118, 94, 0, 0, 0x41f           ; ds_swizzle_b32 v118, v94 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 119, 95, 0, 0, 0x41f           ; ds_swizzle_b32 v119, v95 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 104                   ; v_add_f32_e32 v80, v80, v104
    V_VOP2      VOP2_ADD_F32, 81, V(81), 105                   ; v_add_f32_e32 v81, v81, v105
    V_VOP2      VOP2_ADD_F32, 82, V(82), 106                   ; v_add_f32_e32 v82, v82, v106
    V_VOP2      VOP2_ADD_F32, 83, V(83), 107                   ; v_add_f32_e32 v83, v83, v107
    V_VOP2      VOP2_ADD_F32, 84, V(84), 108                   ; v_add_f32_e32 v84, v84, v108
    V_VOP2      VOP2_ADD_F32, 85, V(85), 109                   ; v_add_f32_e32 v85, v85, v109
    V_VOP2      VOP2_ADD_F32, 86, V(86), 110                   ; v_add_f32_e32 v86, v86, v110
    V_VOP2      VOP2_ADD_F32, 87, V(87), 111                   ; v_add_f32_e32 v87, v87, v111
    V_VOP2      VOP2_ADD_F32, 88, V(88), 112                   ; v_add_f32_e32 v88, v88, v112
    V_VOP2      VOP2_ADD_F32, 89, V(89), 113                   ; v_add_f32_e32 v89, v89, v113
    V_VOP2      VOP2_ADD_F32, 90, V(90), 114                   ; v_add_f32_e32 v90, v90, v114
    V_VOP2      VOP2_ADD_F32, 91, V(91), 115                   ; v_add_f32_e32 v91, v91, v115
    V_VOP2      VOP2_ADD_F32, 92, V(92), 116                   ; v_add_f32_e32 v92, v92, v116
    V_VOP2      VOP2_ADD_F32, 93, V(93), 117                   ; v_add_f32_e32 v93, v93, v117
    V_VOP2      VOP2_ADD_F32, 94, V(94), 118                   ; v_add_f32_e32 v94, v94, v118
    V_VOP2      VOP2_ADD_F32, 95, V(95), 119                   ; v_add_f32_e32 v95, v95, v119
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_CVT_F32_F16, 96, 64                       ; v_cvt_f32_f16_e32 v96, s64
    V_VOP2      VOP2_MUL_F32, 80, V(80), 96                    ; v_mul_f32_e32 v80, v80, v96
    V_VOP2      VOP2_MUL_F32, 80, 93, 80                       ; v_mul_f32_e32 v80, s93, v80
    V_VOP1      VOP1_EXP_F32, 80, V(80)                        ; v_exp_f32_e32 v80, v80
    V_VOP2      VOP2_ADD_F32, 80, 242, 80                      ; v_add_f32_e32 v80, 1.0, v80
    V_VOP1      VOP1_RCP_F32, 80, V(80)                        ; v_rcp_f32_e32 v80, v80
    V_VOP2      VOP2_MUL_F32, 81, V(81), 96                    ; v_mul_f32_e32 v81, v81, v96
    V_VOP2      VOP2_MUL_F32, 81, 93, 81                       ; v_mul_f32_e32 v81, s93, v81
    V_VOP1      VOP1_EXP_F32, 81, V(81)                        ; v_exp_f32_e32 v81, v81
    V_VOP2      VOP2_ADD_F32, 81, 242, 81                      ; v_add_f32_e32 v81, 1.0, v81
    V_VOP1      VOP1_RCP_F32, 81, V(81)                        ; v_rcp_f32_e32 v81, v81
    V_VOP2      VOP2_MUL_F32, 82, V(82), 96                    ; v_mul_f32_e32 v82, v82, v96
    V_VOP2      VOP2_MUL_F32, 82, 93, 82                       ; v_mul_f32_e32 v82, s93, v82
    V_VOP1      VOP1_EXP_F32, 82, V(82)                        ; v_exp_f32_e32 v82, v82
    V_VOP2      VOP2_ADD_F32, 82, 242, 82                      ; v_add_f32_e32 v82, 1.0, v82
    V_VOP1      VOP1_RCP_F32, 82, V(82)                        ; v_rcp_f32_e32 v82, v82
    V_VOP2      VOP2_MUL_F32, 83, V(83), 96                    ; v_mul_f32_e32 v83, v83, v96
    V_VOP2      VOP2_MUL_F32, 83, 93, 83                       ; v_mul_f32_e32 v83, s93, v83
    V_VOP1      VOP1_EXP_F32, 83, V(83)                        ; v_exp_f32_e32 v83, v83
    V_VOP2      VOP2_ADD_F32, 83, 242, 83                      ; v_add_f32_e32 v83, 1.0, v83
    V_VOP1      VOP1_RCP_F32, 83, V(83)                        ; v_rcp_f32_e32 v83, v83
    V_VOP1      VOP1_CVT_F32_F16, 96, 72                       ; v_cvt_f32_f16_e32 v96, s72
    V_VOP2      VOP2_MUL_F32, 84, V(84), 96                    ; v_mul_f32_e32 v84, v84, v96
    V_VOP2      VOP2_MUL_F32, 84, 93, 84                       ; v_mul_f32_e32 v84, s93, v84
    V_VOP1      VOP1_EXP_F32, 84, V(84)                        ; v_exp_f32_e32 v84, v84
    V_VOP2      VOP2_ADD_F32, 84, 242, 84                      ; v_add_f32_e32 v84, 1.0, v84
    V_VOP1      VOP1_RCP_F32, 84, V(84)                        ; v_rcp_f32_e32 v84, v84
    V_VOP2      VOP2_MUL_F32, 85, V(85), 96                    ; v_mul_f32_e32 v85, v85, v96
    V_VOP2      VOP2_MUL_F32, 85, 93, 85                       ; v_mul_f32_e32 v85, s93, v85
    V_VOP1      VOP1_EXP_F32, 85, V(85)                        ; v_exp_f32_e32 v85, v85
    V_VOP2      VOP2_ADD_F32, 85, 242, 85                      ; v_add_f32_e32 v85, 1.0, v85
    V_VOP1      VOP1_RCP_F32, 85, V(85)                        ; v_rcp_f32_e32 v85, v85
    V_VOP2      VOP2_MUL_F32, 86, V(86), 96                    ; v_mul_f32_e32 v86, v86, v96
    V_VOP2      VOP2_MUL_F32, 86, 93, 86                       ; v_mul_f32_e32 v86, s93, v86
    V_VOP1      VOP1_EXP_F32, 86, V(86)                        ; v_exp_f32_e32 v86, v86
    V_VOP2      VOP2_ADD_F32, 86, 242, 86                      ; v_add_f32_e32 v86, 1.0, v86
    V_VOP1      VOP1_RCP_F32, 86, V(86)                        ; v_rcp_f32_e32 v86, v86
    V_VOP2      VOP2_MUL_F32, 87, V(87), 96                    ; v_mul_f32_e32 v87, v87, v96
    V_VOP2      VOP2_MUL_F32, 87, 93, 87                       ; v_mul_f32_e32 v87, s93, v87
    V_VOP1      VOP1_EXP_F32, 87, V(87)                        ; v_exp_f32_e32 v87, v87
    V_VOP2      VOP2_ADD_F32, 87, 242, 87                      ; v_add_f32_e32 v87, 1.0, v87
    V_VOP1      VOP1_RCP_F32, 87, V(87)                        ; v_rcp_f32_e32 v87, v87
    V_VOP1      VOP1_CVT_F32_F16, 96, 80                       ; v_cvt_f32_f16_e32 v96, s80
    V_VOP2      VOP2_MUL_F32, 88, V(88), 96                    ; v_mul_f32_e32 v88, v88, v96
    V_VOP2      VOP2_MUL_F32, 88, 93, 88                       ; v_mul_f32_e32 v88, s93, v88
    V_VOP1      VOP1_EXP_F32, 88, V(88)                        ; v_exp_f32_e32 v88, v88
    V_VOP2      VOP2_ADD_F32, 88, 242, 88                      ; v_add_f32_e32 v88, 1.0, v88
    V_VOP1      VOP1_RCP_F32, 88, V(88)                        ; v_rcp_f32_e32 v88, v88
    V_VOP2      VOP2_MUL_F32, 89, V(89), 96                    ; v_mul_f32_e32 v89, v89, v96
    V_VOP2      VOP2_MUL_F32, 89, 93, 89                       ; v_mul_f32_e32 v89, s93, v89
    V_VOP1      VOP1_EXP_F32, 89, V(89)                        ; v_exp_f32_e32 v89, v89
    V_VOP2      VOP2_ADD_F32, 89, 242, 89                      ; v_add_f32_e32 v89, 1.0, v89
    V_VOP1      VOP1_RCP_F32, 89, V(89)                        ; v_rcp_f32_e32 v89, v89
    V_VOP2      VOP2_MUL_F32, 90, V(90), 96                    ; v_mul_f32_e32 v90, v90, v96
    V_VOP2      VOP2_MUL_F32, 90, 93, 90                       ; v_mul_f32_e32 v90, s93, v90
    V_VOP1      VOP1_EXP_F32, 90, V(90)                        ; v_exp_f32_e32 v90, v90
    V_VOP2      VOP2_ADD_F32, 90, 242, 90                      ; v_add_f32_e32 v90, 1.0, v90
    V_VOP1      VOP1_RCP_F32, 90, V(90)                        ; v_rcp_f32_e32 v90, v90
    V_VOP2      VOP2_MUL_F32, 91, V(91), 96                    ; v_mul_f32_e32 v91, v91, v96
    V_VOP2      VOP2_MUL_F32, 91, 93, 91                       ; v_mul_f32_e32 v91, s93, v91
    V_VOP1      VOP1_EXP_F32, 91, V(91)                        ; v_exp_f32_e32 v91, v91
    V_VOP2      VOP2_ADD_F32, 91, 242, 91                      ; v_add_f32_e32 v91, 1.0, v91
    V_VOP1      VOP1_RCP_F32, 91, V(91)                        ; v_rcp_f32_e32 v91, v91
    V_VOP1      VOP1_CVT_F32_F16, 96, 88                       ; v_cvt_f32_f16_e32 v96, s88
    V_VOP2      VOP2_MUL_F32, 92, V(92), 96                    ; v_mul_f32_e32 v92, v92, v96
    V_VOP2      VOP2_MUL_F32, 92, 93, 92                       ; v_mul_f32_e32 v92, s93, v92
    V_VOP1      VOP1_EXP_F32, 92, V(92)                        ; v_exp_f32_e32 v92, v92
    V_VOP2      VOP2_ADD_F32, 92, 242, 92                      ; v_add_f32_e32 v92, 1.0, v92
    V_VOP1      VOP1_RCP_F32, 92, V(92)                        ; v_rcp_f32_e32 v92, v92
    V_VOP2      VOP2_MUL_F32, 93, V(93), 96                    ; v_mul_f32_e32 v93, v93, v96
    V_VOP2      VOP2_MUL_F32, 93, 93, 93                       ; v_mul_f32_e32 v93, s93, v93
    V_VOP1      VOP1_EXP_F32, 93, V(93)                        ; v_exp_f32_e32 v93, v93
    V_VOP2      VOP2_ADD_F32, 93, 242, 93                      ; v_add_f32_e32 v93, 1.0, v93
    V_VOP1      VOP1_RCP_F32, 93, V(93)                        ; v_rcp_f32_e32 v93, v93
    V_VOP2      VOP2_MUL_F32, 94, V(94), 96                    ; v_mul_f32_e32 v94, v94, v96
    V_VOP2      VOP2_MUL_F32, 94, 93, 94                       ; v_mul_f32_e32 v94, s93, v94
    V_VOP1      VOP1_EXP_F32, 94, V(94)                        ; v_exp_f32_e32 v94, v94
    V_VOP2      VOP2_ADD_F32, 94, 242, 94                      ; v_add_f32_e32 v94, 1.0, v94
    V_VOP1      VOP1_RCP_F32, 94, V(94)                        ; v_rcp_f32_e32 v94, v94
    V_VOP2      VOP2_MUL_F32, 95, V(95), 96                    ; v_mul_f32_e32 v95, v95, v96
    V_VOP2      VOP2_MUL_F32, 95, 93, 95                       ; v_mul_f32_e32 v95, s93, v95
    V_VOP1      VOP1_EXP_F32, 95, V(95)                        ; v_exp_f32_e32 v95, v95
    V_VOP2      VOP2_ADD_F32, 95, 242, 95                      ; v_add_f32_e32 v95, 1.0, v95
    V_VOP1      VOP1_RCP_F32, 95, V(95)                        ; v_rcp_f32_e32 v95, v95
    V_VOP1      VOP1_MOV_B32, 101, 21                          ; v_mov_b32_e32 v101, s21
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(0)                     ; s_cmp_le_u32 s17, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 98, V(40), 80                    ; v_mul_f32_e32 v98, v40, v80
    V_VOP2      VOP2_FMAC_F32, 98, V(41), 84                   ; v_fmac_f32_e32 v98, v41, v84
    V_VOP2      VOP2_FMAC_F32, 98, V(42), 88                   ; v_fmac_f32_e32 v98, v42, v88
    V_VOP2      VOP2_FMAC_F32, 98, V(43), 92                   ; v_fmac_f32_e32 v98, v43, v92
    V_VOP2      VOP2_MUL_F32, 98, 13, 98                       ; v_mul_f32_e32 v98, s13, v98
    G_STOREX    GLOBAL_STORE_DWORD, 101, 98, 42, 0             ; global_store_dword v101, v98, s[42:43]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(1)                     ; s_cmp_le_u32 s17, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 98, V(44), 81                    ; v_mul_f32_e32 v98, v44, v81
    V_VOP2      VOP2_FMAC_F32, 98, V(45), 85                   ; v_fmac_f32_e32 v98, v45, v85
    V_VOP2      VOP2_FMAC_F32, 98, V(46), 89                   ; v_fmac_f32_e32 v98, v46, v89
    V_VOP2      VOP2_FMAC_F32, 98, V(47), 93                   ; v_fmac_f32_e32 v98, v47, v93
    V_VOP2      VOP2_MUL_F32, 98, 13, 98                       ; v_mul_f32_e32 v98, s13, v98
    G_STOREX    GLOBAL_STORE_DWORD, 101, 98, 44, 0             ; global_store_dword v101, v98, s[44:45]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(2)                     ; s_cmp_le_u32 s17, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 98, V(48), 82                    ; v_mul_f32_e32 v98, v48, v82
    V_VOP2      VOP2_FMAC_F32, 98, V(49), 86                   ; v_fmac_f32_e32 v98, v49, v86
    V_VOP2      VOP2_FMAC_F32, 98, V(50), 90                   ; v_fmac_f32_e32 v98, v50, v90
    V_VOP2      VOP2_FMAC_F32, 98, V(51), 94                   ; v_fmac_f32_e32 v98, v51, v94
    V_VOP2      VOP2_MUL_F32, 98, 13, 98                       ; v_mul_f32_e32 v98, s13, v98
    G_STOREX    GLOBAL_STORE_DWORD, 101, 98, 46, 0             ; global_store_dword v101, v98, s[46:47]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(3)                     ; s_cmp_le_u32 s17, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 98, V(52), 83                    ; v_mul_f32_e32 v98, v52, v83
    V_VOP2      VOP2_FMAC_F32, 98, V(53), 87                   ; v_fmac_f32_e32 v98, v53, v87
    V_VOP2      VOP2_FMAC_F32, 98, V(54), 91                   ; v_fmac_f32_e32 v98, v54, v91
    V_VOP2      VOP2_FMAC_F32, 98, V(55), 95                   ; v_fmac_f32_e32 v98, v55, v95
    V_VOP2      VOP2_MUL_F32, 98, 13, 98                       ; v_mul_f32_e32 v98, s13, v98
    G_STOREX    GLOBAL_STORE_DWORD, 101, 98, 48, 0             ; global_store_dword v101, v98, s[48:49]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_hcup_mt_code_end:
    S_CODE_END_PAD
amd_hcup_mt_end:
%define AMD_HCUP_MT_SIZE (amd_hcup_mt_end - amd_hcup_mt_kd)
