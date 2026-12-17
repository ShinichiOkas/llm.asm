; gdn_rec_kernel.inc - RDNA2 (gfx1032).
;   One 128-thread workgroup per value head h (grid 32 * 128). Thread j keeps
;   column j of the head's 128 x 128 state in v8..v135 (S[i][j], i over the key
;   dimension, stored [h][i / 4][j][4] so each wave load reads 512 contiguous bytes):
;   // doc:   q, k = l2norm(q[h % 16]), l2norm(k[h % 16]); q *= 1/sqrt(128)
;     beta = sigmoid(b[h]); g = softplus(a[h] + dt[h]) * A[h]
;     S *= exp(g); delta_j = (v_j - sum_i S[i][j] k_i) * beta
;     S[i][j] += k_i delta_j; o_j = sum_i S[i][j] q_i
;     out_j = o_j * rsqrt(mean(o^2) + eps) * w[j] * sigmoid(z[h][j])
;   // doc: kernarg: +0 co (conv output: q[16][128] | k[16][128] | v[32][128]),
;            +8 ba (beta[32] | alpha[32]), +16 dt[32], +24 A[32], +32 S,
;            +40 z[32][128], +48 w[128], +56 f32 eps, +60 u32 out_off (out = z + out_off)
; Generated from gdn_rec_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gdn_rec_kd, amd_gdn_rec_code, 64, 1056, RSRC1_GFX10(208), RSRC2_KARG_TGIDX
amd_gdn_rec_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX8, 12, 0, 0x20                 ; s_load_dwordx8 s[12:19], s[0:1], 0x20
    S_SOP2      SOP2_AND_B32, 20, 2, IK(15)                    ; s_and_b32 s20, s2, 15
    S_SOP2      SOP2_LSHL_B32, 21, 2, IK(2)                    ; s_lshl_b32 s21, s2, 2
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_LOAD_SO   SMEM_LOAD_DWORD, 22, 6, 21, 0x0                ; s_load_dword s22, s[6:7], s21
    S_SOP2      SOP2_ADD_U32, 23, 21, LIT                      ; s_add_u32 s23, s21, 0x80
    dd          0x00000080
    S_LOAD_SO   SMEM_LOAD_DWORD, 24, 6, 23, 0x0                ; s_load_dword s24, s[6:7], s23
    S_LOAD_SO   SMEM_LOAD_DWORD, 25, 8, 21, 0x0                ; s_load_dword s25, s[8:9], s21
    S_LOAD_SO   SMEM_LOAD_DWORD, 26, 10, 21, 0x0               ; s_load_dword s26, s[10:11], s21
    S_SOP2      SOP2_LSHL_B32, 27, 20, IK(9)                   ; s_lshl_b32 s27, s20, 9
    V_VOP2      VOP2_ADD_NC_U32, 2, 27, 1                      ; v_add_nc_u32_e32 v2, s27, v1
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                  ; global_load_dword v3, v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 2                     ; v_add_nc_u32_e32 v2, 0x2000, v2
    dd          0x00002000
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 2, 4, 0                  ; global_load_dword v4, v2, s[4:5]
    S_SOP2      SOP2_LSHL_B32, 28, 2, IK(9)                    ; s_lshl_b32 s28, s2, 9
    V_VOP2      VOP2_ADD_NC_U32, 7, 28, 1                      ; v_add_nc_u32_e32 v7, s28, v1
    V_VOP2      VOP2_ADD_NC_U32, 7, LIT, 7                     ; v_add_nc_u32_e32 v7, 0x4000, v7
    dd          0x00004000
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 7, 4, 0                  ; global_load_dword v5, v7, s[4:5]
    S_SOP2      SOP2_LSHL_B32, 29, 2, IK(16)                   ; s_lshl_b32 s29, s2, 16
    S_SOP2      SOP2_ADD_U32, 12, 12, 29                       ; s_add_u32 s12, s12, s29
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(4), 0                  ; v_lshlrev_b32_e32 v6, 4, v0
    S_SOP1      SOP1_MOV_B32, 30, 12                           ; s_mov_b32 s30, s12
    S_SOP1      SOP1_MOV_B32, 31, 13                           ; s_mov_b32 s31, s13
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 6, 30, 0               ; global_load_dwordx4 v[8:11], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 6, 30, 0              ; global_load_dwordx4 v[12:15], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 6, 30, 0              ; global_load_dwordx4 v[16:19], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 6, 30, 0              ; global_load_dwordx4 v[20:23], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 6, 30, 0              ; global_load_dwordx4 v[24:27], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 6, 30, 0              ; global_load_dwordx4 v[28:31], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 6, 30, 0              ; global_load_dwordx4 v[32:35], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 6, 30, 0              ; global_load_dwordx4 v[36:39], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 6, 30, 0              ; global_load_dwordx4 v[40:43], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 6, 30, 0              ; global_load_dwordx4 v[44:47], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 48, 6, 30, 0              ; global_load_dwordx4 v[48:51], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 52, 6, 30, 0              ; global_load_dwordx4 v[52:55], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 56, 6, 30, 0              ; global_load_dwordx4 v[56:59], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 60, 6, 30, 0              ; global_load_dwordx4 v[60:63], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 6, 30, 0              ; global_load_dwordx4 v[64:67], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 68, 6, 30, 0              ; global_load_dwordx4 v[68:71], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 72, 6, 30, 0              ; global_load_dwordx4 v[72:75], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 76, 6, 30, 0              ; global_load_dwordx4 v[76:79], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 80, 6, 30, 0              ; global_load_dwordx4 v[80:83], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 84, 6, 30, 0              ; global_load_dwordx4 v[84:87], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 88, 6, 30, 0              ; global_load_dwordx4 v[88:91], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 92, 6, 30, 0              ; global_load_dwordx4 v[92:95], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 96, 6, 30, 0              ; global_load_dwordx4 v[96:99], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 100, 6, 30, 0             ; global_load_dwordx4 v[100:103], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 104, 6, 30, 0             ; global_load_dwordx4 v[104:107], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 108, 6, 30, 0             ; global_load_dwordx4 v[108:111], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 112, 6, 30, 0             ; global_load_dwordx4 v[112:115], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 116, 6, 30, 0             ; global_load_dwordx4 v[116:119], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 120, 6, 30, 0             ; global_load_dwordx4 v[120:123], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 124, 6, 30, 0             ; global_load_dwordx4 v[124:127], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 128, 6, 30, 0             ; global_load_dwordx4 v[128:131], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 132, 6, 30, 0             ; global_load_dwordx4 v[132:135], v6, s[30:31]
    S_SOP2      SOP2_ADD_U32, 30, 30, LIT                      ; s_add_u32 s30, s30, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 31, 31, IK(0)                   ; s_addc_u32 s31, s31, 0
    S_WAITCNT   32, 7, 63                                      ; s_waitcnt vmcnt(32)
    V_VOP2      VOP2_MUL_F32, 136, V(3), 3                     ; v_mul_f32_e32 v136, v3, v3
    V_VOP2      VOP2_MUL_F32, 137, V(4), 4                     ; v_mul_f32_e32 v137, v4, v4
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x401f         ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 139, 137, 0, 0, 0x401f         ; ds_swizzle_b32 v139, v137 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    V_VOP2      VOP2_ADD_F32, 137, V(137), 139                 ; v_add_f32_e32 v137, v137, v139
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x201f         ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 139, 137, 0, 0, 0x201f         ; ds_swizzle_b32 v139, v137 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    V_VOP2      VOP2_ADD_F32, 137, V(137), 139                 ; v_add_f32_e32 v137, v137, v139
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x101f         ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 139, 137, 0, 0, 0x101f         ; ds_swizzle_b32 v139, v137 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    V_VOP2      VOP2_ADD_F32, 137, V(137), 139                 ; v_add_f32_e32 v137, v137, v139
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x81f          ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 139, 137, 0, 0, 0x81f          ; ds_swizzle_b32 v139, v137 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    V_VOP2      VOP2_ADD_F32, 137, V(137), 139                 ; v_add_f32_e32 v137, v137, v139
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x41f          ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 139, 137, 0, 0, 0x41f          ; ds_swizzle_b32 v139, v137 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    V_VOP2      VOP2_ADD_F32, 137, V(137), 139                 ; v_add_f32_e32 v137, v137, v139
    V_VOP2      VOP2_LSHRREV_B32, 139, IK(5), 0                ; v_lshrrev_b32_e32 v139, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 139, IK(3), 139              ; v_lshlrev_b32_e32 v139, 3, v139
    DS_OP       DS_WRITE_B32, 0, 139, 136, 0, 0x400            ; ds_write_b32 v139, v136 offset:1024
    DS_OP       DS_WRITE_B32, 0, 139, 137, 0, 0x404            ; ds_write_b32 v139, v137 offset:1028
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 143, IK(0)                       ; v_mov_b32_e32 v143, 0
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x400            ; ds_read_b128 v[144:147], v143 offset:1024
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x410            ; ds_read_b128 v[148:151], v143 offset:1040
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 144, V(144), 146                 ; v_add_f32_e32 v144, v144, v146
    V_VOP2      VOP2_ADD_F32, 144, V(144), 148                 ; v_add_f32_e32 v144, v144, v148
    V_VOP2      VOP2_ADD_F32, 144, V(144), 150                 ; v_add_f32_e32 v144, v144, v150
    V_VOP2      VOP2_ADD_F32, 145, V(145), 147                 ; v_add_f32_e32 v145, v145, v147
    V_VOP2      VOP2_ADD_F32, 145, V(145), 149                 ; v_add_f32_e32 v145, v145, v149
    V_VOP2      VOP2_ADD_F32, 145, V(145), 151                 ; v_add_f32_e32 v145, v145, v151
    V_VOP1      VOP1_SQRT_F32, 144, V(144)                     ; v_sqrt_f32_e32 v144, v144
    V_VOP2      VOP2_MAX_F32, 144, 18, 144                     ; v_max_f32_e32 v144, s18, v144
    V_VOP1      VOP1_RCP_F32, 144, V(144)                      ; v_rcp_f32_e32 v144, v144
    V_VOP1      VOP1_SQRT_F32, 145, V(145)                     ; v_sqrt_f32_e32 v145, v145
    V_VOP2      VOP2_MAX_F32, 145, 18, 145                     ; v_max_f32_e32 v145, s18, v145
    V_VOP1      VOP1_RCP_F32, 145, V(145)                      ; v_rcp_f32_e32 v145, v145
    V_VOP2      VOP2_MUL_F32, 3, V(3), 144                     ; v_mul_f32_e32 v3, v3, v144
    V_VOP2      VOP2_MUL_F32, 3, LIT, 3                        ; v_mul_f32_e32 v3, 0x3db504f3, v3
    dd          0x3DB504F3
    V_VOP2      VOP2_MUL_F32, 4, V(4), 145                     ; v_mul_f32_e32 v4, v4, v145
    DS_OP       DS_WRITE_B32, 0, 1, 3, 0, 0x0                  ; ds_write_b32 v1, v3
    DS_OP       DS_WRITE_B32, 0, 1, 4, 0, 0x200                ; ds_write_b32 v1, v4 offset:512
    V_VOP1      VOP1_MOV_B32, 140, 25                          ; v_mov_b32_e32 v140, s25
    V_VOP2      VOP2_ADD_F32, 140, 24, 140                     ; v_add_f32_e32 v140, s24, v140
    V_VOP2      VOP2_MUL_F32, 141, LIT, 140                    ; v_mul_f32_e32 v141, 0x3fb8aa3b, v140
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 141, V(141)                      ; v_exp_f32_e32 v141, v141
    V_VOP2      VOP2_ADD_F32, 141, 242, 141                    ; v_add_f32_e32 v141, 1.0, v141
    V_VOP1      VOP1_LOG_F32, 141, V(141)                      ; v_log_f32_e32 v141, v141
    V_VOP2      VOP2_MUL_F32, 141, LIT, 141                    ; v_mul_f32_e32 v141, 0x3f317218, v141
    dd          0x3F317218
    V_VOPC      VOPC_LT_F32, LIT, 140                          ; v_cmp_lt_f32_e32 vcc_lo, 0x41a00000, v140
    dd          0x41A00000
    V_VOP2      VOP2_CNDMASK_B32, 141, V(141), 140             ; v_cndmask_b32_e32 v141, v141, v140, vcc_lo
    V_VOP2      VOP2_MUL_F32, 141, 26, 141                     ; v_mul_f32_e32 v141, s26, v141
    V_VOP2      VOP2_MUL_F32, 141, LIT, 141                    ; v_mul_f32_e32 v141, 0x3fb8aa3b, v141
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 141, V(141)                      ; v_exp_f32_e32 v141, v141
    V_VOP1      VOP1_MOV_B32, 142, 22                          ; v_mov_b32_e32 v142, s22
    V_VOP2      VOP2_MUL_F32, 142, LIT, 142                    ; v_mul_f32_e32 v142, 0xbfb8aa3b, v142
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 142, V(142)                      ; v_exp_f32_e32 v142, v142
    V_VOP2      VOP2_ADD_F32, 142, 242, 142                    ; v_add_f32_e32 v142, 1.0, v142
    V_VOP1      VOP1_RCP_F32, 142, V(142)                      ; v_rcp_f32_e32 v142, v142
    S_WAITCNT   0, 7, 0                                        ; s_waitcnt vmcnt(0) lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_MUL_F32, 8, V(8), 141                     ; v_mul_f32_e32 v8, v8, v141
    V_VOP2      VOP2_MUL_F32, 9, V(9), 141                     ; v_mul_f32_e32 v9, v9, v141
    V_VOP2      VOP2_MUL_F32, 10, V(10), 141                   ; v_mul_f32_e32 v10, v10, v141
    V_VOP2      VOP2_MUL_F32, 11, V(11), 141                   ; v_mul_f32_e32 v11, v11, v141
    V_VOP2      VOP2_MUL_F32, 12, V(12), 141                   ; v_mul_f32_e32 v12, v12, v141
    V_VOP2      VOP2_MUL_F32, 13, V(13), 141                   ; v_mul_f32_e32 v13, v13, v141
    V_VOP2      VOP2_MUL_F32, 14, V(14), 141                   ; v_mul_f32_e32 v14, v14, v141
    V_VOP2      VOP2_MUL_F32, 15, V(15), 141                   ; v_mul_f32_e32 v15, v15, v141
    V_VOP2      VOP2_MUL_F32, 16, V(16), 141                   ; v_mul_f32_e32 v16, v16, v141
    V_VOP2      VOP2_MUL_F32, 17, V(17), 141                   ; v_mul_f32_e32 v17, v17, v141
    V_VOP2      VOP2_MUL_F32, 18, V(18), 141                   ; v_mul_f32_e32 v18, v18, v141
    V_VOP2      VOP2_MUL_F32, 19, V(19), 141                   ; v_mul_f32_e32 v19, v19, v141
    V_VOP2      VOP2_MUL_F32, 20, V(20), 141                   ; v_mul_f32_e32 v20, v20, v141
    V_VOP2      VOP2_MUL_F32, 21, V(21), 141                   ; v_mul_f32_e32 v21, v21, v141
    V_VOP2      VOP2_MUL_F32, 22, V(22), 141                   ; v_mul_f32_e32 v22, v22, v141
    V_VOP2      VOP2_MUL_F32, 23, V(23), 141                   ; v_mul_f32_e32 v23, v23, v141
    V_VOP2      VOP2_MUL_F32, 24, V(24), 141                   ; v_mul_f32_e32 v24, v24, v141
    V_VOP2      VOP2_MUL_F32, 25, V(25), 141                   ; v_mul_f32_e32 v25, v25, v141
    V_VOP2      VOP2_MUL_F32, 26, V(26), 141                   ; v_mul_f32_e32 v26, v26, v141
    V_VOP2      VOP2_MUL_F32, 27, V(27), 141                   ; v_mul_f32_e32 v27, v27, v141
    V_VOP2      VOP2_MUL_F32, 28, V(28), 141                   ; v_mul_f32_e32 v28, v28, v141
    V_VOP2      VOP2_MUL_F32, 29, V(29), 141                   ; v_mul_f32_e32 v29, v29, v141
    V_VOP2      VOP2_MUL_F32, 30, V(30), 141                   ; v_mul_f32_e32 v30, v30, v141
    V_VOP2      VOP2_MUL_F32, 31, V(31), 141                   ; v_mul_f32_e32 v31, v31, v141
    V_VOP2      VOP2_MUL_F32, 32, V(32), 141                   ; v_mul_f32_e32 v32, v32, v141
    V_VOP2      VOP2_MUL_F32, 33, V(33), 141                   ; v_mul_f32_e32 v33, v33, v141
    V_VOP2      VOP2_MUL_F32, 34, V(34), 141                   ; v_mul_f32_e32 v34, v34, v141
    V_VOP2      VOP2_MUL_F32, 35, V(35), 141                   ; v_mul_f32_e32 v35, v35, v141
    V_VOP2      VOP2_MUL_F32, 36, V(36), 141                   ; v_mul_f32_e32 v36, v36, v141
    V_VOP2      VOP2_MUL_F32, 37, V(37), 141                   ; v_mul_f32_e32 v37, v37, v141
    V_VOP2      VOP2_MUL_F32, 38, V(38), 141                   ; v_mul_f32_e32 v38, v38, v141
    V_VOP2      VOP2_MUL_F32, 39, V(39), 141                   ; v_mul_f32_e32 v39, v39, v141
    V_VOP2      VOP2_MUL_F32, 40, V(40), 141                   ; v_mul_f32_e32 v40, v40, v141
    V_VOP2      VOP2_MUL_F32, 41, V(41), 141                   ; v_mul_f32_e32 v41, v41, v141
    V_VOP2      VOP2_MUL_F32, 42, V(42), 141                   ; v_mul_f32_e32 v42, v42, v141
    V_VOP2      VOP2_MUL_F32, 43, V(43), 141                   ; v_mul_f32_e32 v43, v43, v141
    V_VOP2      VOP2_MUL_F32, 44, V(44), 141                   ; v_mul_f32_e32 v44, v44, v141
    V_VOP2      VOP2_MUL_F32, 45, V(45), 141                   ; v_mul_f32_e32 v45, v45, v141
    V_VOP2      VOP2_MUL_F32, 46, V(46), 141                   ; v_mul_f32_e32 v46, v46, v141
    V_VOP2      VOP2_MUL_F32, 47, V(47), 141                   ; v_mul_f32_e32 v47, v47, v141
    V_VOP2      VOP2_MUL_F32, 48, V(48), 141                   ; v_mul_f32_e32 v48, v48, v141
    V_VOP2      VOP2_MUL_F32, 49, V(49), 141                   ; v_mul_f32_e32 v49, v49, v141
    V_VOP2      VOP2_MUL_F32, 50, V(50), 141                   ; v_mul_f32_e32 v50, v50, v141
    V_VOP2      VOP2_MUL_F32, 51, V(51), 141                   ; v_mul_f32_e32 v51, v51, v141
    V_VOP2      VOP2_MUL_F32, 52, V(52), 141                   ; v_mul_f32_e32 v52, v52, v141
    V_VOP2      VOP2_MUL_F32, 53, V(53), 141                   ; v_mul_f32_e32 v53, v53, v141
    V_VOP2      VOP2_MUL_F32, 54, V(54), 141                   ; v_mul_f32_e32 v54, v54, v141
    V_VOP2      VOP2_MUL_F32, 55, V(55), 141                   ; v_mul_f32_e32 v55, v55, v141
    V_VOP2      VOP2_MUL_F32, 56, V(56), 141                   ; v_mul_f32_e32 v56, v56, v141
    V_VOP2      VOP2_MUL_F32, 57, V(57), 141                   ; v_mul_f32_e32 v57, v57, v141
    V_VOP2      VOP2_MUL_F32, 58, V(58), 141                   ; v_mul_f32_e32 v58, v58, v141
    V_VOP2      VOP2_MUL_F32, 59, V(59), 141                   ; v_mul_f32_e32 v59, v59, v141
    V_VOP2      VOP2_MUL_F32, 60, V(60), 141                   ; v_mul_f32_e32 v60, v60, v141
    V_VOP2      VOP2_MUL_F32, 61, V(61), 141                   ; v_mul_f32_e32 v61, v61, v141
    V_VOP2      VOP2_MUL_F32, 62, V(62), 141                   ; v_mul_f32_e32 v62, v62, v141
    V_VOP2      VOP2_MUL_F32, 63, V(63), 141                   ; v_mul_f32_e32 v63, v63, v141
    V_VOP2      VOP2_MUL_F32, 64, V(64), 141                   ; v_mul_f32_e32 v64, v64, v141
    V_VOP2      VOP2_MUL_F32, 65, V(65), 141                   ; v_mul_f32_e32 v65, v65, v141
    V_VOP2      VOP2_MUL_F32, 66, V(66), 141                   ; v_mul_f32_e32 v66, v66, v141
    V_VOP2      VOP2_MUL_F32, 67, V(67), 141                   ; v_mul_f32_e32 v67, v67, v141
    V_VOP2      VOP2_MUL_F32, 68, V(68), 141                   ; v_mul_f32_e32 v68, v68, v141
    V_VOP2      VOP2_MUL_F32, 69, V(69), 141                   ; v_mul_f32_e32 v69, v69, v141
    V_VOP2      VOP2_MUL_F32, 70, V(70), 141                   ; v_mul_f32_e32 v70, v70, v141
    V_VOP2      VOP2_MUL_F32, 71, V(71), 141                   ; v_mul_f32_e32 v71, v71, v141
    V_VOP2      VOP2_MUL_F32, 72, V(72), 141                   ; v_mul_f32_e32 v72, v72, v141
    V_VOP2      VOP2_MUL_F32, 73, V(73), 141                   ; v_mul_f32_e32 v73, v73, v141
    V_VOP2      VOP2_MUL_F32, 74, V(74), 141                   ; v_mul_f32_e32 v74, v74, v141
    V_VOP2      VOP2_MUL_F32, 75, V(75), 141                   ; v_mul_f32_e32 v75, v75, v141
    V_VOP2      VOP2_MUL_F32, 76, V(76), 141                   ; v_mul_f32_e32 v76, v76, v141
    V_VOP2      VOP2_MUL_F32, 77, V(77), 141                   ; v_mul_f32_e32 v77, v77, v141
    V_VOP2      VOP2_MUL_F32, 78, V(78), 141                   ; v_mul_f32_e32 v78, v78, v141
    V_VOP2      VOP2_MUL_F32, 79, V(79), 141                   ; v_mul_f32_e32 v79, v79, v141
    V_VOP2      VOP2_MUL_F32, 80, V(80), 141                   ; v_mul_f32_e32 v80, v80, v141
    V_VOP2      VOP2_MUL_F32, 81, V(81), 141                   ; v_mul_f32_e32 v81, v81, v141
    V_VOP2      VOP2_MUL_F32, 82, V(82), 141                   ; v_mul_f32_e32 v82, v82, v141
    V_VOP2      VOP2_MUL_F32, 83, V(83), 141                   ; v_mul_f32_e32 v83, v83, v141
    V_VOP2      VOP2_MUL_F32, 84, V(84), 141                   ; v_mul_f32_e32 v84, v84, v141
    V_VOP2      VOP2_MUL_F32, 85, V(85), 141                   ; v_mul_f32_e32 v85, v85, v141
    V_VOP2      VOP2_MUL_F32, 86, V(86), 141                   ; v_mul_f32_e32 v86, v86, v141
    V_VOP2      VOP2_MUL_F32, 87, V(87), 141                   ; v_mul_f32_e32 v87, v87, v141
    V_VOP2      VOP2_MUL_F32, 88, V(88), 141                   ; v_mul_f32_e32 v88, v88, v141
    V_VOP2      VOP2_MUL_F32, 89, V(89), 141                   ; v_mul_f32_e32 v89, v89, v141
    V_VOP2      VOP2_MUL_F32, 90, V(90), 141                   ; v_mul_f32_e32 v90, v90, v141
    V_VOP2      VOP2_MUL_F32, 91, V(91), 141                   ; v_mul_f32_e32 v91, v91, v141
    V_VOP2      VOP2_MUL_F32, 92, V(92), 141                   ; v_mul_f32_e32 v92, v92, v141
    V_VOP2      VOP2_MUL_F32, 93, V(93), 141                   ; v_mul_f32_e32 v93, v93, v141
    V_VOP2      VOP2_MUL_F32, 94, V(94), 141                   ; v_mul_f32_e32 v94, v94, v141
    V_VOP2      VOP2_MUL_F32, 95, V(95), 141                   ; v_mul_f32_e32 v95, v95, v141
    V_VOP2      VOP2_MUL_F32, 96, V(96), 141                   ; v_mul_f32_e32 v96, v96, v141
    V_VOP2      VOP2_MUL_F32, 97, V(97), 141                   ; v_mul_f32_e32 v97, v97, v141
    V_VOP2      VOP2_MUL_F32, 98, V(98), 141                   ; v_mul_f32_e32 v98, v98, v141
    V_VOP2      VOP2_MUL_F32, 99, V(99), 141                   ; v_mul_f32_e32 v99, v99, v141
    V_VOP2      VOP2_MUL_F32, 100, V(100), 141                 ; v_mul_f32_e32 v100, v100, v141
    V_VOP2      VOP2_MUL_F32, 101, V(101), 141                 ; v_mul_f32_e32 v101, v101, v141
    V_VOP2      VOP2_MUL_F32, 102, V(102), 141                 ; v_mul_f32_e32 v102, v102, v141
    V_VOP2      VOP2_MUL_F32, 103, V(103), 141                 ; v_mul_f32_e32 v103, v103, v141
    V_VOP2      VOP2_MUL_F32, 104, V(104), 141                 ; v_mul_f32_e32 v104, v104, v141
    V_VOP2      VOP2_MUL_F32, 105, V(105), 141                 ; v_mul_f32_e32 v105, v105, v141
    V_VOP2      VOP2_MUL_F32, 106, V(106), 141                 ; v_mul_f32_e32 v106, v106, v141
    V_VOP2      VOP2_MUL_F32, 107, V(107), 141                 ; v_mul_f32_e32 v107, v107, v141
    V_VOP2      VOP2_MUL_F32, 108, V(108), 141                 ; v_mul_f32_e32 v108, v108, v141
    V_VOP2      VOP2_MUL_F32, 109, V(109), 141                 ; v_mul_f32_e32 v109, v109, v141
    V_VOP2      VOP2_MUL_F32, 110, V(110), 141                 ; v_mul_f32_e32 v110, v110, v141
    V_VOP2      VOP2_MUL_F32, 111, V(111), 141                 ; v_mul_f32_e32 v111, v111, v141
    V_VOP2      VOP2_MUL_F32, 112, V(112), 141                 ; v_mul_f32_e32 v112, v112, v141
    V_VOP2      VOP2_MUL_F32, 113, V(113), 141                 ; v_mul_f32_e32 v113, v113, v141
    V_VOP2      VOP2_MUL_F32, 114, V(114), 141                 ; v_mul_f32_e32 v114, v114, v141
    V_VOP2      VOP2_MUL_F32, 115, V(115), 141                 ; v_mul_f32_e32 v115, v115, v141
    V_VOP2      VOP2_MUL_F32, 116, V(116), 141                 ; v_mul_f32_e32 v116, v116, v141
    V_VOP2      VOP2_MUL_F32, 117, V(117), 141                 ; v_mul_f32_e32 v117, v117, v141
    V_VOP2      VOP2_MUL_F32, 118, V(118), 141                 ; v_mul_f32_e32 v118, v118, v141
    V_VOP2      VOP2_MUL_F32, 119, V(119), 141                 ; v_mul_f32_e32 v119, v119, v141
    V_VOP2      VOP2_MUL_F32, 120, V(120), 141                 ; v_mul_f32_e32 v120, v120, v141
    V_VOP2      VOP2_MUL_F32, 121, V(121), 141                 ; v_mul_f32_e32 v121, v121, v141
    V_VOP2      VOP2_MUL_F32, 122, V(122), 141                 ; v_mul_f32_e32 v122, v122, v141
    V_VOP2      VOP2_MUL_F32, 123, V(123), 141                 ; v_mul_f32_e32 v123, v123, v141
    V_VOP2      VOP2_MUL_F32, 124, V(124), 141                 ; v_mul_f32_e32 v124, v124, v141
    V_VOP2      VOP2_MUL_F32, 125, V(125), 141                 ; v_mul_f32_e32 v125, v125, v141
    V_VOP2      VOP2_MUL_F32, 126, V(126), 141                 ; v_mul_f32_e32 v126, v126, v141
    V_VOP2      VOP2_MUL_F32, 127, V(127), 141                 ; v_mul_f32_e32 v127, v127, v141
    V_VOP2      VOP2_MUL_F32, 128, V(128), 141                 ; v_mul_f32_e32 v128, v128, v141
    V_VOP2      VOP2_MUL_F32, 129, V(129), 141                 ; v_mul_f32_e32 v129, v129, v141
    V_VOP2      VOP2_MUL_F32, 130, V(130), 141                 ; v_mul_f32_e32 v130, v130, v141
    V_VOP2      VOP2_MUL_F32, 131, V(131), 141                 ; v_mul_f32_e32 v131, v131, v141
    V_VOP2      VOP2_MUL_F32, 132, V(132), 141                 ; v_mul_f32_e32 v132, v132, v141
    V_VOP2      VOP2_MUL_F32, 133, V(133), 141                 ; v_mul_f32_e32 v133, v133, v141
    V_VOP2      VOP2_MUL_F32, 134, V(134), 141                 ; v_mul_f32_e32 v134, v134, v141
    V_VOP2      VOP2_MUL_F32, 135, V(135), 141                 ; v_mul_f32_e32 v135, v135, v141
    V_VOP1      VOP1_MOV_B32, 136, IK(0)                       ; v_mov_b32_e32 v136, 0
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x200            ; ds_read_b128 v[144:147], v143 offset:512
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x210            ; ds_read_b128 v[148:151], v143 offset:528
    DS_OP       DS_READ_B128, 152, 143, 0, 0, 0x220            ; ds_read_b128 v[152:155], v143 offset:544
    DS_OP       DS_READ_B128, 156, 143, 0, 0, 0x230            ; ds_read_b128 v[156:159], v143 offset:560
    DS_OP       DS_READ_B128, 160, 143, 0, 0, 0x240            ; ds_read_b128 v[160:163], v143 offset:576
    DS_OP       DS_READ_B128, 164, 143, 0, 0, 0x250            ; ds_read_b128 v[164:167], v143 offset:592
    DS_OP       DS_READ_B128, 168, 143, 0, 0, 0x260            ; ds_read_b128 v[168:171], v143 offset:608
    DS_OP       DS_READ_B128, 172, 143, 0, 0, 0x270            ; ds_read_b128 v[172:175], v143 offset:624
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 136, V(8), 144                  ; v_fmac_f32_e32 v136, v8, v144
    V_VOP2      VOP2_FMAC_F32, 136, V(9), 145                  ; v_fmac_f32_e32 v136, v9, v145
    V_VOP2      VOP2_FMAC_F32, 136, V(10), 146                 ; v_fmac_f32_e32 v136, v10, v146
    V_VOP2      VOP2_FMAC_F32, 136, V(11), 147                 ; v_fmac_f32_e32 v136, v11, v147
    V_VOP2      VOP2_FMAC_F32, 136, V(12), 148                 ; v_fmac_f32_e32 v136, v12, v148
    V_VOP2      VOP2_FMAC_F32, 136, V(13), 149                 ; v_fmac_f32_e32 v136, v13, v149
    V_VOP2      VOP2_FMAC_F32, 136, V(14), 150                 ; v_fmac_f32_e32 v136, v14, v150
    V_VOP2      VOP2_FMAC_F32, 136, V(15), 151                 ; v_fmac_f32_e32 v136, v15, v151
    V_VOP2      VOP2_FMAC_F32, 136, V(16), 152                 ; v_fmac_f32_e32 v136, v16, v152
    V_VOP2      VOP2_FMAC_F32, 136, V(17), 153                 ; v_fmac_f32_e32 v136, v17, v153
    V_VOP2      VOP2_FMAC_F32, 136, V(18), 154                 ; v_fmac_f32_e32 v136, v18, v154
    V_VOP2      VOP2_FMAC_F32, 136, V(19), 155                 ; v_fmac_f32_e32 v136, v19, v155
    V_VOP2      VOP2_FMAC_F32, 136, V(20), 156                 ; v_fmac_f32_e32 v136, v20, v156
    V_VOP2      VOP2_FMAC_F32, 136, V(21), 157                 ; v_fmac_f32_e32 v136, v21, v157
    V_VOP2      VOP2_FMAC_F32, 136, V(22), 158                 ; v_fmac_f32_e32 v136, v22, v158
    V_VOP2      VOP2_FMAC_F32, 136, V(23), 159                 ; v_fmac_f32_e32 v136, v23, v159
    V_VOP2      VOP2_FMAC_F32, 136, V(24), 160                 ; v_fmac_f32_e32 v136, v24, v160
    V_VOP2      VOP2_FMAC_F32, 136, V(25), 161                 ; v_fmac_f32_e32 v136, v25, v161
    V_VOP2      VOP2_FMAC_F32, 136, V(26), 162                 ; v_fmac_f32_e32 v136, v26, v162
    V_VOP2      VOP2_FMAC_F32, 136, V(27), 163                 ; v_fmac_f32_e32 v136, v27, v163
    V_VOP2      VOP2_FMAC_F32, 136, V(28), 164                 ; v_fmac_f32_e32 v136, v28, v164
    V_VOP2      VOP2_FMAC_F32, 136, V(29), 165                 ; v_fmac_f32_e32 v136, v29, v165
    V_VOP2      VOP2_FMAC_F32, 136, V(30), 166                 ; v_fmac_f32_e32 v136, v30, v166
    V_VOP2      VOP2_FMAC_F32, 136, V(31), 167                 ; v_fmac_f32_e32 v136, v31, v167
    V_VOP2      VOP2_FMAC_F32, 136, V(32), 168                 ; v_fmac_f32_e32 v136, v32, v168
    V_VOP2      VOP2_FMAC_F32, 136, V(33), 169                 ; v_fmac_f32_e32 v136, v33, v169
    V_VOP2      VOP2_FMAC_F32, 136, V(34), 170                 ; v_fmac_f32_e32 v136, v34, v170
    V_VOP2      VOP2_FMAC_F32, 136, V(35), 171                 ; v_fmac_f32_e32 v136, v35, v171
    V_VOP2      VOP2_FMAC_F32, 136, V(36), 172                 ; v_fmac_f32_e32 v136, v36, v172
    V_VOP2      VOP2_FMAC_F32, 136, V(37), 173                 ; v_fmac_f32_e32 v136, v37, v173
    V_VOP2      VOP2_FMAC_F32, 136, V(38), 174                 ; v_fmac_f32_e32 v136, v38, v174
    V_VOP2      VOP2_FMAC_F32, 136, V(39), 175                 ; v_fmac_f32_e32 v136, v39, v175
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x280            ; ds_read_b128 v[144:147], v143 offset:640
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x290            ; ds_read_b128 v[148:151], v143 offset:656
    DS_OP       DS_READ_B128, 152, 143, 0, 0, 0x2a0            ; ds_read_b128 v[152:155], v143 offset:672
    DS_OP       DS_READ_B128, 156, 143, 0, 0, 0x2b0            ; ds_read_b128 v[156:159], v143 offset:688
    DS_OP       DS_READ_B128, 160, 143, 0, 0, 0x2c0            ; ds_read_b128 v[160:163], v143 offset:704
    DS_OP       DS_READ_B128, 164, 143, 0, 0, 0x2d0            ; ds_read_b128 v[164:167], v143 offset:720
    DS_OP       DS_READ_B128, 168, 143, 0, 0, 0x2e0            ; ds_read_b128 v[168:171], v143 offset:736
    DS_OP       DS_READ_B128, 172, 143, 0, 0, 0x2f0            ; ds_read_b128 v[172:175], v143 offset:752
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 136, V(40), 144                 ; v_fmac_f32_e32 v136, v40, v144
    V_VOP2      VOP2_FMAC_F32, 136, V(41), 145                 ; v_fmac_f32_e32 v136, v41, v145
    V_VOP2      VOP2_FMAC_F32, 136, V(42), 146                 ; v_fmac_f32_e32 v136, v42, v146
    V_VOP2      VOP2_FMAC_F32, 136, V(43), 147                 ; v_fmac_f32_e32 v136, v43, v147
    V_VOP2      VOP2_FMAC_F32, 136, V(44), 148                 ; v_fmac_f32_e32 v136, v44, v148
    V_VOP2      VOP2_FMAC_F32, 136, V(45), 149                 ; v_fmac_f32_e32 v136, v45, v149
    V_VOP2      VOP2_FMAC_F32, 136, V(46), 150                 ; v_fmac_f32_e32 v136, v46, v150
    V_VOP2      VOP2_FMAC_F32, 136, V(47), 151                 ; v_fmac_f32_e32 v136, v47, v151
    V_VOP2      VOP2_FMAC_F32, 136, V(48), 152                 ; v_fmac_f32_e32 v136, v48, v152
    V_VOP2      VOP2_FMAC_F32, 136, V(49), 153                 ; v_fmac_f32_e32 v136, v49, v153
    V_VOP2      VOP2_FMAC_F32, 136, V(50), 154                 ; v_fmac_f32_e32 v136, v50, v154
    V_VOP2      VOP2_FMAC_F32, 136, V(51), 155                 ; v_fmac_f32_e32 v136, v51, v155
    V_VOP2      VOP2_FMAC_F32, 136, V(52), 156                 ; v_fmac_f32_e32 v136, v52, v156
    V_VOP2      VOP2_FMAC_F32, 136, V(53), 157                 ; v_fmac_f32_e32 v136, v53, v157
    V_VOP2      VOP2_FMAC_F32, 136, V(54), 158                 ; v_fmac_f32_e32 v136, v54, v158
    V_VOP2      VOP2_FMAC_F32, 136, V(55), 159                 ; v_fmac_f32_e32 v136, v55, v159
    V_VOP2      VOP2_FMAC_F32, 136, V(56), 160                 ; v_fmac_f32_e32 v136, v56, v160
    V_VOP2      VOP2_FMAC_F32, 136, V(57), 161                 ; v_fmac_f32_e32 v136, v57, v161
    V_VOP2      VOP2_FMAC_F32, 136, V(58), 162                 ; v_fmac_f32_e32 v136, v58, v162
    V_VOP2      VOP2_FMAC_F32, 136, V(59), 163                 ; v_fmac_f32_e32 v136, v59, v163
    V_VOP2      VOP2_FMAC_F32, 136, V(60), 164                 ; v_fmac_f32_e32 v136, v60, v164
    V_VOP2      VOP2_FMAC_F32, 136, V(61), 165                 ; v_fmac_f32_e32 v136, v61, v165
    V_VOP2      VOP2_FMAC_F32, 136, V(62), 166                 ; v_fmac_f32_e32 v136, v62, v166
    V_VOP2      VOP2_FMAC_F32, 136, V(63), 167                 ; v_fmac_f32_e32 v136, v63, v167
    V_VOP2      VOP2_FMAC_F32, 136, V(64), 168                 ; v_fmac_f32_e32 v136, v64, v168
    V_VOP2      VOP2_FMAC_F32, 136, V(65), 169                 ; v_fmac_f32_e32 v136, v65, v169
    V_VOP2      VOP2_FMAC_F32, 136, V(66), 170                 ; v_fmac_f32_e32 v136, v66, v170
    V_VOP2      VOP2_FMAC_F32, 136, V(67), 171                 ; v_fmac_f32_e32 v136, v67, v171
    V_VOP2      VOP2_FMAC_F32, 136, V(68), 172                 ; v_fmac_f32_e32 v136, v68, v172
    V_VOP2      VOP2_FMAC_F32, 136, V(69), 173                 ; v_fmac_f32_e32 v136, v69, v173
    V_VOP2      VOP2_FMAC_F32, 136, V(70), 174                 ; v_fmac_f32_e32 v136, v70, v174
    V_VOP2      VOP2_FMAC_F32, 136, V(71), 175                 ; v_fmac_f32_e32 v136, v71, v175
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x300            ; ds_read_b128 v[144:147], v143 offset:768
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x310            ; ds_read_b128 v[148:151], v143 offset:784
    DS_OP       DS_READ_B128, 152, 143, 0, 0, 0x320            ; ds_read_b128 v[152:155], v143 offset:800
    DS_OP       DS_READ_B128, 156, 143, 0, 0, 0x330            ; ds_read_b128 v[156:159], v143 offset:816
    DS_OP       DS_READ_B128, 160, 143, 0, 0, 0x340            ; ds_read_b128 v[160:163], v143 offset:832
    DS_OP       DS_READ_B128, 164, 143, 0, 0, 0x350            ; ds_read_b128 v[164:167], v143 offset:848
    DS_OP       DS_READ_B128, 168, 143, 0, 0, 0x360            ; ds_read_b128 v[168:171], v143 offset:864
    DS_OP       DS_READ_B128, 172, 143, 0, 0, 0x370            ; ds_read_b128 v[172:175], v143 offset:880
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 136, V(72), 144                 ; v_fmac_f32_e32 v136, v72, v144
    V_VOP2      VOP2_FMAC_F32, 136, V(73), 145                 ; v_fmac_f32_e32 v136, v73, v145
    V_VOP2      VOP2_FMAC_F32, 136, V(74), 146                 ; v_fmac_f32_e32 v136, v74, v146
    V_VOP2      VOP2_FMAC_F32, 136, V(75), 147                 ; v_fmac_f32_e32 v136, v75, v147
    V_VOP2      VOP2_FMAC_F32, 136, V(76), 148                 ; v_fmac_f32_e32 v136, v76, v148
    V_VOP2      VOP2_FMAC_F32, 136, V(77), 149                 ; v_fmac_f32_e32 v136, v77, v149
    V_VOP2      VOP2_FMAC_F32, 136, V(78), 150                 ; v_fmac_f32_e32 v136, v78, v150
    V_VOP2      VOP2_FMAC_F32, 136, V(79), 151                 ; v_fmac_f32_e32 v136, v79, v151
    V_VOP2      VOP2_FMAC_F32, 136, V(80), 152                 ; v_fmac_f32_e32 v136, v80, v152
    V_VOP2      VOP2_FMAC_F32, 136, V(81), 153                 ; v_fmac_f32_e32 v136, v81, v153
    V_VOP2      VOP2_FMAC_F32, 136, V(82), 154                 ; v_fmac_f32_e32 v136, v82, v154
    V_VOP2      VOP2_FMAC_F32, 136, V(83), 155                 ; v_fmac_f32_e32 v136, v83, v155
    V_VOP2      VOP2_FMAC_F32, 136, V(84), 156                 ; v_fmac_f32_e32 v136, v84, v156
    V_VOP2      VOP2_FMAC_F32, 136, V(85), 157                 ; v_fmac_f32_e32 v136, v85, v157
    V_VOP2      VOP2_FMAC_F32, 136, V(86), 158                 ; v_fmac_f32_e32 v136, v86, v158
    V_VOP2      VOP2_FMAC_F32, 136, V(87), 159                 ; v_fmac_f32_e32 v136, v87, v159
    V_VOP2      VOP2_FMAC_F32, 136, V(88), 160                 ; v_fmac_f32_e32 v136, v88, v160
    V_VOP2      VOP2_FMAC_F32, 136, V(89), 161                 ; v_fmac_f32_e32 v136, v89, v161
    V_VOP2      VOP2_FMAC_F32, 136, V(90), 162                 ; v_fmac_f32_e32 v136, v90, v162
    V_VOP2      VOP2_FMAC_F32, 136, V(91), 163                 ; v_fmac_f32_e32 v136, v91, v163
    V_VOP2      VOP2_FMAC_F32, 136, V(92), 164                 ; v_fmac_f32_e32 v136, v92, v164
    V_VOP2      VOP2_FMAC_F32, 136, V(93), 165                 ; v_fmac_f32_e32 v136, v93, v165
    V_VOP2      VOP2_FMAC_F32, 136, V(94), 166                 ; v_fmac_f32_e32 v136, v94, v166
    V_VOP2      VOP2_FMAC_F32, 136, V(95), 167                 ; v_fmac_f32_e32 v136, v95, v167
    V_VOP2      VOP2_FMAC_F32, 136, V(96), 168                 ; v_fmac_f32_e32 v136, v96, v168
    V_VOP2      VOP2_FMAC_F32, 136, V(97), 169                 ; v_fmac_f32_e32 v136, v97, v169
    V_VOP2      VOP2_FMAC_F32, 136, V(98), 170                 ; v_fmac_f32_e32 v136, v98, v170
    V_VOP2      VOP2_FMAC_F32, 136, V(99), 171                 ; v_fmac_f32_e32 v136, v99, v171
    V_VOP2      VOP2_FMAC_F32, 136, V(100), 172                ; v_fmac_f32_e32 v136, v100, v172
    V_VOP2      VOP2_FMAC_F32, 136, V(101), 173                ; v_fmac_f32_e32 v136, v101, v173
    V_VOP2      VOP2_FMAC_F32, 136, V(102), 174                ; v_fmac_f32_e32 v136, v102, v174
    V_VOP2      VOP2_FMAC_F32, 136, V(103), 175                ; v_fmac_f32_e32 v136, v103, v175
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x380            ; ds_read_b128 v[144:147], v143 offset:896
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x390            ; ds_read_b128 v[148:151], v143 offset:912
    DS_OP       DS_READ_B128, 152, 143, 0, 0, 0x3a0            ; ds_read_b128 v[152:155], v143 offset:928
    DS_OP       DS_READ_B128, 156, 143, 0, 0, 0x3b0            ; ds_read_b128 v[156:159], v143 offset:944
    DS_OP       DS_READ_B128, 160, 143, 0, 0, 0x3c0            ; ds_read_b128 v[160:163], v143 offset:960
    DS_OP       DS_READ_B128, 164, 143, 0, 0, 0x3d0            ; ds_read_b128 v[164:167], v143 offset:976
    DS_OP       DS_READ_B128, 168, 143, 0, 0, 0x3e0            ; ds_read_b128 v[168:171], v143 offset:992
    DS_OP       DS_READ_B128, 172, 143, 0, 0, 0x3f0            ; ds_read_b128 v[172:175], v143 offset:1008
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 136, V(104), 144                ; v_fmac_f32_e32 v136, v104, v144
    V_VOP2      VOP2_FMAC_F32, 136, V(105), 145                ; v_fmac_f32_e32 v136, v105, v145
    V_VOP2      VOP2_FMAC_F32, 136, V(106), 146                ; v_fmac_f32_e32 v136, v106, v146
    V_VOP2      VOP2_FMAC_F32, 136, V(107), 147                ; v_fmac_f32_e32 v136, v107, v147
    V_VOP2      VOP2_FMAC_F32, 136, V(108), 148                ; v_fmac_f32_e32 v136, v108, v148
    V_VOP2      VOP2_FMAC_F32, 136, V(109), 149                ; v_fmac_f32_e32 v136, v109, v149
    V_VOP2      VOP2_FMAC_F32, 136, V(110), 150                ; v_fmac_f32_e32 v136, v110, v150
    V_VOP2      VOP2_FMAC_F32, 136, V(111), 151                ; v_fmac_f32_e32 v136, v111, v151
    V_VOP2      VOP2_FMAC_F32, 136, V(112), 152                ; v_fmac_f32_e32 v136, v112, v152
    V_VOP2      VOP2_FMAC_F32, 136, V(113), 153                ; v_fmac_f32_e32 v136, v113, v153
    V_VOP2      VOP2_FMAC_F32, 136, V(114), 154                ; v_fmac_f32_e32 v136, v114, v154
    V_VOP2      VOP2_FMAC_F32, 136, V(115), 155                ; v_fmac_f32_e32 v136, v115, v155
    V_VOP2      VOP2_FMAC_F32, 136, V(116), 156                ; v_fmac_f32_e32 v136, v116, v156
    V_VOP2      VOP2_FMAC_F32, 136, V(117), 157                ; v_fmac_f32_e32 v136, v117, v157
    V_VOP2      VOP2_FMAC_F32, 136, V(118), 158                ; v_fmac_f32_e32 v136, v118, v158
    V_VOP2      VOP2_FMAC_F32, 136, V(119), 159                ; v_fmac_f32_e32 v136, v119, v159
    V_VOP2      VOP2_FMAC_F32, 136, V(120), 160                ; v_fmac_f32_e32 v136, v120, v160
    V_VOP2      VOP2_FMAC_F32, 136, V(121), 161                ; v_fmac_f32_e32 v136, v121, v161
    V_VOP2      VOP2_FMAC_F32, 136, V(122), 162                ; v_fmac_f32_e32 v136, v122, v162
    V_VOP2      VOP2_FMAC_F32, 136, V(123), 163                ; v_fmac_f32_e32 v136, v123, v163
    V_VOP2      VOP2_FMAC_F32, 136, V(124), 164                ; v_fmac_f32_e32 v136, v124, v164
    V_VOP2      VOP2_FMAC_F32, 136, V(125), 165                ; v_fmac_f32_e32 v136, v125, v165
    V_VOP2      VOP2_FMAC_F32, 136, V(126), 166                ; v_fmac_f32_e32 v136, v126, v166
    V_VOP2      VOP2_FMAC_F32, 136, V(127), 167                ; v_fmac_f32_e32 v136, v127, v167
    V_VOP2      VOP2_FMAC_F32, 136, V(128), 168                ; v_fmac_f32_e32 v136, v128, v168
    V_VOP2      VOP2_FMAC_F32, 136, V(129), 169                ; v_fmac_f32_e32 v136, v129, v169
    V_VOP2      VOP2_FMAC_F32, 136, V(130), 170                ; v_fmac_f32_e32 v136, v130, v170
    V_VOP2      VOP2_FMAC_F32, 136, V(131), 171                ; v_fmac_f32_e32 v136, v131, v171
    V_VOP2      VOP2_FMAC_F32, 136, V(132), 172                ; v_fmac_f32_e32 v136, v132, v172
    V_VOP2      VOP2_FMAC_F32, 136, V(133), 173                ; v_fmac_f32_e32 v136, v133, v173
    V_VOP2      VOP2_FMAC_F32, 136, V(134), 174                ; v_fmac_f32_e32 v136, v134, v174
    V_VOP2      VOP2_FMAC_F32, 136, V(135), 175                ; v_fmac_f32_e32 v136, v135, v175
    V_VOP2      VOP2_SUB_F32, 139, V(5), 136                   ; v_sub_f32_e32 v139, v5, v136
    V_VOP2      VOP2_MUL_F32, 139, V(139), 142                 ; v_mul_f32_e32 v139, v139, v142
    V_VOP1      VOP1_MOV_B32, 137, IK(0)                       ; v_mov_b32_e32 v137, 0
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x200            ; ds_read_b128 v[144:147], v143 offset:512
    DS_OP       DS_READ_B128, 176, 143, 0, 0, 0x0              ; ds_read_b128 v[176:179], v143
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x210            ; ds_read_b128 v[148:151], v143 offset:528
    DS_OP       DS_READ_B128, 180, 143, 0, 0, 0x10             ; ds_read_b128 v[180:183], v143 offset:16
    DS_OP       DS_READ_B128, 152, 143, 0, 0, 0x220            ; ds_read_b128 v[152:155], v143 offset:544
    DS_OP       DS_READ_B128, 184, 143, 0, 0, 0x20             ; ds_read_b128 v[184:187], v143 offset:32
    DS_OP       DS_READ_B128, 156, 143, 0, 0, 0x230            ; ds_read_b128 v[156:159], v143 offset:560
    DS_OP       DS_READ_B128, 188, 143, 0, 0, 0x30             ; ds_read_b128 v[188:191], v143 offset:48
    DS_OP       DS_READ_B128, 160, 143, 0, 0, 0x240            ; ds_read_b128 v[160:163], v143 offset:576
    DS_OP       DS_READ_B128, 192, 143, 0, 0, 0x40             ; ds_read_b128 v[192:195], v143 offset:64
    DS_OP       DS_READ_B128, 164, 143, 0, 0, 0x250            ; ds_read_b128 v[164:167], v143 offset:592
    DS_OP       DS_READ_B128, 196, 143, 0, 0, 0x50             ; ds_read_b128 v[196:199], v143 offset:80
    DS_OP       DS_READ_B128, 168, 143, 0, 0, 0x260            ; ds_read_b128 v[168:171], v143 offset:608
    DS_OP       DS_READ_B128, 200, 143, 0, 0, 0x60             ; ds_read_b128 v[200:203], v143 offset:96
    DS_OP       DS_READ_B128, 172, 143, 0, 0, 0x270            ; ds_read_b128 v[172:175], v143 offset:624
    DS_OP       DS_READ_B128, 204, 143, 0, 0, 0x70             ; ds_read_b128 v[204:207], v143 offset:112
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 8, V(144), 139                  ; v_fmac_f32_e32 v8, v144, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(8), 176                  ; v_fmac_f32_e32 v137, v8, v176
    V_VOP2      VOP2_FMAC_F32, 9, V(145), 139                  ; v_fmac_f32_e32 v9, v145, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(9), 177                  ; v_fmac_f32_e32 v137, v9, v177
    V_VOP2      VOP2_FMAC_F32, 10, V(146), 139                 ; v_fmac_f32_e32 v10, v146, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(10), 178                 ; v_fmac_f32_e32 v137, v10, v178
    V_VOP2      VOP2_FMAC_F32, 11, V(147), 139                 ; v_fmac_f32_e32 v11, v147, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(11), 179                 ; v_fmac_f32_e32 v137, v11, v179
    V_VOP2      VOP2_FMAC_F32, 12, V(148), 139                 ; v_fmac_f32_e32 v12, v148, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(12), 180                 ; v_fmac_f32_e32 v137, v12, v180
    V_VOP2      VOP2_FMAC_F32, 13, V(149), 139                 ; v_fmac_f32_e32 v13, v149, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(13), 181                 ; v_fmac_f32_e32 v137, v13, v181
    V_VOP2      VOP2_FMAC_F32, 14, V(150), 139                 ; v_fmac_f32_e32 v14, v150, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(14), 182                 ; v_fmac_f32_e32 v137, v14, v182
    V_VOP2      VOP2_FMAC_F32, 15, V(151), 139                 ; v_fmac_f32_e32 v15, v151, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(15), 183                 ; v_fmac_f32_e32 v137, v15, v183
    V_VOP2      VOP2_FMAC_F32, 16, V(152), 139                 ; v_fmac_f32_e32 v16, v152, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(16), 184                 ; v_fmac_f32_e32 v137, v16, v184
    V_VOP2      VOP2_FMAC_F32, 17, V(153), 139                 ; v_fmac_f32_e32 v17, v153, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(17), 185                 ; v_fmac_f32_e32 v137, v17, v185
    V_VOP2      VOP2_FMAC_F32, 18, V(154), 139                 ; v_fmac_f32_e32 v18, v154, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(18), 186                 ; v_fmac_f32_e32 v137, v18, v186
    V_VOP2      VOP2_FMAC_F32, 19, V(155), 139                 ; v_fmac_f32_e32 v19, v155, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(19), 187                 ; v_fmac_f32_e32 v137, v19, v187
    V_VOP2      VOP2_FMAC_F32, 20, V(156), 139                 ; v_fmac_f32_e32 v20, v156, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(20), 188                 ; v_fmac_f32_e32 v137, v20, v188
    V_VOP2      VOP2_FMAC_F32, 21, V(157), 139                 ; v_fmac_f32_e32 v21, v157, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(21), 189                 ; v_fmac_f32_e32 v137, v21, v189
    V_VOP2      VOP2_FMAC_F32, 22, V(158), 139                 ; v_fmac_f32_e32 v22, v158, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(22), 190                 ; v_fmac_f32_e32 v137, v22, v190
    V_VOP2      VOP2_FMAC_F32, 23, V(159), 139                 ; v_fmac_f32_e32 v23, v159, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(23), 191                 ; v_fmac_f32_e32 v137, v23, v191
    V_VOP2      VOP2_FMAC_F32, 24, V(160), 139                 ; v_fmac_f32_e32 v24, v160, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(24), 192                 ; v_fmac_f32_e32 v137, v24, v192
    V_VOP2      VOP2_FMAC_F32, 25, V(161), 139                 ; v_fmac_f32_e32 v25, v161, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(25), 193                 ; v_fmac_f32_e32 v137, v25, v193
    V_VOP2      VOP2_FMAC_F32, 26, V(162), 139                 ; v_fmac_f32_e32 v26, v162, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(26), 194                 ; v_fmac_f32_e32 v137, v26, v194
    V_VOP2      VOP2_FMAC_F32, 27, V(163), 139                 ; v_fmac_f32_e32 v27, v163, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(27), 195                 ; v_fmac_f32_e32 v137, v27, v195
    V_VOP2      VOP2_FMAC_F32, 28, V(164), 139                 ; v_fmac_f32_e32 v28, v164, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(28), 196                 ; v_fmac_f32_e32 v137, v28, v196
    V_VOP2      VOP2_FMAC_F32, 29, V(165), 139                 ; v_fmac_f32_e32 v29, v165, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(29), 197                 ; v_fmac_f32_e32 v137, v29, v197
    V_VOP2      VOP2_FMAC_F32, 30, V(166), 139                 ; v_fmac_f32_e32 v30, v166, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(30), 198                 ; v_fmac_f32_e32 v137, v30, v198
    V_VOP2      VOP2_FMAC_F32, 31, V(167), 139                 ; v_fmac_f32_e32 v31, v167, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(31), 199                 ; v_fmac_f32_e32 v137, v31, v199
    V_VOP2      VOP2_FMAC_F32, 32, V(168), 139                 ; v_fmac_f32_e32 v32, v168, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(32), 200                 ; v_fmac_f32_e32 v137, v32, v200
    V_VOP2      VOP2_FMAC_F32, 33, V(169), 139                 ; v_fmac_f32_e32 v33, v169, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(33), 201                 ; v_fmac_f32_e32 v137, v33, v201
    V_VOP2      VOP2_FMAC_F32, 34, V(170), 139                 ; v_fmac_f32_e32 v34, v170, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(34), 202                 ; v_fmac_f32_e32 v137, v34, v202
    V_VOP2      VOP2_FMAC_F32, 35, V(171), 139                 ; v_fmac_f32_e32 v35, v171, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(35), 203                 ; v_fmac_f32_e32 v137, v35, v203
    V_VOP2      VOP2_FMAC_F32, 36, V(172), 139                 ; v_fmac_f32_e32 v36, v172, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(36), 204                 ; v_fmac_f32_e32 v137, v36, v204
    V_VOP2      VOP2_FMAC_F32, 37, V(173), 139                 ; v_fmac_f32_e32 v37, v173, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(37), 205                 ; v_fmac_f32_e32 v137, v37, v205
    V_VOP2      VOP2_FMAC_F32, 38, V(174), 139                 ; v_fmac_f32_e32 v38, v174, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(38), 206                 ; v_fmac_f32_e32 v137, v38, v206
    V_VOP2      VOP2_FMAC_F32, 39, V(175), 139                 ; v_fmac_f32_e32 v39, v175, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(39), 207                 ; v_fmac_f32_e32 v137, v39, v207
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x280            ; ds_read_b128 v[144:147], v143 offset:640
    DS_OP       DS_READ_B128, 176, 143, 0, 0, 0x80             ; ds_read_b128 v[176:179], v143 offset:128
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x290            ; ds_read_b128 v[148:151], v143 offset:656
    DS_OP       DS_READ_B128, 180, 143, 0, 0, 0x90             ; ds_read_b128 v[180:183], v143 offset:144
    DS_OP       DS_READ_B128, 152, 143, 0, 0, 0x2a0            ; ds_read_b128 v[152:155], v143 offset:672
    DS_OP       DS_READ_B128, 184, 143, 0, 0, 0xa0             ; ds_read_b128 v[184:187], v143 offset:160
    DS_OP       DS_READ_B128, 156, 143, 0, 0, 0x2b0            ; ds_read_b128 v[156:159], v143 offset:688
    DS_OP       DS_READ_B128, 188, 143, 0, 0, 0xb0             ; ds_read_b128 v[188:191], v143 offset:176
    DS_OP       DS_READ_B128, 160, 143, 0, 0, 0x2c0            ; ds_read_b128 v[160:163], v143 offset:704
    DS_OP       DS_READ_B128, 192, 143, 0, 0, 0xc0             ; ds_read_b128 v[192:195], v143 offset:192
    DS_OP       DS_READ_B128, 164, 143, 0, 0, 0x2d0            ; ds_read_b128 v[164:167], v143 offset:720
    DS_OP       DS_READ_B128, 196, 143, 0, 0, 0xd0             ; ds_read_b128 v[196:199], v143 offset:208
    DS_OP       DS_READ_B128, 168, 143, 0, 0, 0x2e0            ; ds_read_b128 v[168:171], v143 offset:736
    DS_OP       DS_READ_B128, 200, 143, 0, 0, 0xe0             ; ds_read_b128 v[200:203], v143 offset:224
    DS_OP       DS_READ_B128, 172, 143, 0, 0, 0x2f0            ; ds_read_b128 v[172:175], v143 offset:752
    DS_OP       DS_READ_B128, 204, 143, 0, 0, 0xf0             ; ds_read_b128 v[204:207], v143 offset:240
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 40, V(144), 139                 ; v_fmac_f32_e32 v40, v144, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(40), 176                 ; v_fmac_f32_e32 v137, v40, v176
    V_VOP2      VOP2_FMAC_F32, 41, V(145), 139                 ; v_fmac_f32_e32 v41, v145, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(41), 177                 ; v_fmac_f32_e32 v137, v41, v177
    V_VOP2      VOP2_FMAC_F32, 42, V(146), 139                 ; v_fmac_f32_e32 v42, v146, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(42), 178                 ; v_fmac_f32_e32 v137, v42, v178
    V_VOP2      VOP2_FMAC_F32, 43, V(147), 139                 ; v_fmac_f32_e32 v43, v147, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(43), 179                 ; v_fmac_f32_e32 v137, v43, v179
    V_VOP2      VOP2_FMAC_F32, 44, V(148), 139                 ; v_fmac_f32_e32 v44, v148, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(44), 180                 ; v_fmac_f32_e32 v137, v44, v180
    V_VOP2      VOP2_FMAC_F32, 45, V(149), 139                 ; v_fmac_f32_e32 v45, v149, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(45), 181                 ; v_fmac_f32_e32 v137, v45, v181
    V_VOP2      VOP2_FMAC_F32, 46, V(150), 139                 ; v_fmac_f32_e32 v46, v150, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(46), 182                 ; v_fmac_f32_e32 v137, v46, v182
    V_VOP2      VOP2_FMAC_F32, 47, V(151), 139                 ; v_fmac_f32_e32 v47, v151, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(47), 183                 ; v_fmac_f32_e32 v137, v47, v183
    V_VOP2      VOP2_FMAC_F32, 48, V(152), 139                 ; v_fmac_f32_e32 v48, v152, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(48), 184                 ; v_fmac_f32_e32 v137, v48, v184
    V_VOP2      VOP2_FMAC_F32, 49, V(153), 139                 ; v_fmac_f32_e32 v49, v153, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(49), 185                 ; v_fmac_f32_e32 v137, v49, v185
    V_VOP2      VOP2_FMAC_F32, 50, V(154), 139                 ; v_fmac_f32_e32 v50, v154, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(50), 186                 ; v_fmac_f32_e32 v137, v50, v186
    V_VOP2      VOP2_FMAC_F32, 51, V(155), 139                 ; v_fmac_f32_e32 v51, v155, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(51), 187                 ; v_fmac_f32_e32 v137, v51, v187
    V_VOP2      VOP2_FMAC_F32, 52, V(156), 139                 ; v_fmac_f32_e32 v52, v156, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(52), 188                 ; v_fmac_f32_e32 v137, v52, v188
    V_VOP2      VOP2_FMAC_F32, 53, V(157), 139                 ; v_fmac_f32_e32 v53, v157, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(53), 189                 ; v_fmac_f32_e32 v137, v53, v189
    V_VOP2      VOP2_FMAC_F32, 54, V(158), 139                 ; v_fmac_f32_e32 v54, v158, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(54), 190                 ; v_fmac_f32_e32 v137, v54, v190
    V_VOP2      VOP2_FMAC_F32, 55, V(159), 139                 ; v_fmac_f32_e32 v55, v159, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(55), 191                 ; v_fmac_f32_e32 v137, v55, v191
    V_VOP2      VOP2_FMAC_F32, 56, V(160), 139                 ; v_fmac_f32_e32 v56, v160, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(56), 192                 ; v_fmac_f32_e32 v137, v56, v192
    V_VOP2      VOP2_FMAC_F32, 57, V(161), 139                 ; v_fmac_f32_e32 v57, v161, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(57), 193                 ; v_fmac_f32_e32 v137, v57, v193
    V_VOP2      VOP2_FMAC_F32, 58, V(162), 139                 ; v_fmac_f32_e32 v58, v162, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(58), 194                 ; v_fmac_f32_e32 v137, v58, v194
    V_VOP2      VOP2_FMAC_F32, 59, V(163), 139                 ; v_fmac_f32_e32 v59, v163, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(59), 195                 ; v_fmac_f32_e32 v137, v59, v195
    V_VOP2      VOP2_FMAC_F32, 60, V(164), 139                 ; v_fmac_f32_e32 v60, v164, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(60), 196                 ; v_fmac_f32_e32 v137, v60, v196
    V_VOP2      VOP2_FMAC_F32, 61, V(165), 139                 ; v_fmac_f32_e32 v61, v165, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(61), 197                 ; v_fmac_f32_e32 v137, v61, v197
    V_VOP2      VOP2_FMAC_F32, 62, V(166), 139                 ; v_fmac_f32_e32 v62, v166, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(62), 198                 ; v_fmac_f32_e32 v137, v62, v198
    V_VOP2      VOP2_FMAC_F32, 63, V(167), 139                 ; v_fmac_f32_e32 v63, v167, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(63), 199                 ; v_fmac_f32_e32 v137, v63, v199
    V_VOP2      VOP2_FMAC_F32, 64, V(168), 139                 ; v_fmac_f32_e32 v64, v168, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(64), 200                 ; v_fmac_f32_e32 v137, v64, v200
    V_VOP2      VOP2_FMAC_F32, 65, V(169), 139                 ; v_fmac_f32_e32 v65, v169, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(65), 201                 ; v_fmac_f32_e32 v137, v65, v201
    V_VOP2      VOP2_FMAC_F32, 66, V(170), 139                 ; v_fmac_f32_e32 v66, v170, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(66), 202                 ; v_fmac_f32_e32 v137, v66, v202
    V_VOP2      VOP2_FMAC_F32, 67, V(171), 139                 ; v_fmac_f32_e32 v67, v171, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(67), 203                 ; v_fmac_f32_e32 v137, v67, v203
    V_VOP2      VOP2_FMAC_F32, 68, V(172), 139                 ; v_fmac_f32_e32 v68, v172, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(68), 204                 ; v_fmac_f32_e32 v137, v68, v204
    V_VOP2      VOP2_FMAC_F32, 69, V(173), 139                 ; v_fmac_f32_e32 v69, v173, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(69), 205                 ; v_fmac_f32_e32 v137, v69, v205
    V_VOP2      VOP2_FMAC_F32, 70, V(174), 139                 ; v_fmac_f32_e32 v70, v174, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(70), 206                 ; v_fmac_f32_e32 v137, v70, v206
    V_VOP2      VOP2_FMAC_F32, 71, V(175), 139                 ; v_fmac_f32_e32 v71, v175, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(71), 207                 ; v_fmac_f32_e32 v137, v71, v207
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x300            ; ds_read_b128 v[144:147], v143 offset:768
    DS_OP       DS_READ_B128, 176, 143, 0, 0, 0x100            ; ds_read_b128 v[176:179], v143 offset:256
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x310            ; ds_read_b128 v[148:151], v143 offset:784
    DS_OP       DS_READ_B128, 180, 143, 0, 0, 0x110            ; ds_read_b128 v[180:183], v143 offset:272
    DS_OP       DS_READ_B128, 152, 143, 0, 0, 0x320            ; ds_read_b128 v[152:155], v143 offset:800
    DS_OP       DS_READ_B128, 184, 143, 0, 0, 0x120            ; ds_read_b128 v[184:187], v143 offset:288
    DS_OP       DS_READ_B128, 156, 143, 0, 0, 0x330            ; ds_read_b128 v[156:159], v143 offset:816
    DS_OP       DS_READ_B128, 188, 143, 0, 0, 0x130            ; ds_read_b128 v[188:191], v143 offset:304
    DS_OP       DS_READ_B128, 160, 143, 0, 0, 0x340            ; ds_read_b128 v[160:163], v143 offset:832
    DS_OP       DS_READ_B128, 192, 143, 0, 0, 0x140            ; ds_read_b128 v[192:195], v143 offset:320
    DS_OP       DS_READ_B128, 164, 143, 0, 0, 0x350            ; ds_read_b128 v[164:167], v143 offset:848
    DS_OP       DS_READ_B128, 196, 143, 0, 0, 0x150            ; ds_read_b128 v[196:199], v143 offset:336
    DS_OP       DS_READ_B128, 168, 143, 0, 0, 0x360            ; ds_read_b128 v[168:171], v143 offset:864
    DS_OP       DS_READ_B128, 200, 143, 0, 0, 0x160            ; ds_read_b128 v[200:203], v143 offset:352
    DS_OP       DS_READ_B128, 172, 143, 0, 0, 0x370            ; ds_read_b128 v[172:175], v143 offset:880
    DS_OP       DS_READ_B128, 204, 143, 0, 0, 0x170            ; ds_read_b128 v[204:207], v143 offset:368
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 72, V(144), 139                 ; v_fmac_f32_e32 v72, v144, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(72), 176                 ; v_fmac_f32_e32 v137, v72, v176
    V_VOP2      VOP2_FMAC_F32, 73, V(145), 139                 ; v_fmac_f32_e32 v73, v145, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(73), 177                 ; v_fmac_f32_e32 v137, v73, v177
    V_VOP2      VOP2_FMAC_F32, 74, V(146), 139                 ; v_fmac_f32_e32 v74, v146, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(74), 178                 ; v_fmac_f32_e32 v137, v74, v178
    V_VOP2      VOP2_FMAC_F32, 75, V(147), 139                 ; v_fmac_f32_e32 v75, v147, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(75), 179                 ; v_fmac_f32_e32 v137, v75, v179
    V_VOP2      VOP2_FMAC_F32, 76, V(148), 139                 ; v_fmac_f32_e32 v76, v148, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(76), 180                 ; v_fmac_f32_e32 v137, v76, v180
    V_VOP2      VOP2_FMAC_F32, 77, V(149), 139                 ; v_fmac_f32_e32 v77, v149, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(77), 181                 ; v_fmac_f32_e32 v137, v77, v181
    V_VOP2      VOP2_FMAC_F32, 78, V(150), 139                 ; v_fmac_f32_e32 v78, v150, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(78), 182                 ; v_fmac_f32_e32 v137, v78, v182
    V_VOP2      VOP2_FMAC_F32, 79, V(151), 139                 ; v_fmac_f32_e32 v79, v151, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(79), 183                 ; v_fmac_f32_e32 v137, v79, v183
    V_VOP2      VOP2_FMAC_F32, 80, V(152), 139                 ; v_fmac_f32_e32 v80, v152, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(80), 184                 ; v_fmac_f32_e32 v137, v80, v184
    V_VOP2      VOP2_FMAC_F32, 81, V(153), 139                 ; v_fmac_f32_e32 v81, v153, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(81), 185                 ; v_fmac_f32_e32 v137, v81, v185
    V_VOP2      VOP2_FMAC_F32, 82, V(154), 139                 ; v_fmac_f32_e32 v82, v154, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(82), 186                 ; v_fmac_f32_e32 v137, v82, v186
    V_VOP2      VOP2_FMAC_F32, 83, V(155), 139                 ; v_fmac_f32_e32 v83, v155, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(83), 187                 ; v_fmac_f32_e32 v137, v83, v187
    V_VOP2      VOP2_FMAC_F32, 84, V(156), 139                 ; v_fmac_f32_e32 v84, v156, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(84), 188                 ; v_fmac_f32_e32 v137, v84, v188
    V_VOP2      VOP2_FMAC_F32, 85, V(157), 139                 ; v_fmac_f32_e32 v85, v157, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(85), 189                 ; v_fmac_f32_e32 v137, v85, v189
    V_VOP2      VOP2_FMAC_F32, 86, V(158), 139                 ; v_fmac_f32_e32 v86, v158, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(86), 190                 ; v_fmac_f32_e32 v137, v86, v190
    V_VOP2      VOP2_FMAC_F32, 87, V(159), 139                 ; v_fmac_f32_e32 v87, v159, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(87), 191                 ; v_fmac_f32_e32 v137, v87, v191
    V_VOP2      VOP2_FMAC_F32, 88, V(160), 139                 ; v_fmac_f32_e32 v88, v160, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(88), 192                 ; v_fmac_f32_e32 v137, v88, v192
    V_VOP2      VOP2_FMAC_F32, 89, V(161), 139                 ; v_fmac_f32_e32 v89, v161, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(89), 193                 ; v_fmac_f32_e32 v137, v89, v193
    V_VOP2      VOP2_FMAC_F32, 90, V(162), 139                 ; v_fmac_f32_e32 v90, v162, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(90), 194                 ; v_fmac_f32_e32 v137, v90, v194
    V_VOP2      VOP2_FMAC_F32, 91, V(163), 139                 ; v_fmac_f32_e32 v91, v163, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(91), 195                 ; v_fmac_f32_e32 v137, v91, v195
    V_VOP2      VOP2_FMAC_F32, 92, V(164), 139                 ; v_fmac_f32_e32 v92, v164, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(92), 196                 ; v_fmac_f32_e32 v137, v92, v196
    V_VOP2      VOP2_FMAC_F32, 93, V(165), 139                 ; v_fmac_f32_e32 v93, v165, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(93), 197                 ; v_fmac_f32_e32 v137, v93, v197
    V_VOP2      VOP2_FMAC_F32, 94, V(166), 139                 ; v_fmac_f32_e32 v94, v166, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(94), 198                 ; v_fmac_f32_e32 v137, v94, v198
    V_VOP2      VOP2_FMAC_F32, 95, V(167), 139                 ; v_fmac_f32_e32 v95, v167, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(95), 199                 ; v_fmac_f32_e32 v137, v95, v199
    V_VOP2      VOP2_FMAC_F32, 96, V(168), 139                 ; v_fmac_f32_e32 v96, v168, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(96), 200                 ; v_fmac_f32_e32 v137, v96, v200
    V_VOP2      VOP2_FMAC_F32, 97, V(169), 139                 ; v_fmac_f32_e32 v97, v169, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(97), 201                 ; v_fmac_f32_e32 v137, v97, v201
    V_VOP2      VOP2_FMAC_F32, 98, V(170), 139                 ; v_fmac_f32_e32 v98, v170, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(98), 202                 ; v_fmac_f32_e32 v137, v98, v202
    V_VOP2      VOP2_FMAC_F32, 99, V(171), 139                 ; v_fmac_f32_e32 v99, v171, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(99), 203                 ; v_fmac_f32_e32 v137, v99, v203
    V_VOP2      VOP2_FMAC_F32, 100, V(172), 139                ; v_fmac_f32_e32 v100, v172, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(100), 204                ; v_fmac_f32_e32 v137, v100, v204
    V_VOP2      VOP2_FMAC_F32, 101, V(173), 139                ; v_fmac_f32_e32 v101, v173, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(101), 205                ; v_fmac_f32_e32 v137, v101, v205
    V_VOP2      VOP2_FMAC_F32, 102, V(174), 139                ; v_fmac_f32_e32 v102, v174, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(102), 206                ; v_fmac_f32_e32 v137, v102, v206
    V_VOP2      VOP2_FMAC_F32, 103, V(175), 139                ; v_fmac_f32_e32 v103, v175, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(103), 207                ; v_fmac_f32_e32 v137, v103, v207
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x380            ; ds_read_b128 v[144:147], v143 offset:896
    DS_OP       DS_READ_B128, 176, 143, 0, 0, 0x180            ; ds_read_b128 v[176:179], v143 offset:384
    DS_OP       DS_READ_B128, 148, 143, 0, 0, 0x390            ; ds_read_b128 v[148:151], v143 offset:912
    DS_OP       DS_READ_B128, 180, 143, 0, 0, 0x190            ; ds_read_b128 v[180:183], v143 offset:400
    DS_OP       DS_READ_B128, 152, 143, 0, 0, 0x3a0            ; ds_read_b128 v[152:155], v143 offset:928
    DS_OP       DS_READ_B128, 184, 143, 0, 0, 0x1a0            ; ds_read_b128 v[184:187], v143 offset:416
    DS_OP       DS_READ_B128, 156, 143, 0, 0, 0x3b0            ; ds_read_b128 v[156:159], v143 offset:944
    DS_OP       DS_READ_B128, 188, 143, 0, 0, 0x1b0            ; ds_read_b128 v[188:191], v143 offset:432
    DS_OP       DS_READ_B128, 160, 143, 0, 0, 0x3c0            ; ds_read_b128 v[160:163], v143 offset:960
    DS_OP       DS_READ_B128, 192, 143, 0, 0, 0x1c0            ; ds_read_b128 v[192:195], v143 offset:448
    DS_OP       DS_READ_B128, 164, 143, 0, 0, 0x3d0            ; ds_read_b128 v[164:167], v143 offset:976
    DS_OP       DS_READ_B128, 196, 143, 0, 0, 0x1d0            ; ds_read_b128 v[196:199], v143 offset:464
    DS_OP       DS_READ_B128, 168, 143, 0, 0, 0x3e0            ; ds_read_b128 v[168:171], v143 offset:992
    DS_OP       DS_READ_B128, 200, 143, 0, 0, 0x1e0            ; ds_read_b128 v[200:203], v143 offset:480
    DS_OP       DS_READ_B128, 172, 143, 0, 0, 0x3f0            ; ds_read_b128 v[172:175], v143 offset:1008
    DS_OP       DS_READ_B128, 204, 143, 0, 0, 0x1f0            ; ds_read_b128 v[204:207], v143 offset:496
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 104, V(144), 139                ; v_fmac_f32_e32 v104, v144, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(104), 176                ; v_fmac_f32_e32 v137, v104, v176
    V_VOP2      VOP2_FMAC_F32, 105, V(145), 139                ; v_fmac_f32_e32 v105, v145, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(105), 177                ; v_fmac_f32_e32 v137, v105, v177
    V_VOP2      VOP2_FMAC_F32, 106, V(146), 139                ; v_fmac_f32_e32 v106, v146, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(106), 178                ; v_fmac_f32_e32 v137, v106, v178
    V_VOP2      VOP2_FMAC_F32, 107, V(147), 139                ; v_fmac_f32_e32 v107, v147, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(107), 179                ; v_fmac_f32_e32 v137, v107, v179
    V_VOP2      VOP2_FMAC_F32, 108, V(148), 139                ; v_fmac_f32_e32 v108, v148, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(108), 180                ; v_fmac_f32_e32 v137, v108, v180
    V_VOP2      VOP2_FMAC_F32, 109, V(149), 139                ; v_fmac_f32_e32 v109, v149, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(109), 181                ; v_fmac_f32_e32 v137, v109, v181
    V_VOP2      VOP2_FMAC_F32, 110, V(150), 139                ; v_fmac_f32_e32 v110, v150, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(110), 182                ; v_fmac_f32_e32 v137, v110, v182
    V_VOP2      VOP2_FMAC_F32, 111, V(151), 139                ; v_fmac_f32_e32 v111, v151, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(111), 183                ; v_fmac_f32_e32 v137, v111, v183
    V_VOP2      VOP2_FMAC_F32, 112, V(152), 139                ; v_fmac_f32_e32 v112, v152, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(112), 184                ; v_fmac_f32_e32 v137, v112, v184
    V_VOP2      VOP2_FMAC_F32, 113, V(153), 139                ; v_fmac_f32_e32 v113, v153, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(113), 185                ; v_fmac_f32_e32 v137, v113, v185
    V_VOP2      VOP2_FMAC_F32, 114, V(154), 139                ; v_fmac_f32_e32 v114, v154, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(114), 186                ; v_fmac_f32_e32 v137, v114, v186
    V_VOP2      VOP2_FMAC_F32, 115, V(155), 139                ; v_fmac_f32_e32 v115, v155, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(115), 187                ; v_fmac_f32_e32 v137, v115, v187
    V_VOP2      VOP2_FMAC_F32, 116, V(156), 139                ; v_fmac_f32_e32 v116, v156, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(116), 188                ; v_fmac_f32_e32 v137, v116, v188
    V_VOP2      VOP2_FMAC_F32, 117, V(157), 139                ; v_fmac_f32_e32 v117, v157, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(117), 189                ; v_fmac_f32_e32 v137, v117, v189
    V_VOP2      VOP2_FMAC_F32, 118, V(158), 139                ; v_fmac_f32_e32 v118, v158, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(118), 190                ; v_fmac_f32_e32 v137, v118, v190
    V_VOP2      VOP2_FMAC_F32, 119, V(159), 139                ; v_fmac_f32_e32 v119, v159, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(119), 191                ; v_fmac_f32_e32 v137, v119, v191
    V_VOP2      VOP2_FMAC_F32, 120, V(160), 139                ; v_fmac_f32_e32 v120, v160, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(120), 192                ; v_fmac_f32_e32 v137, v120, v192
    V_VOP2      VOP2_FMAC_F32, 121, V(161), 139                ; v_fmac_f32_e32 v121, v161, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(121), 193                ; v_fmac_f32_e32 v137, v121, v193
    V_VOP2      VOP2_FMAC_F32, 122, V(162), 139                ; v_fmac_f32_e32 v122, v162, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(122), 194                ; v_fmac_f32_e32 v137, v122, v194
    V_VOP2      VOP2_FMAC_F32, 123, V(163), 139                ; v_fmac_f32_e32 v123, v163, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(123), 195                ; v_fmac_f32_e32 v137, v123, v195
    V_VOP2      VOP2_FMAC_F32, 124, V(164), 139                ; v_fmac_f32_e32 v124, v164, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(124), 196                ; v_fmac_f32_e32 v137, v124, v196
    V_VOP2      VOP2_FMAC_F32, 125, V(165), 139                ; v_fmac_f32_e32 v125, v165, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(125), 197                ; v_fmac_f32_e32 v137, v125, v197
    V_VOP2      VOP2_FMAC_F32, 126, V(166), 139                ; v_fmac_f32_e32 v126, v166, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(126), 198                ; v_fmac_f32_e32 v137, v126, v198
    V_VOP2      VOP2_FMAC_F32, 127, V(167), 139                ; v_fmac_f32_e32 v127, v167, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(127), 199                ; v_fmac_f32_e32 v137, v127, v199
    V_VOP2      VOP2_FMAC_F32, 128, V(168), 139                ; v_fmac_f32_e32 v128, v168, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(128), 200                ; v_fmac_f32_e32 v137, v128, v200
    V_VOP2      VOP2_FMAC_F32, 129, V(169), 139                ; v_fmac_f32_e32 v129, v169, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(129), 201                ; v_fmac_f32_e32 v137, v129, v201
    V_VOP2      VOP2_FMAC_F32, 130, V(170), 139                ; v_fmac_f32_e32 v130, v170, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(130), 202                ; v_fmac_f32_e32 v137, v130, v202
    V_VOP2      VOP2_FMAC_F32, 131, V(171), 139                ; v_fmac_f32_e32 v131, v171, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(131), 203                ; v_fmac_f32_e32 v137, v131, v203
    V_VOP2      VOP2_FMAC_F32, 132, V(172), 139                ; v_fmac_f32_e32 v132, v172, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(132), 204                ; v_fmac_f32_e32 v137, v132, v204
    V_VOP2      VOP2_FMAC_F32, 133, V(173), 139                ; v_fmac_f32_e32 v133, v173, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(133), 205                ; v_fmac_f32_e32 v137, v133, v205
    V_VOP2      VOP2_FMAC_F32, 134, V(174), 139                ; v_fmac_f32_e32 v134, v174, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(134), 206                ; v_fmac_f32_e32 v137, v134, v206
    V_VOP2      VOP2_FMAC_F32, 135, V(175), 139                ; v_fmac_f32_e32 v135, v175, v139
    V_VOP2      VOP2_FMAC_F32, 137, V(135), 207                ; v_fmac_f32_e32 v137, v135, v207
    V_VOP2      VOP2_ADD_NC_U32, 2, 28, 1                      ; v_add_nc_u32_e32 v2, s28, v1
    G_LOADX     GLOBAL_LOAD_DWORD, 148, 1, 16, 0               ; global_load_dword v148, v1, s[16:17]
    G_LOADX     GLOBAL_LOAD_DWORD, 149, 2, 14, 0               ; global_load_dword v149, v2, s[14:15]
    V_VOP2      VOP2_MUL_F32, 136, V(137), 137                 ; v_mul_f32_e32 v136, v137, v137
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x401f         ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x201f         ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x101f         ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x81f          ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    DS_OP       DS_SWIZZLE_B32, 138, 136, 0, 0, 0x41f          ; ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 136, V(136), 138                 ; v_add_f32_e32 v136, v136, v138
    V_VOP2      VOP2_LSHRREV_B32, 139, IK(5), 0                ; v_lshrrev_b32_e32 v139, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 139, IK(2), 139              ; v_lshlrev_b32_e32 v139, 2, v139
    DS_OP       DS_WRITE_B32, 0, 139, 136, 0, 0x400            ; ds_write_b32 v139, v136 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 144, 143, 0, 0, 0x400            ; ds_read_b128 v[144:147], v143 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 144, V(144), 145                 ; v_add_f32_e32 v144, v144, v145
    V_VOP2      VOP2_ADD_F32, 144, V(146), 144                 ; v_add_f32_e32 v144, v146, v144
    V_VOP2      VOP2_ADD_F32, 144, V(147), 144                 ; v_add_f32_e32 v144, v147, v144
    V_VOP2      VOP2_MUL_F32, 144, LIT, 144                    ; v_mul_f32_e32 v144, 0x3c000000, v144
    dd          0x3C000000
    V_VOP2      VOP2_ADD_F32, 144, 18, 144                     ; v_add_f32_e32 v144, s18, v144
    V_VOP1      VOP1_RSQ_F32, 144, V(144)                      ; v_rsq_f32_e32 v144, v144
    S_SOP2      SOP2_ADD_U32, 32, 14, 19                       ; s_add_u32 s32, s14, s19
    S_SOP2      SOP2_ADDC_U32, 33, 15, IK(0)                   ; s_addc_u32 s33, s15, 0
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 137, V(137), 144                 ; v_mul_f32_e32 v137, v137, v144
    V_VOP2      VOP2_MUL_F32, 137, V(137), 148                 ; v_mul_f32_e32 v137, v137, v148
    V_VOP2      VOP2_MUL_F32, 149, LIT, 149                    ; v_mul_f32_e32 v149, 0xbfb8aa3b, v149
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 149, V(149)                      ; v_exp_f32_e32 v149, v149
    V_VOP2      VOP2_ADD_F32, 149, 242, 149                    ; v_add_f32_e32 v149, 1.0, v149
    V_VOP1      VOP1_RCP_F32, 149, V(149)                      ; v_rcp_f32_e32 v149, v149
    V_VOP2      VOP2_MUL_F32, 137, V(137), 149                 ; v_mul_f32_e32 v137, v137, v149
    G_STOREX    GLOBAL_STORE_DWORD, 2, 137, 32, 0              ; global_store_dword v2, v137, s[32:33]
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 8, 12, 0              ; global_store_dwordx4 v6, v[8:11], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 12, 12, 0             ; global_store_dwordx4 v6, v[12:15], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 16, 12, 0             ; global_store_dwordx4 v6, v[16:19], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 20, 12, 0             ; global_store_dwordx4 v6, v[20:23], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 24, 12, 0             ; global_store_dwordx4 v6, v[24:27], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 28, 12, 0             ; global_store_dwordx4 v6, v[28:31], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 32, 12, 0             ; global_store_dwordx4 v6, v[32:35], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 36, 12, 0             ; global_store_dwordx4 v6, v[36:39], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 40, 12, 0             ; global_store_dwordx4 v6, v[40:43], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 44, 12, 0             ; global_store_dwordx4 v6, v[44:47], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 48, 12, 0             ; global_store_dwordx4 v6, v[48:51], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 52, 12, 0             ; global_store_dwordx4 v6, v[52:55], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 56, 12, 0             ; global_store_dwordx4 v6, v[56:59], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 60, 12, 0             ; global_store_dwordx4 v6, v[60:63], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 64, 12, 0             ; global_store_dwordx4 v6, v[64:67], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 68, 12, 0             ; global_store_dwordx4 v6, v[68:71], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 72, 12, 0             ; global_store_dwordx4 v6, v[72:75], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 76, 12, 0             ; global_store_dwordx4 v6, v[76:79], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 80, 12, 0             ; global_store_dwordx4 v6, v[80:83], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 84, 12, 0             ; global_store_dwordx4 v6, v[84:87], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 88, 12, 0             ; global_store_dwordx4 v6, v[88:91], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 92, 12, 0             ; global_store_dwordx4 v6, v[92:95], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 96, 12, 0             ; global_store_dwordx4 v6, v[96:99], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 100, 12, 0            ; global_store_dwordx4 v6, v[100:103], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 104, 12, 0            ; global_store_dwordx4 v6, v[104:107], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 108, 12, 0            ; global_store_dwordx4 v6, v[108:111], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 112, 12, 0            ; global_store_dwordx4 v6, v[112:115], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 116, 12, 0            ; global_store_dwordx4 v6, v[116:119], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 120, 12, 0            ; global_store_dwordx4 v6, v[120:123], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 124, 12, 0            ; global_store_dwordx4 v6, v[124:127], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 128, 12, 0            ; global_store_dwordx4 v6, v[128:131], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 6, 132, 12, 0            ; global_store_dwordx4 v6, v[132:135], s[12:13]
    S_SOP2      SOP2_ADD_U32, 12, 12, LIT                      ; s_add_u32 s12, s12, 0x800
    dd          0x00000800
    S_SOP2      SOP2_ADDC_U32, 13, 13, IK(0)                   ; s_addc_u32 s13, s13, 0
    S_ENDPGM                                                   ; s_endpgm
amd_gdn_rec_code_end:
    S_CODE_END_PAD
amd_gdn_rec_end:
%define AMD_GDN_REC_SIZE (amd_gdn_rec_end - amd_gdn_rec_kd)
