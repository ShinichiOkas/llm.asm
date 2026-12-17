; qsasel_kernel.inc - RDNA2 (gfx1032).
;   One group of 256 threads. n = pos + 1, nv = n / 4 complete blocks. nv <= ntop: list =
;   0..pos. Otherwise the ntop blocks with the highest scores (ties at the threshold taken in
;   block order), in block order, 4 cells each, then the n % 4 cells of the incomplete block.
;   list[0] = count, cells follow. Scores are >= 0, so their bits order as u32.
;   Each thread keeps s25 = ceil(nv / 1024) * 4 <= 128 contiguous blocks in v64..v(63+s25),
;   read once. The threshold T (the ntop-th largest) comes from a 4-pass 8-bit radix select
;   with wave-private LDS histograms and a uniform-bucket fast path; scans use lockstep
;   intra-wave LDS + 1-barrier wave-total prefix sum; emit writes dwordx4 per kept block.
;   kernarg +0 scores f32 [>= 32768], +8 P (u32 pos at +4), +16 list u32, +24 u32 ntop
; Generated from qsasel_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_qsasel_kd, amd_qsasel_code, 32, 9344, RSRC1_GFX10(200), RSRC2_KARG_TGIDX
amd_qsasel_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0x0                   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 8, 0, 0x10                  ; s_load_dwordx2 s[8:9], s[0:1], 0x10
    S_LOAD      SMEM_LOAD_DWORD, 10, 0, 0x18                   ; s_load_dword s10, s[0:1], 0x18
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(2), 0                  ; v_lshlrev_b32_e32 v5, 2, v0
    V_VOP1      VOP1_MOV_B32, 9, IK(0)                         ; v_mov_b32_e32 v9, 0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 11, 6, 0x4                    ; s_load_dword s11, s[6:7], 0x4
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 11, 11, IK(1)                    ; s_add_u32 s11, s11, 1
    S_SOP2      SOP2_LSHR_B32, 12, 11, IK(2)                   ; s_lshr_b32 s12, s11, 2
    S_SOPC      SOPC_CMP_GT_U32, 12, 10                        ; s_cmp_gt_u32 s12, s10
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sel                        ; s_cbranch_scc1 .Lsel
    S_SOP1      SOP1_MOV_B32, 16, IK(0)                        ; s_mov_b32 s16, 0
.dense:
    V_VOP2      VOP2_ADD_NC_U32, 3, 16, 0                      ; v_add_nc_u32_e32 v3, s16, v0
    V_VOPC      VOPC_GT_U32, 11, 3                             ; v_cmp_gt_u32_e32 vcc_lo, s11, v3
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 15, R_VCC_LO            ; s_and_saveexec_b32 s15, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 3                  ; v_lshlrev_b32_e32 v4, 2, v3
    G_STOREX    GLOBAL_STORE_DWORD, 4, 3, 8, 4                 ; global_store_dword v4, v3, s[8:9] offset:4
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 15                    ; s_mov_b32 exec_lo, s15
    S_SOP2      SOP2_ADD_U32, 16, 16, LIT                      ; s_add_u32 s16, s16, 0x100
    dd          0x00000100
    S_SOPC      SOPC_CMP_LT_U32, 16, 11                        ; s_cmp_lt_u32 s16, s11
    S_CBRANCH   SOPP_CBRANCH_SCC1, .dense                      ; s_cbranch_scc1 .Ldense
    S_SOP1      SOP1_MOV_B32, 18, 11                           ; s_mov_b32 s18, s11
    S_CBRANCH   SOPP_BRANCH, .count                            ; s_branch .Lcount
.sel:
    S_SOP2      SOP2_ADD_U32, 25, 12, LIT                      ; s_add_u32 s25, s12, 0x3ff
    dd          0x000003FF
    S_SOP2      SOP2_LSHR_B32, 25, 25, IK(10)                  ; s_lshr_b32 s25, s25, 10
    S_SOP2      SOP2_LSHL_B32, 25, 25, IK(2)                   ; s_lshl_b32 s25, s25, 2
    V_VOP2      VOP2_MUL_U32_U24, 17, 25, 0                    ; v_mul_u32_u24_e32 v17, s25, v0
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(2), 17                 ; v_lshlrev_b32_e32 v6, 2, v17
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 6, 4, 0               ; global_load_dwordx4 v[64:67], v6, s[4:5]
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(4)                     ; s_cmp_le_u32 s25, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 68, 6, 4, 16              ; global_load_dwordx4 v[68:71], v6, s[4:5] offset:16
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(8)                     ; s_cmp_le_u32 s25, 8
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 72, 6, 4, 32              ; global_load_dwordx4 v[72:75], v6, s[4:5] offset:32
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(12)                    ; s_cmp_le_u32 s25, 12
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 76, 6, 4, 48              ; global_load_dwordx4 v[76:79], v6, s[4:5] offset:48
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(16)                    ; s_cmp_le_u32 s25, 16
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 80, 6, 4, 64              ; global_load_dwordx4 v[80:83], v6, s[4:5] offset:64
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(20)                    ; s_cmp_le_u32 s25, 20
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 84, 6, 4, 80              ; global_load_dwordx4 v[84:87], v6, s[4:5] offset:80
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(24)                    ; s_cmp_le_u32 s25, 24
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 88, 6, 4, 96              ; global_load_dwordx4 v[88:91], v6, s[4:5] offset:96
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(28)                    ; s_cmp_le_u32 s25, 28
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 92, 6, 4, 112             ; global_load_dwordx4 v[92:95], v6, s[4:5] offset:112
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(32)                    ; s_cmp_le_u32 s25, 32
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 96, 6, 4, 128             ; global_load_dwordx4 v[96:99], v6, s[4:5] offset:128
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(36)                    ; s_cmp_le_u32 s25, 36
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 100, 6, 4, 144            ; global_load_dwordx4 v[100:103], v6, s[4:5] offset:144
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(40)                    ; s_cmp_le_u32 s25, 40
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 104, 6, 4, 160            ; global_load_dwordx4 v[104:107], v6, s[4:5] offset:160
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(44)                    ; s_cmp_le_u32 s25, 44
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 108, 6, 4, 176            ; global_load_dwordx4 v[108:111], v6, s[4:5] offset:176
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(48)                    ; s_cmp_le_u32 s25, 48
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 112, 6, 4, 192            ; global_load_dwordx4 v[112:115], v6, s[4:5] offset:192
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(52)                    ; s_cmp_le_u32 s25, 52
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 116, 6, 4, 208            ; global_load_dwordx4 v[116:119], v6, s[4:5] offset:208
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(56)                    ; s_cmp_le_u32 s25, 56
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 120, 6, 4, 224            ; global_load_dwordx4 v[120:123], v6, s[4:5] offset:224
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(60)                    ; s_cmp_le_u32 s25, 60
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 124, 6, 4, 240            ; global_load_dwordx4 v[124:127], v6, s[4:5] offset:240
    S_SOPC      SOPC_CMP_LE_U32, 25, IK(64)                    ; s_cmp_le_u32 s25, 64
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 128, 6, 4, 256            ; global_load_dwordx4 v[128:131], v6, s[4:5] offset:256
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x44
    dd          0x00000044
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 132, 6, 4, 272            ; global_load_dwordx4 v[132:135], v6, s[4:5] offset:272
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x48
    dd          0x00000048
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 136, 6, 4, 288            ; global_load_dwordx4 v[136:139], v6, s[4:5] offset:288
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x4c
    dd          0x0000004C
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 140, 6, 4, 304            ; global_load_dwordx4 v[140:143], v6, s[4:5] offset:304
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x50
    dd          0x00000050
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 144, 6, 4, 320            ; global_load_dwordx4 v[144:147], v6, s[4:5] offset:320
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x54
    dd          0x00000054
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 148, 6, 4, 336            ; global_load_dwordx4 v[148:151], v6, s[4:5] offset:336
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x58
    dd          0x00000058
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 152, 6, 4, 352            ; global_load_dwordx4 v[152:155], v6, s[4:5] offset:352
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x5c
    dd          0x0000005C
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 156, 6, 4, 368            ; global_load_dwordx4 v[156:159], v6, s[4:5] offset:368
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x60
    dd          0x00000060
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 160, 6, 4, 384            ; global_load_dwordx4 v[160:163], v6, s[4:5] offset:384
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x64
    dd          0x00000064
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 164, 6, 4, 400            ; global_load_dwordx4 v[164:167], v6, s[4:5] offset:400
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x68
    dd          0x00000068
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 168, 6, 4, 416            ; global_load_dwordx4 v[168:171], v6, s[4:5] offset:416
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x6c
    dd          0x0000006C
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 172, 6, 4, 432            ; global_load_dwordx4 v[172:175], v6, s[4:5] offset:432
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x70
    dd          0x00000070
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 176, 6, 4, 448            ; global_load_dwordx4 v[176:179], v6, s[4:5] offset:448
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x74
    dd          0x00000074
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 180, 6, 4, 464            ; global_load_dwordx4 v[180:183], v6, s[4:5] offset:464
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x78
    dd          0x00000078
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 184, 6, 4, 480            ; global_load_dwordx4 v[184:187], v6, s[4:5] offset:480
    S_SOPC      SOPC_CMP_LE_U32, 25, LIT                       ; s_cmp_le_u32 s25, 0x7c
    dd          0x0000007C
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loaded                     ; s_cbranch_scc1 .Lloaded
    G_LOADX     GLOBAL_LOAD_DWORDX4, 188, 6, 4, 496            ; global_load_dwordx4 v[188:191], v6, s[4:5] offset:496
.loaded:
    V_VOP2      VOP2_SUB_NC_U32, 10, 12, 17                    ; v_sub_nc_u32_e32 v10, s12, v17
    V_VOP3      VOP3_MED3_I32, 10, V(10), IK(0), 25, 0x0, 0x0  ; v_med3_i32 v10, v10, 0, s25
    V_VOP1      VOP1_MOV_B32, 11, IK(1)                        ; v_mov_b32_e32 v11, 1
    V_VOP2      VOP2_AND_B32, 19, IK(31), 0                    ; v_and_b32_e32 v19, 31, v0
    V_VOP2      VOP2_LSHRREV_B32, 24, IK(5), 0                 ; v_lshrrev_b32_e32 v24, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 27, V(24)              ; v_readfirstlane_b32 s27, v24
    S_SOP2      SOP2_LSHL_B32, 26, 27, IK(10)                  ; s_lshl_b32 s26, s27, 10
    V_VOP2      VOP2_LSHLREV_B32, 24, IK(2), 24                ; v_lshlrev_b32_e32 v24, 2, v24
    V_VOP2      VOP2_LSHLREV_B32, 33, IK(4), 0                 ; v_lshlrev_b32_e32 v33, 4, v0
    V_VOP1      VOP1_MOV_B32, 20, IK(0)                        ; v_mov_b32_e32 v20, 0
    V_VOP1      VOP1_MOV_B32, 21, IK(0)                        ; v_mov_b32_e32 v21, 0
    V_VOP1      VOP1_MOV_B32, 22, IK(0)                        ; v_mov_b32_e32 v22, 0
    V_VOP1      VOP1_MOV_B32, 23, IK(0)                        ; v_mov_b32_e32 v23, 0
    S_SOP1      SOP1_MOV_B32, 20, IK(0)                        ; s_mov_b32 s20, 0
    S_SOP1      SOP1_MOV_B32, 21, IK(0)                        ; s_mov_b32 s21, 0
    S_SOP1      SOP1_MOV_B32, 22, 10                           ; s_mov_b32 s22, s10
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    DS_OP       DS_WRITE_B128, 0, 33, 20, 0, 0x0               ; ds_write_b128 v33, v[20:23]
    DS_OP       DS_WRITE_B128, 0, 33, 20, 0, 0x1000            ; ds_write_b128 v33, v[20:23] offset:4096
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.h0:
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    S_SOPC      SOPC_CMP_EQ_U32, R_VCC_LO, IK(0)               ; s_cmp_eq_u32 vcc_lo, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h0_end                     ; s_cbranch_scc1 .Lh0_end
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOP2      VOP2_AND_B32, 2, 21, 1                         ; v_and_b32_e32 v2, s21, v1
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v2
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .h0_sk                     ; s_cbranch_execz .Lh0_sk
    V_VOP3      VOP3_BFE_U32, 2, V(1), IK(24), IK(8), 0x0, 0x0 ; v_bfe_u32 v2, v1, 24, 8
    V_VOP1      VOP1_READFIRSTLANE_B32, 52, V(2)               ; v_readfirstlane_b32 s52, v2
    V_VOP3      VOP3_CMP_EQ_U32, 53, 52, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s53, s52, v2
    S_SOPC      SOPC_CMP_EQ_U32, 53, R_EXEC_LO                 ; s_cmp_eq_u32 s53, exec_lo
    S_CBRANCH   SOPP_CBRANCH_SCC0, .h0_gen                     ; s_cbranch_scc0 .Lh0_gen
    S_SOP1      SOP1_BCNT1_I32_B32, 54, R_EXEC_LO              ; s_bcnt1_i32_b32 s54, exec_lo
    S_SOP2      SOP2_LSHL_B32, 52, 52, IK(2)                   ; s_lshl_b32 s52, s52, 2
    S_SOP2      SOP2_ADD_U32, 52, 52, 26                       ; s_add_u32 s52, s52, s26
    V_VOP1      VOP1_MOV_B32, 2, 52                            ; v_mov_b32_e32 v2, s52
    V_VOP1      VOP1_MOV_B32, 3, 54                            ; v_mov_b32_e32 v3, s54
    S_SOP2      SOP2_SUB_U32, 55, IK(0), R_EXEC_LO             ; s_sub_u32 s55, 0, exec_lo
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, 55         ; s_and_b32 exec_lo, exec_lo, s55
    DS_OP       DS_ADD_U32, 0, 2, 3, 0, 0x0                    ; ds_add_u32 v2, v3
    S_CBRANCH   SOPP_BRANCH, .h0_sk                            ; s_branch .Lh0_sk
.h0_gen:
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 2                  ; v_lshlrev_b32_e32 v2, 2, v2
    V_VOP2      VOP2_ADD_NC_U32, 2, 26, 2                      ; v_add_nc_u32_e32 v2, s26, v2
    DS_OP       DS_ADD_U32, 0, 2, 11, 0, 0x0                   ; ds_add_u32 v2, v11
.h0_sk:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPC      SOPC_CMP_LT_U32, 40, 25                        ; s_cmp_lt_u32 s40, s25
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h0                         ; s_cbranch_scc1 .Lh0
.h0_end:
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 6, LIT, 5                     ; v_sub_nc_u32_e32 v6, 0x3fc, v5
    dd          0x000003FC
    DS_OP       DS_READ_B32, 25, 6, 0, 0, 0x0                  ; ds_read_b32 v25, v6
    DS_OP       DS_READ_B32, 26, 6, 0, 0, 0x400                ; ds_read_b32 v26, v6 offset:1024
    DS_OP       DS_READ_B32, 27, 6, 0, 0, 0x800                ; ds_read_b32 v27, v6 offset:2048
    DS_OP       DS_READ_B32, 28, 6, 0, 0, 0xc00                ; ds_read_b32 v28, v6 offset:3072
    DS_OP       DS_READ_B32, 29, 6, 0, 0, 0x1000               ; ds_read_b32 v29, v6 offset:4096
    DS_OP       DS_READ_B32, 30, 6, 0, 0, 0x1400               ; ds_read_b32 v30, v6 offset:5120
    DS_OP       DS_READ_B32, 31, 6, 0, 0, 0x1800               ; ds_read_b32 v31, v6 offset:6144
    DS_OP       DS_READ_B32, 32, 6, 0, 0, 0x1c00               ; ds_read_b32 v32, v6 offset:7168
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 12, V(25), 26                 ; v_add_nc_u32_e32 v12, v25, v26
    V_VOP2      VOP2_ADD_NC_U32, 27, V(27), 28                 ; v_add_nc_u32_e32 v27, v27, v28
    V_VOP2      VOP2_ADD_NC_U32, 29, V(29), 30                 ; v_add_nc_u32_e32 v29, v29, v30
    V_VOP2      VOP2_ADD_NC_U32, 31, V(31), 32                 ; v_add_nc_u32_e32 v31, v31, v32
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 27                 ; v_add_nc_u32_e32 v12, v12, v27
    V_VOP2      VOP2_ADD_NC_U32, 29, V(29), 31                 ; v_add_nc_u32_e32 v29, v29, v31
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 29                 ; v_add_nc_u32_e32 v12, v12, v29
    V_VOP1      VOP1_MOV_B32, 8, V(12)                         ; v_mov_b32_e32 v8, v12
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(1), 19                         ; v_cmp_le_u32_e32 vcc_lo, 1, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(2), 19                         ; v_cmp_le_u32_e32 vcc_lo, 2, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(4), 19                         ; v_cmp_le_u32_e32 vcc_lo, 4, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(8), 19                         ; v_cmp_le_u32_e32 vcc_lo, 8, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(16), 19                        ; v_cmp_le_u32_e32 vcc_lo, 16, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_U32, IK(31), 19                        ; v_cmp_eq_u32_e32 vcc_lo, 31, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    DS_OP       DS_WRITE_B32, 0, 24, 8, 0, 0x2400              ; ds_write_b32 v24, v8 offset:9216
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 25, 9, 0, 0, 0x2400              ; ds_read_b128 v[25:28], v9 offset:9216
    DS_OP       DS_READ_B128, 29, 9, 0, 0, 0x2410              ; ds_read_b128 v[29:32], v9 offset:9232
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_NC_U32, 13, V(8), 12                  ; v_sub_nc_u32_e32 v13, v8, v12
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(0)                     ; s_cmp_gt_u32 s27, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r0                      ; s_cbranch_scc0 .Lsc_r0
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 25                 ; v_add_nc_u32_e32 v13, v13, v25
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(1)                     ; s_cmp_gt_u32 s27, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r0                      ; s_cbranch_scc0 .Lsc_r0
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 26                 ; v_add_nc_u32_e32 v13, v13, v26
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(2)                     ; s_cmp_gt_u32 s27, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r0                      ; s_cbranch_scc0 .Lsc_r0
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 27                 ; v_add_nc_u32_e32 v13, v13, v27
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(3)                     ; s_cmp_gt_u32 s27, 3
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r0                      ; s_cbranch_scc0 .Lsc_r0
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 28                 ; v_add_nc_u32_e32 v13, v13, v28
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(4)                     ; s_cmp_gt_u32 s27, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r0                      ; s_cbranch_scc0 .Lsc_r0
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 29                 ; v_add_nc_u32_e32 v13, v13, v29
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(5)                     ; s_cmp_gt_u32 s27, 5
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r0                      ; s_cbranch_scc0 .Lsc_r0
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 30                 ; v_add_nc_u32_e32 v13, v13, v30
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(6)                     ; s_cmp_gt_u32 s27, 6
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r0                      ; s_cbranch_scc0 .Lsc_r0
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 31                 ; v_add_nc_u32_e32 v13, v13, v31
.sc_r0:
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_ADD_NC_U32, 14, V(13), 12                 ; v_add_nc_u32_e32 v14, v13, v12
    V_VOP3      VOP3_CMP_LE_U32, 50, 22, V(14), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s50, s22, v14
    V_VOP3      VOP3_CMP_GT_U32, 52, 22, V(13), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s52, s22, v13
    S_SOP2      SOP2_AND_B32, 50, 50, 52                       ; s_and_b32 s50, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP2      VOP2_SUB_NC_U32, 15, LIT, 0                    ; v_sub_nc_u32_e32 v15, 0xff, v0
    dd          0x000000FF
    V_VOP2      VOP2_SUB_NC_U32, 16, 22, 13                    ; v_sub_nc_u32_e32 v16, s22, v13
    DS_OP       DS_WRITE_B32, 0, 9, 15, 0, 0x2420              ; ds_write_b32 v9, v15 offset:9248
    DS_OP       DS_WRITE_B32, 0, 9, 16, 0, 0x2424              ; ds_write_b32 v9, v16 offset:9252
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B64, 15, 9, 0, 0, 0x2420               ; ds_read_b64 v[15:16], v9 offset:9248
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(15)              ; v_readfirstlane_b32 s23, v15
    V_VOP1      VOP1_READFIRSTLANE_B32, 22, V(16)              ; v_readfirstlane_b32 s22, v16
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(24)                  ; s_lshl_b32 s23, s23, 24
    S_SOP2      SOP2_OR_B32, 20, 20, 23                        ; s_or_b32 s20, s20, s23
    S_SOP2      SOP2_OR_B32, 21, 21, LIT                       ; s_or_b32 s21, s21, 0xff000000
    dd          0xFF000000
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_WRITE_B128, 0, 33, 20, 0, 0x0               ; ds_write_b128 v33, v[20:23]
    DS_OP       DS_WRITE_B128, 0, 33, 20, 0, 0x1000            ; ds_write_b128 v33, v[20:23] offset:4096
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.h1:
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    S_SOPC      SOPC_CMP_EQ_U32, R_VCC_LO, IK(0)               ; s_cmp_eq_u32 vcc_lo, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h1_end                     ; s_cbranch_scc1 .Lh1_end
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOP2      VOP2_AND_B32, 2, 21, 1                         ; v_and_b32_e32 v2, s21, v1
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v2
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .h1_sk                     ; s_cbranch_execz .Lh1_sk
    V_VOP3      VOP3_BFE_U32, 2, V(1), IK(16), IK(8), 0x0, 0x0 ; v_bfe_u32 v2, v1, 16, 8
    V_VOP1      VOP1_READFIRSTLANE_B32, 52, V(2)               ; v_readfirstlane_b32 s52, v2
    V_VOP3      VOP3_CMP_EQ_U32, 53, 52, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s53, s52, v2
    S_SOPC      SOPC_CMP_EQ_U32, 53, R_EXEC_LO                 ; s_cmp_eq_u32 s53, exec_lo
    S_CBRANCH   SOPP_CBRANCH_SCC0, .h1_gen                     ; s_cbranch_scc0 .Lh1_gen
    S_SOP1      SOP1_BCNT1_I32_B32, 54, R_EXEC_LO              ; s_bcnt1_i32_b32 s54, exec_lo
    S_SOP2      SOP2_LSHL_B32, 52, 52, IK(2)                   ; s_lshl_b32 s52, s52, 2
    S_SOP2      SOP2_ADD_U32, 52, 52, 26                       ; s_add_u32 s52, s52, s26
    V_VOP1      VOP1_MOV_B32, 2, 52                            ; v_mov_b32_e32 v2, s52
    V_VOP1      VOP1_MOV_B32, 3, 54                            ; v_mov_b32_e32 v3, s54
    S_SOP2      SOP2_SUB_U32, 55, IK(0), R_EXEC_LO             ; s_sub_u32 s55, 0, exec_lo
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, 55         ; s_and_b32 exec_lo, exec_lo, s55
    DS_OP       DS_ADD_U32, 0, 2, 3, 0, 0x0                    ; ds_add_u32 v2, v3
    S_CBRANCH   SOPP_BRANCH, .h1_sk                            ; s_branch .Lh1_sk
.h1_gen:
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 2                  ; v_lshlrev_b32_e32 v2, 2, v2
    V_VOP2      VOP2_ADD_NC_U32, 2, 26, 2                      ; v_add_nc_u32_e32 v2, s26, v2
    DS_OP       DS_ADD_U32, 0, 2, 11, 0, 0x0                   ; ds_add_u32 v2, v11
.h1_sk:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPC      SOPC_CMP_LT_U32, 40, 25                        ; s_cmp_lt_u32 s40, s25
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h1                         ; s_cbranch_scc1 .Lh1
.h1_end:
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 6, LIT, 5                     ; v_sub_nc_u32_e32 v6, 0x3fc, v5
    dd          0x000003FC
    DS_OP       DS_READ_B32, 25, 6, 0, 0, 0x0                  ; ds_read_b32 v25, v6
    DS_OP       DS_READ_B32, 26, 6, 0, 0, 0x400                ; ds_read_b32 v26, v6 offset:1024
    DS_OP       DS_READ_B32, 27, 6, 0, 0, 0x800                ; ds_read_b32 v27, v6 offset:2048
    DS_OP       DS_READ_B32, 28, 6, 0, 0, 0xc00                ; ds_read_b32 v28, v6 offset:3072
    DS_OP       DS_READ_B32, 29, 6, 0, 0, 0x1000               ; ds_read_b32 v29, v6 offset:4096
    DS_OP       DS_READ_B32, 30, 6, 0, 0, 0x1400               ; ds_read_b32 v30, v6 offset:5120
    DS_OP       DS_READ_B32, 31, 6, 0, 0, 0x1800               ; ds_read_b32 v31, v6 offset:6144
    DS_OP       DS_READ_B32, 32, 6, 0, 0, 0x1c00               ; ds_read_b32 v32, v6 offset:7168
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 12, V(25), 26                 ; v_add_nc_u32_e32 v12, v25, v26
    V_VOP2      VOP2_ADD_NC_U32, 27, V(27), 28                 ; v_add_nc_u32_e32 v27, v27, v28
    V_VOP2      VOP2_ADD_NC_U32, 29, V(29), 30                 ; v_add_nc_u32_e32 v29, v29, v30
    V_VOP2      VOP2_ADD_NC_U32, 31, V(31), 32                 ; v_add_nc_u32_e32 v31, v31, v32
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 27                 ; v_add_nc_u32_e32 v12, v12, v27
    V_VOP2      VOP2_ADD_NC_U32, 29, V(29), 31                 ; v_add_nc_u32_e32 v29, v29, v31
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 29                 ; v_add_nc_u32_e32 v12, v12, v29
    V_VOP1      VOP1_MOV_B32, 8, V(12)                         ; v_mov_b32_e32 v8, v12
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(1), 19                         ; v_cmp_le_u32_e32 vcc_lo, 1, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(2), 19                         ; v_cmp_le_u32_e32 vcc_lo, 2, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(4), 19                         ; v_cmp_le_u32_e32 vcc_lo, 4, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(8), 19                         ; v_cmp_le_u32_e32 vcc_lo, 8, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(16), 19                        ; v_cmp_le_u32_e32 vcc_lo, 16, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_U32, IK(31), 19                        ; v_cmp_eq_u32_e32 vcc_lo, 31, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    DS_OP       DS_WRITE_B32, 0, 24, 8, 0, 0x2400              ; ds_write_b32 v24, v8 offset:9216
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 25, 9, 0, 0, 0x2400              ; ds_read_b128 v[25:28], v9 offset:9216
    DS_OP       DS_READ_B128, 29, 9, 0, 0, 0x2410              ; ds_read_b128 v[29:32], v9 offset:9232
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_NC_U32, 13, V(8), 12                  ; v_sub_nc_u32_e32 v13, v8, v12
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(0)                     ; s_cmp_gt_u32 s27, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r1                      ; s_cbranch_scc0 .Lsc_r1
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 25                 ; v_add_nc_u32_e32 v13, v13, v25
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(1)                     ; s_cmp_gt_u32 s27, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r1                      ; s_cbranch_scc0 .Lsc_r1
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 26                 ; v_add_nc_u32_e32 v13, v13, v26
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(2)                     ; s_cmp_gt_u32 s27, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r1                      ; s_cbranch_scc0 .Lsc_r1
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 27                 ; v_add_nc_u32_e32 v13, v13, v27
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(3)                     ; s_cmp_gt_u32 s27, 3
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r1                      ; s_cbranch_scc0 .Lsc_r1
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 28                 ; v_add_nc_u32_e32 v13, v13, v28
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(4)                     ; s_cmp_gt_u32 s27, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r1                      ; s_cbranch_scc0 .Lsc_r1
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 29                 ; v_add_nc_u32_e32 v13, v13, v29
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(5)                     ; s_cmp_gt_u32 s27, 5
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r1                      ; s_cbranch_scc0 .Lsc_r1
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 30                 ; v_add_nc_u32_e32 v13, v13, v30
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(6)                     ; s_cmp_gt_u32 s27, 6
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r1                      ; s_cbranch_scc0 .Lsc_r1
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 31                 ; v_add_nc_u32_e32 v13, v13, v31
.sc_r1:
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_ADD_NC_U32, 14, V(13), 12                 ; v_add_nc_u32_e32 v14, v13, v12
    V_VOP3      VOP3_CMP_LE_U32, 50, 22, V(14), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s50, s22, v14
    V_VOP3      VOP3_CMP_GT_U32, 52, 22, V(13), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s52, s22, v13
    S_SOP2      SOP2_AND_B32, 50, 50, 52                       ; s_and_b32 s50, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP2      VOP2_SUB_NC_U32, 15, LIT, 0                    ; v_sub_nc_u32_e32 v15, 0xff, v0
    dd          0x000000FF
    V_VOP2      VOP2_SUB_NC_U32, 16, 22, 13                    ; v_sub_nc_u32_e32 v16, s22, v13
    DS_OP       DS_WRITE_B32, 0, 9, 15, 0, 0x2420              ; ds_write_b32 v9, v15 offset:9248
    DS_OP       DS_WRITE_B32, 0, 9, 16, 0, 0x2424              ; ds_write_b32 v9, v16 offset:9252
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B64, 15, 9, 0, 0, 0x2420               ; ds_read_b64 v[15:16], v9 offset:9248
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(15)              ; v_readfirstlane_b32 s23, v15
    V_VOP1      VOP1_READFIRSTLANE_B32, 22, V(16)              ; v_readfirstlane_b32 s22, v16
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(16)                  ; s_lshl_b32 s23, s23, 16
    S_SOP2      SOP2_OR_B32, 20, 20, 23                        ; s_or_b32 s20, s20, s23
    S_SOP2      SOP2_OR_B32, 21, 21, LIT                       ; s_or_b32 s21, s21, 0xff0000
    dd          0x00FF0000
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_WRITE_B128, 0, 33, 20, 0, 0x0               ; ds_write_b128 v33, v[20:23]
    DS_OP       DS_WRITE_B128, 0, 33, 20, 0, 0x1000            ; ds_write_b128 v33, v[20:23] offset:4096
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.h2:
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    S_SOPC      SOPC_CMP_EQ_U32, R_VCC_LO, IK(0)               ; s_cmp_eq_u32 vcc_lo, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h2_end                     ; s_cbranch_scc1 .Lh2_end
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOP2      VOP2_AND_B32, 2, 21, 1                         ; v_and_b32_e32 v2, s21, v1
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v2
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .h2_sk                     ; s_cbranch_execz .Lh2_sk
    V_VOP3      VOP3_BFE_U32, 2, V(1), IK(8), IK(8), 0x0, 0x0  ; v_bfe_u32 v2, v1, 8, 8
    V_VOP1      VOP1_READFIRSTLANE_B32, 52, V(2)               ; v_readfirstlane_b32 s52, v2
    V_VOP3      VOP3_CMP_EQ_U32, 53, 52, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s53, s52, v2
    S_SOPC      SOPC_CMP_EQ_U32, 53, R_EXEC_LO                 ; s_cmp_eq_u32 s53, exec_lo
    S_CBRANCH   SOPP_CBRANCH_SCC0, .h2_gen                     ; s_cbranch_scc0 .Lh2_gen
    S_SOP1      SOP1_BCNT1_I32_B32, 54, R_EXEC_LO              ; s_bcnt1_i32_b32 s54, exec_lo
    S_SOP2      SOP2_LSHL_B32, 52, 52, IK(2)                   ; s_lshl_b32 s52, s52, 2
    S_SOP2      SOP2_ADD_U32, 52, 52, 26                       ; s_add_u32 s52, s52, s26
    V_VOP1      VOP1_MOV_B32, 2, 52                            ; v_mov_b32_e32 v2, s52
    V_VOP1      VOP1_MOV_B32, 3, 54                            ; v_mov_b32_e32 v3, s54
    S_SOP2      SOP2_SUB_U32, 55, IK(0), R_EXEC_LO             ; s_sub_u32 s55, 0, exec_lo
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, 55         ; s_and_b32 exec_lo, exec_lo, s55
    DS_OP       DS_ADD_U32, 0, 2, 3, 0, 0x0                    ; ds_add_u32 v2, v3
    S_CBRANCH   SOPP_BRANCH, .h2_sk                            ; s_branch .Lh2_sk
.h2_gen:
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 2                  ; v_lshlrev_b32_e32 v2, 2, v2
    V_VOP2      VOP2_ADD_NC_U32, 2, 26, 2                      ; v_add_nc_u32_e32 v2, s26, v2
    DS_OP       DS_ADD_U32, 0, 2, 11, 0, 0x0                   ; ds_add_u32 v2, v11
.h2_sk:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPC      SOPC_CMP_LT_U32, 40, 25                        ; s_cmp_lt_u32 s40, s25
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h2                         ; s_cbranch_scc1 .Lh2
.h2_end:
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 6, LIT, 5                     ; v_sub_nc_u32_e32 v6, 0x3fc, v5
    dd          0x000003FC
    DS_OP       DS_READ_B32, 25, 6, 0, 0, 0x0                  ; ds_read_b32 v25, v6
    DS_OP       DS_READ_B32, 26, 6, 0, 0, 0x400                ; ds_read_b32 v26, v6 offset:1024
    DS_OP       DS_READ_B32, 27, 6, 0, 0, 0x800                ; ds_read_b32 v27, v6 offset:2048
    DS_OP       DS_READ_B32, 28, 6, 0, 0, 0xc00                ; ds_read_b32 v28, v6 offset:3072
    DS_OP       DS_READ_B32, 29, 6, 0, 0, 0x1000               ; ds_read_b32 v29, v6 offset:4096
    DS_OP       DS_READ_B32, 30, 6, 0, 0, 0x1400               ; ds_read_b32 v30, v6 offset:5120
    DS_OP       DS_READ_B32, 31, 6, 0, 0, 0x1800               ; ds_read_b32 v31, v6 offset:6144
    DS_OP       DS_READ_B32, 32, 6, 0, 0, 0x1c00               ; ds_read_b32 v32, v6 offset:7168
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 12, V(25), 26                 ; v_add_nc_u32_e32 v12, v25, v26
    V_VOP2      VOP2_ADD_NC_U32, 27, V(27), 28                 ; v_add_nc_u32_e32 v27, v27, v28
    V_VOP2      VOP2_ADD_NC_U32, 29, V(29), 30                 ; v_add_nc_u32_e32 v29, v29, v30
    V_VOP2      VOP2_ADD_NC_U32, 31, V(31), 32                 ; v_add_nc_u32_e32 v31, v31, v32
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 27                 ; v_add_nc_u32_e32 v12, v12, v27
    V_VOP2      VOP2_ADD_NC_U32, 29, V(29), 31                 ; v_add_nc_u32_e32 v29, v29, v31
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 29                 ; v_add_nc_u32_e32 v12, v12, v29
    V_VOP1      VOP1_MOV_B32, 8, V(12)                         ; v_mov_b32_e32 v8, v12
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(1), 19                         ; v_cmp_le_u32_e32 vcc_lo, 1, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(2), 19                         ; v_cmp_le_u32_e32 vcc_lo, 2, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(4), 19                         ; v_cmp_le_u32_e32 vcc_lo, 4, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(8), 19                         ; v_cmp_le_u32_e32 vcc_lo, 8, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(16), 19                        ; v_cmp_le_u32_e32 vcc_lo, 16, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_U32, IK(31), 19                        ; v_cmp_eq_u32_e32 vcc_lo, 31, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    DS_OP       DS_WRITE_B32, 0, 24, 8, 0, 0x2400              ; ds_write_b32 v24, v8 offset:9216
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 25, 9, 0, 0, 0x2400              ; ds_read_b128 v[25:28], v9 offset:9216
    DS_OP       DS_READ_B128, 29, 9, 0, 0, 0x2410              ; ds_read_b128 v[29:32], v9 offset:9232
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_NC_U32, 13, V(8), 12                  ; v_sub_nc_u32_e32 v13, v8, v12
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(0)                     ; s_cmp_gt_u32 s27, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r2                      ; s_cbranch_scc0 .Lsc_r2
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 25                 ; v_add_nc_u32_e32 v13, v13, v25
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(1)                     ; s_cmp_gt_u32 s27, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r2                      ; s_cbranch_scc0 .Lsc_r2
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 26                 ; v_add_nc_u32_e32 v13, v13, v26
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(2)                     ; s_cmp_gt_u32 s27, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r2                      ; s_cbranch_scc0 .Lsc_r2
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 27                 ; v_add_nc_u32_e32 v13, v13, v27
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(3)                     ; s_cmp_gt_u32 s27, 3
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r2                      ; s_cbranch_scc0 .Lsc_r2
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 28                 ; v_add_nc_u32_e32 v13, v13, v28
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(4)                     ; s_cmp_gt_u32 s27, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r2                      ; s_cbranch_scc0 .Lsc_r2
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 29                 ; v_add_nc_u32_e32 v13, v13, v29
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(5)                     ; s_cmp_gt_u32 s27, 5
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r2                      ; s_cbranch_scc0 .Lsc_r2
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 30                 ; v_add_nc_u32_e32 v13, v13, v30
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(6)                     ; s_cmp_gt_u32 s27, 6
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r2                      ; s_cbranch_scc0 .Lsc_r2
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 31                 ; v_add_nc_u32_e32 v13, v13, v31
.sc_r2:
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_ADD_NC_U32, 14, V(13), 12                 ; v_add_nc_u32_e32 v14, v13, v12
    V_VOP3      VOP3_CMP_LE_U32, 50, 22, V(14), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s50, s22, v14
    V_VOP3      VOP3_CMP_GT_U32, 52, 22, V(13), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s52, s22, v13
    S_SOP2      SOP2_AND_B32, 50, 50, 52                       ; s_and_b32 s50, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP2      VOP2_SUB_NC_U32, 15, LIT, 0                    ; v_sub_nc_u32_e32 v15, 0xff, v0
    dd          0x000000FF
    V_VOP2      VOP2_SUB_NC_U32, 16, 22, 13                    ; v_sub_nc_u32_e32 v16, s22, v13
    DS_OP       DS_WRITE_B32, 0, 9, 15, 0, 0x2420              ; ds_write_b32 v9, v15 offset:9248
    DS_OP       DS_WRITE_B32, 0, 9, 16, 0, 0x2424              ; ds_write_b32 v9, v16 offset:9252
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B64, 15, 9, 0, 0, 0x2420               ; ds_read_b64 v[15:16], v9 offset:9248
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(15)              ; v_readfirstlane_b32 s23, v15
    V_VOP1      VOP1_READFIRSTLANE_B32, 22, V(16)              ; v_readfirstlane_b32 s22, v16
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(8)                   ; s_lshl_b32 s23, s23, 8
    S_SOP2      SOP2_OR_B32, 20, 20, 23                        ; s_or_b32 s20, s20, s23
    S_SOP2      SOP2_OR_B32, 21, 21, LIT                       ; s_or_b32 s21, s21, 0xff00
    dd          0x0000FF00
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_WRITE_B128, 0, 33, 20, 0, 0x0               ; ds_write_b128 v33, v[20:23]
    DS_OP       DS_WRITE_B128, 0, 33, 20, 0, 0x1000            ; ds_write_b128 v33, v[20:23] offset:4096
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.h3:
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    S_SOPC      SOPC_CMP_EQ_U32, R_VCC_LO, IK(0)               ; s_cmp_eq_u32 vcc_lo, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h3_end                     ; s_cbranch_scc1 .Lh3_end
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOP2      VOP2_AND_B32, 2, 21, 1                         ; v_and_b32_e32 v2, s21, v1
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v2
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .h3_sk                     ; s_cbranch_execz .Lh3_sk
    V_VOP3      VOP3_BFE_U32, 2, V(1), IK(0), IK(8), 0x0, 0x0  ; v_bfe_u32 v2, v1, 0, 8
    V_VOP1      VOP1_READFIRSTLANE_B32, 52, V(2)               ; v_readfirstlane_b32 s52, v2
    V_VOP3      VOP3_CMP_EQ_U32, 53, 52, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s53, s52, v2
    S_SOPC      SOPC_CMP_EQ_U32, 53, R_EXEC_LO                 ; s_cmp_eq_u32 s53, exec_lo
    S_CBRANCH   SOPP_CBRANCH_SCC0, .h3_gen                     ; s_cbranch_scc0 .Lh3_gen
    S_SOP1      SOP1_BCNT1_I32_B32, 54, R_EXEC_LO              ; s_bcnt1_i32_b32 s54, exec_lo
    S_SOP2      SOP2_LSHL_B32, 52, 52, IK(2)                   ; s_lshl_b32 s52, s52, 2
    S_SOP2      SOP2_ADD_U32, 52, 52, 26                       ; s_add_u32 s52, s52, s26
    V_VOP1      VOP1_MOV_B32, 2, 52                            ; v_mov_b32_e32 v2, s52
    V_VOP1      VOP1_MOV_B32, 3, 54                            ; v_mov_b32_e32 v3, s54
    S_SOP2      SOP2_SUB_U32, 55, IK(0), R_EXEC_LO             ; s_sub_u32 s55, 0, exec_lo
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, 55         ; s_and_b32 exec_lo, exec_lo, s55
    DS_OP       DS_ADD_U32, 0, 2, 3, 0, 0x0                    ; ds_add_u32 v2, v3
    S_CBRANCH   SOPP_BRANCH, .h3_sk                            ; s_branch .Lh3_sk
.h3_gen:
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 2                  ; v_lshlrev_b32_e32 v2, 2, v2
    V_VOP2      VOP2_ADD_NC_U32, 2, 26, 2                      ; v_add_nc_u32_e32 v2, s26, v2
    DS_OP       DS_ADD_U32, 0, 2, 11, 0, 0x0                   ; ds_add_u32 v2, v11
.h3_sk:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPC      SOPC_CMP_LT_U32, 40, 25                        ; s_cmp_lt_u32 s40, s25
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h3                         ; s_cbranch_scc1 .Lh3
.h3_end:
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 6, LIT, 5                     ; v_sub_nc_u32_e32 v6, 0x3fc, v5
    dd          0x000003FC
    DS_OP       DS_READ_B32, 25, 6, 0, 0, 0x0                  ; ds_read_b32 v25, v6
    DS_OP       DS_READ_B32, 26, 6, 0, 0, 0x400                ; ds_read_b32 v26, v6 offset:1024
    DS_OP       DS_READ_B32, 27, 6, 0, 0, 0x800                ; ds_read_b32 v27, v6 offset:2048
    DS_OP       DS_READ_B32, 28, 6, 0, 0, 0xc00                ; ds_read_b32 v28, v6 offset:3072
    DS_OP       DS_READ_B32, 29, 6, 0, 0, 0x1000               ; ds_read_b32 v29, v6 offset:4096
    DS_OP       DS_READ_B32, 30, 6, 0, 0, 0x1400               ; ds_read_b32 v30, v6 offset:5120
    DS_OP       DS_READ_B32, 31, 6, 0, 0, 0x1800               ; ds_read_b32 v31, v6 offset:6144
    DS_OP       DS_READ_B32, 32, 6, 0, 0, 0x1c00               ; ds_read_b32 v32, v6 offset:7168
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 12, V(25), 26                 ; v_add_nc_u32_e32 v12, v25, v26
    V_VOP2      VOP2_ADD_NC_U32, 27, V(27), 28                 ; v_add_nc_u32_e32 v27, v27, v28
    V_VOP2      VOP2_ADD_NC_U32, 29, V(29), 30                 ; v_add_nc_u32_e32 v29, v29, v30
    V_VOP2      VOP2_ADD_NC_U32, 31, V(31), 32                 ; v_add_nc_u32_e32 v31, v31, v32
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 27                 ; v_add_nc_u32_e32 v12, v12, v27
    V_VOP2      VOP2_ADD_NC_U32, 29, V(29), 31                 ; v_add_nc_u32_e32 v29, v29, v31
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 29                 ; v_add_nc_u32_e32 v12, v12, v29
    V_VOP1      VOP1_MOV_B32, 8, V(12)                         ; v_mov_b32_e32 v8, v12
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(1), 19                         ; v_cmp_le_u32_e32 vcc_lo, 1, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(2), 19                         ; v_cmp_le_u32_e32 vcc_lo, 2, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(4), 19                         ; v_cmp_le_u32_e32 vcc_lo, 4, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(8), 19                         ; v_cmp_le_u32_e32 vcc_lo, 8, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(16), 19                        ; v_cmp_le_u32_e32 vcc_lo, 16, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_U32, IK(31), 19                        ; v_cmp_eq_u32_e32 vcc_lo, 31, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    DS_OP       DS_WRITE_B32, 0, 24, 8, 0, 0x2400              ; ds_write_b32 v24, v8 offset:9216
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 25, 9, 0, 0, 0x2400              ; ds_read_b128 v[25:28], v9 offset:9216
    DS_OP       DS_READ_B128, 29, 9, 0, 0, 0x2410              ; ds_read_b128 v[29:32], v9 offset:9232
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_NC_U32, 13, V(8), 12                  ; v_sub_nc_u32_e32 v13, v8, v12
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(0)                     ; s_cmp_gt_u32 s27, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r3                      ; s_cbranch_scc0 .Lsc_r3
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 25                 ; v_add_nc_u32_e32 v13, v13, v25
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(1)                     ; s_cmp_gt_u32 s27, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r3                      ; s_cbranch_scc0 .Lsc_r3
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 26                 ; v_add_nc_u32_e32 v13, v13, v26
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(2)                     ; s_cmp_gt_u32 s27, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r3                      ; s_cbranch_scc0 .Lsc_r3
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 27                 ; v_add_nc_u32_e32 v13, v13, v27
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(3)                     ; s_cmp_gt_u32 s27, 3
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r3                      ; s_cbranch_scc0 .Lsc_r3
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 28                 ; v_add_nc_u32_e32 v13, v13, v28
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(4)                     ; s_cmp_gt_u32 s27, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r3                      ; s_cbranch_scc0 .Lsc_r3
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 29                 ; v_add_nc_u32_e32 v13, v13, v29
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(5)                     ; s_cmp_gt_u32 s27, 5
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r3                      ; s_cbranch_scc0 .Lsc_r3
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 30                 ; v_add_nc_u32_e32 v13, v13, v30
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(6)                     ; s_cmp_gt_u32 s27, 6
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_r3                      ; s_cbranch_scc0 .Lsc_r3
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 31                 ; v_add_nc_u32_e32 v13, v13, v31
.sc_r3:
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_ADD_NC_U32, 14, V(13), 12                 ; v_add_nc_u32_e32 v14, v13, v12
    V_VOP3      VOP3_CMP_LE_U32, 50, 22, V(14), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s50, s22, v14
    V_VOP3      VOP3_CMP_GT_U32, 52, 22, V(13), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s52, s22, v13
    S_SOP2      SOP2_AND_B32, 50, 50, 52                       ; s_and_b32 s50, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP2      VOP2_SUB_NC_U32, 15, LIT, 0                    ; v_sub_nc_u32_e32 v15, 0xff, v0
    dd          0x000000FF
    V_VOP2      VOP2_SUB_NC_U32, 16, 22, 13                    ; v_sub_nc_u32_e32 v16, s22, v13
    DS_OP       DS_WRITE_B32, 0, 9, 15, 0, 0x2420              ; ds_write_b32 v9, v15 offset:9248
    DS_OP       DS_WRITE_B32, 0, 9, 16, 0, 0x2424              ; ds_write_b32 v9, v16 offset:9252
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B64, 15, 9, 0, 0, 0x2420               ; ds_read_b64 v[15:16], v9 offset:9248
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(15)              ; v_readfirstlane_b32 s23, v15
    V_VOP1      VOP1_READFIRSTLANE_B32, 22, V(16)              ; v_readfirstlane_b32 s22, v16
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(0)                   ; s_lshl_b32 s23, s23, 0
    S_SOP2      SOP2_OR_B32, 20, 20, 23                        ; s_or_b32 s20, s20, s23
    S_SOP2      SOP2_OR_B32, 21, 21, LIT                       ; s_or_b32 s21, s21, 0xff
    dd          0x000000FF
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 12, IK(0)                        ; v_mov_b32_e32 v12, 0
    V_VOP1      VOP1_MOV_B32, 13, IK(0)                        ; v_mov_b32_e32 v13, 0
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.cnt:
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    S_SOPC      SOPC_CMP_EQ_U32, R_VCC_LO, IK(0)               ; s_cmp_eq_u32 vcc_lo, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .cnt_end                    ; s_cbranch_scc1 .Lcnt_end
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOP3      VOP3_CMP_LT_U32, 50, 20, V(1), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s50, s20, v1
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    V_VOP3      VOP3_CNDMASK_B32, 2, IK(0), IK(1), 50, 0x0, 0x0 ; v_cndmask_b32_e64 v2, 0, 1, s50
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 2                  ; v_add_nc_u32_e32 v12, v12, v2
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(1), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v1
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    V_VOP3      VOP3_CNDMASK_B32, 2, IK(0), IK(1), 50, 0x0, 0x0 ; v_cndmask_b32_e64 v2, 0, 1, s50
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 2                  ; v_add_nc_u32_e32 v13, v13, v2
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPC      SOPC_CMP_LT_U32, 40, 25                        ; s_cmp_lt_u32 s40, s25
    S_CBRANCH   SOPP_CBRANCH_SCC1, .cnt                        ; s_cbranch_scc1 .Lcnt
.cnt_end:
    V_VOP1      VOP1_MOV_B32, 8, V(13)                         ; v_mov_b32_e32 v8, v13
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(1), 19                         ; v_cmp_le_u32_e32 vcc_lo, 1, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(2), 19                         ; v_cmp_le_u32_e32 vcc_lo, 2, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(4), 19                         ; v_cmp_le_u32_e32 vcc_lo, 4, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(8), 19                         ; v_cmp_le_u32_e32 vcc_lo, 8, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(16), 19                        ; v_cmp_le_u32_e32 vcc_lo, 16, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_U32, IK(31), 19                        ; v_cmp_eq_u32_e32 vcc_lo, 31, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    DS_OP       DS_WRITE_B32, 0, 24, 8, 0, 0x2400              ; ds_write_b32 v24, v8 offset:9216
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 25, 9, 0, 0, 0x2400              ; ds_read_b128 v[25:28], v9 offset:9216
    DS_OP       DS_READ_B128, 29, 9, 0, 0, 0x2410              ; ds_read_b128 v[29:32], v9 offset:9232
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_NC_U32, 14, V(8), 13                  ; v_sub_nc_u32_e32 v14, v8, v13
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(0)                     ; s_cmp_gt_u32 s27, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_q                       ; s_cbranch_scc0 .Lsc_q
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 25                 ; v_add_nc_u32_e32 v14, v14, v25
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(1)                     ; s_cmp_gt_u32 s27, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_q                       ; s_cbranch_scc0 .Lsc_q
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 26                 ; v_add_nc_u32_e32 v14, v14, v26
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(2)                     ; s_cmp_gt_u32 s27, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_q                       ; s_cbranch_scc0 .Lsc_q
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 27                 ; v_add_nc_u32_e32 v14, v14, v27
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(3)                     ; s_cmp_gt_u32 s27, 3
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_q                       ; s_cbranch_scc0 .Lsc_q
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 28                 ; v_add_nc_u32_e32 v14, v14, v28
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(4)                     ; s_cmp_gt_u32 s27, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_q                       ; s_cbranch_scc0 .Lsc_q
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 29                 ; v_add_nc_u32_e32 v14, v14, v29
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(5)                     ; s_cmp_gt_u32 s27, 5
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_q                       ; s_cbranch_scc0 .Lsc_q
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 30                 ; v_add_nc_u32_e32 v14, v14, v30
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(6)                     ; s_cmp_gt_u32 s27, 6
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_q                       ; s_cbranch_scc0 .Lsc_q
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 31                 ; v_add_nc_u32_e32 v14, v14, v31
.sc_q:
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 14, 22, 14                    ; v_sub_nc_u32_e32 v14, s22, v14
    V_VOP2      VOP2_MAX_I32, 14, IK(0), 14                    ; v_max_i32_e32 v14, 0, v14
    V_VOP2      VOP2_MIN_U32, 14, V(14), 13                    ; v_min_u32_e32 v14, v14, v13
    V_VOP2      VOP2_ADD_NC_U32, 18, V(12), 14                 ; v_add_nc_u32_e32 v18, v12, v14
    V_VOP1      VOP1_MOV_B32, 8, V(18)                         ; v_mov_b32_e32 v8, v18
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(1), 19                         ; v_cmp_le_u32_e32 vcc_lo, 1, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(2), 19                         ; v_cmp_le_u32_e32 vcc_lo, 2, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(4), 19                         ; v_cmp_le_u32_e32 vcc_lo, 4, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(8), 19                         ; v_cmp_le_u32_e32 vcc_lo, 8, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, IK(16), 19                        ; v_cmp_le_u32_e32 vcc_lo, 16, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x2000                ; ds_read_b32 v7, v6 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x2000               ; ds_write_b32 v5, v8 offset:8192
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_EQ_U32, IK(31), 19                        ; v_cmp_eq_u32_e32 vcc_lo, 31, v19
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    DS_OP       DS_WRITE_B32, 0, 24, 8, 0, 0x2400              ; ds_write_b32 v24, v8 offset:9216
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 25, 9, 0, 0, 0x2400              ; ds_read_b128 v[25:28], v9 offset:9216
    DS_OP       DS_READ_B128, 29, 9, 0, 0, 0x2410              ; ds_read_b128 v[29:32], v9 offset:9232
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_NC_U32, 15, V(8), 18                  ; v_sub_nc_u32_e32 v15, v8, v18
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(0)                     ; s_cmp_gt_u32 s27, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_o                       ; s_cbranch_scc0 .Lsc_o
    V_VOP2      VOP2_ADD_NC_U32, 15, V(15), 25                 ; v_add_nc_u32_e32 v15, v15, v25
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(1)                     ; s_cmp_gt_u32 s27, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_o                       ; s_cbranch_scc0 .Lsc_o
    V_VOP2      VOP2_ADD_NC_U32, 15, V(15), 26                 ; v_add_nc_u32_e32 v15, v15, v26
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(2)                     ; s_cmp_gt_u32 s27, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_o                       ; s_cbranch_scc0 .Lsc_o
    V_VOP2      VOP2_ADD_NC_U32, 15, V(15), 27                 ; v_add_nc_u32_e32 v15, v15, v27
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(3)                     ; s_cmp_gt_u32 s27, 3
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_o                       ; s_cbranch_scc0 .Lsc_o
    V_VOP2      VOP2_ADD_NC_U32, 15, V(15), 28                 ; v_add_nc_u32_e32 v15, v15, v28
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(4)                     ; s_cmp_gt_u32 s27, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_o                       ; s_cbranch_scc0 .Lsc_o
    V_VOP2      VOP2_ADD_NC_U32, 15, V(15), 29                 ; v_add_nc_u32_e32 v15, v15, v29
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(5)                     ; s_cmp_gt_u32 s27, 5
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_o                       ; s_cbranch_scc0 .Lsc_o
    V_VOP2      VOP2_ADD_NC_U32, 15, V(15), 30                 ; v_add_nc_u32_e32 v15, v15, v30
    S_SOPC      SOPC_CMP_GT_U32, 27, IK(6)                     ; s_cmp_gt_u32 s27, 6
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sc_o                       ; s_cbranch_scc0 .Lsc_o
    V_VOP2      VOP2_ADD_NC_U32, 15, V(15), 31                 ; v_add_nc_u32_e32 v15, v15, v31
.sc_o:
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 16, IK(0)                        ; v_mov_b32_e32 v16, 0
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.emit:
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    S_SOPC      SOPC_CMP_EQ_U32, R_VCC_LO, IK(0)               ; s_cmp_eq_u32 vcc_lo, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .emit_end                   ; s_cbranch_scc1 .Lemit_end
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOP3      VOP3_CMP_LT_U32, 50, 20, V(1), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s50, s20, v1
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    V_VOP3      VOP3_CMP_EQ_U32, 52, 20, V(1), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s52, s20, v1
    V_VOP3      VOP3_CMP_LT_U32, 53, V(16), V(14), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s53, v16, v14
    S_SOP2      SOP2_AND_B32, 52, 52, 53                       ; s_and_b32 s52, s52, s53
    S_SOP2      SOP2_AND_B32, 52, 52, R_VCC_LO                 ; s_and_b32 s52, s52, vcc_lo
    S_SOP2      SOP2_OR_B32, 54, 50, 52                        ; s_or_b32 s54, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 54                  ; s_and_saveexec_b32 s51, s54
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .emit_sk                   ; s_cbranch_execz .Lemit_sk
    V_VOP2      VOP2_ADD_NC_U32, 2, 40, 17                     ; v_add_nc_u32_e32 v2, s40, v17
    V_VOP2      VOP2_LSHLREV_B32, 25, IK(2), 2                 ; v_lshlrev_b32_e32 v25, 2, v2
    V_VOP2      VOP2_ADD_NC_U32, 26, IK(1), 25                 ; v_add_nc_u32_e32 v26, 1, v25
    V_VOP2      VOP2_ADD_NC_U32, 27, IK(2), 25                 ; v_add_nc_u32_e32 v27, 2, v25
    V_VOP2      VOP2_ADD_NC_U32, 28, IK(3), 25                 ; v_add_nc_u32_e32 v28, 3, v25
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(4), 15                 ; v_lshlrev_b32_e32 v4, 4, v15
    G_STOREX    GLOBAL_STORE_DWORDX4, 4, 25, 8, 4              ; global_store_dwordx4 v4, v[25:28], s[8:9] offset:4
    V_VOP2      VOP2_ADD_NC_U32, 15, IK(1), 15                 ; v_add_nc_u32_e32 v15, 1, v15
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 52                    ; s_mov_b32 exec_lo, s52
    V_VOP2      VOP2_ADD_NC_U32, 16, IK(1), 16                 ; v_add_nc_u32_e32 v16, 1, v16
.emit_sk:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPC      SOPC_CMP_LT_U32, 40, 25                        ; s_cmp_lt_u32 s40, s25
    S_CBRANCH   SOPP_CBRANCH_SCC1, .emit                       ; s_cbranch_scc1 .Lemit
.emit_end:
    S_SOP2      SOP2_AND_B32, 19, 11, IK(3)                    ; s_and_b32 s19, s11, 3
    S_SOP2      SOP2_LSHL_B32, 18, 10, IK(2)                   ; s_lshl_b32 s18, s10, 2
    S_SOP2      SOP2_LSHL_B32, 14, 12, IK(2)                   ; s_lshl_b32 s14, s12, 2
    V_VOPC      VOPC_GT_U32, 19, 0                             ; v_cmp_gt_u32_e32 vcc_lo, s19, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 15, R_VCC_LO            ; s_and_saveexec_b32 s15, vcc_lo
    V_VOP2      VOP2_ADD_NC_U32, 3, 14, 0                      ; v_add_nc_u32_e32 v3, s14, v0
    V_VOP2      VOP2_ADD_NC_U32, 4, 18, 0                      ; v_add_nc_u32_e32 v4, s18, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 4                  ; v_lshlrev_b32_e32 v4, 2, v4
    G_STOREX    GLOBAL_STORE_DWORD, 4, 3, 8, 4                 ; global_store_dword v4, v3, s[8:9] offset:4
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 15                    ; s_mov_b32 exec_lo, s15
    S_SOP2      SOP2_ADD_U32, 18, 18, 19                       ; s_add_u32 s18, s18, s19
.count:
    V_VOPC      VOPC_EQ_U32, IK(0), 0                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 15, R_VCC_LO            ; s_and_saveexec_b32 s15, vcc_lo
    V_VOP1      VOP1_MOV_B32, 3, 18                            ; v_mov_b32_e32 v3, s18
    G_STOREX    GLOBAL_STORE_DWORD, 9, 3, 8, 0                 ; global_store_dword v9, v3, s[8:9]
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 15                    ; s_mov_b32 exec_lo, s15
    S_ENDPGM                                                   ; s_endpgm
amd_qsasel_code_end:
    S_CODE_END_PAD
amd_qsasel_end:
%define AMD_QSASEL_SIZE (amd_qsasel_end - amd_qsasel_kd)
