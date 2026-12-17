; Group selected token/rank pairs by expert for 64x64 Tensor Core tiles.
KERNEL k_bucket_slots
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; s_ids_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; s_exp_cnt_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R20,0x170,CTRL_ALU(1)
    S_MOV_C0 R21,0x174,CTRL_ALU(6)
    S_LDG_E R8,R20,16,CTRL_WR(4,1)
    S_MOV_C0 R22,0x178,CTRL_ALU(1)
    S_MOV_C0 R23,0x17c,CTRL_ALU(1)
    S_MOV_I R9,128,CTRL_ALU(4)
    S_SHL_I R8,R8,3,CTRL_WAIT(16,6)
    S_MOV_I             R18, 1,    CTRL_ALU(4)

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(3, 1) ; lane (0..31)
    S_SHF_R_U32_I       R3, R0, 5,  CTRL_ALU(6)               ; warp (0..3)
    S_IMAD_I            R10, R1, 4, R3, CTRL_ALU(6)           ; e = cta*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R10, R9, CTRL_YLD(13)     ; warp-uniform!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(1)            ; s_ids_ptr = s_ids_va + lane*4
    S_IMAD_WIDE_U32_I   R6, R10, 4, R6, CTRL_ALU(1)           ; &s_exp_cnt[e]
    S_SHL_I R24,R10,9,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22,R24,4,R22,CTRL_ALU(6)
    S_SHF_L_U32_R R24,R18,R2,RZ,CTRL_ALU(6)
    S_IADD3_I R24,R24,-1,RZ,CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_ALU(1)        ; P5 = (lane == 0)
    S_MOV_I             R11, 0, CTRL_ALU(1)                   ; cnt = 0
    S_MOV_I             R12, 0, CTRL_ALU(6)                   ; base = 0

.b1_lp:
    S_IADD3_R           R13, R12, R2, RZ, CTRL_ALU(6)         ; s = base + lane
    S_ISETP_U32_R       CMP_LT, P0, R13, R8, CTRL_YLD(13)     ; P0 = (s < total_slots)
    S_LDG_E             R14, R4, 0, CTRL_WR_RD_WAIT(0, 1, 0, 4), PRED_P0
    S_IADD3_I           R12, R12, 32, RZ, CTRL_ALU(1)         ; base += 32
    S_IMAD_WIDE_U32_I   R4, R18, 128, R4, CTRL_WAIT(2, 1)     ; s_ids_ptr += 128B (wait rd bar 1)
    S_MOV_I             R14, 0xffffffff, CTRL_ALU(6), PRED_NP0
    S_NOP               CTRL_WAIT(1, 1)                       ; wait bar 0 (id)
    S_ISETP_U32_R       CMP_EQ, P1, R14, R10, CTRL_YLD(13)    ; P1 = (id == e)
    S_VOTE_ANY          R15, P2, P1, CTRL_YLD(13)             ; R15=ballot(P1), P2=any(P1)
    S_BRA               .b1_next, PRED_NP2, CTRL_ALU(5)       ; WARP-UNIFORM skip (~88%!)
    S_POPC              R16, R15, CTRL_WR(2, 4)               ; pop = popc(mask) (bar 2)
    S_LOP3_R R25,R15,R24,LOP3_AND,CTRL_ALU(6)
    S_POPC R26,R25,CTRL_WR(3,4)
    S_IADD3_R R26,R11,R26,RZ,CTRL_WAIT(8,6)
    S_IMAD_WIDE_U32_I R28,R26,4,R22,CTRL_ALU(6)
    S_STG_E R28,0,R13,CTRL_RD(5,4),PRED_P1
    S_NOP CTRL_WAIT(32,1)
    S_IADD3_R           R11, R11, R16, RZ, CTRL_WAIT(4, 4)    ; cnt += pop
.b1_next:
    S_ISETP_U32_R       CMP_LT, P4, R12, R8, CTRL_YLD(13)     ; warp-uniform!
    S_BRA               .b1_lp, PRED_P4, CTRL_ALU(5)

    S_STG_E             R6, 0, R11, CTRL_ALU(6), PRED_P5
    FINISH

%macro EMIT_PF_SMEM_SWIZZLE_OFFSETS 0
    S_SHF_R_U32_I       R20, R13, 1, CTRL_ALU(1)
    S_SHL_I             R21, R14, 1, CTRL_ALU(6)            ; half * 2
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)  ; sw_r
    S_LOP3_R            R20, R21, R20, LOP3_XOR, CTRL_ALU(6); c0_swiz
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)            ; c0_swiz * 16
    S_IMAD_I            R100, R13, 64, R20, CTRL_ALU(6)     ; s_st_a0
    S_LOP3_I            R101, R100, 16, LOP3_XOR, CTRL_ALU(1) ; s_st_a1
    S_IADD3_I           R102, R100, 0x1000, RZ, CTRL_ALU(6) ; s_st_b0
    S_IADD3_I           R103, R101, 0x1000, RZ, CTRL_ALU(2) ; s_st_b1

    S_SHF_R_U32_I       R22, R0, 5, CTRL_ALU(6)             ; warp (0..3)
    S_SHF_R_U32_I       R23, R22, 1, CTRL_ALU(1)            ; warp_m (0..1)
    S_LOP3_I            R24, R22, 1, LOP3_AND, CTRL_ALU(6)  ; warp_n (0..1)

    S_LOP3_I            R25, R3, 15, LOP3_AND, CTRL_ALU(1)  ; r_a
    S_SHF_R_U32_I       R26, R3, 4, CTRL_ALU(6)             ; h_a
    S_SHF_R_U32_I       R27, R25, 1, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R27, R26, R27, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R27, R25, 64, R27, CTRL_ALU(6)
    S_IMAD_I            R96, R23, 0x800, R27, CTRL_ALU(6)   ; s_ldsm_a_k0
    S_LOP3_I            R97, R96, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_a_k1

    S_LOP3_I            R25, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R25, R26, 8, R25, CTRL_ALU(1)       ; r_b
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(6)  ; h_b
    S_SHF_R_U32_I       R27, R25, 1, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R27, R28, R27, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R27, R25, 64, R27, CTRL_ALU(6)
    S_IMAD_I            R98, R24, 0x800, R27, CTRL_ALU(6)
    S_IADD3_I           R98, R98, 0x1000, RZ, CTRL_ALU(6)   ; s_ldsm_b_k0
    S_LOP3_I            R99, R98, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_b_k1
%endmacro
%macro EMIT_PF_Q4K_UNPACK_HDR 1
    S_F16_TO_F32_H0     R56, R52, CTRL_WAIT(%1, 1)          ; d
    S_F16_TO_F32_H1     R57, R52, CTRL_ALU(1)               ; dmin
    S_LOP3_I            R58, R53, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1) ; sc03
    S_LOP3_I            R60, R54, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1) ; m03
    S_SHF_R_U32_I       R0,  R53, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R1,  R54, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R2,  R55, 4, CTRL_ALU(4)
    S_LOP3_I            R0,  R0,  0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1,  R1,  0x30303030, LOP3_AND, CTRL_ALU(4)
    S_LOP3_3I           R59, R55, 0x0f0f0f0f, R0, LOP3_AB_OR_C, CTRL_ALU(1) ; sc47
    S_LOP3_3I           R61, R2,  0x0f0f0f0f, R1, LOP3_AB_OR_C, CTRL_ALU(4) ; m47
%endmacro
%macro EMIT_PF_Q4K_DEQUANT_16_STORE 2
    S_LOP3_I            R12, R110, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R110, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R13, 0, CTRL_YLD(13)

    S_SEL_R             R14, R59, R58, P2, CTRL_ALU(1)
    S_SEL_R             R15, R61, R60, P2, CTRL_ALU(6)
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(1), PRED_P3
    S_SHF_R_U32_I       R15, R15, 16, CTRL_ALU(6), PRED_P3
%if %1 == 0
    S_LOP3_3I           R14, R14, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B0, CTRL_ALU(4)
%else
    S_LOP3_3I           R14, R14, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B1, CTRL_ALU(4)
%endif
    S_FMUL_R            R14, R56, R14, CTRL_ALU(1)
    S_FMUL_R            R15, R57, R15, CTRL_ALU(4)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)

    S_PRMT_I            R0, R48, 0x4140, RZ, CTRL_WAIT(%2, 1)
    S_PRMT_I            R1, R48, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R2, R49, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R3, R49, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R4, R50, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, R50, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R6, R51, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, R51, 0x4342, RZ, CTRL_ALU(1)

%if %1 == 0
    S_LOP3_3I           R0, R0, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R1, R1, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R2, R2, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R3, R3, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R4, R4, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R5, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R6, R6, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R7, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)

    S_HADD2_R           R0, R0, R115, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R115, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R115, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R115, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R115, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R115, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R115, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R115, CTRL_ALU(1)
%else
    S_LOP3_3I           R0, R0, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R1, R1, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R2, R2, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R3, R3, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R4, R4, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R5, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R6, R6, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R7, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)

    S_HADD2_R           R0, R0, R117, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R117, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R117, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R117, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R117, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R117, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R117, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R117, CTRL_ALU(1)
%endif

    S_HFMA2_NEGC_R      R0, R14, R0, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R1, R14, R1, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R2, R14, R2, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R3, R14, R3, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R4, R14, R4, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R5, R14, R5, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R6, R14, R6, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R7, R14, R7, R15, CTRL_ALU(6)

    S_STS_128           R100, 0, R0, CTRL_RD(5, 1)
    S_STS_128           R101, 0, R4, CTRL_RD(5, 2)
%endmacro
%macro EMIT_PF_PACK_STORE_X16 1
    S_NOP               CTRL_WAIT((%1) | 32, 1)
    S_F32_TO_F16_PACK   R0, R33, R32, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R1, R35, R34, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R2, R37, R36, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R3, R39, R38, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R4, R41, R40, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R5, R43, R42, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R6, R45, R44, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R7, R47, R46, CTRL_ALU(1), PRED_P0
    S_MOV_I             R0, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R1, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R2, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R3, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R4, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R5, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R6, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R7, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R102, 0, R0, CTRL_RD(5, 1)
    S_STS_128           R103, 0, R4, CTRL_RD(5, 4)
%endmacro
%macro EMIT_PF_HMMA_64x64_BK32_DB 0
    S_LDSM_16_M88_4     R0,  R96, 0x000, CTRL_WR(2, 1)      ; A0_k0
    S_LDSM_16_M88_4     R4,  R96, 0x400, CTRL_WR(2, 1)      ; A1_k0
    S_LDSM_16_M88_4     R8,  R98, 0x000, CTRL_WR(2, 1)      ; B01_k0
    S_LDSM_16_M88_4     R12, R98, 0x400, CTRL_WR(2, 1)      ; B23_k0

    S_LDSM_16_M88_4     R16, R97, 0x000, CTRL_WR(3, 1)      ; A0_k1
    S_LDSM_16_M88_4     R20, R97, 0x400, CTRL_WR(3, 1)      ; A1_k1
    S_LDSM_16_M88_4     R24, R99, 0x000, CTRL_WR(3, 1)      ; B01_k1
    S_LDSM_16_M88_4     R28, R99, 0x400, CTRL_WR(3, 2)      ; B23_k1

    S_HMMA_16816_F32    R64, R0,  R8,  R64, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R68, R0,  R10, R68, CTRL_ALU(4)
    S_HMMA_16816_F32    R72, R0,  R12, R72, CTRL_ALU(4)
    S_HMMA_16816_F32    R76, R0,  R14, R76, CTRL_ALU(4)
    S_HMMA_16816_F32    R80, R4,  R8,  R80, CTRL_ALU(4)
    S_HMMA_16816_F32    R84, R4,  R10, R84, CTRL_ALU(4)
    S_HMMA_16816_F32    R88, R4,  R12, R88, CTRL_ALU(4)
    S_HMMA_16816_F32    R92, R4,  R14, R92, CTRL_ALU(4)

    S_HMMA_16816_F32    R64, R16, R24, R64, CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    R68, R16, R26, R68, CTRL_ALU(4)
    S_HMMA_16816_F32    R72, R16, R28, R72, CTRL_ALU(4)
    S_HMMA_16816_F32    R76, R16, R30, R76, CTRL_ALU(4)
    S_HMMA_16816_F32    R80, R20, R24, R80, CTRL_ALU(4)
    S_HMMA_16816_F32    R84, R20, R26, R84, CTRL_ALU(4)
    S_HMMA_16816_F32    R88, R20, R28, R88, CTRL_ALU(4)
    S_HMMA_16816_F32    R92, R20, R30, R92, CTRL_ALU(4)
%endmacro
%macro EMIT_PF_TRANSPOSE_TO_SMEM 0
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)                        ; >=24c after final HMMA
    S_BAR_SYNC          CTRL_ALU(6)

    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)

    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)
    S_SHF_R_U32_I       R5, R4, 1, CTRL_ALU(1)              ; warp_m
    S_LOP3_I            R6, R4, 1, LOP3_AND, CTRL_ALU(1)    ; warp_n
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t (0..3)

    S_IMAD_I            R9,  R5, 32, R7, CTRL_ALU(1)        ; m0
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)             ; t * 2
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)             ; sw = t * 8
    S_IMAD_I            R10, R6, 32, R10, CTRL_ALU(1)       ; b0
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6) ; m0_swiz
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)
    S_IMAD_I            R12, R10, 256, R9, CTRL_ALU(6)      ; ep0
    S_LOP3_I            R13, R12, 32, LOP3_XOR, CTRL_ALU(1) ; ep1
    S_LOP3_I            R14, R12, 64, LOP3_XOR, CTRL_ALU(1) ; ep2
    S_LOP3_I            R15, R12, 96, LOP3_XOR, CTRL_ALU(6) ; ep3

    S_STS               R12, 0,    R64, CTRL_ALU(1)
    S_STS               R12, 256,  R65, CTRL_ALU(1)
    S_STS               R13, 0,    R66, CTRL_ALU(1)
    S_STS               R13, 256,  R67, CTRL_ALU(1)
    S_STS               R12, 2048, R68, CTRL_ALU(1)
    S_STS               R12, 2304, R69, CTRL_ALU(1)
    S_STS               R13, 2048, R70, CTRL_ALU(1)
    S_STS               R13, 2304, R71, CTRL_ALU(1)
    S_STS               R12, 4096, R72, CTRL_ALU(1)
    S_STS               R12, 4352, R73, CTRL_ALU(1)
    S_STS               R13, 4096, R74, CTRL_ALU(1)
    S_STS               R13, 4352, R75, CTRL_ALU(1)
    S_STS               R12, 6144, R76, CTRL_ALU(1)
    S_STS               R12, 6400, R77, CTRL_ALU(1)
    S_STS               R13, 6144, R78, CTRL_ALU(1)
    S_STS               R13, 6400, R79, CTRL_ALU(1)

    S_STS               R14, 0,    R80, CTRL_ALU(1)
    S_STS               R14, 256,  R81, CTRL_ALU(1)
    S_STS               R15, 0,    R82, CTRL_ALU(1)
    S_STS               R15, 256,  R83, CTRL_ALU(1)
    S_STS               R14, 2048, R84, CTRL_ALU(1)
    S_STS               R14, 2304, R85, CTRL_ALU(1)
    S_STS               R15, 2048, R86, CTRL_ALU(1)
    S_STS               R15, 2304, R87, CTRL_ALU(1)
    S_STS               R14, 4096, R88, CTRL_ALU(1)
    S_STS               R14, 4352, R89, CTRL_ALU(1)
    S_STS               R15, 4096, R90, CTRL_ALU(1)
    S_STS               R15, 4352, R91, CTRL_ALU(1)
    S_STS               R14, 6144, R92, CTRL_ALU(1)
    S_STS               R14, 6400, R93, CTRL_ALU(1)
    S_STS               R15, 6144, R94, CTRL_ALU(1)
    S_STS               R15, 6400, R95, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

%macro GROUPED_SETUP 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm_idx
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; expert e
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    S_S2R               R125, SR_CTAID_Z, CTRL_WR(5, 1)     ; z_tile (bar 5)

    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; exp_cnt_va
    S_MOV_C0            R5,  0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R4,R2,4,R4,CTRL_WAIT(4,6)
    S_LDG_E R126,R4,0,CTRL_WR(4,1)
    S_SHL_I R127,R2,9,CTRL_ALU(6) ; each expert has 512 slot indices

    ; Early exit if t_base = ctaid_z * 64 >= cnt (covers cnt==0 AND unused z tiles, CTA-uniform!)
    S_SHL_I             R125, R125, 6, CTRL_WAIT(48, 6)     ; wait bar 4+5 -> t_base
    S_ISETP_U32_R       CMP_GE, P0, R125, R126, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R15,  0x198, CTRL_ALU(1)            ; M
    S_MOV_C0            R62,  0x19c, CTRL_ALU(1)            ; K
    S_MOV_C0            R16,  0x1a0, CTRL_ALU(1)            ; W_row_stride
    S_MOV_C0            R122, 0x168, CTRL_ALU(1)            ; W_va
    S_MOV_C0            R123, 0x16c, CTRL_ALU(1)
    S_MOV_I             R112, 1, CTRL_ALU(1)
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)       ; +1024h2
    S_MOV_I             R115, 0xe400e400, CTRL_ALU(1)       ; -1024h2
    S_MOV_I             R116, 0x54005400, CTRL_ALU(1)       ; +64h2
    S_MOV_I             R117, 0xd400d400, CTRL_ALU(1)       ; -64h2
    S_MOV_I             R118, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R119, F32_MAGIC_B1, CTRL_ALU(4)

    S_SHF_R_U32_I       R124, R0, 1, CTRL_WAIT(11, 1)       ; row_ld (wait bar 0,1,3)
    S_LOP3_I            R63, R0, 1, LOP3_AND, CTRL_ALU(1)  ; half
    S_SHF_R_U32_I       R111, R62, 6, CTRL_ALU(6)          ; n_chunks = K / 64

    ; g_blk_base (R122:R123) = W_va + (e * M + bm_idx * 64 + row_ld) * W_row_stride
    S_IMAD_I            R17, R1, 64, R124, CTRL_ALU(6)      ; m_row
    S_IMAD_R            R17, R2, R15, R17, CTRL_ALU(6)      ; e*M + m_row
    S_IMAD_WIDE_U32_R   R122, R17, R16, R122, CTRL_ALU(6)   ; g_blk_base

    S_MOV_R             R13, R124, CTRL_ALU(1)
    S_MOV_R             R14, R63, CTRL_ALU(4)
    EMIT_PF_SMEM_SWIZZLE_OFFSETS

    ; Each live z tile owns at most 64 routed rows.

    %assign _acc_i 64
    %rep 32
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep

    ; Reset SMEM offsets to Stage 0 and Q4_K pointers to k_chunk = 0
    S_LOP3_I            R96,  R96,  0xffffdfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R97,  R97,  0xffffdfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R98,  R98,  0xffffdfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R99,  R99,  0xffffdfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R100, R100, 0xffffdfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0xffffdfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0xffffdfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0xffffdfff, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R106, R122, CTRL_ALU(1)
    S_MOV_R             R107, R123, CTRL_ALU(1)
    S_SHL_I             R20,  R63, 4, CTRL_ALU(6)          ; half * 16
    S_IADD3_I           R20,  R20, 16, RZ, CTRL_ALU(6)      ; 16 + half * 16
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_qs_ptr
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; k_chunk = 0

    ; Gather tok_id = sorted_tok[off + t_base + row_ld] if (t_base + row_ld < cnt)
    S_IADD3_R           R18, R125, R124, RZ, CTRL_ALU(6)    ; t_loc
    S_ISETP_U32_R       CMP_LT, P0, R18, R126, CTRL_YLD(13) ; P0 = (t_loc < cnt) (PERSISTENT!)
    S_IADD3_R           R18, R127, R18, RZ, CTRL_ALU(6)     ; idx = off + t_loc
    S_MOV_C0            R4,  0x190, CTRL_ALU(1)             ; sorted_tok_va
    S_MOV_C0            R5,  0x194, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R4,  R18, 4, R4, CTRL_ALU(6), PRED_P0
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_LDG_E             R19, R4, 0, CTRL_WR(4, 1), PRED_P0  ; tok_id (bar 4)
    S_MOV_C0            R104, 0x170, CTRL_ALU(1)            ; X_va
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_SHL_I             R20,  R63, 4, CTRL_ALU(4)          ; half * 16
    S_NOP               CTRL_WAIT(16, 1)                    ; wait bar 4 (tok_id)
    S_MOV_C0 R18,0x1a4,CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE,P3,R18,2,CTRL_YLD(13)
    S_SHF_R_U32_I R19,R19,3,CTRL_ALU(6),PRED_P3 ; gate/up read the token, down reads its route
    S_IMAD_R            R19,  R19, R62, R20, CTRL_ALU(6)   ; tok_id * K + half * 16
    S_IMAD_WIDE_U32_I   R104, R19, 4, R104, CTRL_ALU(6)     ; g_x_ptr
%endmacro

%macro GROUPED_EPILOGUE 0
    EMIT_PF_TRANSPOSE_TO_SMEM

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; gate_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x1a4, CTRL_ALU(1)             ; mode
    S_MOV_I             R44, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R45, F32_POS_80, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_NE, P4, R17, 0, CTRL_YLD(13)    ; P4 = (mode == 1)
    S_ISETP_U32_I       CMP_EQ,P3,R17,2,CTRL_YLD(13)
    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)  ; m4_idx
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; b_loc (0..7)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4..60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)   ; m_glob (wait bar 1+2)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)       ; &Y[0, m_glob]
    S_IMAD_WIDE_U32_I   R14, R21, 4, R14, CTRL_ALU(1), PRED_NP3 ; &gate[0, m_glob]
    S_MOV_I             R25, 0, CTRL_ALU(6)                 ; iter = 0..7

.q4m_ep_lp:
    S_IADD3_R           R26, R125, R20, RZ, CTRL_ALU(6)     ; t_loc = t_base + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R126, CTRL_YLD(13)
    S_BRA               .q4m_ep_tile_end, PRED_NP0, CTRL_ALU(5)

    S_IADD3_R           R26, R127, R26, RZ, CTRL_ALU(6)     ; idx = off + t_loc
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)

    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)  ; wait prev STG rd_bar 2
    S_MOV_C0 R46,0x190,CTRL_ALU(1)
    S_MOV_C0 R47,0x194,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R46,R26,4,R46,CTRL_ALU(6)
    ; The immediately dependent IMAD needs the LDG write barrier armed.
    S_LDG_E R50,R46,0,CTRL_WR(1,6)
    S_IMAD_R            R30, R50, R16, RZ, CTRL_WAIT(2,6)      ; idx * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[idx, m_glob]
    S_BRA               .q4m_ep_store, PRED_NP4, CTRL_ALU(5)

    S_BRA .weighted_down,PRED_P3,CTRL_ALU(5)
    ; mode == 1: load g = gate[idx, m_glob..+3] and compute silu(g) * acc
    S_IMAD_WIDE_U32_I   R52, R30, 4, R14, CTRL_YLD(12)       ; &gate[idx, m_glob]
    S_LDG_E_128         R36, R52, 0, CTRL_WR(1, 4)
    S_FMUL_I            R40, R36, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R41, R37, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R42, R38, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R43, R39, F32_NEG_LOG2E, CTRL_ALU(4)
    S_FMAX_R            R40, R40, R44, CTRL_ALU(1)
    S_FMAX_R            R41, R41, R44, CTRL_ALU(1)
    S_FMAX_R            R42, R42, R44, CTRL_ALU(1)
    S_FMAX_R            R43, R43, R44, CTRL_ALU(6)
    S_FMIN_R            R40, R40, R45, CTRL_ALU(1)
    S_FMIN_R            R41, R41, R45, CTRL_ALU(1)
    S_FMIN_R            R42, R42, R45, CTRL_ALU(1)
    S_FMIN_R            R43, R43, R45, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R40, R40, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R41, R41, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R42, R42, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R43, R43, CTRL_WR(5, 4)
    S_FADD_I            R40, R40, F32_ONE, CTRL_WAIT(60, 1)
    S_FADD_I            R41, R41, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R42, R42, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R43, R43, F32_ONE, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R40, R40, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R42, R42, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R43, R43, CTRL_WR(5, 4)
    S_FMUL_R            R40, R36, R40, CTRL_WAIT(61, 1)      ; wait bar 0 + bar 3
    S_FMUL_R            R41, R37, R41, CTRL_ALU(1)
    S_FMUL_R            R42, R38, R42, CTRL_ALU(1)
    S_FMUL_R            R43, R39, R43, CTRL_ALU(4)
    S_FMUL_R            R32, R32, R40, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R41, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R42, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R43, CTRL_ALU(4)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)
    S_BRA               .q4m_ep_next, PRED_PT, CTRL_ALU(5)

.weighted_down:
    S_IMAD_WIDE_U32_I R52,R50,4,R14,CTRL_ALU(6)
    S_LDG_E R36,R52,0,CTRL_WR(1,6)
    S_FMUL_R R32,R32,R36,CTRL_WAIT(3,1)
    S_FMUL_R R33,R33,R36,CTRL_ALU(1)
    S_FMUL_R R34,R34,R36,CTRL_ALU(1)
    S_FMUL_R R35,R35,R36,CTRL_ALU(6)
.q4m_ep_store:
    S_STG_E_128         R28, 0, R32, CTRL_RD_WAIT(2, 1, 4)

.q4m_ep_next:
    S_IADD3_I           R20, R20, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 8, CTRL_YLD(13)
    S_BRA               .q4m_ep_lp, PRED_P1, CTRL_ALU(5)

.q4m_ep_tile_end:
    S_NOP               CTRL_WAIT(4, 1)                     ; wait final STG rd_bar 2
.q4m_done:
    FINISH
%endmacro

KERNEL k_grouped_q4k
    GROUPED_SETUP
    ; --- Prologue: super-block 0 hdr + chunk 0 qs + X_lo -> Stage 0 ---
    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1)
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_Q4K_UNPACK_HDR 2
    EMIT_PF_Q4K_DEQUANT_16_STORE 0, 1
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.q4m_k_lp:
    ; Phase A: Compute lo-half (16 HMMAs) while prefetching X_hi
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_HMMA_64x64_BK32_DB
    EMIT_PF_Q4K_DEQUANT_16_STORE 1, 0
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R96,  R96,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R97,  R97,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R98,  R98,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R99,  R99,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Phase B: Compute hi-half (16 HMMAs) while prefetching next chunk
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .q4m_no_pf, PRED_NP4, CTRL_ALU(5)

    S_LOP3_I            R0, R110, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R106, R112, Q4K_BLOCK_BYTES, R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 48, R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(6), PRED_NP5

    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1), PRED_P5
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.q4m_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .q4m_ep, PRED_NP4, CTRL_ALU(5)

    S_BRA               .q4m_same_sb, PRED_NP5, CTRL_ALU(5)
    EMIT_PF_Q4K_UNPACK_HDR 2
.q4m_same_sb:
    EMIT_PF_Q4K_DEQUANT_16_STORE 0, 1
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R96,  R96,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R97,  R97,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R98,  R98,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R99,  R99,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .q4m_k_lp, PRED_PT, CTRL_ALU(5)

    ; --- Tile Epilogue: mode=0 -> sgate[off+t, m]; mode=1 -> silu(sgate)*acc -> sup[off+t, m] ---
.q4m_ep:
    GROUPED_EPILOGUE

%include "grouped_q6.inc"
