; Retain logits above a lower bound for the kth score. Each of the 64
; disjoint argmax partitions contributes one distinct witness. Emit the
; original score at its token index and a 32-token membership mask.
align 256
global k_sample_candidates
k_sample_candidates:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1) ; partition maxima
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1) ; device logits
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1) ; host scores
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1) ; host masks
    S_MOV_C0            R9, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1) ; vocabulary size
    S_MOV_C0            R11, 0x184, CTRL_ALU(1) ; bound cap
    S_LOP3_I            R12, R0, 31, LOP3_AND, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R2, R12, 4, R2, CTRL_ALU(6)
    S_LDG_E             R14, R2, 0, CTRL_WR(0, 1)
    S_LDG_E             R15, R2, 128, CTRL_WR(0, 1)
    ; Each warp processes four consecutive, 32-element spans.
    S_SHF_R_U32_I       R17, R0, 5, CTRL_WAIT(2, 6)
    S_IMAD_I            R13, R1, 8, R17, CTRL_ALU(6)
    S_IMAD_I            R13, R13, 128, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)
    %assign _v 0
    %rep 4
        S_IADD3_I       R20, R13, 32*_v, RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LT, P0, R20, R10, CTRL_YLD(13)
        S_MOV_I         (24+_v), 0xff800000, CTRL_ALU(6)
        S_LDG_E         (24+_v), R4, 128*_v, CTRL_WR(1, 1), PRED_P0
        %assign _v _v+1
    %endrep
    S_FMIN_R            R14, R14, R15, CTRL_WAIT(1, 6)
    %assign _s 16
    %rep 5
        S_SHFL_BFLY     R15, R14, _s, CTRL_WR(0, 2)
        S_FMIN_R        R14, R14, R15, CTRL_WAIT(1, 6)
        %assign _s (_s >> 1)
    %endrep
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)
    S_FSETP_R           CMP_LT, P0, R14, RZ, CTRL_YLD(13)
    S_SEL_R             R21, R22, R21, P0, CTRL_ALU(6)
    S_FMUL_R            R14, R14, R21, CTRL_ALU(6)
    S_FMIN_R            R14, R14, R11, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R12, 0, CTRL_YLD(13)
    S_SHL_I             R19, R17, 4, CTRL_WAIT(2, 6)
    %assign _v 0
    %rep 4
        S_IADD3_I       R20, R13, 32*_v, RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LT, P0, R20, R10, CTRL_YLD(13)
        S_FSETP_R       CMP_GE, P1, (24+_v), R14, CTRL_YLD(13)
        ; Invalid lanes compare against -infinity when filtering is disabled.
        S_ISETP_U32_R   CMP_LT, P1, R20, R10, CTRL_YLD(13), PRED_P1
        dq 0x7806 | (R18 << 16)
        dq (7 << 17) | (P1 << 23) | (1 << 8) | CTRL_WAIT(WB120(8), 6) ; SM120: previous STS read R18
        S_STG_E         R6, 128*_v, (24+_v), CTRL_ALU(1), PRED_P1
        S_STS           R19, 4*_v, R18, CTRL_RD(RB120(3), 6), PRED_P2
        %assign _v _v+1
    %endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)
    S_ISETP_U32_I       CMP_NE, P0, R17, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHL_I             R19, R12, 2, CTRL_ALU(6)
    S_LDS               R18, R19, 0, CTRL_WR(0, 1)
    S_IMAD_I            R20, R1, 32, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R20, 4, R8, CTRL_ALU(6)
    S_STG_E             R8, 0, R18, CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
