; Routed Q4_K Gate/Up for one token, with a Q8_1 input shared by all ranks.
; Grid Y selects a rank. The router writes its expert ID at c0[0x198].
%macro Q4_GATE_UP_ROWS 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_S2R               R46, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; w_up_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x194, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)          ; acc_g
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(4)          ; acc_u

    S_MOV_C0            R48, 0x198, CTRL_ALU(1)
    S_MOV_C0            R49, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R46, 4, R48, CTRL_WAIT(4, 6)
    S_LDG_E             R47, R48, 0, CTRL_WR(2, 1)
    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_R            R47, R47, R2, R1, CTRL_WAIT(4, 6)
    S_IMAD_R            R1, R46, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R6,  R47, R4, R6,  CTRL_ALU(1)       ; gate_blk
    S_IMAD_WIDE_U32_R   R14, R47, R4, R14, CTRL_ALU(6)       ; up_blk
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6,  CTRL_ALU(1)        ; gate_qs
    S_IMAD_WIDE_U32_I   R22, R5, 1, R14, CTRL_ALU(2)        ; up_qs

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)             ; c
    S_LOP3_I            R16, R0, 7, LOP3_AND, CTRL_ALU(6)   ; sub
    S_SHL_I             R16, R16, 2, CTRL_ALU(6)
    S_IMAD_I            R16, R5, 64, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R16, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R5, 16, R12, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    ; Prologue: load Block 0 (Gate -> bar 1, Up -> bar 2, X -> bar 3, Xds -> bar 4)
    S_LDG_E_128         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R24, R14, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R28, R22, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R21, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R21, Q4K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R21, Q4K_BLOCK_BYTES, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R21, 256,             R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 64,              R12, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

.q4sw8_lp:
    ; Compute Gate[k], then immediately prefetch Gate[k+1] while Up[k] computes!
    EMIT_Q4K_DP4A_COMPUTE 16, 20, 2, R29
    S_LDG_E_128         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1

    EMIT_Q4K_DP4A_COMPUTE 24, 28, 4, R44
    S_BRA               .q4sw8_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R24, R14, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R28, R22, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R21, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R21, Q4K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R21, Q4K_BLOCK_BYTES, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R21, 256,             R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 64,              R12, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q4sw8_lp, PRED_PT, CTRL_ALU(5)

.q4sw8_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R44, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R44, R44, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R44, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

KERNEL k_moe_gate_up_dp4a_softmax
    ; One warp normalizes the ranked logits while the other warps compute
    ; the expert activations. Down consumes both in the next QMD.
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_LOP3_R R1, R1, R2, LOP3_OR, CTRL_WAIT(7, 6)
    S_ISETP_U32_I CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA .project, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I CMP_GE, P0, R0, 32, CTRL_WAIT_YLD(1, 13)
    S_BRA .project, PRED_P0, CTRL_ALU(5)
    S_MOV_C0 R8, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R9, 0x1a4, CTRL_ALU(1)
    S_MOV_C0 R12, 0x1a8, CTRL_ALU(1)
    S_LOP3_I R2, R0, 7, LOP3_AND, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E R13, R8, 0, CTRL_WR(0, 4)
    S_SHFL_IDX R14, R13, 0, CTRL_WR_WAIT(1, 1, 4)
    S_FSUB_R R13, R13, R14, CTRL_WAIT(2, 6)
    S_FMUL_I R13, R13, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R13, R13, CTRL_WR(2, 4)
    S_MOV_R R15, R13, CTRL_WAIT(4, 6)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY R14, R15, _d, CTRL_WR(0, 4)
        S_FADD_R R15, R15, R14, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_MUFU MUFU_RCP, R15, R15, CTRL_WR(2, 4)
    S_FMUL_R R15, R15, R12, CTRL_WAIT(4, 6)
    S_FMUL_R R13, R13, R15, CTRL_ALU(6)
    S_ISETP_U32_I CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_STG_E R8, 0, R13, CTRL_RD(5, 2), PRED_P0
    S_BRA .project, PRED_PT, CTRL_WAIT(32, 5)
    KERNEL_ALIGN
.project:
    Q4_GATE_UP_ROWS

KERNEL k_moe_gate_up_dp4a
    Q4_GATE_UP_ROWS


; Eight warps independently rank eight expert IDs against all 256 scores.
; The lower ID wins equal logits. Each winning warp owns a unique output slot.
KERNEL k_router_rank256
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R6, 0x168, CTRL_ALU(1)
    S_MOV_C0 R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x170, CTRL_ALU(1)
    S_MOV_C0 R9, 0x174, CTRL_ALU(1)
    S_SHF_R_U32_I R2, R0, 5, CTRL_WAIT(1, 1)
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R2, R1, 8, R2, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I R10, R2, 4, R4, CTRL_ALU(6)
    S_LDG_E R13, R10, 0, CTRL_WR(5, 1)
    S_IMAD_WIDE_U32_I R4, R0, 4, R4, CTRL_ALU(6)
    %assign _i 0
    %rep 8
        S_LDG_E (24+_i), R4, (_i*128), CTRL_WR((_i/2), 1)
        %assign _i _i+1
    %endrep
    S_MOV_I R18, 0, CTRL_ALU(1)
    S_NOP CTRL_WAIT(47, 1)
    %assign _i 0
    %rep 8
        S_IADD3_I R14, R0, (_i*32), RZ, CTRL_ALU(6)
        S_ISETP_U32_R CMP_LT, P1, R14, R2, CTRL_YLD(13)
        S_FSETP_R CMP_GT, P0, (24+_i), R13, CTRL_YLD(13)
        S_FSETP_R CMP_GE, P0, (24+_i), R13, CTRL_YLD(13), PRED_P1
        S_VOTE_ANY R16, P2, P0, CTRL_YLD(13)
        S_POPC R17, R16, CTRL_WR(4, 4)
        S_IADD3_R R18, R18, R17, RZ, CTRL_WAIT(16, PAD120(4, 1))
        %assign _i _i+1
    %endrep
    S_ISETP_U32_I CMP_GE, P0, R18, 8, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R6, R18, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R18, 4, R8, CTRL_ALU(6)
    S_STG_E R6, 0, R2, CTRL_ALU(1)
    S_STG_E R8, 0, R13, CTRL_ALU(4)
    FINISH


; Decode router with K=2048. A CTA streams one row and holds eight values per lane.
KERNEL k_router_gemv2048
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R8, 0x168, CTRL_ALU(1)
    S_MOV_C0 R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(1)
    S_MOV_C0 R2, 0x178, CTRL_ALU(6)
    S_ISETP_U32_R CMP_EQ, P3, R1, R2, CTRL_WAIT_YLD(2, 13)
    S_IMAD_WIDE_U32_I R4, R1, 8192, R4, CTRL_ALU(1), PRED_NP3
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(1), PRED_NP3
    S_MOV_C0 R4, 0x188, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R5, 0x18c, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R10, 0x190, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R11, 0x194, CTRL_ALU(6), PRED_P3
    S_IMAD_WIDE_U32_I R4, R0, 16, R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I R8, R0, 16, R8, CTRL_ALU(6)
    S_LDG_E_128 R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_128 R20, R4, 4096, CTRL_WR(1, 1)
    S_LDG_E_128 R24, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_128 R28, R8, 4096, CTRL_WR(3, 1)
    S_SHF_R_U32_I R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R3, R3, 2, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_FMUL_R R12, R16, R24, CTRL_WAIT(5, 1)
    S_FMUL_R R13, R17, R25, CTRL_ALU(1)
    S_FMUL_R R14, R18, R26, CTRL_ALU(1)
    S_FMUL_R R15, R19, R27, CTRL_ALU(4)
    S_FFMA_R R12, R20, R28, R12, CTRL_WAIT(10, 1)
    S_FFMA_R R13, R21, R29, R13, CTRL_ALU(1)
    S_FFMA_R R14, R22, R30, R14, CTRL_ALU(1)
    S_FFMA_R R15, R23, R31, R15, CTRL_ALU(4)
    S_FADD_R R12, R12, R13, CTRL_ALU(1)
    S_FADD_R R14, R14, R15, CTRL_ALU(4)
    S_FADD_R R12, R12, R14, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R16, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R16, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_STS R3, 0, R12, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_LDS_128 R16, RZ, 0, CTRL_WR(0, 1)
    S_LDS_128 R20, RZ, 16, CTRL_WR(1, 4)
    S_FADD_R R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R R18, R18, R19, CTRL_ALU(1)
    S_FADD_R R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R R22, R22, R23, CTRL_ALU(4)
    S_FADD_R R16, R16, R18, CTRL_ALU(1)
    S_FADD_R R20, R20, R22, CTRL_ALU(4)
    S_FADD_R R16, R16, R20, CTRL_ALU(6)
    S_STG_E R10, 0, R16, CTRL_ALU(4)
    FINISH

; Shared Q8 gate and up, K=2048. Four warps cover a whole pair of rows.
KERNEL k_shared_gu_q8_dp4a
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R6, 0x188, CTRL_ALU(1)
    S_MOV_C0 R7, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x1d0, CTRL_ALU(1)
    S_MOV_C0 R9, 0x1d4, CTRL_ALU(1)
    S_MOV_C0 R10, 0x1d8, CTRL_ALU(1)
    S_MOV_C0 R11, 0x1dc, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R1, 2176, R4, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I R6, R1, 2176, R6, CTRL_ALU(1)
    S_SHF_R_U32_I R2, R0, 1, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I R12, R2, 2, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R14, R2, 2, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R0, 16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R0, 16, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R0, 16, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R2, 8, R10, CTRL_ALU(6)
    S_LDG_E_128 R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_128 R20, R6, 0, CTRL_WR(1, 1)
    S_LDG_E_128 R24, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_U16 R28, R12, 2048, CTRL_WR(3, 1)
    S_LDG_E_U16 R29, R14, 2048, CTRL_WR(4, 1)
    S_LDG_E R30, R10, 0, CTRL_WR(5, 1)
    S_SHF_R_U32_I R2, R0, 5, CTRL_ALU(1)
    S_LOP3_I R3, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IDP4A_S8 R32, R16, R24, RZ, CTRL_WAIT(5, 1)
    S_IDP4A_S8 R33, R20, R24, RZ, CTRL_WAIT(2, 4)
    %assign _i 1
    %rep 3
        S_IDP4A_S8 R32, (16+_i), (24+_i), R32, CTRL_ALU(1)
        S_IDP4A_S8 R33, (20+_i), (24+_i), R33, CTRL_ALU(4)
        %assign _i _i+1
    %endrep
    S_I2F_S32 R32, R32, CTRL_WR(0, 1)
    S_I2F_S32 R33, R33, CTRL_WR(1, 1)
    S_F16_TO_F32_H0 R28, R28, CTRL_WAIT(8, 1)
    S_F16_TO_F32_H0 R29, R29, CTRL_WAIT(16, 4)
    S_FMUL_R R28, R28, R30, CTRL_WAIT(32, 1)
    S_FMUL_R R29, R29, R30, CTRL_ALU(4)
    S_FMUL_R R32, R32, R28, CTRL_WAIT(1, 1)
    S_FMUL_R R33, R33, R29, CTRL_WAIT(2, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R34, R32, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY R35, R33, _d, CTRL_WR(1, 4)
        S_FADD_R R32, R32, R34, CTRL_WAIT(1, 1)
        S_FADD_R R33, R33, R35, CTRL_WAIT(2, 6)
        %assign _d (_d>>1)
    %endrep
    S_SHL_I R2, R2, 2, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P0, R3, 0, CTRL_YLD(13)
    S_STS R2, 0, R32, CTRL_ALU(1), PRED_P0
    S_STS R2, 16, R33, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_LDS_128 R16, RZ, 0, CTRL_WR(0, 1)
    S_LDS_128 R20, RZ, 16, CTRL_WR(1, 1)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(1)
    S_FADD_R R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R R18, R18, R19, CTRL_ALU(1)
    S_FADD_R R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R R22, R22, R23, CTRL_ALU(4)
    S_FADD_R R16, R16, R18, CTRL_ALU(1)
    S_FADD_R R20, R20, R22, CTRL_ALU(4)
    S_FMUL_I R24, R16, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R24, R24, CTRL_WR(0, 4)
    S_FADD_I R24, R24, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU MUFU_RCP, R24, R24, CTRL_WR(0, 4)
    S_FMUL_R R16, R16, R24, CTRL_WAIT(1, 4)
    S_FMUL_R R16, R16, R20, CTRL_ALU(6)
    S_STG_E R10, 0, R16, CTRL_ALU(4)
    FINISH
