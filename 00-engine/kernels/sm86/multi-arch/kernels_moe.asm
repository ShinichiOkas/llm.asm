bits 64
%include "sass_sm86.inc"
%include "sass_qwen35_ext.inc"
section .rodata align=256

%macro EMIT_Q4K_COMPUTE_BLK 3
    S_SHF_R_U32_I       R31, %2, 16, CTRL_WAIT(%3, 1)
    S_LOP3_3I           R24, %2, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R26, R31, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_LOP3_3I           R24, %2,  0x00f0, R39, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2,  0xf000, R2,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R26, R31, 0x00f0, R39, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0xf000, R2,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1H, CTRL_ALU(1)

    S_FMUL_R            R35, R24, R20, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R31, R22, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, (%1 + 3), 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R31, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 2), R45,      0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(3), PRED_P4

    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R24, (%1 + 1), 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, (%1 + 2), 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R31, (%1 + 1), 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R45, (%1 + 2), 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R45, R45, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R31, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R45, R36, R34, CTRL_ALU(4)
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(3)
%endmacro
KERNEL k_gemv_f32_4w
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R36, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M0
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride (K * 4)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w0_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R30, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R38, R0, 5, CTRL_WAIT(7, 1)     ; warp (0..3), wait bars 0+1+2
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)

    ; Select W0[ctaid_x] vs W1[0] if ctaid_x >= M0
    S_ISETP_U32_R       CMP_GE, P3, R1, R2, CTRL_YLD(13)
    S_BRA               .f32_4w_w0, PRED_NP3, CTRL_ALU(5)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(4)
    S_BRA               .f32_4w_ptr, PRED_PT, CTRL_ALU(5)
.f32_4w_w0:
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
.f32_4w_ptr:
    ; Each thread steps by 128*4 = 512 floats (128 threads x 4 floats via LDG.E.128)
    S_IMAD_R            R10, R36, R3, RZ, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R8, R10, 4, R8, CTRL_ALU(6)
    S_SHL_I             R11, R38, 5, CTRL_ALU(6)        ; warp * 32
    S_IADD3_R           R11, R11, R0, RZ, CTRL_ALU(6)   ; tid (0..127)
    S_SHL_I             R11, R11, 2, CTRL_ALU(6)        ; elem = tid * 4

    S_ISETP_U32_R       CMP_GE, P0, R11, R3, CTRL_YLD(13)
    S_BRA               .f32_4w_reduce, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R6, R11, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R11, 4, R8, CTRL_ALU(6)

.f32_4w_lp:
    S_LDG_E_128         R16, R6, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R20, R8, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6, R28, 2048, R6, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R8, R28, 2048, R8, CTRL_ALU(1)
    S_IADD3_I           R11, R11, 512, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R11, R3, CTRL_ALU(4)
    S_FFMA_R            R29, R16, R20, R29, CTRL_WAIT(6, 1)
    S_FFMA_R            R30, R17, R21, R30, CTRL_ALU(3)
    S_FFMA_R            R29, R18, R22, R29, CTRL_ALU(1)
    S_FFMA_R            R30, R19, R23, R30, CTRL_ALU(4)
    S_BRA               .f32_4w_lp, PRED_P1, CTRL_ALU(5)

    S_FADD_R            R29, R29, R30, CTRL_ALU(6)

.f32_4w_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R14, R38, 2, CTRL_ALU(6)
    S_STS               R14, 0, R29, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS_128           R20, RZ, 0, CTRL_WR(0, 1)
    S_BRA               .f32_4w_y1, PRED_P3, CTRL_ALU(5)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_IMAD_R            R12, R36, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(2)
    S_BRA               .f32_4w_st, PRED_PT, CTRL_ALU(5)
.f32_4w_y1:
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R36, 4, R6, CTRL_ALU(2)
.f32_4w_st:
    S_FADD_R            R29, R20, R21, CTRL_WAIT(1, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH
KERNEL k_moe_router_topk_256
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; logits_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; ids_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; prob_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; experts
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; topk
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; expert_scale
    S_MOV_I             R13, F32_NEG_INF, CTRL_ALU(1)   ; my_val default = -inf
    S_MOV_I             R14, 0, CTRL_ALU(1)             ; r = 0
    S_MOV_I             R15, F32_ZERO, CTRL_ALU(1)      ; m0
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(4)      ; sum_p

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(3, 1) ; lane (0..31)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_IMAD_R            R20, R1, R10, R0, CTRL_ALU(6)   ; b*experts + tid
    S_IMAD_WIDE_U32_I   R4, R20, 4, R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R0, R10, CTRL_YLD(13)
    S_LDG_E             R13, R4, 0, CTRL_WR(0, 4), PRED_P0
    S_NOP               CTRL_WAIT(1, 1)                 ; ensure R13 ready before loop

.rt_rank_lp:
    ; 1. Warp-wide max value across 32 lanes
    S_MOV_R             R17, R13, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R17, _d, CTRL_WR(1, 4)
        S_FMAX_R        R17, R17, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    ; 2. Lowest expert ID matching warp max value (IMNMX.U32!)
    S_FSETP_R           CMP_EQ, P0, R13, R17, CTRL_YLD(13)
    S_MOV_I             R18, 0x7fffffff, CTRL_ALU(1)
    S_MOV_R             R18, R0, CTRL_ALU(6), PRED_P0
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R18, _d, CTRL_WR(1, 4)
        S_IMIN_U32_R    R18, R18, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    ; 3. Lane 0 of each warp writes (w_val, w_id) to smem[warp*8 + 0/4]
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R20, R3, 3, CTRL_ALU(6)
    S_STS               R20, 0, R17, CTRL_ALU(1), PRED_P0
    S_STS               R20, 4, R18, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    ; 4. Warp 0 reduces the 8 warp winners -> global (g_val, g_id)
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .rt_bcast, PRED_NP1, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_LT, P0, R2, 8, CTRL_YLD(13)
    S_SHL_I             R20, R2, 3, CTRL_ALU(1)
    S_MOV_I             R17, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R18, 0x7fffffff, CTRL_ALU(4)
    S_LDS               R17, R20, 0, CTRL_WR(1, 1), PRED_P0
    S_LDS               R18, R20, 4, CTRL_WR(1, 4), PRED_P0
    S_MOV_R             R19, R17, CTRL_WAIT(2, 6)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY     R20, R19, _d, CTRL_WR(1, 4)
        S_FMAX_R        R19, R19, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FSETP_R           CMP_NE, P0, R17, R19, CTRL_YLD(13)
    S_MOV_I             R18, 0x7fffffff, CTRL_ALU(6), PRED_P0
    %assign _d 4
    %rep 3
        S_SHFL_BFLY     R20, R18, _d, CTRL_WR(1, 4)
        S_IMIN_U32_R    R18, R18, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    ; Warp 0 stays 100% converged (no intra-warp branch before BAR.SYNC!); predicate STS on lane 0!
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_YLD(13)
    S_MOV_R             R15, R19, CTRL_ALU(6), PRED_P0  ; m0 = top-1 logit (uniform in Warp 0)
    S_FSUB_R            R20, R19, R15, CTRL_ALU(6)
    S_FMUL_I            R20, R20, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)
    S_SHL_I             R21, R14, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_FADD_R            R16, R16, R20, CTRL_WAIT(4, 6)  ; sum_p += p (uniform in Warp 0)
    S_STS               R21, 64,  R18, CTRL_ALU(1), PRED_P0 ; smem[64 + r*4] = win_id
    S_STS               R21, 192, R20, CTRL_ALU(1), PRED_P0 ; smem[192 + r*4] = p
    S_STS               RZ,  320, R18, CTRL_ALU(4), PRED_P0 ; smem[320] = broadcast win_id

.rt_bcast:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R21, RZ, 320, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_EQ, P0, R0, R21, CTRL_WAIT_YLD(1, 13)
    S_MOV_I             R13, F32_NEG_INF, CTRL_ALU(1), PRED_P0
    S_IADD3_I           R14, R14, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R14, R11, CTRL_YLD(13)
    S_BRA               .rt_rank_lp, PRED_P1, CTRL_ALU(5)

    ; Warp 0 computes norm_scale = expert_scale / sum_p (converged!), lane 0 stores to smem[324]
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .rt_out_sync, PRED_NP1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R12, CTRL_WAIT(1, 6)
    S_STS               RZ, 324, R16, CTRL_ALU(4), PRED_P0

.rt_out_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R0, R11, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R21, R0, 2, CTRL_ALU(6)
    S_LDS               R18, R21, 64,  CTRL_WR(0, 1)    ; id[tid]
    S_LDS               R20, R21, 192, CTRL_WR(1, 1)    ; p[tid]
    S_LDS               R22, RZ,  324, CTRL_WR(1, 1)    ; norm_scale
    S_IMAD_R            R23, R1, R11, R0, CTRL_ALU(6)   ; b*topk + tid
    S_IMAD_WIDE_U32_I   R6, R23, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R23, 4, R8, CTRL_ALU(4)
    S_FMUL_R            R20, R20, R22, CTRL_WAIT(2, 6)
    S_STG_E             R6, 0, R18, CTRL_WAIT(1, 1)
    S_STG_E             R8, 0, R20, CTRL_ALU(6)
    FINISH
KERNEL k_moe_gate_up_swiglu_q4k
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R54, SR_CTAID_Y, CTRL_WR(2, 1)  ; rank (0..topk-1)
    S_S2R               R55, SR_CTAID_Z, CTRL_WR(3, 1)  ; tok  (0..batch-1)
    S_MOV_C0            R2,  0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R3,  0x18c, CTRL_ALU(1)         ; K
    S_MOV_C0            R4,  0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R6,  0x160, CTRL_ALU(1)         ; w_gate_va
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)         ; w_up_va
    S_MOV_C0            R45, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)         ; sids_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R56, 0x194, CTRL_ALU(1)         ; topk
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)      ; acc_g
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(4)      ; acc_u

    ; Wait bar 2+3 (mask=12): slot_idx (R56) = tok * topk + rank -> load eid!
    S_IMAD_R            R56, R55, R56, R54, CTRL_WAIT(12, 6)
    S_IMAD_WIDE_U32_I   R10, R56, 4, R10, CTRL_ALU(6)
    S_LDG_E             R57, R10, 0, CTRL_WR(4, 1)      ; eid (bar 4)

    ; Wait bar 0+1 (mask=3): warp, lane, row
    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)      ; row (0..N-1)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    ; Wait bar 4 (mask=16, eid): global_row = eid * N + row
    S_IMAD_R            R57, R57, R2, R1, CTRL_WAIT(16, 6)
    S_IMAD_WIDE_U32_R   R6,  R57, R4, R6,  CTRL_ALU(1)  ; w_gate row
    S_IMAD_WIDE_U32_R   R44, R57, R4, R44, CTRL_ALU(6)  ; w_up row

    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6,  CTRL_ALU(1)    ; gate qs_ptr
    S_IMAD_WIDE_U32_I   R46, R5, 1, R44, CTRL_ALU(1)    ; up qs_ptr

    ; x_ptr = x_va + (tok * K) * 4 + (c*64 + off4) * 4
    S_IMAD_R            R12, R55, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)
    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5,  R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R5, 1, R8, CTRL_ALU(2)

    S_SHF_R_U32_I       R3,  R3, 8, CTRL_ALU(1)
    S_MOV_I             R4,  F32_MAGIC_B0,  CTRL_ALU(1)
    S_MOV_I             R5,  F32_MAGIC_B1,  CTRL_ALU(1)
    S_MOV_I             R50, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R51, F32_MAGIC_B1H, CTRL_ALU(6)

    ; Prologue: prefetch super-block 0 Gate + X (bar 1 = gate, bar 3/4 = x, rd bar 0)
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1) ; gate hdr (bar 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1) ; gate q32 (bar 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1) ; x_lo (bar 3)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2) ; x_hi (bar 4)
    S_IMAD_WIDE_U32_I   R6,  R28, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

.q4moe_lp:
    ; Issue Up loads (bar 5) overlapped with Gate compute!
    S_LDG_E_128         R40, R44, 0,   CTRL_WR_RD_WAIT(5, 0, 0, 1) ; up hdr (bar 5)
    S_LDG_E             R48, R46, 0,   CTRL_WR_RD_WAIT(5, 0, 0, 2) ; up q32 (bar 5)
    S_IMAD_WIDE_U32_I   R44, R28, Q4K_BLOCK_BYTES, R44, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R46, R28, Q4K_BLOCK_BYTES, R46, CTRL_ALU(1)

    ; --- Gate super-block dot (waits bar 1 = mask 2 for both hdr & q32!) ---
    S_SHF_R_U32_I       R31, R30, 16, CTRL_WAIT(2, 1)
    S_LOP3_3I           R24, R30, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R30, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_LOP3_3I           R26, R31, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(3)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(3)

    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_LOP3_3I           R24, R30, 0x00f0, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R30, 0xf000, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R26, R31, 0x00f0, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0xf000, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1H, CTRL_ALU(3)

    S_FMUL_R            R35, R24, R20, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R52, R22, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R13, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, R14, 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R15, 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R52, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R12, CTRL_ALU(1)
    S_LOP3_3I           R13, R15, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, R12, CTRL_ALU(1)
    S_LOP3_3I           R14, R53, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(3), PRED_P4
    S_SHF_R_U32_I       R13, R13, 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(4), PRED_P5
    S_LOP3_3I           R24, R13, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R14, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R13, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R14, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R37, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R52, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R37, R53, R36, R37, CTRL_ALU(4)
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R37, R29, CTRL_ALU(1)

    ; Prefetch NEXT super-block Gate (bar 1) overlapped with Up compute!
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1
    S_IMAD_WIDE_U32_I   R6,  R28, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1), PRED_P1
    S_IMAD_WIDE_U32_I   R10, R28, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1),     PRED_P1

    ; --- Up super-block dot (waits bar 5 = mask 32; reuses X in R16..23 & sum_x in R34/R36!) ---
    S_SHF_R_U32_I       R31, R48, 16, CTRL_WAIT(32, 1)
    S_LOP3_3I           R24, R48, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R48, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R31, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R16, CTRL_ALU(1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_LOP3_3I           R24, R48, 0x00f0, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R48, 0xf000, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R26, R31, 0x00f0, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0xf000, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1H, CTRL_ALU(2)

    S_FMUL_R            R35, R24, R20, CTRL_ALU(1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R41, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, R42, 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R43, 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(2), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H0     R26, R40, CTRL_ALU(1)
    S_LOP3_3I           R41, R43, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, R40, CTRL_ALU(1)
    S_LOP3_3I           R42, R53, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(3), PRED_P4
    S_SHF_R_U32_I       R41, R41, 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       R42, R42, 16, CTRL_ALU(4), PRED_P5
    S_LOP3_3I           R24, R41, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R42, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R41, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R42, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R52, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R53, R36, R34, CTRL_ALU(4)
    S_FFMA_R            R39, R26, R32, R39, CTRL_ALU(4)
    S_FFMA_NEGA_R       R39, R27, R34, R39, CTRL_ALU(4)
    S_BRA               .q4moe_done, PRED_NP1, CTRL_ALU(5)

    ; Issue next X loads (L1-resident) and loop!
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024, R8, CTRL_WAIT(1, 1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q4moe_lp, PRED_PT, CTRL_ALU(5)
.q4moe_done:

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R39, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R39, R39, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x178, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_IMAD_R            R12, R56, R2, R1, CTRL_ALU(6)   ; slot_idx * N + row
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R39, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH
KERNEL k_moe_down_q4k
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R37, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    ; Convert (token, rank) to the activation row and address the selected expert.
    S_S2R R47,SR_CTAID_Z,CTRL_WR(3,1)
    S_MOV_C0 R46,0x184,CTRL_ALU(6)
    S_IMAD_R R37,R47,R46,R37,CTRL_WAIT(12,6)
    S_MOV_C0 R48,0x188,CTRL_ALU(1)
    S_MOV_C0 R49,0x18c,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R48,R37,4,R48,CTRL_ALU(6)
    S_LDG_E R50,R48,0,CTRL_WR(4,1)
    S_IMAD_R R51,R2,R4,RZ,CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R6,R50,R51,R6,CTRL_WAIT(16,6)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)

    S_IMAD_R            R12, R37, R3, RZ, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R39, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R2, F32_MAGIC_B1H, CTRL_ALU(6)

    ; 2-stage ping-pong loop
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

.q4_1w_lp:
    S_LDG_E_128         R40, R6,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R44, R10, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2), PRED_P1
    EMIT_Q4K_COMPUTE_BLK 12, 30, 2
    S_BRA               .q4_1w_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1
    EMIT_Q4K_COMPUTE_BLK 40, 44, 4
    S_BRA               .q4_1w_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q4_1w_lp, PRED_PT, CTRL_ALU(5)

.q4_1w_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0 R6,0x170,CTRL_ALU(1)
    S_MOV_C0 R7,0x174,CTRL_ALU(1)
    S_MOV_C0 R2,0x178,CTRL_ALU(1)
    S_MOV_C0 R48,0x190,CTRL_ALU(1)
    S_MOV_C0 R49,0x194,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R48,R37,4,R48,CTRL_ALU(6)
    S_LDG_E R50,R48,0,CTRL_WR(1,1)
    S_IMAD_R R12,R37,R2,R1,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R6,R12,4,R6,CTRL_ALU(6)
    S_FMUL_R R29,R29,R50,CTRL_WAIT(2,6)
    S_STG_E R6,0,R29,CTRL_ALU(6)
    FINISH
KERNEL k_moe_down_q6k
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R37, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Convert (token, rank) to the activation row and address the selected expert.
    S_S2R R47,SR_CTAID_Z,CTRL_WR(3,1)
    S_MOV_C0 R46,0x184,CTRL_ALU(6)
    S_IMAD_R R37,R47,R46,R37,CTRL_WAIT(12,6)
    S_MOV_C0 R48,0x188,CTRL_ALU(1)
    S_MOV_C0 R49,0x18c,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R48,R37,4,R48,CTRL_ALU(6)
    S_LDG_E R50,R48,0,CTRL_WR(4,1)
    S_IMAD_R R51,R2,R4,RZ,CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R6,R50,R51,R6,CTRL_WAIT(16,6)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)

    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R18, R17, 3, CTRL_ALU(1)
    S_SHL_I             R19, R17, 1, CTRL_ALU(6)

    S_IMAD_I            R20, R16, 64, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_I            R20, R16, 32, R19, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_I            R20, R16, 8, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_R            R20, R37, R3, RZ, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R8, R20, 4, R8, CTRL_ALU(6)
    S_SHL_I             R20, R17, 3, CTRL_ALU(6)
    S_IMAD_I            R20, R16, 512, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R20, 1, R8, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

.q6_1w_lp:
    S_LDG_E_U16         R16, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R17, R10, 32,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R18, R12, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)

    S_LDG_E_S8          R30, R14, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R31, R14, 2,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R32, R14, 4,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R33, R14, 6,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_U16         R34, R6,  208, CTRL_WR_RD_WAIT(2, 0, 0, 1)

    S_LDG_E_64          R20, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R8,  128, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R24, R8,  256, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R8,  384, CTRL_WR_RD_WAIT(4, 0, 0, 4)

    S_IMAD_WIDE_U32_I   R6,  R28, Q6K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q6K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R28, Q6K_BLOCK_BYTES, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, Q6K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    S_IADD3_I           R30, R30, I32_MAGIC_S8_BIAS, RZ, CTRL_WAIT(4, 1)
    S_IADD3_I           R31, R31, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R32, R32, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R33, R33, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R34, CTRL_ALU(2)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)

    ; Group 1
    S_LOP3_I            R19, R18, 0x0303, LOP3_AND, CTRL_WAIT(2, 6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_LOP3_3I           R19, R16, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(3)
    S_FMUL_R            R19, R35, R20, CTRL_WAIT(8, 1)
    S_LOP3_I            R35, R18, 0x0c0c, LOP3_AND, CTRL_ALU(4)
    S_FFMA_R            R19, R36, R21, R19, CTRL_ALU(1)
    S_SHL_I             R35, R35, 2, CTRL_ALU(4)
    S_FMUL_R            R30, R30, R19, CTRL_ALU(1)

    ; Group 2
    S_LOP3_3I           R19, R17, 0x0f0f, R35, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(3)
    S_FMUL_R            R19, R35, R22, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R16, 4, CTRL_ALU(1)
    S_LOP3_I            R35, R18, 0x3030, LOP3_AND, CTRL_ALU(3)
    S_FFMA_R            R19, R36, R23, R19, CTRL_ALU(4)
    S_FFMA_R            R30, R31, R19, R30, CTRL_ALU(1)

    ; Group 3
    S_LOP3_3I           R19, R16, 0x0f0f, R35, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(3)
    S_FMUL_R            R19, R35, R24, CTRL_WAIT(16, 1)
    S_SHF_R_U32_I       R17, R17, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R18, 2, CTRL_ALU(3)
    S_FFMA_R            R19, R36, R25, R19, CTRL_ALU(1)
    S_LOP3_I            R35, R18, 0x3030, LOP3_AND, CTRL_ALU(4)
    S_FFMA_R            R30, R32, R19, R30, CTRL_ALU(1)

    ; Group 4
    S_LOP3_3I           R19, R17, 0x0f0f, R35, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(3)
    S_FMUL_R            R19, R35, R26, CTRL_ALU(4)
    S_FFMA_R            R19, R36, R27, R19, CTRL_ALU(4)
    S_FFMA_R            R30, R33, R19, R30, CTRL_ALU(4)

    S_FFMA_R            R29, R34, R30, R29, CTRL_ALU(4)
    S_BRA               .q6_1w_lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0 R6,0x170,CTRL_ALU(1)
    S_MOV_C0 R7,0x174,CTRL_ALU(1)
    S_MOV_C0 R2,0x178,CTRL_ALU(1)
    S_MOV_C0 R48,0x190,CTRL_ALU(1)
    S_MOV_C0 R49,0x194,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R48,R37,4,R48,CTRL_ALU(6)
    S_LDG_E R50,R48,0,CTRL_WR(1,1)
    S_IMAD_R R12,R37,R2,R1,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R6,R12,4,R6,CTRL_ALU(6)
    S_FMUL_R R29,R29,R50,CTRL_WAIT(2,6)
    S_STG_E R6,0,R29,CTRL_ALU(6)
    FINISH
KERNEL k_moe_scatter_add
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; b
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sx_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; moe_out_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; dim
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)             ; topk
    S_MOV_I             R10, 1, CTRL_ALU(4)

    S_IMAD_I            R11, R1, 128, R0, CTRL_WAIT(7, 6)   ; tid_glob
    S_SHL_I             R11, R11, 2, CTRL_ALU(6)            ; m = tid_glob * 4
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; sx_ptr = sx_va + (b * dim + m) * 4
    S_IMAD_R            R12, R2, R8, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)
    ; src_ptr = moe_out_va + (b * topk * dim + m) * 4
    S_IMAD_R            R13, R2, R9, RZ, CTRL_ALU(6)        ; b * topk
    S_IMAD_R            R13, R13, R8, R11, CTRL_ALU(6)      ; b*topk*dim + m
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)
    S_SHL_I             R14, R8, 2, CTRL_ALU(6)             ; stride = dim * 4

    S_LDG_E_128         R16, R4, 0, CTRL_WR(0, 1)           ; acc0..3 = sx[b, m..m+3]
    S_MOV_I             R15, 0, CTRL_ALU(4)                 ; r = 0
    S_NOP               CTRL_WAIT(1, 1)                     ; wait acc0..3 (bar 0)

.msa_lp:
    S_LDG_E_128         R20, R6, 0, CTRL_WR_RD_WAIT(1, 2, 0, 4) ; bar 1 = data, bar 2 = rd
    S_IMAD_WIDE_U32_R   R6, R10, R14, R6, CTRL_WAIT(4, 1)   ; src_ptr += stride (wait rd bar 2)
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R15, R9, CTRL_ALU(1)
    S_FADD_R            R16, R16, R20, CTRL_WAIT(2, 1)      ; wait bar 1
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(4)
    S_BRA               .msa_lp, PRED_P1, CTRL_ALU(5)

    S_STG_E_128         R4, 0, R16, CTRL_ALU(6)
    FINISH
%include "grouped_prefill.inc"
%rep ((256 - (($-$$) % 256)) % 256) / 16
    S_NOP CTRL_YLD(0)
%endrep
global sass_moe_end
sass_moe_end:
