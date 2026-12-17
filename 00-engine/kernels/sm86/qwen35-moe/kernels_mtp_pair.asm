; Two-token matvecs for the MTP verify pass: every weight is read and unpacked once.
; Each token keeps its own accumulator and repeats the operations of the single-token
; kernel in the same order, so both outputs are bit-identical to two separate launches.
;   grid = ((M + 3) / 4, 1, 1), block = 128, regs = 64, shmem = 0x400
;   c0[0x160] u64 w_va, c0[0x168] u64 y_va ([2, M] f32), c0[0x170] u64 x_va ([2, K])
;   c0[0x178] u32 M, c0[0x17c] u32 K, c0[0x180] u32 row_stride, c0[0x188] u64 xds_va ([2, K/32])
;   x is f32 for Q5_K, s8 (with xds scales) for Q8_0 and Q6_K. y is overwritten.

; R0 = lane, R1 = row, R3 = K, R6 = row weights, R8 = x_va, R22 = xds_va, R28 = 1.
%macro PAIR_PROLOGUE 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)
    S_MOV_C0            R23, 0x18c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(4)
    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
%endmacro

; PAIR_EPILOGUE acc0, acc1, tmp0, tmp1: reduce both accumulators over the warp and store.
%macro PAIR_EPILOGUE 4
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     %3, %1, _d, CTRL_WR(1, 1)
        S_SHFL_BFLY     %4, %2, _d, CTRL_WR(1, 4)
        S_FADD_R        %1, %1, %3, CTRL_WAIT(2, 1)
        S_FADD_R        %2, %2, %4, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_C0            R6, 0x168, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, %1, CTRL_ALU(1)
    S_STG_E             R8, 0, %2, CTRL_ALU(6)
    FINISH
%endmacro

; ============================================================================
; k_gemv_q8_dp4a_pair: k_gemv_q8_dp4a for two tokens (K multiple of 1024).
; ============================================================================
KERNEL k_gemv_q8_dp4a_pair
    PAIR_PROLOGUE
    S_IMAD_WIDE_U32_I   R8, R0, 32, R8, CTRL_ALU(6)     ; x0
    S_IMAD_WIDE_U32_I   R30, R3, 1, R8, CTRL_ALU(1)     ; x1 = x0 + K
    S_IMAD_WIDE_U32_I   R26, R0, 8, R22, CTRL_ALU(1)    ; xds0
    S_SHF_R_U32_I       R5, R3, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R5, 8, R26, CTRL_ALU(1)    ; xds1 = xds0 + K/32
    S_IMAD_I            R14, R0, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R14, 1, R6, CTRL_ALU(1)    ; FP16 weight scales
    S_IMAD_WIDE_U32_I   R6, R0, 32, R6, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R60, F32_ZERO, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R3, 10, CTRL_ALU(6)
.block:
    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R6, 16, CTRL_WR(1, 1)
    S_LDG_E_128         R40, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_128         R48, R30, 0, CTRL_WR(2, 1)
    S_LDG_E_128         R44, R8, 16, CTRL_WR(3, 1)
    S_LDG_E_128         R52, R30, 16, CTRL_WR(3, 1)
    S_LDG_E_U16         R34, R10, 0, CTRL_WR(4, 1)
    S_LDG_E             R35, R26, 0, CTRL_WR(5, 1)
    S_LDG_E             R56, R32, 0, CTRL_WR(5, 1)
    S_IDP4A_S8          R24, R16, R40, RZ, CTRL_WAIT(5, 1)
    S_IDP4A_S8          R57, R16, R48, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R25, R20, R44, RZ, CTRL_WAIT(10, 1)
    S_IDP4A_S8          R58, R20, R52, RZ, CTRL_ALU(2)
%assign _i 1
%rep 3
    S_IDP4A_S8          R24, (R16 + _i), (R40 + _i), R24, CTRL_ALU(1)
    S_IDP4A_S8          R57, (R16 + _i), (R48 + _i), R57, CTRL_ALU(1)
    S_IDP4A_S8          R25, (R20 + _i), (R44 + _i), R25, CTRL_ALU(1)
    S_IDP4A_S8          R58, (R20 + _i), (R52 + _i), R58, CTRL_ALU(2)
%assign _i (_i + 1)
%endrep
    S_F16_TO_F32_H0     R34, R34, CTRL_WAIT(16, 4)
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(1)
    S_IADD3_R           R57, R57, R58, RZ, CTRL_ALU(6)
    S_I2F_S32           R24, R24, CTRL_WR(0, 1)
    S_I2F_S32           R57, R57, CTRL_WR(2, 1)
    S_FMUL_R            R59, R34, R56, CTRL_WAIT(32, 1)
    S_FMUL_R            R34, R34, R35, CTRL_ALU(4)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R28, 1024, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R28, 1024, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R28, 1024, R30, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 64, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R28, 256, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R28, 256, R32, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_FFMA_R            R29, R24, R34, R29, CTRL_WAIT(1, 1)
    S_FFMA_R            R60, R57, R59, R60, CTRL_WAIT(4, 4)
    S_BRA               .block, PRED_P1, CTRL_ALU(5)
    PAIR_EPILOGUE R29, R60, R20, R21

; ============================================================================
; k_matvec_q6_k_pair: k_matvec_q6_k_q8_1 for two tokens (K multiple of 256).
; ============================================================================
%macro Q6K_PAIR_LD_X 0
    EMIT_Q6K_DP4A_LD_X
    S_LDG_E             R50, R46, 0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R51, R46, 64, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R52, R48, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E             R53, R48, 16, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R46, R28, 256, R46, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R48, R28, 64, R48, CTRL_ALU(1)
    EMIT_Q6K_DP4A_ADVANCE R3, 1
%endmacro

; Q6K_PAIR_COMPUTE ql_lo, ql_hi, qh_lo, qh_hi, sc_lo, sc_hi, d, weight_wait_mask
%macro Q6K_PAIR_COMPUTE 8
    S_PRMT_I            R38, %1, 0x5410, %2, CTRL_WAIT(%8, 1)
    S_PRMT_I            R39, %3, 0x5410, %4, CTRL_ALU(1)
    S_I2F_S32           R42, %5, CTRL_ALU(1)
    S_I2F_S32           R43, %6, CTRL_ALU(1)
    S_F16_TO_F32_H0     %7, %7, CTRL_ALU(2)
    S_SHF_R_U32_I       R39, R39, 2, CTRL_ALU(6), PRED_P4
    S_LOP3_I            R40, R39, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R41, R38, 4, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 0x30303030, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R40, R40, 4, CTRL_ALU(6)
    S_LOP3_3I           R40, R38, 0x0f0f0f0f, R40, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R41, R41, 0x0f0f0f0f, R39, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_I            R38, R40, 0x20202020, LOP3_NOTA_AND_B, CTRL_ALU(1)
    S_LOP3_I            R39, R41, 0x20202020, LOP3_NOTA_AND_B, CTRL_ALU(6)
    S_IMAD_I            R38, R38, 7, RZ, CTRL_ALU(1)
    S_IMAD_I            R39, R39, 7, RZ, CTRL_ALU(6)
    S_LOP3_3I           R40, R40, 0x1f1f1f1f, R38, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R41, R41, 0x1f1f1f1f, R39, LOP3_AB_OR_C, CTRL_ALU(6)
    S_IDP4A_S8          R54, R40, R50, RZ, CTRL_WAIT(8, 1)
    S_IDP4A_S8          R55, R41, R51, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R40, R40, R25, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R41, R41, R26, RZ, CTRL_ALU(6)
    S_I2F_S32           R40, R40, CTRL_ALU(1)
    S_I2F_S32           R54, R54, CTRL_ALU(1)
    S_I2F_S32           R41, R41, CTRL_ALU(1)
    S_I2F_S32           R55, R55, CTRL_ALU(6)
    S_FMUL_R            R57, R42, R52, CTRL_WAIT(16, 1)
    S_FMUL_R            R58, R43, R53, CTRL_ALU(1)
    S_FMUL_R            R42, R42, R27, CTRL_ALU(1)
    S_FMUL_R            R43, R43, R37, CTRL_ALU(6)
    S_FMUL_R            R40, R40, R42, CTRL_ALU(1)
    S_FMUL_R            R54, R54, R57, CTRL_ALU(6)
    S_FFMA_R            R40, R41, R43, R40, CTRL_ALU(1)
    S_FFMA_R            R54, R55, R58, R54, CTRL_ALU(6)
    S_FFMA_R            R29, %7, R40, R29, CTRL_ALU(1)
    S_FFMA_R            R56, %7, R54, R56, CTRL_ALU(3)
%endmacro

KERNEL k_matvec_q6_k_pair
    PAIR_PROLOGUE
    ; h = lane>>4 (R16), g = (lane>>3)&1 (R17), q*4 (R18), sub16 = q>>2 (R19)
    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R18, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R17, 0, CTRL_ALU(2)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)
    ; ql = blk + h*64 + g*32 + q*4
    S_IMAD_I            R20, R16, 64, R18, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 32, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(1)
    ; qh = blk + 128 + h*32 + q*4
    S_IMAD_I            R20, R16, 32, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(1)
    ; scales = blk + 192 + h*8 + g*2 + sub16
    S_IMAD_I            R20, R16, 8, R19, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 2, R20, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(1)
    ; xq = xq_va + h*128 + g*32 + q*4, xds = xds_va + (h*4 + g)*8
    S_IMAD_I            R20, R16, 128, R18, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 32, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R20, 1, R8, CTRL_ALU(1)
    S_IMAD_I            R20, R16, 4, R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R20, 8, R22, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R3, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R3, 1, R8, CTRL_ALU(1)     ; second token
    S_IMAD_WIDE_U32_I   R48, R21, 8, R22, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R56, F32_ZERO, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)
    EMIT_Q6K_DP4A_LD_A  PRED_PT
    Q6K_PAIR_LD_X
.lp:
    EMIT_Q6K_DP4A_LD_B  PRED_P1
    Q6K_PAIR_COMPUTE    R16, R17, R18, R19, R20, R21, R24, 2
    S_BRA               .done, PRED_NP1, CTRL_ALU(5)
    Q6K_PAIR_LD_X
    EMIT_Q6K_DP4A_LD_A  PRED_P1
    Q6K_PAIR_COMPUTE    R30, R31, R32, R33, R34, R35, R36, 4
    S_BRA               .done, PRED_NP1, CTRL_ALU(5)
    Q6K_PAIR_LD_X
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.done:
    PAIR_EPILOGUE R29, R56, R20, R21

; ============================================================================
; k_gemv_q5k_pair: k_gemv_q5k_1w for two tokens (K multiple of 256).
;   x0 in R16..23, x1 in R56..63, accumulators R29 and R37.
; ============================================================================
; Q5K_PAIR_STAGE hdr, qs, qh, weight_wait_mask: EMIT_Q5K_COMPUTE_STAGE on two inputs.
%macro Q5K_PAIR_STAGE 4
    S_NOP               CTRL_WAIT(%4, 1)
    S_SHF_R_U32_I       %3, %3, 4, CTRL_ALU(PAD120(4, 1)), PRED_P4
    S_SHF_R_U32_I       %3, %3, 2, CTRL_ALU(PAD120(4, 1)), PRED_P5
    S_LOP3_I            R24, %3, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, %3, 0x02020202, LOP3_AND, CTRL_ALU(PAD120(4, 1))
    S_SHL_I             R24, R24, 4, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, %2, 4, CTRL_ALU(PAD120(4, 1))
    S_LOP3_3I           %2, %2, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %3, R26, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(4, 1))
    S_SHF_R_U32_I       R36, %2, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, %2, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(PAD120(3, 1))
    S_LOP3_3I           R26, R36, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R36, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    ; Low half of both inputs (bar 3)
    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FMUL_R            R40, R24, R56, CTRL_ALU(1)
    S_FMUL_R            R41, R25, R57, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_FADD_R            R44, R56, R57, CTRL_ALU(1)
    S_FADD_R            R45, R58, R59, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_FFMA_R            R40, R26, R58, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R27, R59, R41, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, %3, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, %3, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %3, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)
    S_FADD_R            R44, R44, R45, CTRL_ALU(1)
    S_LOP3_3I           R26, R36, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R36, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R40, R40, R41, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    ; High half (bar 4)
    S_FMUL_R            R35, R24, R20, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FMUL_R            R45, R24, R60, CTRL_ALU(1)
    S_FMUL_R            R41, R25, R61, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R55, R22, R23, CTRL_ALU(1)
    S_FADD_R            R46, R60, R61, CTRL_ALU(1)
    S_FADD_R            R47, R62, R63, CTRL_ALU(1)
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_FFMA_R            R45, R26, R62, R45, CTRL_ALU(1)
    S_FFMA_R            R41, R27, R63, R41, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R54, (%1 + 3), 4, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R55, CTRL_ALU(1)
    S_FADD_R            R46, R46, R47, CTRL_ALU(1)
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_FADD_R            R45, R45, R41, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, %1, CTRL_ALU(1)
    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, %1, CTRL_ALU(1)
    S_LOP3_3I           (%1 + 2), R54, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(4, 1)), PRED_P4
    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(PAD120(4, 1)), PRED_P5
    S_LOP3_3I           R24, (%1 + 1), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, (%1 + 2), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, (%1 + 1), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, (%1 + 2), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(PAD120(1, 1))
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(1)
    S_FMUL_R            R40, R24, R40, CTRL_ALU(1)
    S_FMUL_R            R44, R25, R44, CTRL_ALU(2)
    S_FFMA_R            R32, R54, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R55, R36, R34, CTRL_ALU(1)
    S_FFMA_R            R40, R54, R45, R40, CTRL_ALU(1)
    S_FFMA_R            R44, R55, R46, R44, CTRL_ALU(2)
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(2)
    S_FFMA_R            R37, R26, R40, R37, CTRL_ALU(2)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(2)
    S_FFMA_NEGA_R       R37, R27, R44, R37, CTRL_ALU(4)
%endmacro

%macro Q5K_PAIR_LD_X 0
    S_LDG_E_128         R16, R8, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R56, R38, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8, 128, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_128         R60, R38, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6, R28, Q5K_BLOCK_BYTES, R6, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R28, 1024, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R28, 1024, R38, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
%endmacro

; Q5K_PAIR_LD_W hdr, qs, qh, bar, predicate
%macro Q5K_PAIR_LD_W 5
    S_LDG_E_128         %1, R6, 0, CTRL_WR_RD_WAIT(%4, 0, 0, 1), %5
    S_LDG_E             %2, R10, 0, CTRL_WR_RD_WAIT(%4, 0, 0, 1), %5
    S_LDG_E             %3, R42, 0, CTRL_WR_RD_WAIT(%4, 0, 0, 2), %5
%endmacro

KERNEL k_gemv_q5k_pair
    PAIR_PROLOGUE
    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)
    ; qs = row + 48 + lane*4, qh = row + 16 + (lane&7)*4
    S_SHL_I             R5, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_IADD3_I           R13, R12, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R13, 1, R6, CTRL_ALU(1)
    ; x = x_va + ((lane>>3)*64 + (lane&7)*4) * 4
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R3, 4, R8, CTRL_ALU(1)     ; second token
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(6)
    Q5K_PAIR_LD_W       R12, R30, R31, 1, PRED_PT
    Q5K_PAIR_LD_X
.lp:
    Q5K_PAIR_LD_W       R48, R52, R53, 2, PRED_P1
    Q5K_PAIR_STAGE      R12, R30, R31, 2
    S_BRA               .done, PRED_NP1, CTRL_ALU(5)
    Q5K_PAIR_LD_X
    Q5K_PAIR_LD_W       R12, R30, R31, 1, PRED_P1
    Q5K_PAIR_STAGE      R48, R52, R53, 4
    S_BRA               .done, PRED_NP1, CTRL_ALU(5)
    Q5K_PAIR_LD_X
    S_BRA               .lp, PRED_PT, CTRL_ALU(5)
.done:
    PAIR_EPILOGUE R29, R37, R20, R21
