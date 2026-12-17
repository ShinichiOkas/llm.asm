; ============================================================================
; kernels_mv_gguf_sm86.inc - decode GEMVs (one token) on raw GGUF Q4_K / Q5_K
; blocks with the Q8_1 decode activations (k_quant_q8_1_vec: xq[K] s8 and
; xds[K/32] {f32 d, f32 s_x8 = sum(x) / 8}), dp4a, 128-bit loads, as llama.cpp's
; mul_mat_vec_q reads them (vec_dot_q4_K_q8_1 / vec_dot_q5_K_q8_1). No weight
; copies. Include after kernels_kq_gguf_sm86.inc.
;
;   k_mv_q4kg / k_mv_q5kg   grid = ((M + 3) / 4), block = 128 (one warp per
;                           row; warps past M exit), regs = 96 (R0..R87 used),
;                           shmem = 0x400
;   c0[0x160] Y  [0x168] W  [0x170] xq  [0x178] xds  [0x180] u32 M
;   [0x184] u32 K / 256  [0x188] u32 W row bytes  [0x18c] u32 add_res (Y += )
;
; A warp takes 4 blocks per stage and two stages per trip. Lane l: block
; b = l / 8 of the stage, c = l % 8: 16 nibble bytes at qs + 16 c (j = c / 2:
; low nibbles = sub-block 2j, high = 2j + 1, elements 16 (c % 2) .. + 15 of
; each), the block head (d, dmin, 6-bit scales and mins), for Q5_K 16 qh bytes
; at 16 + 16 (c % 2) (bits 2j, 2j + 1), 2 x 16 activation bytes and the two
; Q8_1 scales. The minimum term dmin m d_x sum(q8) uses the quantized
; activations (dp4a with ones), as llama.cpp does. Lanes whose block is past
; the row add nothing.
; ============================================================================

global k_mv_q4kg, k_mv_q5kg

; MVG_LOAD stage regs (W, H, X, D, Q), immediate offsets of this stage
; (w, x, d), WR barrier, predicate, Q5?
%macro MVG_LOAD 11
%if %11
    S_LDG_E_128         %1, R6, (%6 + 48), CTRL_WR_RD_WAIT(%9, 0, 0, 1), %10
    S_LDG_E_128         %5, R14, (%6 + 16), CTRL_WR_RD_WAIT(%9, 0, 0, 1), %10
%else
    S_LDG_E_128         %1, R6, (%6 + 16), CTRL_WR_RD_WAIT(%9, 0, 0, 1), %10
%endif
    S_LDG_E_128         %2, R4, %6, CTRL_WR_RD_WAIT(%9, 0, 0, 1), %10
    S_LDG_E_128         %3, R8, %7, CTRL_WR_RD_WAIT(%9, 0, 0, 1), %10
    S_LDG_E_128         (%3 + 4), R8, (%7 + 32), CTRL_WR_RD_WAIT(%9, 0, 0, 1), %10
    S_LDG_E_128         %4, R10, %8, CTRL_WR_RD_WAIT(%9, 0, 0, 1), %10
%endmacro

; MVG_COMPUTE W, H, X, D, Q, wait mask, accumulate predicate, Q5?
; Temps R72..R87. Each group of independent instructions ends with a
; 6-cycle stall before the next group reads its results.
%macro MVG_COMPUTE 8
    ; nibbles: T0..3 low (sub-block 2j), T4..7 high (2j + 1)
    S_LOP3_I            R72, %1, 0x0f0f0f0f, LOP3_AND, CTRL_WAIT(%6, 1)
    S_LOP3_I            R73, (%1 + 1), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R74, (%1 + 2), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R75, (%1 + 3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R76, %1, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R77, (%1 + 1), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R78, (%1 + 2), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R79, (%1 + 3), 4, CTRL_ALU(1)
    ; scales / mins of sub-blocks 4..7 (used when j >= 2), all bytes
    S_SHF_R_U32_I       R80, (%2 + 1), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R81, (%2 + 2), 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R82, (%2 + 3), 4, CTRL_ALU(1)
    S_LOP3_I            R83, (%2 + 1), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)   ; sc0..3
    S_LOP3_I            R84, (%2 + 2), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(6)   ; m0..3
%if %8
    S_SHF_R_U32_I       %5, %5, 4, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%5 + 1), (%5 + 1), 4, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%5 + 2), (%5 + 2), 4, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%5 + 3), (%5 + 3), 4, CTRL_ALU(6), PRED_P5
%endif
    S_LOP3_I            R76, R76, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R77, R77, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R78, R78, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R79, R79, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R80, R80, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R81, R81, 0x30303030, LOP3_AND, CTRL_ALU(1)
%if %8
    S_SHF_R_U32_I       %5, %5, 2, CTRL_ALU(1), PRED_P6
    S_SHF_R_U32_I       (%5 + 1), (%5 + 1), 2, CTRL_ALU(1), PRED_P6
    S_SHF_R_U32_I       (%5 + 2), (%5 + 2), 2, CTRL_ALU(1), PRED_P6
    S_SHF_R_U32_I       (%5 + 3), (%5 + 3), 2, CTRL_ALU(6), PRED_P6
    ; fifth bits: low += (q & 1) << 4, high += (q & 2) << 3
    S_LOP3_I            R85, %5, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R86, (%5 + 1), 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R87, (%5 + 2), 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %5, 0x02020202, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%5 + 1), (%5 + 1), 0x02020202, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%5 + 2), (%5 + 2), 0x02020202, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R72, R85, 16, R72, CTRL_ALU(1)
    S_IMAD_I            R73, R86, 16, R73, CTRL_ALU(1)
    S_IMAD_I            R74, R87, 16, R74, CTRL_ALU(1)
    S_IMAD_I            R76, %5, 8, R76, CTRL_ALU(1)
    S_IMAD_I            R77, (%5 + 1), 8, R77, CTRL_ALU(1)
    S_IMAD_I            R78, (%5 + 2), 8, R78, CTRL_ALU(1)
    S_LOP3_I            R85, (%5 + 3), 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R86, (%5 + 3), 0x02020202, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R75, R85, 16, R75, CTRL_ALU(1)
    S_IMAD_I            R79, R86, 8, R79, CTRL_ALU(6)
%endif
    ; dp4a: R72 = low . x_lo, R76 = high . x_hi (two chains each); R85, R86 =
    ; the sums of the lane's 16 x_lo, x_hi (dp4a with 0x01010101 in R21): the
    ; minimum term on the quantized activations, as llama.cpp's vec_dot_q4_K_q8_1
    S_IDP4A_S8          R72, R72, %3, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R73, R73, (%3 + 1), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R76, R76, (%3 + 4), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R77, R77, (%3 + 5), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R85, R21, %3, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R86, R21, (%3 + 4), RZ, CTRL_ALU(1)
    S_LOP3_3I           R80, (%2 + 3), 0x0f0f0f0f, R80, LOP3_AB_OR_C, CTRL_ALU(1)  ; sc4..7
    S_LOP3_3I           R81, R82, 0x0f0f0f0f, R81, LOP3_AB_OR_C, CTRL_ALU(6)       ; m4..7
    S_IDP4A_S8          R72, R74, (%3 + 2), R72, CTRL_ALU(1)
    S_IDP4A_S8          R73, R75, (%3 + 3), R73, CTRL_ALU(1)
    S_IDP4A_S8          R76, R78, (%3 + 6), R76, CTRL_ALU(1)
    S_IDP4A_S8          R77, R79, (%3 + 7), R77, CTRL_ALU(1)
    S_IDP4A_S8          R85, R21, (%3 + 1), R85, CTRL_ALU(1)
    S_IDP4A_S8          R86, R21, (%3 + 5), R86, CTRL_ALU(1)
    S_MOV_R             R83, R80, CTRL_ALU(1), PRED_P5
    S_MOV_R             R84, R81, CTRL_ALU(6), PRED_P5
    S_IADD3_R           R72, R72, R73, RZ, CTRL_ALU(1)
    S_IADD3_R           R76, R76, R77, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R85, R21, (%3 + 2), R85, CTRL_ALU(1)
    S_IDP4A_S8          R86, R21, (%3 + 6), R86, CTRL_ALU(1)
    S_PRMT_I            R82, R83, 0x5410, R84, CTRL_ALU(1), PRED_NP6   ; {sc_lo, sc_hi, m_lo, m_hi}
    S_PRMT_I            R82, R83, 0x7632, R84, CTRL_ALU(1), PRED_P6
    S_F16_TO_F32_H0     R73, %2, CTRL_ALU(1)                ; d
    S_F16_TO_F32_H1     R77, %2, CTRL_ALU(6)                ; dmin
    S_IDP4A_S8          R85, R21, (%3 + 3), R85, CTRL_ALU(1)
    S_IDP4A_S8          R86, R21, (%3 + 7), R86, CTRL_ALU(1)
    S_I2F_S32           R72, R72, CTRL_ALU(1)
    S_I2F_S32           R76, R76, CTRL_ALU(1)
    S_PRMT_I            R78, R82, 0x4440, RZ, CTRL_ALU(1)
    S_PRMT_I            R79, R82, 0x4441, RZ, CTRL_ALU(1)
    S_PRMT_I            R80, R82, 0x4442, RZ, CTRL_ALU(1)
    S_PRMT_I            R81, R82, 0x4443, RZ, CTRL_ALU(6)
    S_FMUL_R            R72, R72, %4, CTRL_ALU(1)           ; idot_lo d_x_lo
    S_FMUL_R            R76, R76, (%4 + 2), CTRL_ALU(1)
    S_I2F_S32           R85, R85, CTRL_ALU(1)
    S_I2F_S32           R86, R86, CTRL_ALU(1)
    S_I2F_S32           R78, R78, CTRL_ALU(1)
    S_I2F_S32           R79, R79, CTRL_ALU(1)
    S_I2F_S32           R80, R80, CTRL_ALU(1)
    S_I2F_S32           R81, R81, CTRL_ALU(6)
    S_FMUL_R            R72, R72, R78, CTRL_ALU(1)          ; sc_lo idot_lo d_x_lo
    S_FMUL_R            R85, R85, %4, CTRL_ALU(1)           ; d_x_lo sum q_lo
    S_FMUL_R            R86, R86, (%4 + 2), CTRL_ALU(6)
    S_FFMA_R            R72, R76, R79, R72, CTRL_ALU(1)     ; + sc_hi idot_hi d_x_hi
    S_FMUL_R            R80, R80, R85, CTRL_ALU(6)          ; m_lo d_x_lo sum q_lo
    S_FFMA_R            R80, R81, R86, R80, CTRL_ALU(6)     ; + m_hi d_x_hi sum q_hi
    S_FFMA_R            R12, R73, R72, R12, CTRL_ALU(6), %7  ; acc += d (...)
    S_FFMA_NEGA_R       R12, R77, R80, R12, CTRL_ALU(6), %7  ; acc -= dmin (...)
%endmacro

; EMIT_MV_KG 4|5, block bytes
%macro EMIT_MV_KG 2
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x184, CTRL_ALU(1)              ; blocks per row
    S_MOV_C0            R5, 0x188, CTRL_ALU(1)              ; row bytes
    S_MOV_I             R13, 1, CTRL_ALU(1)
    S_MOV_I             R12, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; W
    S_MOV_C0            R6, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; xq
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; xds
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R15, 0x180, CTRL_ALU(1)             ; M
    S_NOP               CTRL_WAIT(3, 1)
    S_SHF_R_U32_I       R16, R0, 5, CTRL_ALU(1)             ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane
    S_IMAD_I            R1, R1, 4, R16, CTRL_ALU(1)         ; row
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)             ; b
    S_LOP3_I            R18, R0, 7, LOP3_AND, CTRL_ALU(1)   ; c
    S_MOV_R             R7, R6, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R15, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R19, R18, 1, CTRL_ALU(1)            ; j
    S_LOP3_I            R20, R18, 1, LOP3_AND, CTRL_ALU(1)  ; c % 2
    S_MOV_R             R6, R4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P5, R19, 2, CTRL_ALU(1)     ; P5: sub-blocks 4..7
    S_LOP3_I            R21, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P6, R21, 0, CTRL_ALU(1)     ; P6: j odd
    S_MOV_I             R21, 0x01010101, CTRL_ALU(1)        ; dp4a ones (activation sums)
    ; R4:R5 <- block head of (row, b): W + row * stride + b * BS; R6:R7 nibbles + 16 c
    S_IMAD_WIDE_U32_R   R6, R1, R5, R6, CTRL_ALU(6)
    S_IMAD_I            R22, R17, %2, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R22, 1, R6, CTRL_ALU(6)
    S_MOV_R             R4, R6, CTRL_ALU(1)
    S_MOV_R             R5, R7, CTRL_ALU(1)
    S_SHL_I             R23, R18, 4, CTRL_ALU(6)            ; 16 c
    S_IMAD_WIDE_U32_I   R6, R23, 1, R6, CTRL_ALU(1)
    ; xq + b * 256 + 64 j + 16 (c % 2); xds + b * 64 + 16 j
    S_IMAD_I            R25, R17, 256, RZ, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R25, R19, 64, R25, CTRL_ALU(1)
    S_IMAD_I            R26, R19, 16, R26, CTRL_ALU(6)
    S_IMAD_I            R25, R20, 16, R25, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R25, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R26, 1, R10, CTRL_ALU(6)
%if %1 == 5
    S_IMAD_WIDE_U32_I   R14, R20, 16, R4, CTRL_ALU(6)       ; qh: head + 16 (c % 2) (+ 16 in the load)
%endif
%%lp:
    S_ISETP_U32_R       CMP_LT, P0, R3, R2, CTRL_ALU(1)
    S_IADD3_R           R27, R3, R17, RZ, CTRL_ALU(6)       ; this lane's block, stage A
    S_IADD3_I           R28, R27, 4, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R27, R2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R28, R2, CTRL_YLD(13)
    S_BRA               %%done, PRED_NP0, CTRL_ALU(5)
    MVG_LOAD R24, R28, R32, R40, R44, 0, 0, 0, 1, PRED_P2, (%1 == 5)
    MVG_LOAD R48, R52, R56, R64, R68, (4 * %2), 1024, 256, 2, PRED_P3, (%1 == 5)
    S_NOP               CTRL_ALU(2)                         ; the last load's read barrier is set
    S_IMAD_WIDE_U32_I   R4,  R13, (8 * %2), R4, CTRL_WAIT(1, 1)   ; RD 0: address reads done
    S_IMAD_WIDE_U32_I   R6,  R13, (8 * %2), R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R13, 2048, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R13, 512, R10, CTRL_ALU(1)
%if %1 == 5
    S_IMAD_WIDE_U32_I   R14, R13, (8 * %2), R14, CTRL_ALU(1)
%endif
    S_IADD3_I           R3, R3, 8, RZ, CTRL_ALU(1)
    MVG_COMPUTE R24, R28, R32, R40, R44, 2, PRED_P2, (%1 == 5)
    MVG_COMPUTE R48, R52, R56, R64, R68, 4, PRED_P3, (%1 == 5)
    S_BRA               %%lp, PRED_PT, CTRL_ALU(5)
%%done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R12, _d, CTRL_WR(1, 4)
        S_FADD_R        R12, R12, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)              ; Y
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x18c, CTRL_ALU(6)             ; add_res
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R20, CTRL_WAIT(2, 6)
%%st:
    S_STG_E             R6, 0, R12, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

align 256
k_mv_q4kg:
    EMIT_MV_KG 4, 144
align 256
k_mv_q5kg:
    EMIT_MV_KG 5, 176
