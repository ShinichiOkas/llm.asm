; ============================================================================
; kernels_q4k_vec_sm86.inc - Q4_K x Q8_1 decode GEMV with 128-bit weight loads
; (included at the end of kernels_q4k_dp4a_sm86.asm)
;
; Same device row layout, activation layout and cbuf0 ABI as k_matvec_q4_k_q8_1.
; A warp reads a 4-super-block chunk of a row per stage: lane l loads 16 bytes
; of nibbles (LDG.128 at 16*l: block l>>3, 64-value group c=(l>>1)&3, words
; 4h..4h+3 with h=l&1), its group's 8-byte scale/min word, 32 bytes of
; interleaved activations and 16 bytes of {d,s} pairs. Two stages (8 super-
; blocks) are in flight per warp. Lanes whose super-block is past the end of
; the row add nothing (predicated accumulate), so K needs only be a multiple
; of 256. As in llama.cpp's mul_mat_vec_q, each thread covers several 4-byte
; groups of a block with independent dp4a chains.
; ============================================================================

global k_mv_q4k_v4, k_mv_q4k_c4, k_mv_q6k_w4

; VQ_LOAD W, M, X, D, qptr, mptr, qoff, moff, xoff, doff, bar, pred
;   R8 = activation pointer, R12 = {d,s} pointer. Address reads on rd barrier 0.
%macro VQ_LOAD 12
    S_LDG_E_128 %1,     %5,  %7,        CTRL_WR_RD_WAIT(%11, 0, 0, 1), %12
    S_LDG_E_64  %2,     %6,  %8,        CTRL_WR_RD_WAIT(%11, 0, 0, 1), %12
    S_LDG_E_128 %3,     R8,  %9,        CTRL_WR_RD_WAIT(%11, 0, 0, 1), %12
    S_LDG_E_128 (%3+4), R8,  (%9 + 16), CTRL_WR_RD_WAIT(%11, 0, 0, 1), %12
    S_LDG_E_128 %4,     R12, %10,       CTRL_WR_RD_WAIT(%11, 0, 0, 2), %12
%endmacro
; VQ_COMPUTE W, M, X, D, waitmask, pred, acc, T, E
;   W: 4 nibble words, M: {d|dmin f16x2, sc_lo sc_hi m_lo m_hi}, X: 8 words
;   (lo0 hi0 lo1 hi1 ..), D: {d_lo s_lo d_hi s_hi}. T: 8 temps, E: 6 temps.
;   Needs R2 = 0x4b400000, R4 = F32_MAGIC_B0, R5 = F32_MAGIC_B1.
%macro VQ_COMPUTE 9
    S_LOP3_I      %8,     %1,     0x0f0f0f0f, LOP3_AND, CTRL_WAIT(%5, 1)
    S_SHF_R_U32_I (%8+1), %1,     4, CTRL_ALU(1)
    S_LOP3_I      (%8+2), (%1+1), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (%8+3), (%1+1), 4, CTRL_ALU(1)
    S_LOP3_I      (%8+4), (%1+2), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (%8+5), (%1+2), 4, CTRL_ALU(1)
    S_LOP3_I      (%8+6), (%1+3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (%8+7), (%1+3), 4, CTRL_ALU(1)
    S_LOP3_I      (%8+1), (%8+1), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (%8+3), (%8+3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (%8+5), (%8+5), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I      (%8+7), (%8+7), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8    %8,     %8,     %3,     RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+1), (%8+1), (%3+1), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+2), (%8+2), (%3+2), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+3), (%8+3), (%3+3), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+4), (%8+4), (%3+4), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+5), (%8+5), (%3+5), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+6), (%8+6), (%3+6), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+7), (%8+7), (%3+7), RZ, CTRL_ALU(1)
    S_LOP3_I      %9,     (%2+1), 0xff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I      (%9+1), (%2+1), 0x4441, RZ, CTRL_ALU(1)
    S_PRMT_I      (%9+2), (%2+1), 0x7652, R4, CTRL_ALU(1)
    S_PRMT_I      (%9+3), (%2+1), 0x7634, R5, CTRL_ALU(1)
    S_F16_TO_F32_H0 (%9+4), %2, CTRL_ALU(1)
    S_F16_TO_F32_H1 (%9+5), %2, CTRL_ALU(1)
    S_IADD3_R     %8,     %8,     (%8+2), (%8+4), CTRL_ALU(1)
    S_IADD3_R     (%8+1), (%8+1), (%8+3), (%8+5), CTRL_ALU(1)
    S_FADD_I      (%9+2), (%9+2), F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I      (%9+3), (%9+3), F32_NEG_MAGIC_B1, CTRL_ALU(3)
    S_IADD3_R     %8,     %8,     (%8+6), RZ, CTRL_ALU(1)
    S_IADD3_R     (%8+1), (%8+1), (%8+7), RZ, CTRL_ALU(1)
    S_FMUL_R      (%9+2), (%9+2), (%4+1), CTRL_ALU(1)
    S_FMUL_R      (%9+3), (%9+3), (%4+3), CTRL_ALU(3)
    S_IMAD_R      %8,     %8,     %9,     R2, CTRL_ALU(1)
    S_IMAD_R      (%8+1), (%8+1), (%9+1), R2, CTRL_ALU(4)
    S_FADD_R      (%9+2), (%9+2), (%9+3), CTRL_ALU(1)
    S_FADD_I      %8,     %8,     0xcb400000, CTRL_ALU(1)
    S_FADD_I      (%8+1), (%8+1), 0xcb400000, CTRL_ALU(4)
    S_FMUL_I      (%9+2), (%9+2), 0x40800000, CTRL_ALU(1)
    S_FMUL_R      %8,     %8,     %4,     CTRL_ALU(5)
    S_FFMA_R      %8,     (%8+1), (%4+2), %8, CTRL_ALU(5)
    S_FFMA_R      %7,     (%9+4), %8,     %7, CTRL_ALU(5), %6
    S_FFMA_NEGA_R %7,     (%9+5), (%9+2), %7, CTRL_ALU(5), %6
%endmacro


; ----------------------------------------------------------------------------
; Register map (1w / 4w): R0 lane, R1 row, R2 0x4b400000, R3 n_blks,
; R4/R5 magic, R6 meta ptr, R8 x ptr, R10 nibble ptr, R12 {d,s} ptr,
; R14 super-block of stage A, R15 first super-block of stage A's chunk,
; R22 acc, R23 lane>>3, R42 = 1, R43 warp (4w),
; stage A: W R16-19 M R20-21 X R24-31 D R32-35;
; stage B: W R36-39 M R40-41 X R44-51 D R52-55; T R56-63, E R64-69, R70.
; ----------------------------------------------------------------------------
; VQ_LOOP sb, adv, label: stage B is sb chunks after stage A; both advance
; by adv chunks per iteration.
%macro VQ_LOOP 3
.%3_lp:
    S_ISETP_U32_R       CMP_LT, P1, R15, R3, CTRL_ALU(1)
    S_IADD3_R           R14, R15, R23, RZ, CTRL_ALU(5)
    S_IADD3_I           R70, R14, (4 * %1), RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R14, R3, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P3, R70, R3, CTRL_YLD(13)
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)
    VQ_LOAD R16, R20, R24, R32, R10, R6, 0, 0, 0, 0, 1, PRED_P2
    VQ_LOAD R36, R40, R44, R52, R10, R6, (512 * %1), (128 * %1), (1024 * %1), (256 * %1), 2, PRED_P3
    S_IMAD_WIDE_U32_I   R10, R42, (512 * %2), R10, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6,  R42, (128 * %2), R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R42, (1024 * %2), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R42, (256 * %2), R12, CTRL_ALU(1)
    S_IADD3_I           R15, R15, (4 * %2), RZ, CTRL_ALU(1)
    VQ_COMPUTE R16, R20, R24, R32, 2, PRED_P2, R22, R56, R64
    VQ_COMPUTE R36, R40, R44, R52, 4, PRED_P3, R22, R56, R64
    S_BRA               .%3_lp, PRED_PT, CTRL_ALU(5)
.%3_done:
%endmacro

; ============================================================================
; k_mv_q4k_v4: one row per CTA, four warps split the row by chunks
; (warp w: chunks w, w+4, w+8, ...).
;   grid = (M), block = 128, regs = 80, shmem = 0x400; same cbuf0 as v1
; ============================================================================
align 256
k_mv_q4k_v4:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)       ; row
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_I             R42, 1, CTRL_ALU(1)
    S_MOV_I             R22, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R43, R0, 5, CTRL_WAIT(3, 2)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)   ; lane
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(1)         ; row base
    S_SHL_I             R15, R43, 2, CTRL_ALU(4)            ; first super-block 4*warp
    S_SHF_R_U32_I       R23, R0, 3, CTRL_ALU(1)             ; j
    S_SHF_R_U32_I       R5, R0, 1, CTRL_ALU(1)              ; lane >> 1
    S_SHF_R_U32_I       R14, R3, 1, CTRL_ALU(1)             ; K/2
    S_SHL_I             R2, R0, 4, CTRL_ALU(4)              ; 16*lane
    S_IMAD_I            R2, R43, 512, R2, CTRL_ALU(6)       ; + 512*warp
    S_IMAD_WIDE_U32_I   R10, R2, 1, R6, CTRL_ALU(1)         ; nibbles
    S_IMAD_I            R14, R5, 8, R14, CTRL_ALU(6)
    S_IMAD_I            R14, R43, 128, R14, CTRL_ALU(6)     ; + 128*warp
    S_IMAD_WIDE_U32_I   R6, R14, 1, R6, CTRL_ALU(1)         ; meta
    S_SHL_I             R2, R0, 5, CTRL_ALU(5)              ; 32*lane
    S_IMAD_I            R2, R43, 1024, R2, CTRL_ALU(6)      ; + 1024*warp
    S_IMAD_WIDE_U32_I   R8, R2, 1, R8, CTRL_ALU(1)          ; x
    S_SHL_I             R2, R5, 4, CTRL_ALU(5)              ; 16*(lane>>1)
    S_IMAD_I            R2, R43, 256, R2, CTRL_ALU(6)       ; + 256*warp
    S_IMAD_WIDE_U32_I   R12, R2, 1, R12, CTRL_ALU(1)        ; {d,s}
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    VQ_LOOP 4, 8, qv4

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R22, _d, CTRL_WR_WAIT(1, WB120(2), 4)
        S_FADD_R        R22, R22, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R43, 2, CTRL_ALU(6)
    S_STS               R5, 0, R22, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

    S_ISETP_U32_I       CMP_NE, P0, R43, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R24, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R25, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(4)
    S_FADD_R            R22, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(4)
    S_FADD_R            R22, R22, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .qv4_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R22, R22, R20, CTRL_WAIT(2, 6)
.qv4_st:
    S_STG_E             R6, 0, R22, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256


; ============================================================================
; k_mv_q4k_c4: as k_mv_q4k_v4, but reads each super-block's 16-byte GGML
; header (f16 d, f16 dmin, 12 bytes of packed 6-bit scales and minima) from
; the compact plane the loader writes after the 32-byte groups (-DQ4K_COMPACT:
; row = 128*nb nibbles, 32*nb groups, 16*nb headers). A decode row then reads
; 144 bytes per super-block, as the GGUF file holds it, instead of 160. Scale
; and minimum unpacking follows llama.cpp's vec_dot_q4_K_q8_1 (branch-free
; selection by the lane's 64-value group c: P5 = c & 1, P4 = c >= 2).
;   grid = (M), block = 128, regs = 88, shmem = 0x400; cbuf0 as k_mv_q4k_v4
; Registers: R0 lane, R1 row, R2 0x4b400000, R3 n_blks, R4 0x4b000000,
; R6 header ptr, R8 x ptr, R10 nibble ptr, R12 {d,s} ptr, R14/R72 super-block
; of stage A/B, R15 first super-block of stage A, R73 acc, R74 lane>>3,
; R75 = 1, R76 warp; stage A W R16-19 H R20-23 X R24-31 D R32-35;
; stage B W R36-39 H R40-43 X R44-51 D R52-55; T R56-63, E R64-71.
; ============================================================================
%macro VC_LOAD 9
    S_LDG_E_128 %1,     R10, %5,        CTRL_WR_RD_WAIT(%8, 0, 0, 1), %9
    S_LDG_E_128 %2,     R6,  %6,        CTRL_WR_RD_WAIT(%8, 0, 0, 1), %9
    S_LDG_E_128 %3,     R8,  %7,        CTRL_WR_RD_WAIT(%8, 0, 0, 1), %9
    S_LDG_E_128 (%3+4), R8,  (%7 + 16), CTRL_WR_RD_WAIT(%8, 0, 0, 1), %9
    S_LDG_E_128 %4,     R12, (%5 / 2),  CTRL_WR_RD_WAIT(%8, 0, 0, 2), %9
%endmacro

; VC_COMPUTE W, H, X, D, waitmask, pred, acc, T, E
%macro VC_COMPUTE 9
    S_LOP3_I      %8,     %1,     0x0f0f0f0f, LOP3_AND, CTRL_WAIT(%5, 1)
    S_SHF_R_U32_I (%8+1), %1,     4, CTRL_ALU(1)
    S_LOP3_I      (%8+2), (%1+1), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (%8+3), (%1+1), 4, CTRL_ALU(1)
    S_LOP3_I      (%8+4), (%1+2), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (%8+5), (%1+2), 4, CTRL_ALU(1)
    S_LOP3_I      (%8+6), (%1+3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I (%8+7), (%1+3), 4, CTRL_ALU(1)
    S_LOP3_I      (%8+1), (%8+1), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (%8+3), (%8+3), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (%8+5), (%8+5), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I      (%8+7), (%8+7), 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8    %8,     %8,     %3,     RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+1), (%8+1), (%3+1), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+2), (%8+2), (%3+2), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+3), (%8+3), (%3+3), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+4), (%8+4), (%3+4), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+5), (%8+5), (%3+5), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+6), (%8+6), (%3+6), RZ, CTRL_ALU(1)
    S_IDP4A_S8    (%8+7), (%8+7), (%3+7), RZ, CTRL_ALU(1)
    ; s0, s2, s4 = 16-bit scale words (c & 1) of header words 1, 2, 3
    S_SHF_R_U32_I %9,     (%2+1), 16, CTRL_ALU(1)
    S_SHF_R_U32_I (%9+1), (%2+2), 16, CTRL_ALU(1)
    S_SHF_R_U32_I (%9+2), (%2+3), 16, CTRL_ALU(4)
    S_IADD3_R     %8,     %8,     (%8+2), (%8+4), CTRL_ALU(1)
    S_SEL_R       %9,     %9,     (%2+1), P5, CTRL_ALU(1)
    S_SEL_R       (%9+1), (%9+1), (%2+2), P5, CTRL_ALU(1)
    S_SEL_R       (%9+2), (%9+2), (%2+3), P5, CTRL_ALU(1)
    S_IADD3_R     (%8+1), (%8+1), (%8+3), (%8+5), CTRL_ALU(4)
    ; c >= 2: sc = (s4 & 0x0f0f) | ((s0 >> 2) & 0x3030), m = ((s4 >> 4) & 0x0f0f) | ((s2 >> 2) & 0x3030)
    S_SHF_R_U32_I (%9+3), %9,     2, CTRL_ALU(1)
    S_SHF_R_U32_I (%9+5), (%9+1), 2, CTRL_ALU(1)
    S_SHF_R_U32_I (%9+6), (%9+2), 4, CTRL_ALU(1)
    S_IADD3_R     %8,     %8,     (%8+6), RZ, CTRL_ALU(1)
    S_IADD3_R     (%8+1), (%8+1), (%8+7), RZ, CTRL_ALU(2)
    S_LOP3_I      (%9+3), (%9+3), 0x3030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (%9+5), (%9+5), 0x3030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      %9,     %9,     0x3f3f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      (%9+1), (%9+1), 0x3f3f, LOP3_AND, CTRL_ALU(3)
    S_LOP3_3I     (%9+4), (%9+2), 0x0f0f, (%9+3), LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I     (%9+7), (%9+6), 0x0f0f, (%9+5), LOP3_AB_OR_C, CTRL_ALU(5)
    S_SEL_R       %9,     (%9+4), %9,     P4, CTRL_ALU(1)          ; sc pair
    S_SEL_R       (%9+1), (%9+7), (%9+1), P4, CTRL_ALU(5)          ; m pair
    S_LOP3_I      (%9+2), %9,     0xff, LOP3_AND, CTRL_ALU(1)      ; sc_lo
    S_PRMT_I      (%9+3), %9,     0x4441, RZ, CTRL_ALU(1)          ; sc_hi
    S_PRMT_I      (%9+4), (%9+1), 0x7650, R4, CTRL_ALU(1)          ; 2^23 + m_lo
    S_PRMT_I      (%9+5), (%9+1), 0x7651, R4, CTRL_ALU(1)          ; 2^23 + m_hi
    S_F16_TO_F32_H0 (%9+6), %2, CTRL_ALU(1)                        ; d
    S_F16_TO_F32_H1 (%9+7), %2, CTRL_ALU(1)                        ; dmin
    S_IMAD_R      %8,     %8,     (%9+2), R2, CTRL_ALU(1)
    S_IMAD_R      (%8+1), (%8+1), (%9+3), R2, CTRL_ALU(1)
    S_FADD_I      (%9+4), (%9+4), F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I      (%9+5), (%9+5), F32_NEG_MAGIC_B0, CTRL_ALU(4)
    S_FADD_I      %8,     %8,     0xcb400000, CTRL_ALU(1)
    S_FADD_I      (%8+1), (%8+1), 0xcb400000, CTRL_ALU(1)
    S_FMUL_R      (%9+4), (%9+4), (%4+1), CTRL_ALU(1)
    S_FMUL_R      (%9+5), (%9+5), (%4+3), CTRL_ALU(3)
    S_FMUL_R      %8,     %8,     %4,     CTRL_ALU(5)
    S_FADD_R      (%9+4), (%9+4), (%9+5), CTRL_ALU(1)
    S_FFMA_R      %8,     (%8+1), (%4+2), %8, CTRL_ALU(4)
    S_FMUL_I      (%9+4), (%9+4), 0x40800000, CTRL_ALU(1)
    S_FFMA_R      %7,     (%9+6), %8,     %7, CTRL_ALU(5), %6
    S_FFMA_NEGA_R %7,     (%9+7), (%9+4), %7, CTRL_ALU(5), %6
%endmacro

align 256
k_mv_q4k_c4:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)       ; row
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_I             R75, 1, CTRL_ALU(1)
    S_MOV_I             R73, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R76, R0, 5, CTRL_WAIT(3, 2)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)   ; lane
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(1)         ; row base
    S_SHL_I             R15, R76, 2, CTRL_ALU(4)            ; first super-block 4*warp
    S_SHF_R_U32_I       R74, R0, 3, CTRL_ALU(1)             ; j
    S_SHF_R_U32_I       R5, R0, 1, CTRL_ALU(1)              ; lane >> 1
    S_SHL_I             R2, R0, 4, CTRL_ALU(4)              ; 16*lane
    S_LOP3_I            R14, R5, 3, LOP3_AND, CTRL_ALU(1)   ; c
    S_IMAD_I            R2, R76, 512, R2, CTRL_ALU(5)       ; + 512*warp
    S_ISETP_U32_I       CMP_GE, P4, R14, 2, CTRL_ALU(1)
    S_LOP3_I            R14, R14, 1, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P5, R14, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R2, 1, R6, CTRL_ALU(1)         ; nibbles
    S_SHF_R_U32_I       R14, R3, 1, CTRL_ALU(1)             ; K/2
    S_SHF_R_U32_I       R2, R3, 3, CTRL_ALU(4)              ; K/8
    S_IADD3_R           R14, R14, R2, RZ, CTRL_ALU(5)       ; header plane
    S_IMAD_I            R14, R74, 16, R14, CTRL_ALU(6)      ; + 16*j
    S_IMAD_I            R14, R76, 64, R14, CTRL_ALU(6)      ; + 64*warp
    S_IMAD_WIDE_U32_I   R6, R14, 1, R6, CTRL_ALU(1)         ; headers
    S_SHL_I             R2, R0, 5, CTRL_ALU(5)              ; 32*lane
    S_IMAD_I            R2, R76, 1024, R2, CTRL_ALU(6)      ; + 1024*warp
    S_IMAD_WIDE_U32_I   R8, R2, 1, R8, CTRL_ALU(1)          ; x
    S_SHL_I             R2, R5, 4, CTRL_ALU(5)              ; 16*(lane>>1)
    S_IMAD_I            R2, R76, 256, R2, CTRL_ALU(6)       ; + 256*warp
    S_IMAD_WIDE_U32_I   R12, R2, 1, R12, CTRL_ALU(1)        ; {d,s}
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(6)

.qc4_lp:
    S_ISETP_U32_R       CMP_LT, P1, R15, R3, CTRL_ALU(1)
    S_IADD3_R           R14, R15, R74, RZ, CTRL_ALU(5)
    S_IADD3_I           R72, R14, 16, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R14, R3, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P3, R72, R3, CTRL_YLD(13)
    S_BRA               .qc4_done, PRED_NP1, CTRL_ALU(5)
    VC_LOAD R16, R20, R24, R32, 0, 0, 0, 1, PRED_P2
    VC_LOAD R36, R40, R44, R52, 2048, 256, 4096, 2, PRED_P3
    S_IMAD_WIDE_U32_I   R10, R75, 4096, R10, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6,  R75, 512, R6,   CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R75, 8192, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R75, 2048, R12, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 32, RZ, CTRL_ALU(1)
    VC_COMPUTE R16, R20, R24, R32, 2, PRED_P2, R73, R56, R64
    VC_COMPUTE R36, R40, R44, R52, 4, PRED_P3, R73, R56, R64
    S_BRA               .qc4_lp, PRED_PT, CTRL_ALU(5)
.qc4_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R73, _d, CTRL_WR_WAIT(1, WB120(2), 4)
        S_FADD_R        R73, R73, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R76, 2, CTRL_ALU(6)
    S_STS               R5, 0, R73, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

    S_ISETP_U32_I       CMP_NE, P0, R76, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R24, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R25, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(4)
    S_FADD_R            R73, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(4)
    S_FADD_R            R73, R73, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .qc4_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R73, R73, R20, CTRL_WAIT(2, 6)
.qc4_st:
    S_STG_E             R6, 0, R73, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; k_mv_q6k_w4: Q6_K x Q8_1 decode GEMV, 32 weights per lane per
; super-block in the style of llama.cpp's vec_dot_q6_K_q8_1 (several 4-byte
; groups per thread, dp4a with a -32 byte vector). Device row as
; pack_q6k_row: 192*nb bytes ql|qh per super-block, 16*nb int8 scales,
; 2*nb f16 deltas. Needs an even number of super-blocks (4-byte aligned rows).
; Lane l: super-block j = l>>3 of a 4-block chunk, half n = (l>>2)&1,
; 16-value quarter h = (l>>1)&1, s = l&1 (ql bytes 0..31 / 32..63 of the half).
; The lane's low nibbles hold sub-block 2s of its quarter (scale sc[8n+h+2s]),
; the high nibbles sub-block 2s+4 (sc[8n+h+2s+4]).
;   grid (M), block 128, four warps per row (warp w: chunks w, w+4, ...). regs = 72. cbuf0 as k_matvec_q6_k_q8_1.
; R0 lane, R1 row, R2 0x4b400000, R3 n_blks, R4 0xe0e0e0e0, R6 ql, R8 x,
; R10 qh, R12 {d,s}, R14 block, R15 chunk start, R16 scales, R18 deltas,
; a R20-23, c R24-27, sc R28-29, d R30, X R32-47, D R48-51, T R52-63,
; R64 acc, R65 j, R66 = 1, R67 warp. P5 = s.
; ============================================================================
%macro Q6V_LOAD 0
    S_LDG_E      R20, R6, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E      R21, R6, 4,   CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E      R22, R6, 8,   CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E      R23, R6, 12,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E      R24, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E      R25, R10, 4,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E      R26, R10, 8,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E      R27, R10, 12, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_S8   R28, R16, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_S8   R29, R16, 4,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_U16  R30, R18, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_128  R32, R8, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_128  R36, R8, 16,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_128  R40, R8, 64,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_128  R44, R8, 80,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_64   R48, R12, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P2
    S_LDG_E_64   R50, R12, 16, CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P2
%endmacro

; Q6V_ADVANCE chunks
%macro Q6V_ADVANCE 1
    S_IMAD_WIDE_U32_I   R6,  R66, (768 * %1), R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R66, (768 * %1), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R66, (64 * %1), R16,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R66, (8 * %1), R18,   CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R66, (1024 * %1), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R66, (256 * %1), R12, CTRL_ALU(1)
    S_IADD3_I           R15, R15, (4 * %1), RZ, CTRL_ALU(1)
%endmacro

%macro Q6V_COMPUTE 0
    ; e = s ? c >> 2 : c
    S_SHF_R_U32_I R52, R24, 2, CTRL_WAIT(2, 1)
    S_SHF_R_U32_I R53, R25, 2, CTRL_ALU(1)
    S_SHF_R_U32_I R54, R26, 2, CTRL_ALU(1)
    S_SHF_R_U32_I R55, R27, 2, CTRL_ALU(1)
    ; activation words of the lane's half of each 32-value group: s ? odd : even
    S_SEL_R       R56, R33, R32, P5, CTRL_ALU(1)
    S_SEL_R       R57, R35, R34, P5, CTRL_ALU(1)
    S_SEL_R       R58, R37, R36, P5, CTRL_ALU(1)
    S_SEL_R       R59, R39, R38, P5, CTRL_ALU(1)
    S_SEL_R       R24, R52, R24, P5, CTRL_ALU(1)
    S_SEL_R       R25, R53, R25, P5, CTRL_ALU(1)
    S_SEL_R       R26, R54, R26, P5, CTRL_ALU(1)
    S_SEL_R       R27, R55, R27, P5, CTRL_ALU(1)
    S_SEL_R       R60, R41, R40, P5, CTRL_ALU(1)
    S_SEL_R       R61, R43, R42, P5, CTRL_ALU(1)
    S_SEL_R       R62, R45, R44, P5, CTRL_ALU(1)
    S_SEL_R       R63, R47, R46, P5, CTRL_ALU(1)
    %assign _k 0
    %rep 4
        S_SHL_I       R52, (R24+_k), 4, CTRL_ALU(1)
        S_SHF_R_U32_I R53, (R20+_k), 4, CTRL_ALU(1)
        S_LOP3_I      R54, (R24+_k), 0x30303030, LOP3_AND, CTRL_ALU(4)
        S_LOP3_I      R52, R52, 0x30303030, LOP3_AND, CTRL_ALU(1)
        S_LOP3_3I     (R24+_k), R53, 0x0f0f0f0f, R54, LOP3_AB_OR_C, CTRL_ALU(4)
        S_LOP3_3I     (R20+_k), (R20+_k), 0x0f0f0f0f, R52, LOP3_AB_OR_C, CTRL_ALU(1)
        %assign _k _k+1
    %endrep
    ; low group (a, X R56-59), high group (c, X R60-63); -32 via dp4a(0xe0e0e0e0, x)
    S_IDP4A_S8    R52, R20, R56, RZ, CTRL_ALU(1)
    S_IDP4A_S8    R53, R24, R60, RZ, CTRL_ALU(1)
    S_IDP4A_S8    R54, R4,  R56, RZ, CTRL_ALU(1)
    S_IDP4A_S8    R55, R4,  R60, RZ, CTRL_ALU(4)
    S_IDP4A_S8    R52, R21, R57, R52, CTRL_ALU(1)
    S_IDP4A_S8    R53, R25, R61, R53, CTRL_ALU(1)
    S_IDP4A_S8    R54, R4,  R57, R54, CTRL_ALU(1)
    S_IDP4A_S8    R55, R4,  R61, R55, CTRL_ALU(4)
    S_IDP4A_S8    R52, R22, R58, R52, CTRL_ALU(1)
    S_IDP4A_S8    R53, R26, R62, R53, CTRL_ALU(1)
    S_IDP4A_S8    R54, R4,  R58, R54, CTRL_ALU(1)
    S_IDP4A_S8    R55, R4,  R62, R55, CTRL_ALU(4)
    S_IDP4A_S8    R52, R23, R59, R52, CTRL_ALU(1)
    S_IDP4A_S8    R53, R27, R63, R53, CTRL_ALU(1)
    S_IDP4A_S8    R54, R4,  R59, R54, CTRL_ALU(1)
    S_IDP4A_S8    R55, R4,  R63, R55, CTRL_ALU(4)
    S_IADD3_R     R52, R52, R54, R2, CTRL_ALU(1)       ; 2^23*1.5 + low sum
    S_IADD3_R     R53, R53, R55, R2, CTRL_ALU(1)       ; 2^23*1.5 + high sum
    S_IADD3_R     R28, R28, R2, RZ, CTRL_ALU(1)        ; scales
    S_IADD3_R     R29, R29, R2, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0 R30, R30, CTRL_ALU(1)
    S_FADD_I      R52, R52, 0xcb400000, CTRL_ALU(1)
    S_FADD_I      R53, R53, 0xcb400000, CTRL_ALU(1)
    S_FADD_I      R28, R28, 0xcb400000, CTRL_ALU(1)
    S_FADD_I      R29, R29, 0xcb400000, CTRL_ALU(3)
    S_FMUL_R      R52, R52, R48, CTRL_ALU(1)           ; * d_x (low group)
    S_FMUL_R      R53, R53, R50, CTRL_ALU(4)           ; * d_x (high group)
    S_FMUL_R      R52, R52, R28, CTRL_ALU(5)
    S_FFMA_R      R52, R53, R29, R52, CTRL_ALU(5)
    S_FFMA_R      R64, R30, R52, R64, CTRL_ALU(5), PRED_P2
%endmacro

; Q6V_PROLOGUE four: four = 1: one row per CTA, warp w starts at chunk w
%macro Q6V_PROLOGUE 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R5,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_I             R66, 1, CTRL_ALU(1)
    S_MOV_I             R64, F32_ZERO, CTRL_ALU(4)
    S_SHF_R_U32_I       R67, R0, 5, CTRL_WAIT(3, 2)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane
%if %1
    S_SHL_I             R15, R67, 2, CTRL_ALU(6)            ; first block 4*warp
%else
    S_IMAD_I            R1, R1, 4, R67, CTRL_ALU(6)         ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_I             R15, 0, CTRL_ALU(1)
%endif
    S_IMAD_WIDE_U32_R   R6, R1, R5, R6, CTRL_ALU(1)         ; row base
    S_SHF_R_U32_I       R65, R0, 3, CTRL_ALU(1)             ; j
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_LOP3_I            R31, R0, 1, LOP3_AND, CTRL_ALU(1)   ; s
    S_SHF_R_U32_I       R14, R0, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P5, R31, 0, CTRL_ALU(1)
    S_LOP3_I            R14, R14, 1, LOP3_AND, CTRL_ALU(1)  ; h
    S_LOP3_I            R5, R5, 1, LOP3_AND, CTRL_ALU(1)    ; n
    S_IADD3_R           R2, R15, R65, RZ, CTRL_ALU(5)       ; B = first + j
    ; ql = 192B + 64n + 32s + 16h
    S_IMAD_I            R4, R2, 192, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R5, 64, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R31, 32, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R14, 16, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R4, 1, R6, CTRL_ALU(1)
    ; qh = 192B + 128 + 32n + 16h
    S_IMAD_I            R4, R2, 192, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R5, 32, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R14, 16, R4, CTRL_ALU(6)
    S_IADD3_I           R4, R4, 128, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R10, R4, 1, R6, CTRL_ALU(1)
    ; scales = 192nb + 16B + 8n + h + 2s
    S_IMAD_I            R4, R3, 192, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R2, 16, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R5, 8, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R31, 2, R4, CTRL_ALU(6)
    S_IADD3_R           R4, R4, R14, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R16, R4, 1, R6, CTRL_ALU(1)
    ; deltas = 208nb + 2B
    S_IMAD_I            R4, R3, 208, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R2, 2, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R4, 1, R6, CTRL_ALU(1)
    ; x = 256B + 128n + 32h
    S_IMAD_I            R4, R2, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R5, 128, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R14, 32, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R4, 1, R8, CTRL_ALU(1)
    ; {d,s} = 64B + 32n + 8s
    S_IMAD_I            R4, R2, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R4, R5, 32, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R31, 8, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R4, 1, R12, CTRL_ALU(1)
    S_MOV_R             R6, R20, CTRL_ALU(1)
    S_MOV_R             R7, R21, CTRL_ALU(1)
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, 0xe0e0e0e0, CTRL_ALU(6)
%endmacro

; Q6V_LOOP adv(chunks), label
%macro Q6V_LOOP 2
.%2_lp:
    S_ISETP_U32_R       CMP_LT, P1, R15, R3, CTRL_ALU(1)
    S_IADD3_R           R14, R15, R65, RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P2, R14, R3, CTRL_YLD(13)
    S_BRA               .%2_done, PRED_NP1, CTRL_ALU(5)
    Q6V_LOAD
    Q6V_ADVANCE %1
    Q6V_COMPUTE
    S_BRA               .%2_lp, PRED_PT, CTRL_ALU(5)
.%2_done:
%endmacro

align 256
k_mv_q6k_w4:
    Q6V_PROLOGUE 1
    Q6V_LOOP 4, q6w4
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R64, _d, CTRL_WR_WAIT(1, WB120(2), 4)
        S_FADD_R        R64, R64, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R67, 2, CTRL_ALU(6)
    S_STS               R5, 0, R64, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)
    S_ISETP_U32_I       CMP_NE, P0, R67, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R24, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R25, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(4)
    S_FADD_R            R64, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(4)
    S_FADD_R            R64, R64, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q6w4_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R64, R64, R20, CTRL_WAIT(2, 6)
.q6w4_st:
    S_STG_E             R6, 0, R64, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
