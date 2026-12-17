; ============================================================================
; kernels_decode.asm - High-Throughput Hand-Assembled Ampere SM86 (GA102)
;                      Turbo Decode Kernels for Qwen3.5 Dense & MoE
;
; Zero nvcc, zero ptxas, zero libcuda.so, zero I2FP in inner loops.
; Every 128-bit instruction satisfies SM86 scoreboard rules (zero stall>=12
; with yield=1; independent write/read barriers per concurrent pipe).
; ============================================================================

; ============================================================================
; 1. k_embed_q8_fast
;    Vectorized Q8_0 token embedding lookup & dequant -> FP32 [T, dim].
;    grid = (dim / 256, T, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 emb_va
;    c0[0x168] u64 out_va
;    c0[0x170] u64 ids_va         (u32[ctaid_y] = token_id)
;    c0[0x178] u32 dim            (multiple of 256)
;    c0[0x17c] u32 row_stride     ((dim / 32) * 34)
; ============================================================================
KERNEL k_embed_q8_fast
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; emb_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; ids_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x17c, CTRL_ALU(4)         ; row_stride

    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_WAIT(4, 6)  ; wait ctaid_y (bar 2)
    S_LDG_E             R12, R8, 0, CTRL_WR(3, 1)       ; token_id (bar 3)

    S_IMAD_I            R13, R1, 256, R0, CTRL_WAIT(3, 6) ; col = ctaid_x*256 + tid
    S_ISETP_U32_R       CMP_GE, P0, R13, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; out_ptr (R6:R7) = out_va + (ctaid_y * dim + col) * 4
    S_IMAD_R            R14, R2, R10, R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)

    ; blk = col >> 5, off_in_blk = col & 31
    S_SHF_R_U32_I       R15, R13, 5, CTRL_ALU(1)
    S_LOP3_I            R16, R13, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R15, R15, Q8_0_BLOCK_BYTES, RZ, CTRL_ALU(6) ; blk * 34
    S_IADD3_I           R16, R16, 2, R15, CTRL_ALU(4)   ; blk * 34 + 2 + off

    ; Wait bar 3 (token_id): row_base = emb_va + token_id * row_stride
    S_IMAD_WIDE_U32_R   R4, R12, R11, R4, CTRL_WAIT(8, 6)
    S_IMAD_WIDE_U32_I   R18, R15, 1, R4, CTRL_ALU(1)    ; &d_f16
    S_IMAD_WIDE_U32_I   R20, R16, 1, R4, CTRL_ALU(6)    ; &qs[off]
    S_LDG_E_U16         R22, R18, 0, CTRL_WR(0, 1)
    S_LDG_E_S8          R23, R20, 0, CTRL_WR(1, 4)

    S_F16_TO_F32_H0     R22, R22, CTRL_WAIT(1, 1)
    S_IADD3_I           R23, R23, I32_MAGIC_S8_BIAS, RZ, CTRL_WAIT(2, 6)
    S_FADD_I            R23, R23, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(6)
    S_FMUL_R            R23, R23, R22, CTRL_ALU(6)
    S_STG_E             R6, 0, R23, CTRL_ALU(6)
    FINISH

; ============================================================================
; SHARED MACROS: ZERO-I2FP 2-STAGE PIPELINED NATIVE GGUF Q8_0 (34B / 32 elems)
;
; Each warp processes 8 Q8_0 blocks = 256 elements = 272 bytes per step.
;   blk = lane >> 2 (0..7), sub = lane & 3 (0..3)
;   P4 = ((blk & 1) != 0):
;     odd  blk (P4):  qs at 4B-aligned q_p4 -> LDG.E w0, w1
;     even blk (!P4): qs at +2 mod 4        -> LDG.E w0, w1, w2 + SHF.R.U32.2R
;
; Persistent regs (<= R45, fits cleanly in regs = 48 -> 40 warps/SM!):
;   R0      = lane (0..31)
;   R2      = F32_MAGIC_B0 (0x4b000000)
;   R4      = F32_MAGIC_B1 (0x47000000)
;   R5      = 0x80808080 (s8 -> u8 bias XOR mask)
;   R6:R7   = q_p4_ptr (4-byte aligned)
;   R8:R9   = x_ptr (16-byte aligned)
;   R10:R11 = d_ptr (2-byte aligned)
;   R28     = const 1
;   R29     = FP32 accumulator
;   Half A W (bar 1, mask 2): R12..R15 (w0, w1, w2, d)
;   Half B W (bar 2, mask 4): R40..R43 (w0, w1, w2, d)
;   X (L1/L2): R16..R19 (x0..x3, bar 3, mask 8), R20..R23 (x4..x7, bar 4, mask 16)
;   Scratch: R24..R27, R30..R35, R44..R45
; ============================================================================
%macro EMIT_Q8_LOAD_W 3
    ; %1 = base reg (12 or 40), %2 = wr_bar (1 or 2), %3 = pred (PRED_PT or PRED_P1)
    S_LDG_E             (%1 + 0), R6,  0, CTRL_WR_RD_WAIT(%2, 0, 0, 1), %3
    S_LDG_E             (%1 + 1), R6,  4, CTRL_WR_RD_WAIT(%2, 0, 0, 1), %3
    S_LDG_E             (%1 + 2), R6,  8, CTRL_WR_RD_WAIT(%2, 0, 0, 1), %3
    S_LDG_E_U16         (%1 + 3), R10, 0, CTRL_WR_RD_WAIT(%2, 0, 0, 2), %3
%endmacro

%assign Q8_PLANAR 0
%macro EMIT_Q8_COMPUTE_BLK 2
    ; %1 = W base reg (12 or 40), %2 = W wait mask (2 or 4)
    ; Unconditional wait on d_f16 -> d_f32 ensures all lanes synchronize bar!
    S_F16_TO_F32_H0     R34, (%1 + 3), CTRL_WAIT(%2, 1)
%if !Q8_PLANAR
    S_SHF_R_U32_2R      (%1 + 0), (%1 + 0), 16, (%1 + 1), CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      (%1 + 1), (%1 + 1), 16, (%1 + 2), CTRL_ALU(4), PRED_NP4

%endif
    ; Signed int8 -> biased unsigned u8 (s8 + 128) via XOR 0x80808080
    S_LOP3_R            R30, (%1 + 0), R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R31, (%1 + 1), R5, LOP3_XOR, CTRL_ALU(4)

    ; Extract low 4 signed int8 -> FP32 via Zero-I2FP Magic-Float
    S_SHF_R_U32_I       R32, R30, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R30, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R30, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R32, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R32, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)

    ; Wait bar 3 (mask=8, x0..x3 in R16..19): dual-accum + interleave high 4 unpack!
    S_FMUL_R            R35, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R44, R25, R17, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R31, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R31, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R35, R26, R18, R35, CTRL_ALU(1)
    S_FFMA_R            R44, R27, R19, R44, CTRL_ALU(1)
    S_LOP3_3I           R25, R31, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R33, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R33, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(3)

    ; Wait bar 4 (mask=16, x4..x7 in R20..23): finish 8-elem dot & scale by d!
    S_FFMA_R            R35, R24, R20, R35, CTRL_WAIT(16, 1)
    S_FFMA_R            R44, R25, R21, R44, CTRL_ALU(3)
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R44, R27, R23, R44, CTRL_ALU(4)
    S_FADD_R            R35, R35, R44, CTRL_ALU(4)
    S_FFMA_R            R29, R35, R34, R29, CTRL_ALU(3)
%endmacro

; Note: For odd blk (P4=true) on the VERY LAST chunk of the VERY LAST row of a
; tensor, [q_p4 + 8] could reach +4 bytes past tensor end if loaded unconditionally.
; Guard the 3rd load with PRED_NP4 (even blocks ALWAYS have >= 4 bytes remaining
; inside the 272-byte chunk because blk <= 6 ends at byte 238 < 272!).
; Combine P1 & !P4 by branching on !P1 around Half B prefetch or using P2 = P1 && !P4!
%macro EMIT_Q8_LOAD_W_SAFE 3
    ; %1 = base reg (12 or 40), %2 = wr_bar (1 or 2), %3 = 0 (uncond) or 1 (if P1)
%if Q8_PLANAR
    %if %3 == 0
        %define q8_pred PRED_PT
    %else
        %define q8_pred PRED_P1
    %endif
    S_LDG_E_64 %1, R6, 0, CTRL_WR_RD_WAIT(%2, 0, 0, 1), q8_pred
    S_LDG_E_U16 (%1+3), R10, 0, CTRL_WR_RD_WAIT(%2, 0, 0, 2), q8_pred
    %undef q8_pred
%elif %3 == 0
    S_LDG_E             (%1 + 0), R6,  0, CTRL_WR_RD_WAIT(%2, 0, 0, 1)
    S_LDG_E             (%1 + 1), R6,  4, CTRL_WR_RD_WAIT(%2, 0, 0, 1)
    S_LDG_E             (%1 + 2), R6,  8, CTRL_WR_RD_WAIT(%2, 0, 0, 1), PRED_NP4
    S_LDG_E_U16         (%1 + 3), R10, 0, CTRL_WR_RD_WAIT(%2, 0, 0, 2)
%else
    ; P2 = P1 && !P4 (set in EMIT_Q8_ADVANCE)
    S_LDG_E             (%1 + 0), R6,  0, CTRL_WR_RD_WAIT(%2, 0, 0, 1), PRED_P1
    S_LDG_E             (%1 + 1), R6,  4, CTRL_WR_RD_WAIT(%2, 0, 0, 1), PRED_P1
    S_LDG_E             (%1 + 2), R6,  8, CTRL_WR_RD_WAIT(%2, 0, 0, 1), PRED_P2
    S_LDG_E_U16         (%1 + 3), R10, 0, CTRL_WR_RD_WAIT(%2, 0, 0, 2), PRED_P1
%endif
%endmacro

%macro EMIT_Q8_ADVANCE 2
    S_IMAD_WIDE_U32_I   R6,  R28, ((272 - Q8_PLANAR*16) * %2), R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, ((272 - Q8_PLANAR*256) * %2), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, (1024 * %2), R8,  CTRL_ALU(1)
%if %2 == 1
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, %1, 0, CTRL_ALU(1)
%if !Q8_PLANAR
    S_ISETP_U32_I       CMP_NE, P2, RZ, 0, CTRL_ALU(1)          ; P2 = false
    S_ISETP_U32_I       CMP_NE, P2, %1, 0, CTRL_YLD(13), PRED_NP4 ; P2 = (cnt!=0 && !P4)
%else
    S_NOP CTRL_YLD(13)
%endif
%else
    S_IADD3_I           %1, %1, 4, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_R       CMP_LT, P1, %1, R37, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, RZ, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, %1, R37, CTRL_YLD(13), PRED_NP4
%endif
%endmacro

%macro EMIT_Q8_PIPELINED_LOOP 3
    ; Prologue: load Chunk 0 (Half A + X)
    EMIT_Q8_LOAD_W_SAFE 12, 1, 0
    S_LDG_E_128         R16, R8, 0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8, 16, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q8_ADVANCE     %1, %2

.%3_lp_a:
    ; Prefetch Half B W while computing Half A
    EMIT_Q8_LOAD_W_SAFE 40, 2, 1
    EMIT_Q8_COMPUTE_BLK 12, 2
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    ; Issue Half B X loads + advance pointers
    S_LDG_E_128         R16, R8, 0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8, 16, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q8_ADVANCE     %1, %2

    ; Prefetch next Half A W while computing Half B
    EMIT_Q8_LOAD_W_SAFE 12, 1, 1
    EMIT_Q8_COMPUTE_BLK 40, 4
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    ; Issue next Half A X loads + advance pointers, loop
    S_LDG_E_128         R16, R8, 0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8, 16, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q8_ADVANCE     %1, %2
    S_BRA               .%3_lp_a, PRED_PT, CTRL_ALU(5)
.%3_done:
%endmacro

; ============================================================================
; 2. k_gemv_q8_1w (1-Warp/Row, 4 Rows/CTA, Multi-Proj 1..4, Optional add_res / sigmoid scale)
;    grid = ((total_M + 3) / 4, batch, 1), block = 128, regs = 48, shmem = 0x400
;    c0[0x160] u64 w0_va
;    c0[0x168] u64 x_va
;    c0[0x170] u64 y0_va
;    c0[0x178] u32 M0
;    c0[0x17c] u32 K              (multiple of 256)
;    c0[0x180] u32 row_stride     ((K / 32) * 34)
;    c0[0x184] u32 flags          (bit0=add_res, bit1=mul_sigmoid(scale_va[0]), bit2=multi_proj)
;    c0[0x188] u64 scale_va       (for bit1: sigmoid(*scale_va))
;    Multi-proj (when bit2=1, batch=1):
;    c0[0x190] u64 w1_va, c0[0x198] u64 y1_va, c0[0x1a0] u32 M01, c0[0x1a4] u32 total_M
;    c0[0x1a8] u64 w2_va, c0[0x1b0] u64 y2_va, c0[0x1b8] u32 M012
;    c0[0x1c0] u64 w3_va, c0[0x1c8] u64 y3_va
; ============================================================================
%macro Q8_GEMV_1W 2
%assign Q8_PLANAR %2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R36, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M0
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w0_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x170, CTRL_ALU(1)         ; y0_va (held in R38:R39!)
    S_MOV_C0            R39, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)         ; flags
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R14, R0, 5, CTRL_WAIT(7, 1)     ; warp (0..3), wait bars 0+1+2
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R14, CTRL_ALU(6)     ; g_row = ctaid_x*4 + warp

    ; Check multi_proj flag (bit 2)
    S_LOP3_I            R13, R12, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R13, 0, CTRL_YLD(13)
    S_BRA               .q8_1w_single, PRED_P0, CTRL_ALU(5)

    ; Multi-projection routing (1..4 matrices sharing X)
    S_MOV_C0            R14, 0x1a4, CTRL_ALU(6)         ; total_M
    S_ISETP_U32_R       CMP_GE, P0, R1, R14, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Select matrix 0..3 by comparing g_row against M0, M01, M012
    S_ISETP_U32_R       CMP_LT, P0, R1, R2, CTRL_YLD(13)
    S_BRA               .q8_1w_sel_done, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R14, 0x1a0, CTRL_ALU(6)         ; M01
    S_ISETP_U32_R       CMP_LT, P0, R1, R14, CTRL_YLD(13)
    S_BRA               .q8_1w_m23, PRED_NP0, CTRL_ALU(5)
    S_ISUB_R            R1, R1, R2, CTRL_ALU(1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)
    S_MOV_C0            R38, 0x198, CTRL_ALU(1)
    S_MOV_C0            R39, 0x19c, CTRL_ALU(4)
    S_BRA               .q8_1w_sel_done, PRED_PT, CTRL_ALU(5)

.q8_1w_m23:
    S_MOV_C0            R15, 0x1b8, CTRL_ALU(6)         ; M012
    S_ISETP_U32_R       CMP_LT, P0, R1, R15, CTRL_YLD(13)
    S_BRA               .q8_1w_m3, PRED_NP0, CTRL_ALU(5)
    S_ISUB_R            R1, R1, R14, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R39, 0x1b4, CTRL_ALU(4)
    S_BRA               .q8_1w_sel_done, PRED_PT, CTRL_ALU(5)

.q8_1w_m3:
    S_ISUB_R            R1, R1, R15, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            R39, 0x1cc, CTRL_ALU(4)
    S_BRA               .q8_1w_sel_done, PRED_PT, CTRL_ALU(5)

.q8_1w_single:
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    ; Offset Y (R38:R39) by ctaid_y * M0 and X by ctaid_y * K (wait bar 2 = ctaid_y)
    S_IMAD_R            R14, R36, R2, R1, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R38, R14, 4, R38, CTRL_ALU(1)
    S_IMAD_R            R15, R36, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(4)
    S_BRA               .q8_1w_save_y, PRED_PT, CTRL_ALU(5)

.q8_1w_sel_done:
    S_IMAD_WIDE_U32_I   R38, R1, 4, R38, CTRL_ALU(6)

.q8_1w_save_y:
%if Q8_PLANAR == 2
    ; Every lane owns one 32-element quantization block per 1024 columns.
    S_IMAD_WIDE_U32_R R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_I R14, R0, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R14, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R0, 32, R6, CTRL_ALU(1)
    S_MOV_C0 R8, 0x1d0, CTRL_ALU(1)
    S_MOV_C0 R9, 0x1d4, CTRL_ALU(1)
    S_MOV_C0 R26, 0x1d8, CTRL_ALU(1)
    S_MOV_C0 R27, 0x1dc, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R8, R0, 32, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R26, R0, 8, R26, CTRL_ALU(1)
    S_SHF_R_U32_I R3, R3, 10, CTRL_ALU(6)
.q8_int_block:
    S_LDG_E_128 R16, R6, 0, CTRL_WR(0, 1)
    S_LDG_E_128 R20, R6, 16, CTRL_WR(1, 1)
    S_LDG_E_128 R40, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_128 R44, R8, 16, CTRL_WR(3, 1)
    S_LDG_E_U16 R34, R10, 0, CTRL_WR(4, 1)
    S_LDG_E R35, R26, 0, CTRL_WR(5, 1)
    S_IDP4A_S8 R24, R16, R40, RZ, CTRL_WAIT(5, 1)
    S_IDP4A_S8 R25, R20, R44, RZ, CTRL_WAIT(10, 4)
    S_IDP4A_S8 R24, R17, R41, R24, CTRL_ALU(1)
    S_IDP4A_S8 R25, R21, R45, R25, CTRL_ALU(4)
    S_IDP4A_S8 R24, R18, R42, R24, CTRL_ALU(1)
    S_IDP4A_S8 R25, R22, R46, R25, CTRL_ALU(4)
    S_IDP4A_S8 R24, R19, R43, R24, CTRL_ALU(1)
    S_IDP4A_S8 R25, R23, R47, R25, CTRL_ALU(4)
    S_F16_TO_F32_H0 R34, R34, CTRL_WAIT(16, 4)
    S_IADD3_R R24, R24, R25, RZ, CTRL_ALU(6)
    S_I2F_S32 R24, R24, CTRL_WR(0, 1)
    S_FMUL_R R34, R34, R35, CTRL_WAIT(32, 4)
    S_IADD3_I R3, R3, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R28, 1024, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R28, 1024, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R28, 64, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R26, R28, 256, R26, CTRL_ALU(1)
    S_ISETP_U32_I CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_FFMA_R R29, R24, R34, R29, CTRL_WAIT(1, 4)
    S_BRA .q8_int_block, PRED_P1, CTRL_ALU(5)
%else
%if Q8_PLANAR
    S_IMAD_WIDE_U32_R R6, R1, R4, R6, CTRL_ALU(6)
    S_SHF_R_U32_I R14, R0, 2, CTRL_ALU(6)
    S_IMAD_I R14, R14, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R14, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R0, 8, R6, CTRL_ALU(1)
%else
    ; Setup Q8_0 lane pointers (blk = lane>>2, sub = lane&3, P4 = blk&1)
    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)         ; blk (0..7)
    S_LOP3_I            R15, R0, 3, LOP3_AND, CTRL_ALU(6) ; sub (0..3)
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R16, 0, CTRL_ALU(1) ; P4 = odd blk!

    ; row_base = w_va + local_row * row_stride
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_I            R14, R14, Q8_0_BLOCK_BYTES, RZ, CTRL_ALU(6) ; blk * 34
    S_IMAD_WIDE_U32_I   R10, R14, 1, R6, CTRL_ALU(1)    ; d_ptr = row_base + blk*34
    S_IMAD_I            R15, R15, 8, R14, CTRL_ALU(6)   ; blk*34 + sub*8
    S_IADD3_I           R15, R15, 2, RZ, CTRL_ALU(6)    ; + 2
    S_LOP3_I            R15, R15, 0xfffffffc, LOP3_AND, CTRL_ALU(6) ; & ~3
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_ALU(1)     ; q_p4_ptr
%endif
    S_IMAD_WIDE_U32_I   R8, R0, 32, R8, CTRL_ALU(2)     ; x_ptr = x_va + lane*32

    ; Loop count & Magic-Float constants
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_chunks = K / 256
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R5, 0x80808080, CTRL_ALU(6)

    EMIT_Q8_PIPELINED_LOOP R3, 1, q8_1w
%endif

    ; Warp reduction of R29
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; y_ptr is live in R38:R39 (zero SMEM!). Apply optional sigmoid scale & add_res.
    S_MOV_C0            R12, 0x184, CTRL_ALU(6)         ; flags

    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .q8_1w_chk_res, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R36, 4, R14, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(2, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)

.q8_1w_chk_res:
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .q8_1w_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R38, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_STG_E             R38, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.q8_1w_store:
    S_STG_E             R38, 0, R29, CTRL_ALU(6)
    FINISH
%endmacro
Q8_GEMV_1W k_gemv_q8_1w, 0
Q8_GEMV_1W k_gemv_q8_planar, 1
Q8_GEMV_1W k_gemv_q8_dp4a, 2
%assign Q8_PLANAR 0


; ============================================================================
; 3. k_gemv_q8_4w (4-Warp/Row Cooperative Zero-I2FP GGUF Q8_0 GEMV)
;    grid = (M, batch, 1), block = 128, regs = 48, shmem = 0x400
;    Same c0[0x160..0x18f] ABI as k_gemv_q8_1w (single matrix + flags bit0/bit1).
; ============================================================================
KERNEL k_gemv_q8_4w
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R36, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R38, R0, 5, CTRL_WAIT(7, 1)     ; warp (0..3), wait bars 0+1+2
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHF_R_U32_I       R37, R3, 8, CTRL_ALU(6)         ; n_chunks = K / 256

    ; Handle n_chunks < 4 cleanly (all 4 warps MUST reach BAR.SYNC!)
    S_ISETP_U32_R       CMP_GE, P0, R38, R37, CTRL_YLD(13)
    S_BRA               .q8_4w_reduce, PRED_P0, CTRL_ALU(5)

    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)         ; blk (0..7)
    S_LOP3_I            R15, R0, 3, LOP3_AND, CTRL_ALU(6) ; sub (0..3)
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R16, 0, CTRL_ALU(1)

    ; row_base = w_va + row * row_stride + warp * 272
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R38, 272, R6, CTRL_ALU(6)
    S_IMAD_I            R14, R14, Q8_0_BLOCK_BYTES, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R14, 1, R6, CTRL_ALU(1)    ; d_ptr
    S_IMAD_I            R15, R15, 8, R14, CTRL_ALU(6)
    S_IADD3_I           R15, R15, 2, RZ, CTRL_ALU(6)
    S_LOP3_I            R15, R15, 0xfffffffc, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_ALU(1)     ; q_p4_ptr

    ; x_ptr = x_va + (ctaid_y * K + warp * 256) * 4 + lane * 32
    S_IMAD_R            R15, R36, R3, RZ, CTRL_WAIT(4, 6)
    S_IMAD_I            R15, R38, 256, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R0, 32, R8, CTRL_ALU(2)

    S_MOV_R             R3, R38, CTRL_ALU(1)
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R5, 0x80808080, CTRL_ALU(6)

    EMIT_Q8_PIPELINED_LOOP R3, 4, q8_4w

.q8_4w_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R14, R38, 2, CTRL_ALU(6)
    S_STS               R14, 0, R29, CTRL_RD(RB120(3), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)

    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS_128           R20, RZ, 0, CTRL_WR(0, 1)
    S_MOV_C0            R6, 0x170, CTRL_WAIT(WB120(1), 1)          ; y_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R12, 0x184, CTRL_ALU(4)         ; flags

    S_FADD_R            R29, R20, R21, CTRL_WAIT(1, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(4)

    S_IMAD_R            R14, R36, R2, R1, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(4)

    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .q8_4w_chk_res, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R36, 4, R14, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(2, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)

.q8_4w_chk_res:
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .q8_4w_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q8_4w_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; 4. k_gemv_q8_swiglu_1w & k_gemv_q8_swiglu_4w
;    Fused SiLU(W_gate @ x) * (W_up @ x) for Q8_0 reading X once!
;    Shared macro: %1 = name, %2 = 1 (4 rows/CTA) or 4 (4 warps/row, 1 row/CTA)
;    block = 128, regs = 64, shmem = 0x400
;    c0[0x160] u64 w_gate_va
;    c0[0x168] u64 x_va
;    c0[0x170] u64 y_va
;    c0[0x178] u32 M
;    c0[0x17c] u32 K              (multiple of 256)
;    c0[0x180] u32 row_stride     ((K / 32) * 34)
;    c0[0x188] u64 w_up_va
; ============================================================================
%macro Q8_SWIGLU_KERNEL 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R36, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_gate_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R46, 0x188, CTRL_ALU(1)         ; w_up_va
    S_MOV_C0            R47, 0x18c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)      ; acc_g
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(4)      ; acc_u

    S_SHF_R_U32_I       R38, R0, 5, CTRL_WAIT(3, 1)     ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
%if %2 == 1
    S_IMAD_I            R1, R1, 4, R38, CTRL_ALU(6)     ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
%else
    S_SHF_R_U32_I       R37, R3, 8, CTRL_ALU(6)         ; n_chunks
    S_ISETP_U32_R       CMP_GE, P0, R38, R37, CTRL_YLD(13)
    S_BRA               %%reduce, PRED_P0, CTRL_ALU(5)
%endif

    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R16, 0, CTRL_ALU(1)

    ; Gate & Up row bases
    S_IMAD_WIDE_U32_R   R6,  R1, R4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R46, R1, R4, R46, CTRL_ALU(6)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R6,  R38, 272, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R38, 272, R46, CTRL_ALU(6)
%endif
    S_IMAD_I            R14, R14, Q8_0_BLOCK_BYTES, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R14, 1, R6,  CTRL_ALU(1)   ; gate d_ptr
    S_IMAD_WIDE_U32_I   R48, R14, 1, R46, CTRL_ALU(1)   ; up d_ptr
    S_IMAD_I            R15, R15, 8, R14, CTRL_ALU(6)
    S_IADD3_I           R15, R15, 2, RZ, CTRL_ALU(6)
    S_LOP3_I            R15, R15, 0xfffffffc, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R15, 1, R6,  CTRL_ALU(1)   ; gate q_p4
    S_IMAD_WIDE_U32_I   R46, R15, 1, R46, CTRL_ALU(1)   ; up q_p4

    S_IMAD_R            R15, R36, R3, RZ, CTRL_WAIT(4, 6)
%if %2 == 4
    S_IMAD_I            R15, R38, 256, R15, CTRL_ALU(6)
    S_MOV_R             R3, R38, CTRL_ALU(1)
%else
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)
%endif
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R0, 32, R8, CTRL_ALU(2)

    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R5, 0x80808080, CTRL_ALU(6)

%%lp:
    ; Gate W (bar 1), Up W (bar 2), X_lo (bar 3), X_hi (bar 4), all rd_bar=0
    S_LDG_E             R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R13, R6,  4, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R14, R6,  8, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_NP4
    S_LDG_E_U16         R15, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)

    S_LDG_E             R40, R46, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R41, R46, 4, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R42, R46, 8, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_NP4
    S_LDG_E_U16         R43, R48, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1)

    S_LDG_E_128         R16, R8, 0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8, 16, CTRL_WR_RD_WAIT(4, 0, 0, 2)

    ; Advance pointers (wait rd_bar 0)
    S_IMAD_WIDE_U32_I   R6,  R28, (272 * %2),  R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, (272 * %2),  R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R28, (272 * %2),  R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R28, (272 * %2),  R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, (1024 * %2), R8,  CTRL_ALU(1)
%if %2 == 1
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)
%else
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_R       CMP_LT, P1, R3, R37, CTRL_ALU(2)
%endif

    ; Gate dot -> R29
    EMIT_Q8_COMPUTE_BLK 12, 2

    ; Up dot -> R39 (X already in R16..23; wait bar 2 = mask 4 for Up W!)
    S_F16_TO_F32_H0     R34, R43, CTRL_WAIT(4, 1)
    S_SHF_R_U32_2R      R40, R40, 16, R41, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R41, R41, 16, R42, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R30, R40, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R31, R41, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R32, R30, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R30, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R30, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R32, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R32, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FMUL_R            R35, R24, R16, CTRL_ALU(1)
    S_FMUL_R            R44, R25, R17, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R31, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R31, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R35, R26, R18, R35, CTRL_ALU(1)
    S_FFMA_R            R44, R27, R19, R44, CTRL_ALU(1)
    S_LOP3_3I           R25, R31, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R33, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R33, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(3)
    S_FFMA_R            R35, R24, R20, R35, CTRL_ALU(1)
    S_FFMA_R            R44, R25, R21, R44, CTRL_ALU(3)
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R44, R27, R23, R44, CTRL_ALU(4)
    S_FADD_R            R35, R35, R44, CTRL_ALU(4)
    S_FFMA_R            R39, R35, R34, R39, CTRL_ALU(4)
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

%%reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R39, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R39, R39, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

%if %2 == 4
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R14, R38, 2, CTRL_ALU(6)
    S_STS               R14, 0,  R29, CTRL_RD(RB120(3), 1), PRED_P0
    S_STS               R14, 16, R39, CTRL_RD(RB120(3), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)
    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LDS_128           R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_128           R24, RZ, 16, CTRL_WR(1, 4)
    S_FADD_R            R29, R20, R21, CTRL_WAIT(1, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R39, R24, R25, CTRL_WAIT(2, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(1)
    S_FADD_R            R39, R39, R26, CTRL_ALU(6)
%else
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
%endif

    ; SiLU(gate) * up -> Y[ctaid_y * M + row]
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_IMAD_R            R14, R36, R2, R1, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R39, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH
%endmacro

Q8_SWIGLU_KERNEL k_gemv_q8_swiglu_1w, 1
Q8_SWIGLU_KERNEL k_gemv_q8_swiglu_4w, 4

; ============================================================================
; 5. ZERO-I2FP Q4_K MACROS & KERNELS (Adapted from 07-gpu-sass/q4k/)
;    - k_gemv_q4k_1w (4 rows/CTA, 128 threads, 48 regs)
;    - k_moe_gate_up_swiglu_q4k (grid=((N+3)/4, topk, batch), 128 threads, 64 regs)
; ============================================================================
%macro EMIT_Q4K_COMPUTE_BLK 3
    S_SHF_R_U32_I       R31, %2, 16, CTRL_WAIT(%3, 1)
    S_LOP3_3I           R24, %2, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(PAD120(2, 1)) ; SM120: R31 read 5 cycles after its SHF (3.2)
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
    S_LOP3_3I           (%1 + 2), R45,      0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(3, 1)), PRED_P4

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

KERNEL k_gemv_q4k_1w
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
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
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
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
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
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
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

    S_MOV_C0            R6, 0x170, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_R            R12, R37, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q4_1w_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q4_1w_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; 6. k_moe_gate_up_swiglu_q4k
;    Fused Multi-Expert Q4_K Gate + Up + SiLU(gate)*up, reading X ONCE!
;    grid = ((N + 3) / 4, topk, batch), block = 128, regs = 64, shmem = 0x400
;    c0[0x160] u64 w_gate_va
;    c0[0x168] u64 w_up_va
;    c0[0x170] u64 x_va           ([batch, K] f32)
;    c0[0x178] u64 y_va           ([batch, topk, N] f32)
;    c0[0x180] u64 sids_va        ([batch, topk] u32)
;    c0[0x188] u32 N              (ffwidth, e.g. 512)
;    c0[0x18c] u32 K              (dim, e.g. 2048)
;    c0[0x190] u32 row_stride     ((K / 256) * 144)
;    c0[0x194] u32 topk
; ============================================================================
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
    S_LOP3_3I           R14, R53, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(3, 1)), PRED_P4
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
    S_F16_TO_F32_H1     R27, R40, CTRL_ALU(PAD120(1, 1)) ; SM120: R25 read 5 cycles after its LOP3 (3.2)
    S_LOP3_3I           R42, R53, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(3, 1)), PRED_P4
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

; ============================================================================
; 7. ZERO-I2FP Q5_K SUPER-BLOCK DOT MACRO + KERNELS
;    block_q5_K = 176 bytes (16B aligned):
;      +0..15  : d(f16), dmin(f16), scales[12]  (identical to Q4_K)
;      +16..47 : qh[32] (bit 2*c for low nibble, bit 2*c+1 for high nibble)
;      +48..175: qs[128] (4 chunks x 32B nibble pairs)
;
;    Persistent regs (max R45 -> fits in regs = 48 -> 40 warps/SM!):
;      R0 = lane, R2 = F32_MAGIC_B0, R4 = F32_MAGIC_B1, R28 = const 1
;      R6:R7 = blk_ptr, R8:R9 = x_ptr, R10:R11 = qs_ptr, R42:R43 = qh_ptr
;      R29 = dot accumulator, P4 = (lane >= 16), P5 = ((lane & 8) != 0)
; ============================================================================
; Stage-parameterized Zero-I2FP Q5_K super-block compute macro.
; Args: %1 = hdr_base (12 or 48), %2 = qs_reg (30 or 52), %3 = qh_reg (31 or 53),
;       %4 = weight wait mask (2 or 4), %5 = init_dot (1=write R29 fresh, 0=accum into R29).
; Uses ONLY: hdr_base+1/2, qs_reg, qh_reg, R24..27, R32..36, R58, R61, R29.
; Never clobbers the other stage's registers or R60!
%macro EMIT_Q5K_COMPUTE_STAGE 5
    ; Wait weight bar (%4) covering hdr, qs, qh
    S_NOP               CTRL_WAIT(%4, 1)
    S_SHF_R_U32_I       %3, %3, 4, CTRL_ALU(PAD120(4, 1)), PRED_P4
    S_SHF_R_U32_I       %3, %3, 2, CTRL_ALU(PAD120(4, 1)), PRED_P5

    S_LOP3_I            R24, %3, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, %3, 0x02020202, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R24, R24, 4, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, %2, 4, CTRL_ALU(4)
    S_LOP3_3I           %2, %2,  0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %3, R26, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4)

    S_SHF_R_U32_I       R36, %2, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, %2,  0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2,  0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R36, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R36, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    ; Wait bar 3 (mask=8, x_lo in R16..19)
    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, %3, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, %3,  0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R25, %3,  0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R36, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R36, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    ; Wait bar 4 (mask=16, x_hi in R20..23)
    S_FMUL_R            R35, R24, R20, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R61, R22, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R58, (%1 + 3), 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R61, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 2), R58,      0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(3, 1)), PRED_P4

    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R24, (%1 + 1), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, (%1 + 2), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R58, (%1 + 1), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R61, (%1 + 2), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R58, R58, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R61, R61, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R58, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R61, R36, R34, CTRL_ALU(4)
%if %5 == 1
    S_FMUL_R            R29, R26, R32, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%else
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%endif
%endmacro

; ============================================================================
; 8. k_moe_down_q5k_accum
;    4-Rows/CTA (1 Warp/Row, ZERO End-BAR.SYNC!) + SMEM-Cached sids/sprob +
;    2-Stage Software Pipelined Q5_K Across Experts (K==512 fast path + general)!
;    grid = ((N + 3) / 4, batch, 1), block = 128, regs = 64, shmem = 0x400
;    c0[0x160] u64 w_va           ([E, N, K] Q5_K)
;    c0[0x168] u64 x_va           ([batch, topk, K] f32)
;    c0[0x170] u64 y_va           ([batch, N] f32)
;    c0[0x178] u64 sids_va        ([batch, topk] u32)
;    c0[0x180] u64 sprob_va       ([batch, topk] f32)
;    c0[0x188] u32 N              (dim, e.g. 2048)
;    c0[0x18c] u32 K              (ffwidth, e.g. 512, multiple of 256)
;    c0[0x190] u32 row_stride     ((K / 256) * 176)
;    c0[0x194] u32 topk           (<= 32)
;    c0[0x198] u32 add_res        (0=store, 1=add directly into y_va!)
; ============================================================================
KERNEL k_moe_down_q5k_accum
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; cta_x
    S_S2R               R44, SR_CTAID_Y, CTRL_WR(2, 1)  ; tok (0..batch-1)
    S_MOV_C0            R40, 0x194, CTRL_ALU(1)         ; topk
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R54, 0x160, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R55, 0x164, CTRL_ALU(1)
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)      ; row_acc = 0.0f
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(4)

    ; Cooperatively cache sids[tok, 0..topk-1] & sprob[tok, 0..topk-1] in SMEM ONCE!
    ; Uniform warp branch (Warps 1..3 skip; Warp 0 stays 100% converged with @P0 predication!)
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_WAIT_YLD(7, 13)
    S_BRA               .q5dn_smem_wait, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R0, R40, CTRL_YLD(13)
    S_IMAD_R            R5, R44, R40, R0, CTRL_ALU(6)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R5, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R5, 4, R18, CTRL_ALU(6)
    S_LDG_E             R12, R16, 0, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R13, R18, 0, CTRL_WR(4, 1), PRED_P0
    S_SHL_I             R14, R0, 2, CTRL_ALU(6)
    S_STS               R14, 0,   R12, CTRL_RD_WAIT(RB120(2), 8, 1),  PRED_P0
    S_STS               R14, 128, R13, CTRL_RD_WAIT(RB120(2), 16, 4), PRED_P0
.q5dn_smem_wait:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)          ; SM120: STS read R12..R14 (3.8)

    ; Assign 1 row per warp (4 rows/CTA): no more BAR.SYNC needed!
    S_SHF_R_U32_I       R38, R0, 5, CTRL_ALU(1)         ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R38, CTRL_ALU(6)     ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R47, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(1)

    ; Precompute lane offsets ONCE: R39 = 48 + lane*4, R46 = 16 + (lane&7)*4
    S_SHL_I             R39, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R46, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R39, R39, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R46, R46, 2, CTRL_ALU(6)
    S_IADD3_I           R46, R46, 16, RZ, CTRL_ALU(1)

    ; Base x_ptr for (tok, rank=0, lane): x_va + (tok*topk*K + c*64 + off4)*4
    S_IMAD_R            R15, R44, R40, RZ, CTRL_ALU(6)  ; tok * topk
    S_IMAD_R            R15, R15, R58, RZ, CTRL_ALU(6)  ; tok * topk * K
    S_IMAD_WIDE_U32_I   R56, R15, 4, R56, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R0, 3, CTRL_ALU(1)         ; c = lane >> 3
    S_LOP3_I            R20, R0, 7, LOP3_AND, CTRL_ALU(6) ; lane & 7
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)        ; off4 * 4 bytes
    S_IMAD_I            R15, R15, 256, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R15, 1, R56, CTRL_ALU(6)   ; x_tok_lane_base!

    ; Fast 2-stage pipelined path for K == 512 (Qwen3.5-35B-A3B: 2 superblocks/expert)!
    S_ISETP_U32_I       CMP_EQ, P0, R58, 512, CTRL_YLD(13)
    S_BRA               .q5dn_gen, PRED_NP0, CTRL_ALU(5)

    ; --- K == 512 2-Stage Pipelined Loop Across All topk Experts ---
    S_LDS               R59, RZ, 0,   CTRL_WR(5, 1)     ; eid[0] (bar 5)
    S_LDS               R41, RZ, 128, CTRL_WR(5, 1)     ; prob[0] (bar 5)
    S_MOV_R             R8,  R56, CTRL_ALU(1)
    S_MOV_R             R9,  R57, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(4)             ; rank = 0

    S_IMAD_R            R59, R59, R47, R1, CTRL_WAIT(32, 6) ; eid[0]*N + row
    S_IMAD_WIDE_U32_R   R6,  R59, R45, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R46, 1, R6, CTRL_ALU(6)

    ; Prologue: load expert 0 Stage A (blk 0) + x[0, 0]
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)

.q5_512_lp:
    ; 1. Issue Stage B (blk 1 of current expert at +176) overlapped with Stage A compute!
    S_LDG_E_128         R48, R6,  Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R52, R10, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R53, R42, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 2)

    ; 2. Compute Stage A (blk 0 -> R29 fresh)
    EMIT_Q5K_COMPUTE_STAGE 12, 30, 31, 2, 1

    ; 3. Issue x[r, 1] (L1-resident) and advance R8:R9 by 512*4 = 2048 bytes (wait rd bar 0!)
    S_LDG_E_128         R16, R8, 1024, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8, 1152, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R8,  R28, 2048, R8, CTRL_WAIT(1, 1)

    ; 4. Advance rank and prefetch NEXT expert's Stage A (blk 0) overlapped with Stage B compute!
    S_IADD3_I           R38, R38, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R38, R40, CTRL_YLD(13)
    S_SHL_I             R60, R38, 2, CTRL_ALU(6), PRED_P1
    S_LDS               R59, R60, 0, CTRL_WR(5, 4), PRED_P1 ; eid[r+1] (bar 5)
    S_IMAD_R            R59, R59, R47, R1,  CTRL_WAIT(32, 6), PRED_P1
    S_IMAD_WIDE_U32_R   R6,  R59, R45, R54, CTRL_ALU(6), PRED_P1
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6,    CTRL_ALU(1), PRED_P1
    S_IMAD_WIDE_U32_I   R42, R46, 1, R6,    CTRL_ALU(6), PRED_P1
    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R31, R42, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1

    ; 5. Compute Stage B (blk 1 -> accumulate into R29; hides next expert Stage A load!)
    EMIT_Q5K_COMPUTE_STAGE 48, 52, 53, 4, 0

    ; 6. row_acc += prob[r] * dot_e (bar 5 clean for prob[r] from prev iter!)
    S_FFMA_R            R37, R29, R41, R37, CTRL_ALU(4)
    S_BRA               .q5dn_reduce, PRED_NP1, CTRL_ALU(5)

    ; 7. Load prob[r+1] + x[r+1, 0] and loop!
    S_LDS               R41, R60, 128, CTRL_WR(5, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    ; Wait bar 5 (prob[r+1]) & bar 0 (Stage A rd) before Stage B uses R6/R10/R42!
    S_NOP               CTRL_WAIT(33, 1)
    S_BRA               .q5_512_lp, PRED_PT, CTRL_ALU(5)

.q5dn_gen:
    ; General K % 256 == 0 path (e.g. K=256 in unit tests)
    S_MOV_I             R38, 0, CTRL_ALU(1)             ; rank = 0
    S_MOV_R             R8,  R56, CTRL_ALU(1)
    S_MOV_R             R9,  R57, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R58, 8, CTRL_ALU(6)        ; n_blks = K / 256
.q5gen_rank_lp:
    S_SHL_I             R60, R38, 2, CTRL_ALU(6)
    S_LDS               R59, R60, 0,   CTRL_WR(5, 1)    ; eid
    S_LDS               R41, R60, 128, CTRL_WR(5, 4)    ; prob
    S_IMAD_R            R59, R59, R47, R1, CTRL_WAIT(32, 6)
    S_IMAD_WIDE_U32_R   R6,  R59, R45, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R46, 1, R6, CTRL_ALU(6)
    S_MOV_R             R3,  R50, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)
.q5gen_blk_lp:
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    EMIT_Q5K_COMPUTE_STAGE 12, 30, 31, 2, 0
    S_BRA               .q5gen_blk_lp, PRED_P1, CTRL_ALU(5)

    S_FFMA_R            R37, R29, R41, R37, CTRL_ALU(4)
    S_IADD3_I           R38, R38, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R38, R40, CTRL_YLD(13)
    S_BRA               .q5gen_rank_lp, PRED_P0, CTRL_ALU(5)

.q5dn_reduce:
    ; Pure warp reduction (ZERO end-BAR.SYNC, ZERO end-SMEM!)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R37, _d, CTRL_WR(1, 4)
        S_FADD_R        R37, R37, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R15, 0x198, CTRL_ALU(4)         ; add_res
    S_IMAD_R            R12, R44, R47, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R15, 0, CTRL_YLD(13)
    S_BRA               .q5_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R37, R37, R20, CTRL_WAIT(2, 6)
.q5_store:
    S_STG_E             R6, 0, R37, CTRL_ALU(6)
    FINISH

; ============================================================================
; 8b. k_moe_down_q4k_accum
;     4-Rows/CTA (1 Warp/Row, ZERO End-BAR.SYNC!) + SMEM-Cached sids/sprob +
;     2-Stage Software Pipelined Q4_K Across Experts (K==512 fast path + general)!
;     grid = ((N + 3) / 4, batch, 1), block = 128, regs = 64, shmem = 0x400
;     Same c0[0x160..0x19b] ABI as k_moe_down_q5k_accum (row_stride = (K/256)*144).
; ============================================================================
%macro EMIT_Q4K_COMPUTE_STAGE 4
    ; %1 = hdr_base (12 or 48), %2 = qs_reg (30 or 52), %3 = weight wait mask (2 or 4),
    ; %4 = init_dot (1=write R29 fresh, 0=accum into R29).
    ; Persistent regs read: R2(B0), R4(B1), R42(B0H), R43(B1H), R16..23(x), P4, P5.
    ; Scratch modified: hdr_base+1/2, R24..27, R31..36, R46, R29.
    S_SHF_R_U32_I       R31, %2, 16, CTRL_WAIT(%3, 1)
    S_LOP3_3I           R24, %2,  0x000f, R2,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2,  0x0f00, R4,  LOP3_AB_OR_C, CTRL_ALU(PAD120(2, 1)) ; SM120: R31 read 5 cycles after its SHF (3.2)
    S_LOP3_3I           R26, R31, 0x000f, R2,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0x0f00, R4,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_LOP3_3I           R24, %2,  0x00f0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2,  0xf000, R43, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R26, R31, 0x00f0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0xf000, R43, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1H, CTRL_ALU(2)

    S_FMUL_R            R35, R24, R20, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R31, R22, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, (%1 + 3), 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R31, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 2), R46,      0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(3, 1)), PRED_P4

    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R24, (%1 + 1), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, (%1 + 2), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R31, (%1 + 1), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R46, (%1 + 2), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R46, R46, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R31, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R46, R36, R34, CTRL_ALU(4)
%if %4 == 1
    S_FMUL_R            R29, R26, R32, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%else
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%endif
%endmacro

KERNEL k_moe_down_q4k_accum
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; cta_x
    S_S2R               R44, SR_CTAID_Y, CTRL_WR(2, 1)  ; tok (0..batch-1)
    S_MOV_C0            R40, 0x194, CTRL_ALU(1)         ; topk
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R54, 0x160, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R55, 0x164, CTRL_ALU(1)
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)      ; row_acc = 0.0f
    S_MOV_I             R2,  F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4,  F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R42, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R43, F32_MAGIC_B1H, CTRL_ALU(4)

    ; Cooperatively cache sids[tok, 0..topk-1] & sprob[tok, 0..topk-1] in SMEM ONCE!
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_WAIT_YLD(7, 13)
    S_BRA               .q4dn_smem_wait, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R0, R40, CTRL_YLD(13)
    S_IMAD_R            R5, R44, R40, R0, CTRL_ALU(6)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R5, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R5, 4, R18, CTRL_ALU(6)
    S_LDG_E             R12, R16, 0, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R13, R18, 0, CTRL_WR(4, 1), PRED_P0
    S_SHL_I             R14, R0, 2, CTRL_ALU(6)
    S_STS               R14, 0,   R12, CTRL_RD_WAIT(RB120(2), 8, 1),  PRED_P0
    S_STS               R14, 128, R13, CTRL_RD_WAIT(RB120(2), 16, 4), PRED_P0
.q4dn_smem_wait:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)          ; SM120: STS read R12..R14 (3.8)

    ; Assign 1 row per warp (4 rows/CTA): no more BAR.SYNC needed!
    S_SHF_R_U32_I       R38, R0, 5, CTRL_ALU(1)         ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R38, CTRL_ALU(6)     ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R47, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(1)

    ; Precompute Q4_K qs lane offset ONCE: R39 = 16 + lane*4
    S_SHL_I             R39, R0, 2, CTRL_ALU(6)
    S_IADD3_I           R39, R39, 16, RZ, CTRL_ALU(1)

    ; Base x_ptr for (tok, rank=0, lane): x_va + (tok*topk*K + c*64 + off4)*4
    S_IMAD_R            R15, R44, R40, RZ, CTRL_ALU(6)  ; tok * topk
    S_IMAD_R            R15, R15, R58, RZ, CTRL_ALU(6)  ; tok * topk * K
    S_IMAD_WIDE_U32_I   R56, R15, 4, R56, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R0, 3, CTRL_ALU(1)         ; c = lane >> 3
    S_LOP3_I            R20, R0, 7, LOP3_AND, CTRL_ALU(6) ; lane & 7
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)        ; off4 * 4 bytes
    S_IMAD_I            R15, R15, 256, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R15, 1, R56, CTRL_ALU(6)   ; x_tok_lane_base!

    ; Fast 2-stage pipelined path for K == 512 (Qwen3.6-35B-A3B: 2 superblocks/expert)!
    S_ISETP_U32_I       CMP_EQ, P0, R58, 512, CTRL_YLD(13)
    S_BRA               .q4dn_gen, PRED_NP0, CTRL_ALU(5)

    ; --- K == 512 2-Stage Pipelined Loop Across All topk Experts ---
    S_LDS               R59, RZ, 0,   CTRL_WR(5, 1)     ; eid[0] (bar 5)
    S_LDS               R41, RZ, 128, CTRL_WR(5, 1)     ; prob[0] (bar 5)
    S_MOV_R             R8,  R56, CTRL_ALU(1)
    S_MOV_R             R9,  R57, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(4)             ; rank = 0

    S_IMAD_R            R59, R59, R47, R1, CTRL_WAIT(32, 6) ; eid[0]*N + row
    S_IMAD_WIDE_U32_R   R6,  R59, R45, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6, CTRL_ALU(6)

    ; Prologue: load expert 0 Stage A (blk 0) + x[0, 0]
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)

.q4_512_lp:
    ; 1. Issue Stage B (blk 1 of current expert at +144) overlapped with Stage A compute!
    S_LDG_E_128         R48, R6,  Q4K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R52, R10, Q4K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 2)

    ; 2. Compute Stage A (blk 0 -> R29 fresh)
    EMIT_Q4K_COMPUTE_STAGE 12, 30, 2, 1

    ; 3. Issue x[r, 1] (L1-resident) and advance R8:R9 by 512*4 = 2048 bytes (wait rd bar 0!)
    S_LDG_E_128         R16, R8, 1024, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8, 1152, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R8,  R28, 2048, R8, CTRL_WAIT(1, 1)

    ; 4. Advance rank and prefetch NEXT expert's Stage A (blk 0) overlapped with Stage B compute!
    S_IADD3_I           R38, R38, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R38, R40, CTRL_YLD(13)
    S_SHL_I             R60, R38, 2, CTRL_ALU(6), PRED_P1
    S_LDS               R59, R60, 0, CTRL_WR(5, 4), PRED_P1 ; eid[r+1] (bar 5)
    S_IMAD_R            R59, R59, R47, R1,  CTRL_WAIT(32, 6), PRED_P1
    S_IMAD_WIDE_U32_R   R6,  R59, R45, R54, CTRL_ALU(6), PRED_P1
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6,    CTRL_ALU(6), PRED_P1
    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1

    ; 5. Compute Stage B (blk 1 -> accumulate into R29; hides next expert Stage A load!)
    EMIT_Q4K_COMPUTE_STAGE 48, 52, 4, 0

    ; 6. row_acc += prob[r] * dot_e (bar 5 clean for prob[r] from prev iter!)
    S_FFMA_R            R37, R29, R41, R37, CTRL_ALU(4)
    S_BRA               .q4dn_reduce, PRED_NP1, CTRL_ALU(5)

    ; 7. Load prob[r+1] + x[r+1, 0] and loop!
    S_LDS               R41, R60, 128, CTRL_WR(5, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_NOP               CTRL_WAIT(33, 1)
    S_BRA               .q4_512_lp, PRED_PT, CTRL_ALU(5)

.q4dn_gen:
    ; General K % 256 == 0 path (e.g. K=256 in unit tests)
    S_MOV_I             R38, 0, CTRL_ALU(1)             ; rank = 0
    S_MOV_R             R8,  R56, CTRL_ALU(1)
    S_MOV_R             R9,  R57, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R58, 8, CTRL_ALU(6)        ; n_blks = K / 256
.q4gen_rank_lp:
    S_SHL_I             R60, R38, 2, CTRL_ALU(6)
    S_LDS               R59, R60, 0,   CTRL_WR(5, 1)    ; eid
    S_LDS               R41, R60, 128, CTRL_WR(5, 4)    ; prob
    S_IMAD_R            R59, R59, R47, R1, CTRL_WAIT(32, 6)
    S_IMAD_WIDE_U32_R   R6,  R59, R45, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6, CTRL_ALU(6)
    S_MOV_R             R3,  R50, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)
.q4gen_blk_lp:
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    EMIT_Q4K_COMPUTE_STAGE 12, 30, 2, 0
    S_BRA               .q4gen_blk_lp, PRED_P1, CTRL_ALU(5)

    S_FFMA_R            R37, R29, R41, R37, CTRL_ALU(4)
    S_IADD3_I           R38, R38, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R38, R40, CTRL_YLD(13)
    S_BRA               .q4gen_rank_lp, PRED_P0, CTRL_ALU(5)

.q4dn_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R37, _d, CTRL_WR(1, 4)
        S_FADD_R        R37, R37, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R15, 0x198, CTRL_ALU(4)         ; add_res
    S_IMAD_R            R12, R44, R47, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R15, 0, CTRL_YLD(13)
    S_BRA               .q4_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R37, R37, R20, CTRL_WAIT(2, 6)
.q4_store:
    S_STG_E             R6, 0, R37, CTRL_ALU(6)
    FINISH

; ============================================================================
; 9. k_gemv_q6k_1w (4 Rows/CTA, 128 Threads, 48 Regs, Zero-I2FP, LM Head)
;    grid = ((M + 3) / 4, batch, 1), block = 128, regs = 48, shmem = 0x400
;    c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;    c0[0x178] u32 M, c0[0x17c] u32 K, c0[0x180] u32 row_stride, c0[0x184] u32 add_res
; ============================================================================
KERNEL k_gemv_q6k_1w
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
    S_SHF_R_U32_I       R18, R18, 2, CTRL_ALU(PAD120(3, 1))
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

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_R            R12, R37, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q6_1w_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q6_1w_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; 10. k_gemv_f32_4w (4-Warp/Row Vectorized LDG.E.128 F32 GEMV + Optional 2nd Matrix!)
;     Ideal for MoE router (256 x 2048) + shared-expert gate (1 x 2048) in ONE QMD!
;     grid = (M0 + has_w1, batch, 1), block = 128, regs = 40, shmem = 0x400
;     c0[0x160] u64 w0_va, c0[0x168] u64 x_va, c0[0x170] u64 y0_va
;     c0[0x178] u32 M0, c0[0x17c] u32 K (multiple of 32), c0[0x180] u32 row_stride
;     c0[0x188] u64 w1_va (optional 1-row matrix when ctaid_x == M0)
;     c0[0x190] u64 y1_va
; ============================================================================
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
    S_IADD3_I           R11, R11, 512, RZ, CTRL_ALU(PAD120(4, 1))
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
    S_STS               R14, 0, R29, CTRL_RD(RB120(3), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)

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

; ============================================================================
; 11. k_rmsnorm_256
;     Vectorized LDG.E.128 / STG.E.128 RMSNorm (1-pass register-resident for
;     dim == 2048 or dim == 1024; general vectorized loop for any dim % 4 == 0).
;     grid = (batch, 1, 1), block = 256, regs = 40, shmem = 0x400
;     c0[0x160] u64 x_va
;     c0[0x168] u64 w_va
;     c0[0x170] u64 y_va
;     c0[0x178] u32 dim
;     c0[0x17c] f32 eps
;     c0[0x180] f32 inv_dim
; ============================================================================
%macro RMS_QUANT4 2
    ; Eight lanes cover one Q8_1 block. Pack four rounded signed bytes per lane.
    S_FMAX_ABS_R R24, RZ, %1, CTRL_ALU(1)
    S_FMAX_ABS_R R25, RZ, (%1+1), CTRL_ALU(1)
    S_FADD_R R26, %1, (%1+1), CTRL_ALU(1)
    S_FADD_R R27, (%1+2), (%1+3), CTRL_ALU(4)
    S_FMAX_ABS_R R24, R24, (%1+2), CTRL_ALU(1)
    S_FMAX_ABS_R R25, R25, (%1+3), CTRL_ALU(4)
    S_FADD_R R26, R26, R27, CTRL_ALU(1)
    S_FMAX_R R24, R24, R25, CTRL_ALU(6)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY R30, R24, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY R31, R26, _d, CTRL_WR(1, 4)
        S_FMAX_R R24, R24, R30, CTRL_WAIT(1, 1)
        S_FADD_R R26, R26, R31, CTRL_WAIT(2, 6)
        %assign _d (_d>>1)
    %endrep
    S_MUFU MUFU_RCP, R25, R24, CTRL_WR(2, 1)
    S_FMUL_I R28, R24, F32_INV_127, CTRL_ALU(1)
    S_FMUL_I R29, R26, 0x3e000000, CTRL_ALU(1)
    S_FSETP_R CMP_GT, P0, R24, RZ, CTRL_YLD(13)
    S_FMUL_I R25, R25, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R R25, R25, RZ, P0, CTRL_ALU(6)
    S_MOV_I R30, 0x4b400000, CTRL_ALU(6)
    %assign _j 0
    %rep 4
        S_FFMA_R (32+_j), (%1+_j), R25, R30, CTRL_ALU(2+4*(_j==3))
        %assign _j _j+1
    %endrep
    S_PRMT_I R32, R32, 0x0040, R33, CTRL_ALU(4)
    S_PRMT_I R34, R34, 0x0040, R35, CTRL_ALU(6)
    S_PRMT_I R32, R32, 0x5410, R34, CTRL_ALU(6)
    S_STG_E R40, %2, R32, CTRL_RD(5, 1)
    S_STG_E_64 R42, ((%2)/4), R28, CTRL_RD(5, 1), PRED_P1
    S_NOP CTRL_WAIT(32, 1)
%endmacro

; q8 output pointer + tid * 4 (R40), {d, s} pointer + (tid / 8) * 8 (R42),
; P1 = first lane of each eight (it writes the block's {d, s})
%macro RMS_QSETUP 0
    S_MOV_C0 R40, 0x188, CTRL_ALU(1)
    S_MOV_C0 R41, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R42, 0x190, CTRL_ALU(1)
    S_MOV_C0 R43, 0x194, CTRL_ALU(1)
    S_SHF_R_U32_I R44, R0, 3, CTRL_ALU(1)
    S_LOP3_I R45, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R40, R0, 4, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R42, R44, 8, R42, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P1, R45, 0, CTRL_YLD(13)
%endmacro

%macro RMS256 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; eps
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; inv_dim
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(4)      ; ss

    ; Advance x_va and y_va by b * dim * 4
    S_IMAD_R            R14, R1, R10, RZ, CTRL_WAIT(3, 6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(4)         ; elem = tid * 4

    ; Check fast 1-pass dim == 2048 (P3) or dim == 1024 (P4)
    S_ISETP_U32_I       CMP_EQ, P3, R10, 2048, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R10, 1024, CTRL_YLD(13)
    S_BRA               .rms256_fast2048, PRED_P3, CTRL_ALU(5)
    S_BRA               .rms256_fast1024, PRED_P4, CTRL_ALU(5)
    S_BRA               .rms256_gen_ss,   PRED_PT, CTRL_ALU(5)

.rms256_fast2048:
    ; Load all 8 floats per thread (x_lo, x_hi, w_lo, w_hi) ONCE!
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0,    CTRL_WR(1, 1)   ; x0..3
    S_LDG_E_128         R20, R32, 4096, CTRL_WR(2, 1)   ; x4..7
    S_LDG_E_128         R24, R34, 0,    CTRL_WR_RD_WAIT(3, RB120(5), 0, 1)   ; w0..3
    S_LDG_E_128         R28, R34, 4096, CTRL_WR_RD_WAIT(4, RB120(5), 0, 2)   ; w4..7

    S_FMUL_R            R13, R16, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R20, R20, R13, CTRL_WAIT(4, 1)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R22, R22, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)
    S_BRA               .rms256_reduce, PRED_PT, CTRL_ALU(5)

.rms256_fast1024:
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R34, 0, CTRL_WR_RD_WAIT(3, RB120(5), 0, 2)
    S_FMUL_R            R13, R16, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)
    S_BRA               .rms256_reduce, PRED_PT, CTRL_ALU(5)

.rms256_gen_ss:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .rms256_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(1)
    S_FFMA_R            R13, R16, R16, R13, CTRL_WAIT(2, 4)
    S_FFMA_R            R13, R17, R17, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R19, R19, R13, CTRL_ALU(4)
    S_BRA               .rms256_gen_ss, PRED_PT, CTRL_ALU(5)

.rms256_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS and the w loads read R13/R14/R34 (3.8)

    ; Every thread loads 8 warp partials via two 4-reg-aligned LDS.128 into R32..R35 -> zero 2nd BAR.SYNC!
    S_LDS_128           R32, RZ, 0, CTRL_WR(0, 4)
    S_FADD_R            R13, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R14, R34, R35, CTRL_ALU(4)
    S_LDS_128           R32, RZ, 16, CTRL_WR(0, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R15, R34, R35, CTRL_ALU(4)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R13, R12, R11, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R13, R13, CTRL_WR(0, 4)

    S_BRA               .rms256_wr2048, PRED_P3, CTRL_ALU(5)
    S_BRA               .rms256_wr1024, PRED_P4, CTRL_ALU(5)
    S_BRA               .rms256_gen_wr, PRED_PT, CTRL_ALU(5)

.rms256_wr2048:
    ; x0..7 (R16..23) & w0..7 (R24..31, bars 3+4 = mask 24) already loaded! Wait bar 0+3+4 = 25!
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(25, 1)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R13, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R13, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R13, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R31, CTRL_ALU(4)
    S_STG_E_128         R36, 0,    R16, CTRL_ALU(1)
    S_STG_E_128         R36, 4096, R20, CTRL_ALU(6)
%if %2
    S_BRA .rms256_quant, PRED_PT, CTRL_ALU(5)
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)

.rms256_wr1024:
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(9, 1)  ; bar 0 + bar 3
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(4)
    S_STG_E_128         R36, 0, R16, CTRL_ALU(6)
%if %2
.rms256_quant:
    RMS_QSETUP
    RMS_QUANT4 16, 0
    S_EXIT PRED_NP3, CTRL_ALU(5)
    RMS_QUANT4 20, 1024
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)

.rms256_gen_wr:
    S_SHL_I             R15, R0, 2, CTRL_WAIT(1, 6)     ; wait bar 0 (inv_rms)
%ifndef SASS_SM120
%if %2
    ; the generic width packs its Q8_1 copy too (dim % 128 == 0: whole warps
    ; per trip): 1024 elements a trip, the q8 and {d, s} pointers move along
    RMS_QSETUP
    S_MOV_I             R47, 1, CTRL_ALU(1)
%endif
%endif
.rms256_gen_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .rms256_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_WAIT(8, 1) ; last trip's STG read R36, R16..R19
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R34, 0, CTRL_WR(2, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(6, 1)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(4)
    S_STG_E_128         R36, 0, R16, CTRL_RD(3, 6)
%ifndef SASS_SM120
%if %2
    RMS_QUANT4 16, 0
    S_IMAD_WIDE_U32_I   R40, R47, 1024, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R47, 256, R42, CTRL_ALU(1)
%endif
%endif
    S_BRA               .rms256_gen_lp, PRED_PT, CTRL_ALU(5)
.rms256_done:
    FINISH
%endmacro
RMS256 k_rmsnorm_256, 0
RMS256 k_norm_quant256, 1

%ifndef SASS_SM120
; ============================================================================
; k_swiglu_q8_1_vec: one token's SwiGLU, up * silu(gate) (k_swiglu's math),
; written as f32 and as the Q8_1 decode activations of k_quant_q8_1_vec
; (xq[K] s8, xds[K/32] {f32 d, f32 s_x8}) for the down projection's GEMV.
;   grid = (K/256), block = 256, regs = 32
;   c0[0x160] xq  [0x168] xds  [0x170] up  [0x178] u32 K  [0x180] gate
;   [0x188] out (f32)
; ============================================================================
KERNEL k_swiglu_q8_1_vec
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID, CTRL_WR(2, 4)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; xq
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; xds
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; up
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; K
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)             ; gate
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)             ; out
    S_MOV_C0            R25, 0x18c, CTRL_ALU(4)
    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)   ; idx
    S_ISETP_U32_R       CMP_GE, P0, R11, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R2, 0, CTRL_WAIT(4, 1)  ; P1 = (lane == 0)
    S_IMAD_WIDE_U32_I   R8, R11, 4, R8, CTRL_ALU(1)         ; &up[idx]
    S_IMAD_WIDE_U32_I   R22, R11, 4, R22, CTRL_ALU(1)       ; &gate[idx]
    S_IMAD_WIDE_U32_I   R24, R11, 4, R24, CTRL_ALU(6)       ; &out[idx]
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 1)           ; up
    S_LDG_E             R17, R22, 0, CTRL_WR(1, 1)          ; gate
    S_IMAD_WIDE_U32_I   R4, R11, 1, R4, CTRL_ALU(1)         ; &xq[idx]
    S_SHF_R_U32_I       R15, R11, 5, CTRL_ALU(6)            ; blk = idx >> 5
    S_IMAD_WIDE_U32_I   R6, R15, 8, R6, CTRL_ALU(4)         ; &xds[blk]
    ; silu(gate) * up, as k_swiglu (SIGMOID: ex2(-g log2 e) + 1, rcp)
    S_FMUL_I            R18, R17, 0xbfb8aa3b, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(2, 2)
    S_FADD_I            R18, R18, 0x3f800000, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(2, 2)
    S_FMUL_R            R18, R17, R18, CTRL_WAIT(4, 6)
    S_FMUL_R            R14, R14, R18, CTRL_WAIT(1, 6)
    S_STG_E             R24, 0, R14, CTRL_RD(3, 2)
    ; then k_quant_q8_1_vec: warp amax (R16) and sum (R17) of the 32 values
    S_FMAX_ABS_R        R16, RZ, R14, CTRL_ALU(1)
    S_MOV_R             R17, R14, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R18, R16, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R19, R17, _d, CTRL_WR(1, 4)
        S_FMAX_R        R16, R16, R18, CTRL_WAIT(1, 1)
        S_FADD_R        R17, R17, R19, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FMUL_I            R12, R16, F32_INV_127, CTRL_ALU(1)
    S_FMUL_I            R13, R17, 0x3e000000, CTRL_ALU(1)   ; 1/8
    S_MUFU              MUFU_RCP, R20, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(4)
    S_STG_E_64          R6, 0, R12, CTRL_ALU(1), PRED_P1    ; {d_x, s_x8}
    S_FMUL_I            R20, R20, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R            R20, R20, RZ, P2, CTRL_ALU(6)
    S_FMUL_R            R14, R14, R20, CTRL_WAIT(8, 6)      ; (the f32 store read R14)
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    S_STG_E_U8          R4, 0, R14, CTRL_ALU(6)
    FINISH
%endif

; ============================================================================
; 12. k_conv4_l2_fused
;     Fused causal 4-tap depthwise convolution + SiLU + Q/K head L2-norm!
;     Parallel across BOTH heads (grid_x = convwidth/128) AND 16-token chunks
;     (grid_y = ceil(T/16))! Race-free conv_state update owned solely by chunk 0!
;     grid = (convwidth / 128, ceil(T / 16), 1), block = 128, regs = 48, shmem = 0x400
;     c0[0x160] u64 x_va           ([T, convwidth] f32)
;     c0[0x168] u64 taps_va        ([convwidth, 4] f32)
;     c0[0x170] u64 hist_va        ([convwidth, 3] f32)
;     c0[0x178] u64 sq_va          ([T, keywidth] f32)
;     c0[0x180] u64 sk_va          ([T, keywidth] f32)
;     c0[0x188] u64 sv_va          ([T, valuewidth] f32)
;     c0[0x190] u32 convwidth
;     c0[0x194] u32 keywidth
;     c0[0x198] u32 valuewidth
;     c0[0x19c] u32 hkey
;     c0[0x1a0] u32 T              (batch)
;     c0[0x1a4] f32 eps
; ============================================================================
KERNEL k_conv4_l2_fused
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R34, SR_CTAID_Y, CTRL_WR(2, 1)  ; chunk_idx (0..ceil(T/16)-1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; taps_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; hist_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)         ; convwidth
    S_MOV_C0            R40, 0x1a0, CTRL_ALU(1)         ; T (preserved!)
    S_MOV_C0            R14, 0x19c, CTRL_ALU(1)         ; hkey
    S_MOV_C0            R15, 0x1a4, CTRL_ALU(4)         ; eps

    S_IMAD_I            R2,  R1, 128, R0, CTRL_WAIT(7, 6) ; ch = cta*128 + tid (wait bars 0..2)
    S_LOP3_I            R3,  R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R36, R0, 5, CTRL_ALU(1)         ; warp (0..3)
    S_SHL_I             R39, R34, 4, CTRL_ALU(6)        ; b_start = chunk_idx * 16
    S_ISETP_U32_R       CMP_GE, P0, R39, R40, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; P2 = (chunk_idx == 0) (PERSISTENT!), P6 = (T <= 16) (PERSISTENT!)
    S_ISETP_U32_I       CMP_EQ, P2, R34, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P6, R40, 16, CTRL_ALU(1)
    S_IADD3_I           R33, R39, 16, RZ, CTRL_ALU(6)   ; b_start + 16
    S_ISETP_U32_R       CMP_GT, P0, R33, R40, CTRL_YLD(13)
    S_SEL_R             R33, R40, R33, P0, CTRL_ALU(6)  ; b_end = min(b_start+16, T)
    S_ISUB_R            R13, R33, R39, CTRL_ALU(6)      ; cnt = b_end - b_start

    S_IMAD_WIDE_U32_I   R4, R2, 4,  R4, CTRL_ALU(1)     ; x_base[0, ch]
    S_IMAD_WIDE_U32_I   R6, R2, 16, R6, CTRL_ALU(1)     ; taps_ptr
    S_IMAD_WIDE_U32_I   R8, R2, 12, R8, CTRL_ALU(6)     ; hist_ptr

    ; Issue taps (LDG.E.128 -> R16..19, bar 0)
    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 1)

    ; Load initial 3-token history R20..R22 (bar 1): chunk 0 from hist_va, chunk > 0 from sqkv[b_start-3..b_start-1]!
    S_BRA               .c4_hist_from_x, PRED_NP2, CTRL_ALU(5)
    S_LDG_E             R20, R8, 0, CTRL_WR(1, 1)
    S_LDG_E             R21, R8, 4, CTRL_WR(1, 1)
    S_LDG_E             R22, R8, 8, CTRL_WR(1, 1)
    S_BRA               .c4_hist_issued, PRED_PT, CTRL_ALU(5)

.c4_hist_from_x:
    ; b_start >= 16 >= 3: read sqkv[b_start-3, b_start-2, b_start-1]
    S_IADD3_I           R32, R39, -3, RZ, CTRL_ALU(6)
    S_IMAD_R            R32, R32, R12, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R32, 4, R4, CTRL_ALU(6)    ; &x[b_start-3, ch]
    S_LDG_E             R20, R30, 0, CTRL_WR_RD_WAIT(1, 5, 0, 4)
    S_IMAD_WIDE_U32_I   R30, R12, 4, R30, CTRL_WAIT(32, 6)
    S_LDG_E             R21, R30, 0, CTRL_WR_RD_WAIT(1, 5, 0, 4)
    S_IMAD_WIDE_U32_I   R30, R12, 4, R30, CTRL_WAIT(32, 6)
    S_LDG_E             R22, R30, 0, CTRL_WR(1, 1)
    ; Advance x_ptr to b_start
    S_IMAD_R            R32, R39, R12, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R32, 4, R4, CTRL_ALU(2)

.c4_hist_issued:
    ; Select output buffer & stride (CTA-uniform!): P4 = do_l2 (Q or K head)
    S_SHL_I             R37, R14, 1, CTRL_ALU(6)        ; 2 * hkey
    S_ISETP_U32_R       CMP_LT, P4, R1, R37, CTRL_ALU(1) ; P4 = (cta < 2*hkey)
    S_ISETP_U32_R       CMP_LT, P0, R1, R14, CTRL_YLD(13)
    S_BRA               .c4_sel_q, PRED_P0, CTRL_ALU(5)
    S_BRA               .c4_sel_k, PRED_P4, CTRL_ALU(5)

    ; V head: sv_va + (ch - 2*keywidth)*4, out_stride = valuewidth
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R35, 0x198, CTRL_ALU(1)         ; valuewidth
    S_MOV_C0            R38, 0x194, CTRL_ALU(6)         ; keywidth
    S_SHL_I             R38, R38, 1, CTRL_ALU(6)
    S_ISUB_R            R38, R2, R38, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R38, 4, R10, CTRL_ALU(2)
    S_BRA               .c4_ready, PRED_PT, CTRL_ALU(5)

.c4_sel_q:
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R35, 0x194, CTRL_ALU(6)         ; keywidth
    S_IMAD_WIDE_U32_I   R10, R2, 4, R10, CTRL_ALU(2)
    S_BRA               .c4_ready, PRED_PT, CTRL_ALU(5)

.c4_sel_k:
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R35, 0x194, CTRL_ALU(6)         ; keywidth
    S_ISUB_R            R38, R2, R35, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R38, 4, R10, CTRL_ALU(2)

.c4_ready:
    ; Advance out_ptr by b_start * out_stride * 4
    S_IMAD_R            R32, R39, R35, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R32, 4, R10, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R3, 0, CTRL_ALU(1)  ; P5 = (lane == 0)
    S_SHL_I             R36, R36, 2, CTRL_ALU(2)        ; warp * 4 (smem off)
    S_NOP               CTRL_WAIT(3, 1)                 ; wait taps + hist (bar 0+1)

%ifdef SASS_SM120
%ifdef PP_CONV_WINDOW
    S_ISETP_U32_I       CMP_NE, P0, R13, 16, CTRL_YLD(13)
    S_BRA               .c4_lp, PRED_P0, CTRL_ALU(5)

%macro C4_WINDOW_TOKEN 4
    S_FMUL_R            R24, R16, %1, CTRL_ALU(4)
    S_FFMA_R            R24, R17, %2, R24, CTRL_ALU(4)
    S_FFMA_R            R24, R18, %3, R24, CTRL_ALU(4)
    S_FFMA_R            R24, R19, %4, R24, CTRL_ALU(6)
%define C4_STORE %%store
%include "conv4_output.inc"
%undef C4_STORE
    S_IMAD_WIDE_U32_I   R10, R35, 4, R10, CTRL_WAIT(16, 4)
    S_BRA               %%next, PRED_NP4, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
%%next:
%endmacro

.c4_window:
    S_IMAD_WIDE_U32_I   R42, R12, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R12, 8, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R12, 12, R4, CTRL_ALU(1)
    S_LDG_E             R23, R4, 0, CTRL_WR_RD_WAIT(2, 0, 0, 4)
    S_LDG_E             R32, R42, 0, CTRL_WR(2, 1)
    S_LDG_E             R33, R44, 0, CTRL_WR(2, 1)
    S_LDG_E             R34, R46, 0, CTRL_WR(2, 1)
    S_IMAD_WIDE_U32_I   R4, R12, 16, R4, CTRL_WAIT(1, 1)
    S_IADD3_I           R13, R13, -4, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R13, 0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(4, 1)
    C4_WINDOW_TOKEN     R20, R21, R22, R23
    C4_WINDOW_TOKEN     R21, R22, R23, R32
    C4_WINDOW_TOKEN     R22, R23, R32, R33
    C4_WINDOW_TOKEN     R23, R32, R33, R34
    S_MOV_R             R20, R32, CTRL_ALU(1)
    S_MOV_R             R21, R33, CTRL_ALU(1)
    S_MOV_R             R22, R34, CTRL_ALU(1)
    S_BRA               .c4_window, PRED_P1, CTRL_ALU(5)
    S_BRA               .c4_end_check, PRED_PT, CTRL_ALU(5)
%unmacro C4_WINDOW_TOKEN 4
%endif
%endif

.c4_lp:
    S_LDG_E             R23, R4, 0, CTRL_WR_RD_WAIT(2, 0, 0, 4)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_WAIT(1, 1)
    S_FMUL_R            R24, R16, R20, CTRL_ALU(4)
    S_FFMA_R            R24, R17, R21, R24, CTRL_ALU(4)
    S_FFMA_R            R24, R18, R22, R24, CTRL_ALU(4)
    S_FFMA_R            R24, R19, R23, R24, CTRL_WAIT(4, 6) ; wait x_cur (bar 2)

    ; Shift history in registers
    S_MOV_R             R20, R21, CTRL_ALU(1)
    S_MOV_R             R21, R22, CTRL_ALU(1)
    S_MOV_R             R22, R23, CTRL_ALU(1)

%define C4_STORE .c4_store
%include "conv4_output.inc"
%undef C4_STORE
    S_IADD3_I           R13, R13, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R13, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R10, R35, 4, R10, CTRL_WAIT(16, 4)
    ; If looping with L2-norm, sync so next iter's STS doesn't race LDS!
    S_BRA               .c4_end_check, PRED_NP1, CTRL_ALU(5)
    S_BRA               .c4_lp, PRED_NP4, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .c4_lp, PRED_PT, CTRL_ALU(5)

.c4_end_check:
    ; Only chunk 0 updates conv_state (100% race-free across grid_y chunks!)
    S_EXIT              PRED_NP2, CTRL_ALU(4)
    S_BRA               .c4_save_hist, PRED_P6, CTRL_ALU(5)
    ; T > 16: load final 3 tokens sqkv[T-3, T-2, T-1] -> R20..R22!
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_IADD3_I           R32, R40, -3, RZ, CTRL_ALU(6)
    S_IMAD_R            R32, R32, R12, R2, CTRL_ALU(6)  ; (T-3)*convwidth + ch
    S_IMAD_WIDE_U32_I   R4,  R32, 4, R4, CTRL_ALU(6)
    S_LDG_E             R20, R4, 0, CTRL_WR_RD_WAIT(1, 5, 0, 4)
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4, CTRL_WAIT(32, 6)
    S_LDG_E             R21, R4, 0, CTRL_WR_RD_WAIT(1, 5, 0, 4)
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4, CTRL_WAIT(32, 6)
    S_LDG_E             R22, R4, 0, CTRL_WR(1, 4)
    S_NOP               CTRL_WAIT(2, 1)
.c4_save_hist:
    S_STG_E             R8, 0, R20, CTRL_ALU(1)
    S_STG_E             R8, 4, R21, CTRL_ALU(1)
    S_STG_E             R8, 8, R22, CTRL_ALU(6)
    FINISH

; ============================================================================
; 13. k_delta128_fast
;     4 Warps/CTA (4 v_cols/CTA), LDG.E.128 / STG.E.128, Register-Resident
;     S[0..3] across T tokens (T=1 decode OR T=1..512 prefill!), Exact Kahan Softplus!
;     grid = (valuewidth / 4, 1, 1), block = 128, regs = 48, shmem = 0x400
;     c0[0x160] u64 sq_va          ([T, keywidth] f32)
;     c0[0x168] u64 sk_va          ([T, keywidth] f32)
;     c0[0x170] u64 sv_va          ([T, v_stride] f32)
;     c0[0x178] u64 sa_va          ([T, Hv] f32)
;     c0[0x180] u64 sb_va          ([T, Hv] f32)
;     c0[0x188] u64 acoef_va       ([Hv] f32)
;     c0[0x190] u64 dt_va          ([Hv] f32)
;     c0[0x198] u64 state_va       ([Hv, 128, 128] f32)
;     c0[0x1a0] u64 out_va         ([T, valuewidth] f32)
;     c0[0x1a8] u32 Hk
;     c0[0x1ac] u32 Hv
;     c0[0x1b0] u32 v_stride
;     c0[0x1b4] u32 T
; ============================================================================
KERNEL k_delta128_fast
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; sk_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; sv_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; sa_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; sb_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R15, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x1a0, CTRL_ALU(1)         ; out_va
    S_MOV_C0            R17, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a8, CTRL_ALU(1)         ; Hk
    S_MOV_C0            R19, 0x1ac, CTRL_ALU(1)         ; Hv
    S_MOV_C0            R20, 0x1b0, CTRL_ALU(1)         ; v_stride
    S_MOV_C0            R21, 0x1b4, CTRL_ALU(1)         ; T
    S_MOV_I             R3, 1, CTRL_ALU(4)

    S_SHF_R_U32_I       R22, R0, 5, CTRL_WAIT(3, 1)     ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R22, CTRL_ALU(6)     ; v_idx = cta*4 + warp
    S_SHF_R_U32_I       R2, R1, 7, CTRL_ALU(6)          ; h = v_idx >> 7

    ; kh = h & (Hk - 1); k_elem = kh*128 + lane*4
    S_IADD3_I           R23, R18, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R23, R2, R23, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R24, R0, 2, CTRL_ALU(6)         ; lane * 4
    S_IMAD_I            R23, R23, 128, R24, CTRL_ALU(6) ; kh*128 + lane*4

    S_IMAD_WIDE_U32_I   R4,  R23, 4, R4,  CTRL_ALU(1)   ; q_ptr (16B aligned)
    S_IMAD_WIDE_U32_I   R6,  R23, 4, R6,  CTRL_ALU(1)   ; k_ptr (16B aligned)
    S_IMAD_WIDE_U32_I   R8,  R1,  4, R8,  CTRL_ALU(1)   ; v_ptr
    S_IMAD_WIDE_U32_I   R10, R2,  4, R10, CTRL_ALU(1)   ; alpha_ptr
    S_IMAD_WIDE_U32_I   R12, R2,  4, R12, CTRL_ALU(1)   ; beta_ptr
    S_IMAD_WIDE_U32_I   R16, R1,  4, R16, CTRL_ALU(1)   ; out_ptr
    S_IMAD_I            R25, R1, 128, R24, CTRL_ALU(6)  ; v_idx*128 + lane*4
    S_IMAD_WIDE_U32_I   R14, R25, 4, R14, CTRL_ALU(6)   ; state_ptr (16B aligned)

    ; Load A[h] -> R22, dt_bias[h] -> R23, and state S[0..3] -> R32..R35 ONCE!
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)         ; acoef_va
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x190, CTRL_ALU(1)         ; dt_va
    S_MOV_C0            R29, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R2, 4, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R2, 4, R28, CTRL_ALU(6)
    S_LDG_E_128         R32, R14, 0, CTRL_WR(0, 1)      ; S[0..3] (bar 0)
    S_LDG_E             R22, R26, 0, CTRL_WR(5, 1)      ; A_val (bar 5)
    S_LDG_E             R23, R28, 0, CTRL_WR(5, 2)      ; dt_bias (bar 5)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_WAIT(WB120(32), 2) ; P5 = (lane == 0); SM120: A/dt loads read R26..R29

.d128_lp:
    ; Issue ALL per-token loads back-to-back with separate barriers (rd_bar=0)!
    S_LDG_E_128         R24, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1) ; k[0..3] (bar 1)
    S_LDG_E_128         R28, R4,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1) ; q[0..3] (bar 2)
    S_LDG_E             R36, R10, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1) ; alpha (bar 3)
    S_LDG_E             R37, R12, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1) ; beta (bar 3)
    S_LDG_E             R38, R8,  0, CTRL_WR_RD_WAIT(4, 0, 0, 2) ; v (bar 4)

    ; Advance input pointers while loads fly (wait rd_bar 0 = mask 1, wait S on iter 0!)
    S_IMAD_WIDE_U32_I   R4,  R18, 512, R4,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6,  R18, 512, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R20, 4,   R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R19, 4,   R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R19, 4,   R12, CTRL_ALU(1)

    ; Exact softplus(alpha + dt_bias) -> g = exp(A * softplus) (wait bar 3+5 = mask 40)
    S_FADD_R            R36, R36, R23, CTRL_WAIT(40, 4) ; x = alpha + dt_bias
    ; Start beta sigmoid in parallel (R37)
    S_FMUL_I            R37, R37, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMAX_ABS_R        R39, RZ, R36, CTRL_ALU(4)       ; |x|
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(3, 1) ; exp(-beta)
    S_FMUL_I            R39, R39, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(5, 4) ; u = exp(-|x|)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R40, R39, F32_ONE, CTRL_WAIT(32, 4) ; 1 + u
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(3, 1) ; beta_sig (bar 3)
    ; Kahan low-part recovery for ln(1 + u):
    S_FADD_I            R41, R40, 0xbf800000, CTRL_ALU(4) ; (1+u) - 1
    S_MUFU              MUFU_RCP, R42, R40, CTRL_WR(5, 1) ; 1/(1+u)
    S_FSUB_R            R41, R39, R41, CTRL_ALU(4)      ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, R39, R40, CTRL_WR(0, 1) ; log2(1+u) (bar 0)
    S_FMUL_R            R41, R41, R42, CTRL_WAIT(32, 4) ; lo / (1+u)
    S_FMAX_R            R36, R36, RZ, CTRL_ALU(1)       ; max(x, 0)
    S_FFMA_I            R39, R39, F32_LN2, R41, CTRL_WAIT(1, 6) ; ln(1+u)
    S_FADD_R            R36, R36, R39, CTRL_ALU(4)      ; softplus(x)
    S_FMUL_R            R36, R36, R22, CTRL_ALU(4)      ; A * softplus(x)
    S_FMUL_I            R36, R36, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(5, 1) ; g = exp(...) (bar 5)

    ; dot_sk = sum(S[0..3] * k[0..3]) (wait bar 1 = mask 2 for k[0..3]!)
    S_FMUL_R            R39, R24, R32, CTRL_WAIT(2, 1)
    S_FMUL_R            R40, R25, R33, CTRL_ALU(4)
    S_FFMA_R            R39, R26, R34, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R27, R35, R40, CTRL_ALU(4)
    S_FADD_R            R39, R39, R40, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R40, R39, _d, CTRL_WR(0, 4)
        S_FADD_R        R39, R39, R40, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    ; delta = beta_sig * (v - g * dot_sk) (wait bar 3+4+5 = mask 56!)
    S_FMUL_R            R39, R39, R36, CTRL_WAIT(56, 4)
    S_FSUB_R            R39, R38, R39, CTRL_ALU(4)
    S_FMUL_R            R39, R39, R37, CTRL_ALU(4)      ; R39 = delta

    ; S_new[0..3] = g * S[0..3] + k[0..3] * delta; dot_sq = sum(S_new * q) (wait bar 2 = mask 4!)
    S_FMUL_R            R32, R32, R36, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R36, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R36, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R36, CTRL_ALU(4)
    S_FFMA_R            R32, R24, R39, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R25, R39, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R26, R39, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R27, R39, R35, CTRL_ALU(4)

    S_FMUL_R            R40, R28, R32, CTRL_WAIT(4, 1)
    S_FMUL_R            R41, R29, R33, CTRL_ALU(4)
    S_FFMA_R            R40, R30, R34, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R31, R35, R41, CTRL_ALU(4)
    S_FADD_R            R40, R40, R41, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R41, R40, _d, CTRL_WR(0, 4)
        S_FADD_R        R40, R40, R41, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FMUL_I            R40, R40, F32_INV_SQRT128, CTRL_ALU(6)
    S_STG_E             R16, 0, R40, CTRL_RD(0, 2), PRED_P5
    S_IADD3_I           R21, R21, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R21, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R16, R19, 512, R16, CTRL_WAIT(1, 4)
    S_BRA               .d128_lp, PRED_P1, CTRL_ALU(5)

    ; Write updated state S[0..3] back to VRAM ONCE!
    S_STG_E_128         R14, 0, R32, CTRL_ALU(6)
    FINISH

; ============================================================================
; 14. k_rmsnorm_swiglu_heads
;     Fused per-128-element head RMSNorm + SiLU(sz) gate multiplication!
;     grid = (hvalue, T, 1), block = 128, regs = 32, shmem = 0x400
;     c0[0x160] u64 sout_va        ([T, valuewidth] f32)
;     c0[0x168] u64 w_va           ([128] f32)
;     c0[0x170] u64 sz_va          ([T, valuewidth] f32)
;     c0[0x178] u64 snorm_va       ([T, valuewidth] f32)
;     c0[0x180] u32 valuewidth
;     c0[0x184] f32 eps
; ============================================================================
KERNEL k_rmsnorm_swiglu_heads
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; head (0..hvalue-1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b (0..T-1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; sout_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; sz_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; snorm_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; valuewidth
    S_MOV_C0            R13, 0x184, CTRL_ALU(4)         ; eps

    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(7, 6) ; h*128 + tid
    S_IMAD_R            R14, R2, R12, R14, CTRL_ALU(6)    ; b*vw + h*128 + tid
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R0,  4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)

    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)       ; sout
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 1)       ; norm w
    S_LDG_E             R18, R8, 0, CTRL_WR(2, 1)       ; z

    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(6)         ; warp
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)

    ; Start SiLU(z) while waiting sout (bar 2)
    S_FMUL_I            R21, R18, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(3, 1)

    ; RMSNorm over 128 elements (wait bar 0 = sout)
    S_FMUL_R            R22, R16, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R23, R22, _d, CTRL_WR(4, 4)
        S_FADD_R        R22, R22, R23, CTRL_WAIT(16, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R20, 0, R22, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R22 (3.7)
    S_LDS_128           R24, RZ, 0, CTRL_WR(4, 4)
    S_FADD_R            R22, R24, R25, CTRL_WAIT(16, 1)
    S_FADD_R            R23, R26, R27, CTRL_ALU(4)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    ; inv_rms = rsqrt(ss * (1/128) + eps)  [1/128 = 0x3c000000]
    S_FFMA_I            R22, R22, 0x3c000000, R13, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R22, R22, CTRL_WR(4, 1)

    ; Finish SiLU(z) = z / (1 + exp(-z)) (wait bar 3)
    S_FADD_I            R21, R21, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(3, 4)
    S_FMUL_R            R18, R18, R21, CTRL_WAIT(8, 4)  ; silu(z)

    ; out = sout * inv_rms * w * silu(z) (wait bar 1+4 = mask 18)
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(18, 4)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(6)
    S_STG_E             R10, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; 15. k_qk_norm_rope_kv
;     Fused Q-head RMSNorm + partial RoPE -> sq, K-head RMSNorm + partial RoPE
;     -> k_cache[pos+b], and V-head copy -> v_cache[pos+b]!
;     Reads start_pos from [state_va + 4] (zero decode QMD patching!).
;     grid = (nhead + 2 * nkv, T, 1), block = 128, regs = 40, shmem = 0x400
;     c0[0x160] u64 sqkv_va        ([T, 2*qwidth] interleaved Q+gate)
;     c0[0x168] u64 sk_in_va       ([T, kvwidth] raw K)
;     c0[0x170] u64 sv_in_va       ([T, kvwidth] raw V)
;     c0[0x178] u64 sq_out_va      ([T, qwidth] rotated Q)
;     c0[0x180] u64 k_cache_va     ([max_seq, kvwidth] f32)
;     c0[0x188] u64 v_cache_va     ([max_seq, kvwidth] f32)
;     c0[0x190] u64 qn_va          ([hdim] f32)
;     c0[0x198] u64 kn_va          ([hdim] f32)
;     c0[0x1a0] u64 rope_va        ([T, rope_dim] cos[half] then sin[half])
;     c0[0x1a8] u64 state_va       ([+4] = u32 start_pos)
;     c0[0x1b0] u32 nhead
;     c0[0x1b4] u32 nkv
;     c0[0x1b8] u32 hdim           (128 or 256)
;     c0[0x1bc] u32 rope_dim       (even, <= hdim)
;     c0[0x1c0] f32 eps
;     c0[0x1c4] f32 inv_hdim       (1.0 / hdim)
; ============================================================================
%macro QK_NORM_ROPE_KV 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; head slot
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b (0..T-1)
    S_MOV_C0            R4,  0x1a8, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R5,  0x1ac, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1b0, CTRL_ALU(1)         ; nhead
    S_MOV_C0            R11, 0x1b4, CTRL_ALU(1)         ; nkv
    S_MOV_C0            R12, 0x1b8, CTRL_ALU(1)         ; hdim (128 or 256)
    S_MOV_C0            R13, 0x1bc, CTRL_ALU(1)         ; rope_dim
    S_MOV_C0            R14, 0x1c0, CTRL_ALU(1)         ; eps
    S_MOV_C0            R15, 0x1c4, CTRL_ALU(4)         ; inv_hdim

    S_LDG_E             R3, R4, 4, CTRL_WR_RD_WAIT(3, 5, 0, 1) ; start_pos (bar 3, rd=bar 5)

    ; P4 = (hdim == 256)
    S_ISETP_U32_I       CMP_EQ, P4, R12, 256, CTRL_ALU(1)
    S_IADD3_R           R16, R10, R11, RZ, CTRL_WAIT(39, 6) ; wait bars 0,1,2 + rd bar 5 before overwriting R4:R5!
    S_IMAD_R            R17, R11, R12, RZ, CTRL_ALU(1)  ; kvwidth = nkv * hdim
    S_ISETP_U32_R       CMP_GE, P0, R1, R16, CTRL_YLD(13)
    S_BRA               .qkr_v_copy, PRED_P0, CTRL_ALU(5)

    ; --- Q or K head: determine pointers (Q: cta < nhead, K: cta >= nhead) ---
    S_ISETP_U32_R       CMP_LT, P3, R1, R10, CTRL_YLD(13) ; P3 = is_Q
    S_BRA               .qkr_is_k, PRED_NP3, CTRL_ALU(5)

    ; Q head: in = sqkv_va + (b*2*qwidth + h*2*hdim)*4; out = sq_out_va + (b*qwidth + h*hdim)*4; w = qn_va
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; sqkv_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)          ; sq_out_va
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)          ; qn_va
    S_MOV_C0            R9, 0x194, CTRL_ALU(4)
    S_IMAD_R            R18, R10, R12, RZ, CTRL_ALU(6)  ; qwidth = nhead * hdim
    S_IMAD_R            R19, R2, R18, RZ, CTRL_ALU(6)   ; b * qwidth
    S_IMAD_R            R19, R1, R12, R19, CTRL_ALU(6)  ; b*qwidth + h*hdim
    S_SHL_I             R20, R19, 1, CTRL_ALU(6)        ; 2 * (b*qwidth + h*hdim)
    S_IMAD_WIDE_U32_I   R4, R20, 4, R4, CTRL_ALU(1)     ; in_head_ptr
    S_IMAD_WIDE_U32_I   R6, R19, 4, R6, CTRL_ALU(2)     ; out_head_ptr
    S_BRA               .qkr_norm_rope, PRED_PT, CTRL_ALU(5)

.qkr_is_k:
    ; K head: kh = cta - nhead; in = sk_in + (b*kvwidth + kh*hdim)*4; out = k_cache + ((start_pos+b)*kvwidth + kh*hdim)*4
    S_ISUB_R            R18, R1, R10, CTRL_ALU(6)       ; kh
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)          ; sk_in_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)          ; k_cache_va
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)          ; kn_va
    S_MOV_C0            R9, 0x19c, CTRL_ALU(4)
    S_IMAD_R            R19, R2, R17, RZ, CTRL_ALU(6)   ; b * kvwidth
    S_IMAD_R            R19, R18, R12, R19, CTRL_ALU(6) ; + kh * hdim
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(1)     ; in_head_ptr
    S_IADD3_R           R20, R3, R2, RZ, CTRL_WAIT(8, 6) ; start_pos + b (wait bar 3)
    S_IMAD_R            R20, R20, R17, RZ, CTRL_ALU(6)  ; (start_pos+b)*kvwidth
    S_IMAD_R            R20, R18, R12, R20, CTRL_ALU(6) ; + kh * hdim
    S_IMAD_WIDE_U32_I   R6, R20, %2, R6, CTRL_ALU(2)     ; out_head_ptr

.qkr_norm_rope:
    ; Load elem tid (and tid+128 if hdim==256) from in_head_ptr & norm_w
    S_IMAD_WIDE_U32_I   R22, R0, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R0, 4, R8, CTRL_ALU(6)
    S_LDG_E             R26, R22, 0,   CTRL_WR(0, 1)    ; x_lo
    S_LDG_E             R27, R22, 512, CTRL_WR(0, 1), PRED_P4 ; x_hi
    S_LDG_E             R28, R24, 0,   CTRL_WR(1, 1)    ; w_lo
    S_LDG_E             R29, R24, 512, CTRL_WR(1, 1), PRED_P4 ; w_hi

    ; ss = x_lo^2 (+ x_hi^2 if P4)
    S_FMUL_R            R30, R26, R26, CTRL_WAIT(1, 4)
    S_FFMA_R            R30, R27, R27, R30, CTRL_ALU(4), PRED_P4

    ; 4-warp CTA reduction
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R31, R30, _d, CTRL_WR(2, 4)
        S_FADD_R        R30, R30, R31, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_YLD(13)
    S_SHL_I             R20, R20, 2, CTRL_ALU(6)
    S_STS               R20, 0, R30, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R20/R30 (3.7)
    S_LDS_128           R32, RZ, 0, CTRL_WR(2, 4)
    S_FADD_R            R30, R32, R33, CTRL_WAIT(4, 1)
    S_FADD_R            R31, R34, R35, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R30, R15, R14, CTRL_ALU(6) ; ss * inv_hdim + eps
    S_MUFU              MUFU_RSQ, R30, R30, CTRL_WR(2, 4)

    ; Normalize x_lo & x_hi (wait bar 1+2 = mask 6)
    S_FMUL_R            R26, R26, R30, CTRL_WAIT(6, 1)
    S_FMUL_R            R27, R27, R30, CTRL_ALU(4), PRED_P4
    S_FMUL_R            R26, R26, R28, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R29, CTRL_ALU(4), PRED_P4

    ; Publish normalized head to smem[0..hdim*4-1] for general split-half RoPE!
    S_BAR_SYNC          CTRL_ALU(6)                     ; ensure all LDS_128 done before overwrite
    S_SHL_I             R20, R0, 2, CTRL_ALU(6)         ; tid * 4
    S_STS               R20, 0,   R26, CTRL_ALU(1)
    S_STS               R20, 512, R27, CTRL_ALU(4), PRED_P4
    S_BAR_SYNC          CTRL_ALU(6)

    ; Partial split-half RoPE: half = rope_dim >> 1
    S_SHF_R_U32_I       R21, R13, 1, CTRL_ALU(6)        ; half
    S_ISETP_U32_R       CMP_LT, P0, R0, R21, CTRL_YLD(13)
    S_BRA               .qkr_tail, PRED_NP0, CTRL_ALU(5)

    ; Rotate pair (tid, tid + half)
    S_IADD3_R           R22, R0, R21, RZ, CTRL_ALU(6)   ; tid + half
    S_SHL_I             R23, R22, 2, CTRL_ALU(6)        ; (tid+half)*4
    S_LDS               R28, R23, 0, CTRL_WR(0, 1)      ; v1 = smem[tid+half] (v0 is R26!)
    S_MOV_C0            R24, 0x1a0, CTRL_ALU(1)         ; rope_va
    S_MOV_C0            R25, 0x1a4, CTRL_ALU(1)
    S_IMAD_R            R31, R2, R13, R0, CTRL_ALU(6)   ; b*rope_dim + tid
    S_IMAD_WIDE_U32_I   R24, R31, 4, R24, CTRL_ALU(6)   ; &cos[b, tid]
    S_IMAD_WIDE_U32_I   R32, R21, 4, R24, CTRL_ALU(6)   ; &sin[b, tid]
    S_LDG_E             R29, R24, 0, CTRL_WR(1, 1)      ; cos
    S_LDG_E             R30, R32, 0, CTRL_WR(1, 4)      ; sin

    S_FMUL_R            R34, R28, R30, CTRL_WAIT(3, 1)  ; v1 * sin
    S_FMUL_R            R35, R26, R29, CTRL_ALU(1)      ; v0 * cos
    S_FMUL_R            R31, R28, R29, CTRL_ALU(4)      ; v1 * cos
    S_FSUB_R            R35, R35, R34, CTRL_ALU(1)      ; rot0 = v0*cos - v1*sin
    S_FFMA_R            R31, R26, R30, R31, CTRL_ALU(4) ; rot1 = v0*sin + v1*cos

%if %2 == 2
    S_BRA               .qkr_half_rot, PRED_NP3, CTRL_ALU(5)
%endif
    S_IMAD_WIDE_U32_I   R24, R0,  4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R22, 4, R6, CTRL_ALU(6)
    S_STG_E             R24, 0, R35, CTRL_RD(RB120(5), 1)
    S_STG_E             R32, 0, R31, CTRL_RD(RB120(5), 6)

.qkr_tail:
%if %2 == 2
    S_BRA               .qkr_half_tail, PRED_NP3, CTRL_WAIT(WB120(32), 5) ; SM120: STG read R24/R32 (3.7)
%endif
    ; Store unrotated tail elements: tid >= rope_dim, and (if hdim==256) tid+128 >= rope_dim!
    S_ISETP_U32_R       CMP_GE, P0, R0, R13, CTRL_WAIT(WB120(32), 1)
    S_IADD3_I           R22, R0, 128, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P1, R22, R13, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R0, 4, R6, CTRL_ALU(6)
    S_STG_E             R24, 0,   R26, CTRL_ALU(1), PRED_P0
    S_BRA               .qkr_done, PRED_NP4, CTRL_ALU(5)
    S_STG_E             R24, 512, R27, CTRL_ALU(6), PRED_P1
.qkr_done:
    FINISH

%if %2 == 2
.qkr_half_rot:
    S_F32_TO_F16_PACK   R34, R31, R35, CTRL_WR(0, 1)
    S_IMAD_WIDE_U32_I   R24, R0, 2, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R22, 2, R6, CTRL_ALU(6)
    S_SHF_R_U32_I       R35, R34, 16, CTRL_WAIT(1, 6)
    S_STG_E_U16         R24, 0, R34, CTRL_RD(5, 1)
    S_STG_E_U16         R36, 0, R35, CTRL_RD(5, 6)
.qkr_half_tail:
    S_ISETP_U32_R       CMP_GE, P0, R0, R13, CTRL_WAIT(32, 1)
    S_IADD3_I           R22, R0, 128, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P1, R22, R13, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R0, 2, R6, CTRL_ALU(6)
    S_F32_TO_F16_PACK   R32, R27, R26, CTRL_WR(0, 6)
    S_SHF_R_U32_I       R33, R32, 16, CTRL_WAIT(1, 6)
    S_STG_E_U16         R24, 0, R32, CTRL_ALU(1), PRED_P0
    S_BRA               .qkr_done, PRED_NP4, CTRL_ALU(5)
    S_STG_E_U16         R24, 256, R33, CTRL_ALU(6), PRED_P1
    FINISH
%endif
.qkr_v_copy:
    ; V head copy: vh = cta - (nhead + nkv)
    S_ISUB_R            R18, R1, R16, CTRL_ALU(6)       ; vh
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)          ; sv_in_va
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)          ; v_cache_va
    S_MOV_C0            R7, 0x18c, CTRL_ALU(4)
    S_IMAD_R            R19, R2, R17, RZ, CTRL_ALU(6)
    S_IMAD_R            R19, R18, R12, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(1)
    S_IADD3_R           R20, R3, R2, RZ, CTRL_WAIT(8, 6) ; start_pos + b (wait bar 3)
    S_IMAD_R            R20, R20, R17, RZ, CTRL_ALU(6)
    S_IMAD_R            R20, R18, R12, R20, CTRL_ALU(6)
    S_IADD3_R           R20, R20, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R20, %2, R6, CTRL_ALU(6)
    S_LDG_E             R26, R4, 0,   CTRL_WR(0, 1)
    S_LDG_E             R27, R4, 512, CTRL_WR(1, 4), PRED_P4
%if %2 == 2
    S_F32_TO_F16_PACK   R32, R27, R26, CTRL_WR_WAIT(0, 3, 6)
    S_SHF_R_U32_I       R33, R32, 16, CTRL_WAIT(1, 6)
    S_STG_E_U16         R6, 0, R32, CTRL_ALU(1)
    S_STG_E_U16         R6, 256, R33, CTRL_ALU(6), PRED_P4
%else
    S_STG_E             R6, 0,   R26, CTRL_WAIT(1, 1)
    S_STG_E             R6, 512, R27, CTRL_WAIT(2, 6), PRED_P4
%endif
    FINISH
%endmacro
QK_NORM_ROPE_KV k_qk_norm_rope_kv, 4
QK_NORM_ROPE_KV k_qk_norm_rope_kv_half, 2

; ============================================================================
; 16. k_attn_gate_128 & k_attn_gate_256
;     4-Warp FlashDecoding over persistent K/V cache + exact SMEM online softmax
;     merge + fused interleaved sigmoid(gate) output multiplication!
;     Reads start_pos from [state_va + 4] (zero decode QMD patching!).
;     grid = (nhead, T, 1), block = 128, regs = 48, shmem = 0x1400
;     c0[0x160] u64 sq_va          ([T, qwidth] rotated Q)
;     c0[0x168] u64 k_cache_va     ([max_seq, kvwidth] f32)
;     c0[0x170] u64 v_cache_va     ([max_seq, kvwidth] f32)
;     c0[0x178] u64 sqkv_va        ([T, 2*qwidth] interleaved Q+gate)
;     c0[0x180] u64 out_va         ([T, qwidth] gated attn out)
;     c0[0x188] u64 state_va       ([+4] = u32 start_pos)
;     c0[0x190] u32 nhead
;     c0[0x194] u32 nkv
;     c0[0x198] u32 gqa_shift      (log2(nhead / nkv))
;     c0[0x19c] f32 scale          (1.0 / sqrt(hdim))
; ============================================================================
%macro KV_LOAD4 5
%if %5 == 4
    S_LDG_E_128         %1, %2, %3, %4
%else
    S_LDG_E_64          %1, %2, (%3 / 2), %4
%endif
%endmacro

; Expand four contiguous half values in place. Process the high word first.
%macro KV_EXPAND4 2
    S_F16_TO_F32_H1     (%1+3), (%1+1), CTRL_WAIT(%2, 1)
    S_F16_TO_F32_H0     (%1+2), (%1+1), CTRL_ALU(1)
    S_F16_TO_F32_H1     (%1+1), %1, CTRL_ALU(1)
    S_F16_TO_F32_H0     %1, %1, CTRL_ALU(6)
%endmacro

%macro ATTN_GATE_DECODE 3-4 0
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)   ; q_h
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4,  0x188, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R5,  0x18c, CTRL_ALU(1)
%if %4
    ; Capture the stripe index before the KV pipeline reuses its scoreboards.
    S_S2R R48, SR_CTAID_Z, CTRL_WR(5, 4)
    S_NOP CTRL_WAIT(32, 6)
%endif
    S_MOV_C0            R10, 0x194, CTRL_ALU(1)         ; nkv
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)         ; scale
    S_MOV_I             R12, F32_NEG_BIG, CTRL_ALU(1)   ; m_w
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(1)      ; l_w
    S_MOV_I             R15, 1, CTRL_ALU(1)
    %assign _oi 40
    %rep (%2 / 32)
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    S_LDG_E             R9, R4, 4, CTRL_WR_RD_WAIT(3, 5, 0, 1) ; start_pos (bar 3, rd=bar 5)

    S_SHF_R_U32_I       R1, R0, 5, CTRL_WAIT(7, 1)      ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)

    ; Load Q[b, q_h, lane*4 .. +3] (and +128 if hdim=256) into R32..R39
    ; Wait rd bar 5 (mask=32) before overwriting R4:R5!
    S_MOV_C0            R4,  0x160, CTRL_WAIT(32, 1)    ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(6)         ; nhead
    S_IMAD_R            R16, R3, R14, R2, CTRL_ALU(6)   ; b*nhead + q_h
    S_IMAD_I            R16, R16, %2, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R0, 4, R16, CTRL_ALU(6)    ; + lane*4
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R32, R4, 0, CTRL_WR(4, 1)
%if %2 == 256
    S_LDG_E_128         R36, R4, 512, CTRL_WR(4, 1)
%endif

    ; Compute kv_head = q_h >> gqa_shift (shift by 1 in loop or directly? gqa_shift is 0..5!)
    S_MOV_C0            R17, 0x198, CTRL_ALU(6)         ; gqa_shift
    S_MOV_R             R18, R2, CTRL_ALU(1)            ; kh = q_h
%%sh_lp:
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_YLD(13)
    S_BRA               %%sh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R18, R18, 1, CTRL_ALU(1)
    S_IADD3_I           R17, R17, -1, RZ, CTRL_ALU(6)
    S_BRA               %%sh_lp, PRED_PT, CTRL_ALU(5)
%%sh_done:

    ; max_t = start_pos + b (wait bar 3 = mask 8)
    S_IADD3_R           R9, R9, R3, RZ, CTRL_WAIT(8, 6)
    ; kv_tok_bytes = nkv * hdim * 4, kv_step_bytes = 4 * kv_tok_bytes
    S_IMAD_I            R10, R10, (%2 * %3), RZ, CTRL_ALU(6)
    S_SHL_I             R14, R10, 2, CTRL_ALU(1)

    ; Wait Q load (bar 4 = mask 16) before any branch so bar 4 is clean for %%merge!
    S_NOP               CTRL_WAIT(16, 1)
    ; t = warp (0..3); if t > max_t, warp skips directly to SMEM publish!
%if %4
    S_NOP CTRL_WAIT(32, 6)
    S_IMAD_I R8, R48, 4, R1, CTRL_ALU(8)
    S_SHL_I R14, R10, 5, CTRL_ALU(4)
%else
    S_MOV_R             R8, R1, CTRL_ALU(PAD120(4, 1))
%endif
    S_ISETP_U32_R       CMP_GT, P0, R8, R9, CTRL_YLD(13)
    S_BRA               %%merge, PRED_P0, CTRL_ALU(5)

    ; k_ptr = k_cache + warp*kv_tok_bytes + (kh*hdim + lane*4)*4
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_IMAD_I            R18, R18, %2, RZ, CTRL_ALU(6)
    S_IMAD_I            R18, R0, 4, R18, CTRL_ALU(6)
    S_SHL_I             R18, R18, (%3 / 2), CTRL_ALU(6)
    S_IMAD_R            R18, R8, R10, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R18, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R18, 1, R6, CTRL_ALU(6)

%%kv_lp:
    KV_LOAD4            R16, R4, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), %3
%if %2 == 256
    KV_LOAD4            R20, R4, 512, CTRL_WR_RD_WAIT(1, 0, 0, 1), %3
%endif
    ; Prefetch V[t] right away on bar 2 (overlapped with K dot + softmax!)
    KV_LOAD4            R24, R6, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1), %3
%if %2 == 256
    KV_LOAD4            R28, R6, 512, CTRL_WR_RD_WAIT(2, 0, 0, 2), %3
%endif
    S_IMAD_WIDE_U32_R   R4, R15, R14, R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_R   R6, R15, R14, R6, CTRL_ALU(1)
    S_IADD3_I           R8, R8, (4+28*%4), RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)

%if %3 == 2
    KV_EXPAND4 R16, 2
%if %2 == 256
    KV_EXPAND4 R20, 0
%endif
    KV_EXPAND4 R24, 4
%if %2 == 256
    KV_EXPAND4 R28, 0
%endif
%endif
    ; Wait bar 1 (mask=2, K[t]): compute dot(Q, K)
    S_FMUL_R            R16, R16, R32, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R33, CTRL_ALU(4)
    S_FFMA_R            R16, R18, R34, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R19, R35, R17, CTRL_ALU(4)
%if %2 == 256
    S_FFMA_R            R16, R20, R36, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R21, R37, R17, CTRL_ALU(4)
    S_FFMA_R            R16, R22, R38, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R23, R39, R17, CTRL_ALU(4)
%endif
    S_FADD_R            R16, R16, R17, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R17, R16, _d, CTRL_WR(3, 4)
        S_FADD_R        R16, R16, R17, CTRL_WAIT(8, 6)
        %assign _d (_d >> 1)
    %endrep

    ; Online softmax update (R16 = score = dot * scale)
    S_FMUL_R            R16, R16, R11, CTRL_ALU(6)
    S_FMAX_R            R17, R12, R16, CTRL_ALU(6)      ; new_m (FMNMX->FADD >= 5c on SM86!)
    S_FSUB_R            R18, R12, R17, CTRL_ALU(1)      ; m_w - new_m
    S_FSUB_R            R19, R16, R17, CTRL_ALU(4)      ; score - new_m
    S_FMUL_I            R18, R18, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(3, 1) ; alpha (bar 3)
    S_MUFU              MUFU_EX2, R19, R19, CTRL_WR(4, 4) ; p     (bar 4)
    S_MOV_R             R12, R17, CTRL_ALU(1)           ; m_w = new_m

    ; Wait bar 2 (V) + bar 3 (alpha) + bar 4 (p) -> mask 28!
    S_FFMA_R            R13, R13, R18, R19, CTRL_WAIT(28, 1) ; l_w = l_w*alpha + p
    S_FMUL_R            R40, R40, R18, CTRL_ALU(1)
    S_FMUL_R            R41, R41, R18, CTRL_ALU(1)
    S_FMUL_R            R42, R42, R18, CTRL_ALU(1)
    S_FMUL_R            R43, R43, R18, CTRL_ALU(4)
%if %2 == 256
    S_FMUL_R            R44, R44, R18, CTRL_ALU(1)
    S_FMUL_R            R45, R45, R18, CTRL_ALU(1)
    S_FMUL_R            R46, R46, R18, CTRL_ALU(1)
    S_FMUL_R            R47, R47, R18, CTRL_ALU(1)
%endif
    S_FFMA_R            R40, R24, R19, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R25, R19, R41, CTRL_ALU(1)
    S_FFMA_R            R42, R26, R19, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R27, R19, R43, CTRL_ALU(1)
%if %2 == 256
    S_FFMA_R            R44, R28, R19, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R29, R19, R45, CTRL_ALU(1)
    S_FFMA_R            R46, R30, R19, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R31, R19, R47, CTRL_ALU(4)
%else
    S_NOP               CTRL_ALU(4)
%endif
    S_BRA               %%kv_lp, PRED_P1, CTRL_ALU(5)

%%merge:
%if %4
    ; Each of 32 warps publishes its online numerator and normalizer.
    ; Support batch >= 1 via bh = b * nhead + q_h (R3 = b, R2 = q_h).
    S_MOV_C0 R14, 0x190, CTRL_ALU(6)
    S_IMAD_R R2, R3, R14, R2, CTRL_ALU(6)
    S_IMAD_I R8, R48, 4, R1, CTRL_ALU(6)
    S_IMAD_I R8, R2, 32, R8, CTRL_ALU(6)
    S_MOV_C0 R4, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R5, 0x1a4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R4, R8, 1056, R4, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STG_E R4, 1024, R12, CTRL_RD(0, 1), PRED_P0
    S_STG_E R4, 1028, R13, CTRL_RD(0, 1), PRED_P0
    S_IMAD_WIDE_U32_I R4, R0, 16, R4, CTRL_WAIT(1, 6)
    S_STG_E_128 R4, 0, R40, CTRL_ALU(1)
    S_STG_E_128 R4, 512, R44, CTRL_ALU(4)
    FINISH
%else
    ; Publish m_w, l_w, and O_w[0..hdim-1] to SMEM
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R16, R1, 2, CTRL_ALU(1)         ; warp * 4
    S_SHL_I             R17, R1, 10, CTRL_ALU(1)        ; warp * 1024
    S_SHL_I             R18, R0, 4, CTRL_ALU(4)         ; lane * 16
    S_STS               R16, 0,  R12, CTRL_RD(RB120(5), 1), PRED_P0 ; smem[0 + w*4] = m_w
    S_STS               R16, 16, R13, CTRL_RD(RB120(5), 1), PRED_P0 ; smem[16 + w*4] = l_w
    S_IADD3_I           R17, R17, 0x100, R18, CTRL_ALU(6)
    S_STS_128           R17, 0,   R40, CTRL_RD(RB120(5), 1)
%if %2 == 256
    S_STS_128           R17, 512, R44, CTRL_RD(RB120(5), 4)
%else
    S_NOP               CTRL_ALU(4)
%endif
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R16/R17 (3.7)

    ; Exact 4-warp online softmax merge (all 128 threads cooperate on output elems!)
    S_LDS_128           R20, RZ, 0,  CTRL_WR(0, 1)      ; m0..m3
    S_LDS_128           R24, RZ, 16, CTRL_WR(1, 1)      ; l0..l3
    S_IMAD_I            R16, R1, 32, R0, CTRL_ALU(4)    ; tid = warp*32 + lane

    S_FMAX_R            R17, R20, R21, CTRL_WAIT(1, 1)
    S_FMAX_R            R18, R22, R23, CTRL_ALU(6)
    S_FMAX_R            R17, R17, R18, CTRL_ALU(6)      ; m_max (FMNMX->FADD >= 5c on SM86!)

    S_FSUB_R            R28, R20, R17, CTRL_ALU(1)
    S_FSUB_R            R29, R21, R17, CTRL_ALU(1)
    S_FSUB_R            R30, R22, R17, CTRL_ALU(1)
    S_FSUB_R            R31, R23, R17, CTRL_ALU(4)
    S_FMUL_I            R28, R28, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R29, R29, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R30, R30, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R31, R31, F32_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R29, R29, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(5, 4)

    ; Guard unused warps (l_w == 0) so c_w = 0 exactly (wait bars 1..5 = mask 62)
    S_FSETP_R           CMP_GT, P0, R24, RZ, CTRL_WAIT(62, 1)
    S_FSETP_R           CMP_GT, P1, R25, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P2, R26, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P3, R27, RZ, CTRL_YLD(13)
    S_FSEL_R            R28, R28, RZ, P0, CTRL_ALU(1)
    S_FSEL_R            R29, R29, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            R30, R30, RZ, P2, CTRL_ALU(1)
    S_FSEL_R            R31, R31, RZ, P3, CTRL_ALU(4)

    S_FMUL_R            R18, R24, R28, CTRL_ALU(1)
    S_FMUL_R            R19, R25, R29, CTRL_ALU(4)
    S_FFMA_R            R18, R26, R30, R18, CTRL_ALU(1)
    S_FFMA_R            R19, R27, R31, R19, CTRL_ALU(4)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)      ; l_tot
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(0, 4) ; inv_l (bar 0)

    ; Load gate_va & out_va while rcp finishes
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)          ; sqkv_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(4)         ; nhead

    S_IMAD_R            R19, R3, R14, R2, CTRL_ALU(6)   ; b*nhead + q_h
    S_IMAD_I            R20, R19, %2, R16, CTRL_ALU(1)  ; out_idx = (b*nhead+q_h)*hdim + tid
    S_IMAD_I            R21, R19, (2 * %2), R16, CTRL_ALU(6) ; gate base + tid
    S_IADD3_I           R21, R21, %2, RZ, CTRL_ALU(6)   ; + hdim (interleaved gate!)
    S_IMAD_WIDE_U32_I   R4, R21, 4, R4, CTRL_ALU(1)     ; gate_ptr
    S_IMAD_WIDE_U32_I   R6, R20, 4, R6, CTRL_ALU(6)     ; out_ptr

    ; Scale c0..c3 *= inv_l (wait bar 0)
    S_FMUL_R            R28, R28, R18, CTRL_WAIT(1, 1)
    S_FMUL_R            R29, R29, R18, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R18, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R18, CTRL_ALU(1)

    ; Elem 0..127 (tid): load O0..O3 from SMEM + gate from VRAM
    S_SHL_I             R17, R16, 2, CTRL_ALU(6)
    S_IADD3_I           R17, R17, 0x100, RZ, CTRL_ALU(6)
    S_LDS               R20, R17, 0x000, CTRL_WR(1, 1)
    S_LDS               R21, R17, 0x400, CTRL_WR(1, 1)
    S_LDS               R22, R17, 0x800, CTRL_WR(1, 1)
    S_LDS               R23, R17, 0xc00, CTRL_WR(1, 1)
    S_LDG_E             R24, R4,  0,     CTRL_WR(2, 1 + (%2 == 128))  ; gate_lo
%if %2 == 256
    S_LDG_E             R25, R4,  512,   CTRL_WR(3, 4)  ; gate_hi
%endif

    ; sigmoid(gate_lo) (wait bar 2)
    S_FMUL_I            R24, R24, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R24, R24, CTRL_WR(2, 1)

    ; out_lo = (O0*c0 + O1*c1 + O2*c2 + O3*c3) (wait bar 1)
    S_FMUL_R            R32, R20, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R33, R21, R29, CTRL_ALU(4)
    S_FFMA_R            R32, R22, R30, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R23, R31, R33, CTRL_ALU(4)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)

    S_FADD_I            R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R24, R24, CTRL_WR(2, 4)
    S_FMUL_R            R32, R32, R24, CTRL_WAIT(4, 6)
    S_STG_E             R6, 0, R32, CTRL_RD(RB120(4), 1)

%if %2 == 256
    ; Elem 128..255 (tid + 128)
    S_LDS               R20, R17, 0x200, CTRL_WR(1, 1)
    S_LDS               R21, R17, 0x600, CTRL_WR(1, 1)
    S_LDS               R22, R17, 0xa00, CTRL_WR(1, 1)
    S_LDS               R23, R17, 0xe00, CTRL_WR(1, 1)

    S_FMUL_I            R25, R25, F32_NEG_LOG2E, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(3, 1)

    S_FMUL_R            R32, R20, R28, CTRL_WAIT((2 | WB120(16)), 1) ; SM120: + STG read R32
    S_FMUL_R            R33, R21, R29, CTRL_ALU(4)
    S_FFMA_R            R32, R22, R30, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R23, R31, R33, CTRL_ALU(4)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)

    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(3, 4)
    S_FMUL_R            R32, R32, R25, CTRL_WAIT(8, 6)
    S_STG_E             R6, 512, R32, CTRL_ALU(6)
%endif
    FINISH
%endif
%endmacro

ATTN_GATE_DECODE k_attn_gate_128, 128, 4
ATTN_GATE_DECODE k_attn_gate_256, 256, 4
ATTN_GATE_DECODE k_attn_gate_128_half, 128, 2
ATTN_GATE_DECODE k_attn_gate_256_half, 256, 2
ATTN_GATE_DECODE k_attn_gate_256_stripes, 256, 2, 1

; ============================================================================
; 17. k_argmax_fast_p1 & k_argmax_fast_p2
;     Vectorized 256-thread argmax with exact lowest-index tie-breaking!
;     p1: grid = (128, 1, 1), block = 256, regs = 32, shmem = 0x400
;         c0[0x160] u64 logits_va, c0[0x168] u64 scratch_va (128x {f32,u32}), c0[0x170] u32 vocab
;     p2: grid = (1, 1, 1), block = 128, regs = 32, shmem = 0x400
;         c0[0x160] u64 scratch_va, c0[0x168] u64 out_id_va, c0[0x170] u32 count (128)
; ============================================================================
%macro ARGMAX_TIE_UPDATE 4
    ; Update best (%1=val, %2=id) with candidate (%3=val, %4=id), lowest ID wins ties!
    S_FSETP_R           CMP_GT, P0, %3, %1, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P1, %3, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, %4, %2, CTRL_YLD(13)
    S_SEL_R             %2, %4, %2, P2, CTRL_ALU(1), PRED_P1
    S_MOV_R             %2, %4, CTRL_ALU(1), PRED_P0
    S_MOV_R             %1, %3, CTRL_ALU(6), PRED_P0
%endmacro

KERNEL k_argmax_fast_p1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; logits_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; scratch_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; vocab
    S_MOV_I             R10, F32_NEG_INF, CTRL_ALU(1)   ; best_val
    S_MOV_I             R11, 0x7fffffff, CTRL_ALU(4)    ; best_id

    ; Global stride = 128 CTAs * 256 threads = 32768 elements!
    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; idx
.am1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R12, R8, CTRL_YLD(13)
    S_BRA               .am1_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R14, R12, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P1, R16, R10, CTRL_WAIT_YLD(1, 13)
    S_MOV_R             R10, R16, CTRL_ALU(1), PRED_P1
    S_MOV_R             R11, R12, CTRL_ALU(1), PRED_P1
    S_IADD3_I           R12, R12, 32768, RZ, CTRL_ALU(6)
    S_BRA               .am1_lp, PRED_PT, CTRL_ALU(5)

.am1_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R10, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R17, R11, _d, CTRL_WR(1, 4)
        S_NOP           CTRL_WAIT(3, 1)
        ARGMAX_TIE_UPDATE R10, R11, R16, R17
        %assign _d (_d >> 1)
    %endrep

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)          ; warp (0..7)
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 3, CTRL_ALU(6)         ; warp * 8
    S_STS_64            R14, 0, R10, CTRL_RD(RB120(2), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)          ; SM120: STS read R10/R11/R14 (3.7)

    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    ; Warp 0 lanes 0..7 load all 8 warp winners -> 3 butterfly shuffles!
    S_ISETP_U32_I       CMP_LT, P0, R2, 8, CTRL_YLD(13)
    S_SHL_I             R14, R2, 3, CTRL_ALU(6)
    S_MOV_I             R10, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R11, 0x7fffffff, CTRL_ALU(1)
    S_LDS_64            R10, R14, 0, CTRL_WR(0, 4), PRED_P0
    S_NOP               CTRL_WAIT(1, 1)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY     R16, R10, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R17, R11, _d, CTRL_WR(1, 4)
        S_NOP           CTRL_WAIT(3, 1)
        ARGMAX_TIE_UPDATE R10, R11, R16, R17
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R1, 8, R6, CTRL_ALU(6)
    S_STG_E_64          R6, 0, R10, CTRL_ALU(6)
    FINISH

KERNEL k_argmax_fast_p2
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)     ; 0..127
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; scratch_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; out_id_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(4)          ; count (128)

    S_MOV_I             R10, F32_NEG_INF, CTRL_WAIT(1, 1)
    S_MOV_I             R11, 0x7fffffff, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R0, R8, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R4, R0, 8, R4, CTRL_ALU(6)
    S_LDG_E_64          R10, R4, 0, CTRL_WR(0, 4), PRED_P0
    S_NOP               CTRL_WAIT(1, 1)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R10, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R17, R11, _d, CTRL_WR(1, 4)
        S_NOP           CTRL_WAIT(3, 1)
        ARGMAX_TIE_UPDATE R10, R11, R16, R17
        %assign _d (_d >> 1)
    %endrep

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)          ; warp (0..3)
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 3, CTRL_ALU(6)
    S_STS_64            R14, 0, R10, CTRL_RD(RB120(2), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)          ; SM120: STS read R10/R11/R14 (3.7)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS_64            R10, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_64            R12, RZ, 8,  CTRL_WR(1, 1)
    S_LDS_64            R14, RZ, 16, CTRL_WR(2, 1)
    S_LDS_64            R16, RZ, 24, CTRL_WR(3, 4)
    S_NOP               CTRL_WAIT(15, 1)
    ARGMAX_TIE_UPDATE   R10, R11, R12, R13
    ARGMAX_TIE_UPDATE   R10, R11, R14, R15
    ARGMAX_TIE_UPDATE   R10, R11, R16, R17
    S_STG_E             R6, 0, R11, CTRL_ALU(6)
    FINISH

; ============================================================================
; 18. k_vec_add_128
;     Vectorized LDG.E.128 / STG.E.128 residual add: dst[i] = a[i] + b[i].
;     grid = ((total_elems + 511) / 512, 1, 1), block = 128, regs = 24, shmem = 0x400
;     c0[0x160] u64 a_va, c0[0x168] u64 b_va, c0[0x170] u64 dst_va, c0[0x178] u32 total_elems (mult of 4)
; ============================================================================
KERNEL k_vec_add_128
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)

    S_IMAD_I            R2, R1, 128, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R2, R2, 2, CTRL_ALU(6)          ; elem = (cta*128 + tid) * 4
    S_ISETP_U32_R       CMP_GE, P0, R2, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R2, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R12, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R16, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R16, CTRL_WAIT(3, 1)
    S_FADD_R            R13, R13, R17, CTRL_ALU(1)
    S_FADD_R            R14, R14, R18, CTRL_ALU(1)
    S_FADD_R            R15, R15, R19, CTRL_ALU(4)
    S_STG_E_128         R8, 0, R12, CTRL_ALU(6)
    FINISH

; ============================================================================
; 19. k_moe_router_topk_256
;     Fast 256-Thread (8-Warp) Parallel MoE Softmax + Exact Lowest-ID Top-K!
;     Handles any experts <= 256 and topk <= 32 in ~1.5 us (6x faster than 32t).
;     grid = (batch, 1, 1), block = 256, regs = 32, shmem = 0x400
;     c0[0x160] u64 logits_va      ([batch, experts] f32)
;     c0[0x168] u64 ids_va         ([batch, topk] u32)
;     c0[0x170] u64 prob_va        ([batch, topk] f32)
;     c0[0x178] u32 experts        (<= 256)
;     c0[0x17c] u32 topk           (<= 32)
;     c0[0x180] f32 expert_scale
; ============================================================================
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

    ; Count the zero bits below the first winning lane in the ballot.
    S_FSETP_R CMP_EQ, P0, R13, R17, CTRL_YLD(13)
    S_VOTE_ANY R20, P2, P0, CTRL_YLD(13)
    S_IADD3_I R18, R20, -1, RZ, CTRL_ALU(6)
    S_LOP3_R R18, R20, R18, 0x0c, CTRL_ALU(6)
    S_POPC R18, R18, CTRL_WR(1, 4)
    S_IMAD_I R18, R3, 32, R18, CTRL_WAIT(2, 6)

    ; 3. Lane 0 of each warp writes (w_val, w_id) to smem[warp*8 + 0/4]
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R20, R3, 3, CTRL_ALU(6)
    S_STS               R20, 0, R17, CTRL_RD(RB120(3), 1), PRED_P0
    S_STS               R20, 4, R18, CTRL_RD(RB120(3), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)          ; SM120: STS read R17/R18/R20 (3.7)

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
    S_STS               R21, 64,  R18, CTRL_RD(RB120(3), 1), PRED_P0 ; smem[64 + r*4] = win_id
    S_STS               R21, 192, R20, CTRL_RD(RB120(3), 1), PRED_P0 ; smem[192 + r*4] = p
    S_STS               RZ,  320, R18, CTRL_RD(RB120(3), 4), PRED_P0 ; smem[320] = broadcast win_id

.rt_bcast:
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)          ; SM120: STS read R18/R20/R21 (3.7)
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

