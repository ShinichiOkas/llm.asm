; ============================================================================
; kernels_gqa_hmma_sm70.asm - Hand-Assembled Volta SM70 (GV100) Tensor Core
;                             HMMA.884.F32.F32 FlashAttention-2 for Causal GQA!
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; Architecture (Volta SM70 8x32 quadpair panel layout, direct row-major V):
;   - Tile: Br = 16 Q-tokens, Bc = 32 KV-tokens, D = 128
;   - CTA:  64 threads = 2 warps (2 GQA Q-heads sharing 1 KV-head -> 2x KV reuse)
;   - Regs: 128 (max GP reg = R123, safely below 128 - 3 = 125 Volta ITS limit)
;   - SMEM: 16 KB (0x4000 -> 4 CTAs/SM @ uniform 64KB carveout):
;       0x0000..0x0FFF: smem_Q0[16, 128] f16 (XOR-swizzled, 0 bank conflicts)
;       0x1000..0x1FFF: smem_Q1[16, 128] f16 (XOR-swizzled, 0 bank conflicts)
;       0x2000..0x3FFF: smem_K[32, 128]  f16 during Q@K^T (XOR-swizzled)
;                       reused as smem_P0[16,32] (0x2000) + smem_P1[16,32] (0x2400)
;                       during P@V (0 bank conflicts!)
;   - V[32, 128] loaded directly from L1/L2 via 100%-coalesced 64B-sector LDG.E.64
;     into HMMA.884.F32.F32.ROW.ROW (zero SMEM staging, zero V transpose!)
;   - O[16, 128] lives 100% in FP32 registers R60..R123 (8 panels of 8x32)
;   - Online softmax across all 32 cols uses only 3 SHFL.BFLY (^2, ^4, ^8), 0 SMEM
;   - cbuf0 ABI: identical to k_causal_gqa_batch_f16_outf16!
; ============================================================================

%define F32_NEG_1E20    0xe0ad78ec  ; -1.0e20f
%define F32_NEG_150     0xc3160000  ; -150.0f (exp2(-150) == exact 0.0f in FP32)

global k_causal_gqa_hmma_batch_f16_outf16

; Helper: 4-step HMMA.884.F32.F32.ROW.COL (8x32 panel, 4 quadpairs side-by-side)
%macro GQA_HMMA_RC4 5
    ; args: acc_base, a2, b2, first_ctrl, last_ctrl
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Helper: 4-step HMMA.884.F32.F32.ROW.ROW (8x32 panel, direct row-major V!)
%macro GQA_HMMA_RR4 5
    ; args: acc_base, a2, b2, first_ctrl, last_ctrl
    S_HMMA_884_F32_RR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Helper: online softmax for one row across 32 columns (4 local regs -> 8 lanes via ^2,^4,^8)
; args: r0, r1, r4, r5 (score regs -> prob regs), m_reg, l_reg, o_off (0 or 2 or 8 or 10)
; Clobbers R0..R7.
%macro GQA_SOFTMAX_ROW 7
    ; 1. Local max of 4 scores -> R0
    S_FMAX_R            R0, %1, %2, CTRL_ALU(1)
    S_FMAX_R            R1, %3, %4, CTRL_ALU(6)
    S_FMAX_R            R0, R0, R1, CTRL_ALU(6)
    ; 2. 8-lane row-max across bits 1,2,3 (^2, ^4, ^8)
    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 4, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 8, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    ; 3. m_new = fmax(m_old, row_max) -> R0; alpha = exp2(max((m_old-m_new)*log2e, -150)) -> R2
    S_FMAX_R            R0, R0, %5, CTRL_ALU(6)             ; m_new
    S_FSUB_R            R2, %5, R0, CTRL_ALU(1)             ; m_old - m_new
    S_FSUB_R            %1, %1, R0, CTRL_ALU(1)
    S_FSUB_R            %2, %2, R0, CTRL_ALU(1)
    S_FSUB_R            %3, %3, R0, CTRL_ALU(1)
    S_FSUB_R            %4, %4, R0, CTRL_ALU(3)
    S_MOV_I             R3, F32_NEG_150, CTRL_ALU(1)
    S_FMUL_I            R2, R2, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %1, %1, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %2, %2, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, F32_LOG2E, CTRL_ALU(3)
    S_FMAX_R            R2, R2, R3, CTRL_ALU(1)
    S_FMAX_R            %1, %1, R3, CTRL_ALU(1)
    S_FMAX_R            %2, %2, R3, CTRL_ALU(1)
    S_FMAX_R            %3, %3, R3, CTRL_ALU(1)
    S_FMAX_R            %4, %4, R3, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R2, R2, CTRL_WR(0, 1)     ; alpha (bar 0)
    S_MUFU              MUFU_EX2, %1, %1, CTRL_WR(1, 1)     ; p0 (bar 1)
    S_MUFU              MUFU_EX2, %2, %2, CTRL_WR(2, 1)     ; p1 (bar 2)
    S_MUFU              MUFU_EX2, %3, %3, CTRL_WR(3, 1)     ; p4 (bar 3)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(4, 2)     ; p5 (bar 4)
    ; 4. Update m_old = m_new, rescale l & O[d=0..3] by alpha (wait bar 0)
    S_MOV_R             %5, R0, CTRL_ALU(1)
    S_FMUL_R            %6, %6, R2, CTRL_WAIT(1, 1)
    %assign _dp 0
    %rep 4
        %assign _ob (60 + _dp*16 + (%7))
        S_FMUL_R        (_ob+0), (_ob+0), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+1), (_ob+1), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+4), (_ob+4), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+5), (_ob+5), R2, CTRL_ALU(1)
        %assign _dp _dp+1
    %endrep
    ; 5. Sum p0+p1+p4+p5 across 8 lanes (^2, ^4, ^8) -> l += row_sum
    S_FADD_R            R4, %1, %2, CTRL_WAIT(6, 1)         ; wait bar 1+2
    S_FADD_R            R5, %3, %4, CTRL_WAIT(24, 6)        ; wait bar 3+4
    S_FADD_R            R4, R4, R5, CTRL_ALU(6)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R5, R4, 4, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R5, R4, 8, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_FADD_R            %6, %6, R4, CTRL_ALU(6)
%endmacro

%macro GQA_STORE_P_PANEL 4
    ; args: s_base (36 for top, 44 for bot), row_add (0 for top, 8 for bot), row_c0_reg, col_c0_reg
    ; Batch 1 of 4 F2F (distinct XU bars 0..3!)
    S_F2F_F16_F32       R0, (%1+0), CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, (%1+1), CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, (%1+4), CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, (%1+5), CTRL_WR(3, 1)

    ; base_A = 0x2000 + warp_id*1024 + (row_c0 + row_add)*64 + ((col_c0 & 2) << 1)
    S_IADD3_I           R8, %3, %2, RZ, CTRL_ALU(6)
    S_SHL_I             R8, R8, 6, CTRL_ALU(6)
    S_IMAD_I            R8, R25, 1024, R8, CTRL_ALU(6)
    S_IADD3_I           R8, R8, 0x2000, RZ, CTRL_ALU(1)
    S_LOP3_I            R9, %4, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R9, R9, 1, CTRL_ALU(6)
    S_IADD3_R           R8, R8, R9, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, %4, 2, CTRL_ALU(6)             ; col_8b_0 = col_c0 >> 2
    S_IADD3_I           R11, R10, 1, RZ, CTRL_ALU(1)        ; col_8b_1 = col_8b_0 + 1
    S_IADD3_I           R12, %3, 2, RZ, CTRL_ALU(6)         ; rB_mod8 = row_c0 + 2

    S_LOP3_R            R13, R10, %3, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R14, R11, %3, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R15, R10, R12, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R16, R11, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R13, R13, 3, CTRL_ALU(1)
    S_SHL_I             R14, R14, 3, CTRL_ALU(1)
    S_SHL_I             R15, R15, 3, CTRL_ALU(1)
    S_SHL_I             R16, R16, 3, CTRL_ALU(6)
    S_IADD3_R           R13, R8, R13, RZ, CTRL_ALU(1)
    S_IADD3_R           R14, R8, R14, RZ, CTRL_ALU(1)
    S_IADD3_I           R9,  R8, 128, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R9, R15, RZ, CTRL_ALU(1)
    S_IADD3_R           R16, R9, R16, RZ, CTRL_ALU(2)

    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
    ; Batch 2 of 4 F2F (distinct XU bars 0..3!)
    S_F2F_F16_F32       R4, (%1+2), CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, (%1+3), CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, (%1+6), CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, (%1+7), CTRL_WR(3, 4)
    S_STS               R13, 0, R0, CTRL_RD(5, 1)
    S_STS               R14, 0, R2, CTRL_RD(5, 1)
    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STS               R15, 0, R4, CTRL_RD(5, 1)
    S_STS               R16, 0, R6, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

%macro GQA_EP_ROW 4
    S_IADD3_I           R14, R18, %2, RZ, CTRL_ALU(6)       ; b = qb*16 + row_c0 + row_delta
    S_ISETP_U32_R       CMP_LT, P0, R14, R19, CTRL_YLD(13)  ; b < batch_B
    S_BRA               .%1_skip, PRED_NP0, CTRL_ALU(5)

    S_IMAD_R            R15, R14, R20, R21, CTRL_ALU(6)     ; b*q_dim + q_h*128 + col_c0
    S_IMAD_WIDE_U32_I   R16, R15, 2, R22, CTRL_ALU(6)

    %assign _dp 0
    %rep 4
        %assign _ob (60 + _dp*16 + (%3))
        %if _dp == 0
            S_FMUL_R    R0, (_ob+0), %4, CTRL_ALU(1)
        %else
            S_FMUL_R    R0, (_ob+0), %4, CTRL_WAIT(16, 1)
        %endif
        S_FMUL_R        R1, (_ob+1), %4, CTRL_ALU(1)
        S_FMUL_R        R2, (_ob+4), %4, CTRL_ALU(1)
        S_FMUL_R        R3, (_ob+5), %4, CTRL_ALU(6)
        S_F2F_F16_F32   R0, R0, CTRL_WR(0, 1)
        S_F2F_F16_F32   R1, R1, CTRL_WR(1, 1)
        S_F2F_F16_F32   R2, R2, CTRL_WR(2, 1)
        S_F2F_F16_F32   R3, R3, CTRL_WR(3, 4)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R2, R2, 0x5410, R3, CTRL_WAIT(12, 6)
        S_STG_E         R16, (_dp*64 + 0), R0, CTRL_RD(4, 1)
        S_STG_E         R16, (_dp*64 + 8), R2, CTRL_RD(4, 2)
        %assign _dp _dp+1
    %endrep
    S_NOP               CTRL_WAIT(16, 1)
.%1_skip:
%endmacro

%macro GQA_MASK4 5
    S_ISETP_U32_R       CMP_GT, P0, R6, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P1, R7, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R8, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R9, %1, CTRL_YLD(13)
    S_FSEL_R            %2, R10, %2, P0, CTRL_ALU(1)
    S_FSEL_R            %3, R10, %3, P1, CTRL_ALU(1)
    S_FSEL_R            %4, R10, %4, P2, CTRL_ALU(1)
    S_FSEL_R            %5, R10, %5, P3, CTRL_ALU(4)
%endmacro

align 256
k_causal_gqa_hmma_batch_f16_outf16:
    ; --- Phase 0: Thread coords & metadata ---
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..63)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)      ; pair_idx
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)      ; qb
    S_S2R               R24, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    ; Zero O[16, 128] accumulators R60..R123
    %assign _oi 60
    %rep 64
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    ; Load batch_B (R18) and start_pos (R19) from HBM2 state_va (c0[0x188])
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)
    S_LDG_E             R18, R16, 16, CTRL_WR(4, 1)         ; batch_B
    S_LDG_E             R19, R16, 20, CTRL_WR(4, 4)         ; start_pos

    ; Init softmax state R52..R59: m = -1e20, l = 0
    S_MOV_I             R52, F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R53, F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R54, F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R55, F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R56, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R57, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R58, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R59, F32_ZERO, CTRL_ALU(1)

    ; Wait bar 0+1+2+3+4 (mask=31): warp_id (R25), q_h (R21), kh (R20), batch_B (R18), start_pos (R19)
    S_SHF_R_U32_I       R25, R0, 5, CTRL_WAIT(31, 6)
    S_SHL_I             R20, R1, 1, CTRL_ALU(6)
    S_MOV_C0            R16, 0x19c, CTRL_ALU(1)             ; gqa_recip (bar 4 already waited!)
    S_IADD3_R           R21, R20, R25, RZ, CTRL_ALU(6)      ; q_h = h0 + warp_id
    S_IMAD_R            R20, R20, R16, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R20, 16, CTRL_ALU(6)           ; kh

    ; q_pos_base (R28), max_kv_cta (R27)
    S_SHL_I             R22, R2, 4, CTRL_ALU(6)             ; qb * 16
    S_IADD3_R           R28, R19, R22, RZ, CTRL_ALU(1)      ; q_pos_base
    S_IADD3_I           R23, R22, 15, RZ, CTRL_ALU(1)       ; qb*16 + 15
    S_IADD3_I           R16, R18, -1, RZ, CTRL_ALU(6)       ; B - 1
    S_ISETP_U32_R       CMP_LT, P0, R23, R16, CTRL_YLD(13)
    S_SEL_R             R23, R23, R16, P0, CTRL_ALU(6)
    S_IADD3_R           R27, R19, R23, RZ, CTRL_ALU(6)      ; max_kv_cta

    ; --- Phase 1: Load Q[16, 128] FP32 * att_scale -> FP16 smem_Q[warp_id] ---
    S_SHF_R_U32_I       R12, R24, 4, CTRL_ALU(1)            ; r_in_pass (0..1)
    S_LOP3_I            R13, R24, 15, LOP3_AND, CTRL_ALU(6) ; chunk (0..15)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)             ; pqkv_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)             ; qkv_dim
    S_MOV_C0            R17, 0x1a0, CTRL_ALU(6)             ; att_scale
    S_IADD3_R           R23, R22, R12, RZ, CTRL_ALU(6)      ; b_cur = qb*16 + r_in_pass
    S_IMAD_R            R3,  R23, R16, RZ, CTRL_ALU(6)
    S_IMAD_I            R3,  R21, 128, R3, CTRL_ALU(6)
    S_IMAD_I            R3,  R13, 8,   R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R3,  4,   R14, CTRL_ALU(1)     ; q_ptr (R14:R15)
    S_SHL_I             R16, R16, 3, CTRL_ALU(1)            ; 2 * qkv_dim * 4 bytes
    S_MOV_I             R2,  0, CTRL_ALU(6)

.gqa_q_lp:
    S_IADD3_R           R3, R23, R2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R3, R18, CTRL_YLD(13)
    S_LDG_E_128         R4, R14, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R8, R14, 16, CTRL_WR(1, 2), PRED_P0

    S_IADD3_R           R3, R2, R12, RZ, CTRL_ALU(6)
    S_LOP3_R            R1, R13, R3, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R1, R1, 4, CTRL_ALU(1)
    S_SHL_I             R3, R3, 8, CTRL_ALU(6)
    S_IADD3_R           R1, R3, R1, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R25, 0x1000, R1, CTRL_ALU(2)

    S_FMUL_R            R4,  R4,  R17, CTRL_WAIT(1, 1), PRED_P0
    S_FMUL_R            R5,  R5,  R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R6,  R6,  R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R7,  R7,  R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R8,  R8,  R17, CTRL_WAIT(2, 1), PRED_P0
    S_FMUL_R            R9,  R9,  R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R10, R10, R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R11, R11, R17, CTRL_ALU(4), PRED_P0

    S_F2F_F16_F32       R4,  R4,  CTRL_WR(0, 1), PRED_P0
    S_F2F_F16_F32       R5,  R5,  CTRL_WR(1, 1), PRED_P0
    S_F2F_F16_F32       R6,  R6,  CTRL_WR(2, 1), PRED_P0
    S_F2F_F16_F32       R7,  R7,  CTRL_WR(3, 4), PRED_P0

    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1), PRED_P0
    S_PRMT_I            R5, R6, 0x5410, R7, CTRL_WAIT(12, 1), PRED_P0

    S_F2F_F16_F32       R8,  R8,  CTRL_WR(0, 1), PRED_P0
    S_F2F_F16_F32       R9,  R9,  CTRL_WR(1, 1), PRED_P0
    S_F2F_F16_F32       R10, R10, CTRL_WR(2, 1), PRED_P0
    S_F2F_F16_F32       R11, R11, CTRL_WR(3, 4), PRED_P0

    S_PRMT_I            R6, R8, 0x5410, R9, CTRL_WAIT(3, 1), PRED_P0
    S_PRMT_I            R7, R10, 0x5410, R11, CTRL_WAIT(12, 2), PRED_P0

    S_MOV_I             R4, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R5, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R6, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R7, 0, CTRL_ALU(6), PRED_NP0

    S_STS_128           R1, 0, R4, CTRL_RD(5, 2)
    S_MOV_I             R3, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R16, R3, R14, CTRL_WAIT(32, 1)
    S_IADD3_I           R2, R2, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R2, 16, CTRL_YLD(13)
    S_BRA               .gqa_q_lp, PRED_P1, CTRL_ALU(5)

    ; --- Phase 2: Precompute persistent KV pointers & HMMA SMEM bases ---
    ; Max GP reg = R123 (123+3=126 < 128 Volta limit!).
    ; Note: row_A == (R29 >> 8) & 7, and (row_K & 15) == (R30 >> 8) & 15!
    S_LOP3_I            R3,  R24, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R1,  R24, 4, CTRL_ALU(6)
    S_IMAD_I            R3,  R1,  4, R3, CTRL_ALU(6)        ; row_A (0..7)
    S_SHL_I             R29, R3,  8, CTRL_ALU(6)
    S_IMAD_I            R29, R25, 0x1000, R29, CTRL_ALU(1)  ; s_q_base
    S_LOP3_I            R2,  R24, 12, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R3,  R2,  2, R3, CTRL_ALU(6)        ; row_K (0..31)
    S_SHL_I             R30, R3,  8, CTRL_ALU(6)
    S_IADD3_I           R30, R30, 0x2000, RZ, CTRL_ALU(1)   ; s_k_base

    S_MOV_C0            R32, 0x178, CTRL_ALU(1)             ; k_cache_l_va
    S_MOV_C0            R33, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x180, CTRL_ALU(1)             ; v_cache_l_va
    S_MOV_C0            R35, 0x184, CTRL_ALU(1)
    S_MOV_C0            R4,  0x198, CTRL_ALU(6)             ; kv_head_stride (bytes)
    S_IMAD_R            R5,  R20, R4, RZ, CTRL_ALU(6)       ; kh * kv_head_stride
    S_SHF_R_U32_I       R6,  R0, 4, CTRL_ALU(1)             ; r_init (0..3)
    S_LOP3_I            R7,  R0, 15, LOP3_AND, CTRL_ALU(6)  ; chunk (0..15)
    S_IMAD_I            R8,  R6, 256, R5, CTRL_ALU(6)
    S_IMAD_I            R8,  R7, 16,  R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R8, 1, R32, CTRL_ALU(1)        ; k_ptr

    S_LOP3_I            R9,  R24, 3, LOP3_AND, CTRL_ALU(1)  ; v_row
    S_IMAD_I            R10, R1,  4, RZ, CTRL_ALU(6)
    S_IMAD_I            R10, R2,  2, R10, CTRL_ALU(6)       ; v_col
    S_IMAD_I            R11, R9,  256, R5, CTRL_ALU(6)
    S_IMAD_I            R11, R10, 2, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R11, 1, R34, CTRL_ALU(1)       ; v_ptr

    S_MOV_I             R26, 0, CTRL_ALU(6)                 ; t_base = 0
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Phase 3: OUTER KV TILE LOOP (t_base = 0, 32, ... <= max_kv_cta)
    ; ========================================================================
.gqa_kv_lp:
    ; --- 3a. Cooperatively load K[32, 128] FP16 -> smem_K ---
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_SHF_R_U32_I       R12, R0, 4, CTRL_WAIT(1, 1)
    S_LOP3_I            R13, R0, 15, LOP3_AND, CTRL_ALU(6)
    %assign _kp 0
    %rep 8
        S_IADD3_I       R14, R12, (_kp*4), RZ, CTRL_ALU(6)
        S_IADD3_R       R15, R26, R14, RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LE, P0, R15, R27, CTRL_YLD(13)
        S_LDG_E_128     R4, R32, (_kp*1024), CTRL_WR(0, 1), PRED_P0
        S_LOP3_I        R16, R14, 15, LOP3_AND, CTRL_ALU(6)
        S_LOP3_R        R16, R13, R16, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R16, R16, 4, CTRL_ALU(1)
        S_SHL_I         R14, R14, 8, CTRL_ALU(6)
        S_IADD3_R       R16, R14, R16, RZ, CTRL_ALU(6)
        S_MOV_I         R4, 0, CTRL_WAIT(1, 1), PRED_NP0
        S_MOV_I         R5, 0, CTRL_ALU(1), PRED_NP0
        S_MOV_I         R6, 0, CTRL_ALU(1), PRED_NP0
        S_MOV_I         R7, 0, CTRL_ALU(6), PRED_NP0
        S_STS_128       R16, 0x2000, R4, CTRL_RD_WAIT(5, 1, 2)
        %if _kp < 7
            S_NOP       CTRL_WAIT(32, 1)
        %endif
        %assign _kp _kp+1
    %endrep
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; --- 3b. S[16, 32] = Q[16, 128] @ K[32, 128]^T ---
    %assign _si 36
    %rep 16
        S_MOV_I         _si, F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep

    ; Prologue: load chunk c=0 into R0..R11 (bar 0) using self-addressed LDS.128 (0 WAR hazards!)
    S_SHF_R_U32_I       R0, R29, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R8, R30, 8, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 7, LOP3_AND, CTRL_ALU(1)    ; row_A
    S_LOP3_I            R8, R8, 15, LOP3_AND, CTRL_ALU(6)   ; row_K & 15
    S_LOP3_I            R4, R0, 8, LOP3_XOR, CTRL_ALU(1)    ; row_A ^ 8
    S_SHL_I             R0, R0, 4, CTRL_ALU(1)
    S_SHL_I             R8, R8, 4, CTRL_ALU(6)
    S_SHL_I             R4, R4, 4, CTRL_ALU(6)
    S_IADD3_R           R0, R29, R0, RZ, CTRL_ALU(1)
    S_IADD3_R           R4, R29, R4, RZ, CTRL_ALU(1)
    S_IADD3_R           R8, R30, R8, RZ, CTRL_ALU(6)
    S_LDS_128           R0, R0, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R4, R4, 0x800, CTRL_WR(0, 1)
    S_LDS_128           R8, R8, 0x000, CTRL_WR(0, 2)

    S_MOV_I             R31, 0, CTRL_ALU(6)
.gqa_qk_lp:
    ; Load chunk c+1 into R12..R23 (bar 1) using self-addressed LDS.128!
    ; Wait bar 3 (HMMA read-done of R12..R23) before writing R19, R12, R20, R16.
    ; Compute R12 and R20 BEFORE R16 so R19 (=c+1) is never clobbered while live!
    S_IADD3_I           R19, R31, 1, RZ, CTRL_WAIT(8, 1)
    S_SHF_R_U32_I       R12, R29, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R30, 8, CTRL_ALU(6)
    S_LOP3_I            R12, R12, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R20, R20, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R16, R12, 8, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R12, R19, R12, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R16, R19, R16, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R12, R12, 4, CTRL_ALU(1)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_SHL_I             R16, R16, 4, CTRL_ALU(1)
    S_IADD3_R           R12, R29, R12, RZ, CTRL_ALU(1)
    S_IADD3_R           R20, R30, R20, RZ, CTRL_ALU(6)
    S_IADD3_R           R16, R29, R16, RZ, CTRL_ALU(6)
    S_LDS_128           R12, R12, 0x000, CTRL_WR(1, 1)
    S_LDS_128           R20, R20, 0x000, CTRL_WR(1, 1)
    S_LDS_128           R16, R16, 0x800, CTRL_WR(1, 2)

    GQA_HMMA_RC4        36, 0, 8,  CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    GQA_HMMA_RC4        44, 4, 8,  CTRL_ALU(2),     CTRL_ALU(2)
    GQA_HMMA_RC4        36, 2, 10, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    GQA_HMMA_RC4        44, 6, 10, CTRL_ALU(2),     CTRL_RD(2, 2)

    S_IADD3_I           R31, R31, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R31, 16, CTRL_YLD(13)
    S_BRA               .gqa_qk_tail, PRED_NP1, CTRL_ALU(5)

    ; Load chunk c into R0..R11 (bar 0) using self-addressed LDS.128!
    ; Wait bar 2 (HMMA read-done of R0..R11) before writing R0, R4, R8.
    S_SHF_R_U32_I       R0, R29, 8, CTRL_WAIT(4, 1)
    S_SHF_R_U32_I       R8, R30, 8, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8, R8, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R4, R0, 8, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R0, R31, R0, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R8, R31, R8, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R4, R31, R4, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R0, R0, 4, CTRL_ALU(1)
    S_SHL_I             R8, R8, 4, CTRL_ALU(6)
    S_SHL_I             R4, R4, 4, CTRL_ALU(1)
    S_IADD3_R           R0, R29, R0, RZ, CTRL_ALU(1)
    S_IADD3_R           R8, R30, R8, RZ, CTRL_ALU(6)
    S_IADD3_R           R4, R29, R4, RZ, CTRL_ALU(6)
    S_LDS_128           R0, R0, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R4, R4, 0x800, CTRL_WR(0, 1)
    S_LDS_128           R8, R8, 0x000, CTRL_WR(0, 2)

    GQA_HMMA_RC4        36, 12, 20, CTRL_WAIT(2, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    GQA_HMMA_RC4        44, 16, 20, CTRL_ALU(2),     CTRL_ALU(2)
    GQA_HMMA_RC4        36, 14, 22, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    GQA_HMMA_RC4        44, 18, 22, CTRL_ALU(2),     CTRL_RD(3, 2)
    S_BRA               .gqa_qk_lp, PRED_PT, CTRL_ALU(5)

.gqa_qk_tail:
    GQA_HMMA_RC4        36, 12, 20, CTRL_WAIT(6, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    GQA_HMMA_RC4        44, 16, 20, CTRL_ALU(2),     CTRL_ALU(2)
    GQA_HMMA_RC4        36, 14, 22, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    GQA_HMMA_RC4        44, 18, 22, CTRL_ALU(2),     CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)

    ; --- 3c. Causal mask (diagonal tile only) ---
    S_IADD3_I           R0, R26, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P1, R0, R28, CTRL_YLD(13)
    S_BRA               .gqa_no_mask, PRED_P1, CTRL_ALU(5)

    S_LOP3_I            R0, R24, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R24, 4, CTRL_ALU(1)
    S_LOP3_I            R3, R24, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R4, R24, 2, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R0, R2, 4, R0, CTRL_ALU(1)
    S_IMAD_I            R1, R3, 2, R4, CTRL_ALU(6)

    S_IADD3_R           R2, R28, R0, RZ, CTRL_ALU(1)
    S_IADD3_R           R6, R26, R1, RZ, CTRL_ALU(6)
    S_IADD3_I           R3, R2, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R4, R2, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R5, R2, 10, RZ, CTRL_ALU(1)
    S_IADD3_I           R7, R6, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R8, R6, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R9, R6, 5, RZ, CTRL_ALU(1)
    S_MOV_I             R10, F32_NEG_1E20, CTRL_ALU(6)

    GQA_MASK4           R2, R36, R37, R40, R41
    GQA_MASK4           R3, R38, R39, R42, R43
    GQA_MASK4           R4, R44, R45, R48, R49
    GQA_MASK4           R5, R46, R47, R50, R51

.gqa_no_mask:
    ; --- 3d. Online softmax ---
    GQA_SOFTMAX_ROW     R36, R37, R40, R41, R52, R56, 0
    GQA_SOFTMAX_ROW     R38, R39, R42, R43, R53, R57, 2
    GQA_SOFTMAX_ROW     R44, R45, R48, R49, R54, R58, 8
    GQA_SOFTMAX_ROW     R46, R47, R50, R51, R55, R59, 10

    ; --- 3e. Pack P[16, 32] -> FP16 smem_P ---
    S_BAR_SYNC          CTRL_ALU(6)
    S_LOP3_I            R22, R24, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R24, 4, CTRL_ALU(1)
    S_LOP3_I            R19, R24, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R20, R24, 2, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R22, R18, 4, R22, CTRL_ALU(1)
    S_IMAD_I            R23, R19, 2, R20, CTRL_ALU(6)
    GQA_STORE_P_PANEL   36, 0, R22, R23
    GQA_STORE_P_PANEL   44, 8, R22, R23
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- 3f. O[16, 128] += P[16, 32] @ V[32, 128] (direct LDG.E.64 + HMMA.884.RR) ---
    S_SHF_R_U32_I       R22, R29, 8, CTRL_ALU(6)
    S_LOP3_I            R22, R22, 7, LOP3_AND, CTRL_ALU(6)  ; row_A (0..7)
    S_SHL_I             R20, R22, 6, CTRL_ALU(6)
    S_IMAD_I            R20, R25, 1024, R20, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 0x2000, RZ, CTRL_ALU(1)
    S_LOP3_I            R21, R24, 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           R21, R26, R21, RZ, CTRL_ALU(6)

    %assign _k4 0
    %rep 8
        S_IADD3_I       R18, R21, (_k4*4), RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LE, P5, R18, R27, CTRL_YLD(13)
        S_LOP3_I        R19, R22, _k4, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R19, R19, 3, CTRL_ALU(6)
        S_IADD3_R       R19, R20, R19, RZ, CTRL_ALU(6)
        %if _k4 == 0
            S_LDS_64    R0,  R19, 0,   CTRL_WR(0, 1)
        %else
            S_LDS_64    R0,  R19, 0,   CTRL_WR_WAIT(0, 4, 1)
        %endif
        S_LDS_64        R2,  R19, 512, CTRL_WR(0, 1)
        S_LDG_E_64      R4,  R34, (_k4*1024 + 0),   CTRL_WR(1, 1), PRED_P5
        S_LDG_E_64      R6,  R34, (_k4*1024 + 64),  CTRL_WR(1, 1), PRED_P5
        S_LDG_E_64      R8,  R34, (_k4*1024 + 128), CTRL_WR(1, 1), PRED_P5
        S_LDG_E_64      R10, R34, (_k4*1024 + 192), CTRL_WR(1, 2), PRED_P5

        S_MOV_I         R4,  0, CTRL_WAIT(2, 1), PRED_NP5
        S_MOV_I         R5,  0, CTRL_ALU(1), PRED_NP5
        S_MOV_I         R6,  0, CTRL_ALU(1), PRED_NP5
        S_MOV_I         R7,  0, CTRL_ALU(1), PRED_NP5
        S_MOV_I         R8,  0, CTRL_ALU(1), PRED_NP5
        S_MOV_I         R9,  0, CTRL_ALU(1), PRED_NP5
        S_MOV_I         R10, 0, CTRL_ALU(1), PRED_NP5
        S_MOV_I         R11, 0, CTRL_ALU(4), PRED_NP5

        GQA_HMMA_RR4    60,  0, 4,  CTRL_WAIT(3, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
        GQA_HMMA_RR4    68,  2, 4,  CTRL_ALU(2),     CTRL_ALU(2)
        GQA_HMMA_RR4    76,  0, 6,  CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
        GQA_HMMA_RR4    84,  2, 6,  CTRL_ALU(2),     CTRL_ALU(2)
        GQA_HMMA_RR4    92,  0, 8,  CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
        GQA_HMMA_RR4    100, 2, 8,  CTRL_ALU(2),     CTRL_ALU(2)
        GQA_HMMA_RR4    108, 0, 10, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
        %if _k4 == 7
            GQA_HMMA_RR4 116, 2, 10, CTRL_ALU(2),    CTRL_WR(2, 2)
        %else
            GQA_HMMA_RR4 116, 2, 10, CTRL_ALU(2),    CTRL_RD(2, 2)
        %endif
        %assign _k4 _k4+1
    %endrep

    S_MOV_I             R18, 1, CTRL_WAIT(4, 6)
    S_IADD3_I           R26, R26, 32, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R18, 8192, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R18, 8192, R34, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, R26, R27, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .gqa_kv_lp, PRED_P4, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 4: Epilogue (O /= l -> FP16 out_f16[B, q_dim], direct STG.E!)
    ; ========================================================================
    S_MUFU              MUFU_RCP, R56, R56, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R57, R57, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R58, R58, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R59, R59, CTRL_WR(3, 1)

    S_S2R               R10, SR_CTAID_X, CTRL_WR(4, 4)
    S_MOV_C0            R22, 0x160, CTRL_ALU(1)
    S_MOV_C0            R23, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x194, CTRL_ALU(6)
    S_LDG_E             R19, R16, 16, CTRL_WR(5, 4)

    S_LOP3_I            R12, R24, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R4,  R24, 4, CTRL_ALU(1)
    S_LOP3_I            R5,  R24, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6,  R24, 2, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R12, R4, 4, R12, CTRL_ALU(1)
    S_IMAD_I            R13, R5, 2, R6, CTRL_ALU(6)

    ; Wait R10 (bar 4) & inv_l (bars 0..3) before reading SR_CTAID_Y into R11 with bar 0!
    S_IMAD_I            R21, R10, 2, R25, CTRL_WAIT(31, 1)
    S_S2R               R11, SR_CTAID_Y, CTRL_WR(0, 6)
    S_IMAD_I            R21, R21, 128, R13, CTRL_ALU(1)
    S_IMAD_I            R18, R11, 16, R12, CTRL_WAIT(33, 6)
    GQA_EP_ROW          ep0t, 0,  0,  R56
    GQA_EP_ROW          ep1t, 2,  2,  R57
    GQA_EP_ROW          ep0b, 8,  8,  R58
    GQA_EP_ROW          ep1b, 10, 10, R59

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
