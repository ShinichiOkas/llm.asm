; ============================================================================
; kernels_qwen4.asm - Ampere SM86 (GA102) Hand-Assembled SASS Kernels for
;                     Qwen4-35B-A3B (qwen4exp):
;                       - 4-stream Hyper-Connections (HC)
;                       - PLE / Engram N-gram GPU block (layer 1)
;                       - Turbo 4-warp/CTA IQ4_XS MoE Gate+Up+SwiGLU
;                       - MTP eh_proj stream combine helper
; ============================================================================

; Helper: write 16-entry float kvalues_iq4nl LUT into SMEM[0..63]
; Clobbers R10, P0; uses tid in R0. Uses predicated STS (ZERO warp divergence on SM86 ITS!).
%macro EMIT_INIT_IQ4NL_SMEM 0
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_MOV_I             R10, 0xc2fe0000, CTRL_ALU(6)    ; -127.0f
    S_STS               RZ,  0, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2d00000, CTRL_WAIT(32, 6) ; -104.0f
    S_STS               RZ,  4, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2a60000, CTRL_WAIT(32, 6) ; -83.0f
    S_STS               RZ,  8, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2820000, CTRL_WAIT(32, 6) ; -65.0f
    S_STS               RZ, 12, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2440000, CTRL_WAIT(32, 6) ; -49.0f
    S_STS               RZ, 16, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc20c0000, CTRL_WAIT(32, 6) ; -35.0f
    S_STS               RZ, 20, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc1b00000, CTRL_WAIT(32, 6) ; -22.0f
    S_STS               RZ, 24, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc1200000, CTRL_WAIT(32, 6) ; -10.0f
    S_STS               RZ, 28, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x3f800000, CTRL_WAIT(32, 6) ; +1.0f
    S_STS               RZ, 32, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x41500000, CTRL_WAIT(32, 6) ; +13.0f
    S_STS               RZ, 36, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x41c80000, CTRL_WAIT(32, 6) ; +25.0f
    S_STS               RZ, 40, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42180000, CTRL_WAIT(32, 6) ; +38.0f
    S_STS               RZ, 44, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42540000, CTRL_WAIT(32, 6) ; +53.0f
    S_STS               RZ, 48, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x428a0000, CTRL_WAIT(32, 6) ; +69.0f
    S_STS               RZ, 52, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42b20000, CTRL_WAIT(32, 6) ; +89.0f
    S_STS               RZ, 56, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42e20000, CTRL_WAIT(32, 6) ; +113.0f
    S_STS               RZ, 60, R10, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
%endmacro

; ============================================================================
; 1. k_hc_broadcast
;    Broadcast [batch, dim] -> [batch, 4, dim] (4 identical residual streams)
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 src_va
;    c0[0x168] u64 dst_va
;    c0[0x170] u32 dim
; ============================================================================
KERNEL k_hc_broadcast
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; src_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; dst_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d = cta_x*256 + tid
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; src_ptr = src_va + (b * dim + d) * 4
    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)

    ; dst_ptr = dst_va + (b * 4 * dim + d) * 4
    S_SHL_I             R14, R2, 2, CTRL_ALU(6)         ; b * 4
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(6)
    S_SHL_I             R15, R10, 2, CTRL_ALU(6)        ; stride = dim * 4

    S_STG_E             R6, 0, R16, CTRL_WR_RD_WAIT(7, 5, 1, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; 2. k_hc_norm4
;    Per-stream RMSNorm over [batch, 4, dim] with weight [4, dim] -> [batch, 4, dim]
;    grid = (4, batch, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 x_va
;    c0[0x168] u64 w_va
;    c0[0x170] u64 y_va
;    c0[0x178] u32 dim            (multiple of 4; 1-pass fast path for dim==2048)
;    c0[0x17c] f32 eps
;    c0[0x180] f32 inv_dim        (1.0 / dim)
; ============================================================================
KERNEL k_hc_norm4
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; c (0..3)
    S_S2R               R38, SR_CTAID_Y, CTRL_WR(2, 1)  ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; eps
    S_MOV_C0            R12, 0x180, CTRL_ALU(4)         ; inv_dim

    ; stream_idx = b * 4 + c
    S_IMAD_I            R39, R38, 4, R1, CTRL_WAIT(6, 6)
    S_IMAD_R            R14, R39, R10, RZ, CTRL_ALU(6)  ; stream_idx * dim
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)     ; x_base
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)     ; y_base
    S_IMAD_R            R14, R1, R10, RZ, CTRL_ALU(6)   ; c * dim
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(4)     ; w_base

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(1)         ; tid * 4
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P3, R10, 2048, CTRL_YLD(13)
    S_BRA               .hcn_fast2048, PRED_P3, CTRL_ALU(5)
    S_BRA               .hcn_gen_ss,   PRED_PT, CTRL_ALU(5)

.hcn_fast2048:
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0,    CTRL_WR(1, 1)
    S_LDG_E_128         R20, R32, 4096, CTRL_WR(2, 1)
    S_LDG_E_128         R24, R34, 0,    CTRL_WR_RD_WAIT(3, RB120(5), 0, 1)
    S_LDG_E_128         R28, R34, 4096, CTRL_WR_RD_WAIT(4, RB120(5), 0, 2)

    S_FMUL_R            R13, R16, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R20, R20, R13, CTRL_WAIT(4, 1)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R22, R22, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)
    S_BRA               .hcn_reduce, PRED_PT, CTRL_ALU(5)

.hcn_gen_ss:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .hcn_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(1)
    S_FFMA_R            R13, R16, R16, R13, CTRL_WAIT(2, 4)
    S_FFMA_R            R13, R17, R17, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R19, R19, R13, CTRL_ALU(4)
    S_BRA               .hcn_gen_ss, PRED_PT, CTRL_ALU(5)

.hcn_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R13/R14, w LDG read R34 (3.7)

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

    S_BRA               .hcn_wr2048, PRED_P3, CTRL_ALU(5)
    S_BRA               .hcn_gen_wr, PRED_PT, CTRL_ALU(5)

.hcn_wr2048:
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
    S_EXIT              PRED_PT, CTRL_ALU(5)

.hcn_gen_wr:
    S_SHL_I             R15, R0, 2, CTRL_WAIT(1, 6)
.hcn_gen_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .hcn_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_WAIT(8, 1) ; last trip's STG read R16/R36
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
    S_BRA               .hcn_gen_lp, PRED_PT, CTRL_ALU(5)
.hcn_done:
    FINISH

; ============================================================================
; 3. k_hc_down_silu
;    In-place: lo[i] = silu(lo[i] * inv_hc)
;    grid = ((count + 255) / 256, 1, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 lo_va
;    c0[0x168] u32 count
;    c0[0x16c] f32 inv_hc         (0.25f = 1/4)
; ============================================================================
KERNEL k_hc_down_silu
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)         ; count
    S_MOV_C0            R11, 0x16c, CTRL_ALU(4)         ; inv_hc

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_LDG_E             R14, R4, 0, CTRL_WR(0, 4)
    S_FMUL_R            R14, R14, R11, CTRL_WAIT(1, 6)  ; v = lo * inv_hc
    S_FMUL_I            R15, R14, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R15, R15, CTRL_WR(0, 4)
    S_FADD_I            R15, R15, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(0, 4)
    S_FMUL_R            R14, R14, R15, CTRL_WAIT(1, 6)
    S_STG_E             R4, 0, R14, CTRL_ALU(6)
    FINISH

; ============================================================================
; 4. k_hc_gate_mean
;    mixed[b, d] = 0.25 * sum_{c=0..3} (xn[b, c, d] * sigmoid(gr[b, c, d]))
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 xn_va
;    c0[0x168] u64 gr_va
;    c0[0x170] u64 out_va
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_hc_gate_mean
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; xn_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; gr_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R13, R2, 2, CTRL_WAIT(4, 6)     ; b * 4
    S_IMAD_R            R13, R13, R10, R12, CTRL_ALU(6) ; b*4*dim + d
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)     ; xn_ptr
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)     ; gr_ptr
    S_IMAD_R            R14, R2, R10, R12, CTRL_ALU(6)  ; b*dim + d
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)     ; out_ptr
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)        ; stride = dim * 4

    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(4)             ; c = 0
.hcgm_lp:
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)       ; xn[c]
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 4)       ; gr[c]
    S_FMUL_I            R18, R17, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(1, 4)
    S_FADD_I            R18, R18, F32_ONE, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(1, 4)
    S_FFMA_R            R20, R16, R18, R20, CTRL_WAIT(3, 6)
    S_IMAD_WIDE_U32_I   R4, R15, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R21, 4, CTRL_YLD(13)
    S_BRA               .hcgm_lp, PRED_P0, CTRL_ALU(5)

    S_FMUL_I            R20, R20, 0x3e800000, CTRL_ALU(6) ; * 0.25f
    S_STG_E             R8, 0, R20, CTRL_ALU(6)
    FINISH

; ============================================================================
; 5. k_hc_write
;    R[b, c, d] += blk_out[b, d] * (2.0 * sigmoid(inject[b, c] * 0.25))
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 R_va           (in-place [batch, 4*dim])
;    c0[0x168] u64 bo_va          ([batch, dim])
;    c0[0x170] u64 inj_va         ([batch, 4])
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_hc_write
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; R_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; bo_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; inj_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)     ; bo_ptr
    S_IMAD_WIDE_U32_I   R8, R2, 16, R8, CTRL_ALU(1)     ; inj_ptr[b]
    S_SHL_I             R14, R2, 2, CTRL_ALU(6)         ; b * 4
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)     ; R_ptr[b,0,d]
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)        ; stride = dim * 4

    S_LDG_E             R24, R6, 0, CTRL_WR(0, 1)       ; bo (bar 0)
    S_LDG_E_128         R16, R8, 0, CTRL_WR(1, 4)       ; inj[0..3] (bar 1)

    ; w[c] = 2.0 * sigmoid(inj[c] * 0.25) for c=0..3
    %assign _c 0
    %rep 4
        %if _c == 0
            S_FMUL_I    R20, (R16+_c), 0xbe800000, CTRL_WAIT(2, 6) ; -0.25 * inj -> wait bar 1
        %else
            S_FMUL_I    R20, (R16+_c), 0xbe800000, CTRL_ALU(6)
        %endif
        S_FMUL_I        R20, R20, F32_LOG2E, CTRL_ALU(6)
        S_MUFU          MUFU_EX2, R20, R20, CTRL_WR(2, 4)
        S_FADD_I        R20, R20, F32_ONE, CTRL_WAIT(4, 6)
        S_MUFU          MUFU_RCP, R20, R20, CTRL_WR(2, 4)
        S_FMUL_I        R20, R20, 0x40000000, CTRL_WAIT(4, 6) ; 2.0 * sigmoid
        S_LDG_E         R25, R4, 0, CTRL_WR(3, 4)
        %if _c == 0
            S_FMUL_R    R21, R24, R20, CTRL_WAIT(1, 6)  ; wait bar 0 (bo)
        %else
            S_FMUL_R    R21, R24, R20, CTRL_ALU(6)
        %endif
        S_FADD_R        R25, R25, R21, CTRL_WAIT(8, 6)  ; wait bar 3 (R)
        S_STG_E         R4, 0, R25, CTRL_RD(5, 2)
        %if _c < 3
            S_IMAD_WIDE_U32_I R4, R15, 1, R4, CTRL_WAIT(32, 6)
        %endif
        %assign _c _c+1
    %endrep
    FINISH

; ============================================================================
; 6. k_ple_gate_bcast
;    For each (b, c):
;      s = dot(key[b,c], qry[b,c]) * inv_sqrt_dim
;      g = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
;      gated[b, c, d] = val[b, d] * g
;    grid = (4, batch, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 key_va         ([batch, 4*dim])
;    c0[0x168] u64 qry_va         ([batch, 4*dim])
;    c0[0x170] u64 val_va         ([batch, dim])
;    c0[0x178] u64 gated_va       ([batch, 4*dim])
;    c0[0x180] u32 dim            (multiple of 4; 2048 for Qwen4-35B-A3B)
;    c0[0x184] f32 inv_sqrt_dim   (1 / sqrt(dim))
; ============================================================================
KERNEL k_ple_gate_bcast
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; c (0..3)
    S_S2R               R38, SR_CTAID_Y, CTRL_WR(2, 1)  ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; key_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; qry_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; val_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)         ; gated_va
    S_MOV_C0            R25, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x184, CTRL_ALU(4)         ; inv_sqrt_dim

    ; stream_idx = b * 4 + c
    S_IMAD_I            R39, R38, 4, R1, CTRL_WAIT(6, 6)
    S_IMAD_R            R14, R39, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)   ; key_base
    S_IMAD_WIDE_U32_I   R6,  R14, 4, R6,  CTRL_ALU(1)   ; qry_base
    S_IMAD_WIDE_U32_I   R24, R14, 4, R24, CTRL_ALU(1)   ; gated_base
    S_IMAD_R            R14, R38, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(4)   ; val_base

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(1)         ; tid * 4
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(4)

.pg_dot_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .pg_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 1)      ; key[4]
    S_LDG_E_128         R20, R34, 0, CTRL_WR(2, 2)      ; qry[4]
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FFMA_R            R13, R16, R20, R13, CTRL_WAIT(6, 4)
    S_FFMA_R            R13, R17, R21, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R22, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R19, R23, R13, CTRL_ALU(4)
    S_BRA               .pg_dot_lp, PRED_PT, CTRL_ALU(5)

.pg_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R13/R14 (3.7)

    S_LDS_128           R32, RZ, 0, CTRL_WR(0, 4)
    S_FADD_R            R13, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R14, R34, R35, CTRL_ALU(4)
    S_LDS_128           R32, RZ, 16, CTRL_WR(0, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R15, R34, R35, CTRL_ALU(4)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)      ; dot
    S_FMUL_R            R13, R13, R11, CTRL_ALU(6)      ; s = dot * inv_sqrt_dim

    ; signed sqrt: mag = sqrt(max(|s|, 1e-6)), restore sign (0 if |s| == 0)
    S_LOP3_I            R26, R13, 0x80000000, LOP3_AND, CTRL_ALU(1) ; sign_bit
    S_LOP3_I            R27, R13, 0x7fffffff, LOP3_AND, CTRL_ALU(6) ; abs_s
    S_ISETP_U32_I       CMP_EQ, P2, R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0x358637bd, CTRL_ALU(PAD120(4, 1)) ; 1e-6f (SM120: FMNMX reads R28 5 cycles on, 3.2)
    S_FMAX_R            R28, R27, R28, CTRL_ALU(6)      ; clamped = max(|s|, 1e-6)
    S_MUFU              MUFU_RSQ, R29, R28, CTRL_WR(0, 4)
    S_FMUL_R            R28, R28, R29, CTRL_WAIT(1, 6)  ; sqrt(clamped)
    S_LOP3_R            R28, R28, R26, LOP3_OR, CTRL_ALU(6) ; apply sign
    S_SEL_R             R28, RZ, R28, P2, CTRL_ALU(6)   ; 0 if s == 0

    ; g = sigmoid(R28)
    S_FMUL_I            R28, R28, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(0, 4)
    S_FADD_I            R28, R28, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R28, R28, CTRL_WR(0, 4)

    ; gated[stream_idx, d] = val[b, d] * g
    S_SHL_I             R15, R0, 2, CTRL_WAIT(1, 6)
.pg_wr_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .pg_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R8,  CTRL_WAIT(8, 1) ; val (last trip's STG read R16/R34)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R24, CTRL_ALU(6)   ; gated
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FMUL_R            R16, R16, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R28, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R28, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R28, CTRL_ALU(4)
    S_STG_E_128         R34, 0, R16, CTRL_RD(3, 6)
    S_BRA               .pg_wr_lp, PRED_PT, CTRL_ALU(5)
.pg_done:
    FINISH

; ============================================================================
; 7. k_ple_conv_add
;    Causal dilated depthwise conv (kern=4, dil=3, nhist=9) + SiLU + add3 + shift hist
;    Processes full batch sequentially per channel in registers (1 load + 1 store of hist!).
;    grid = ((hc_dim + 255) / 256, 1, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 R_va           (in-place [batch, hc_dim])
;    c0[0x168] u64 gated_va       ([batch, hc_dim])
;    c0[0x170] u64 norm_va        ([batch, hc_dim])
;    c0[0x178] u64 hist_va        ([hc_dim, 9], row-fastest: hist[ch*9 + r])
;    c0[0x180] u64 kw_f16_va      ([hc_dim, 4] f16: kw[ch*4 + k])
;    c0[0x188] u32 hc_dim         (8192)
;    c0[0x18c] u32 batch
; ============================================================================
KERNEL k_ple_conv_add
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; R_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; gated_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; norm_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; hist_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; kw_f16_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)         ; hc_dim
    S_MOV_C0            R15, 0x18c, CTRL_ALU(4)         ; batch

    S_IMAD_I            R2, R1, 256, R0, CTRL_WAIT(3, 6) ; ch
    S_ISETP_U32_R       CMP_GE, P0, R2, R14, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Advance pointers to channel ch
    S_IMAD_WIDE_U32_I   R4,  R2, 4,  R4,  CTRL_ALU(1)   ; R[0, ch]
    S_IMAD_WIDE_U32_I   R6,  R2, 4,  R6,  CTRL_ALU(1)   ; gated[0, ch]
    S_IMAD_WIDE_U32_I   R8,  R2, 4,  R8,  CTRL_ALU(1)   ; norm[0, ch]
    S_IMAD_WIDE_U32_I   R10, R2, 36, R10, CTRL_ALU(1)   ; hist[ch*9] (9*4=36B)
    S_IMAD_WIDE_U32_I   R12, R2, 8,  R12, CTRL_ALU(6)   ; kw_f16[ch*4] (4*2=8B)

    ; Load 4 F16 taps -> R16..R19 (f32)
    S_LDG_E_64          R30, R12, 0, CTRL_WR(0, 1)      ; R30=w0|w1, R31=w2|w3
    ; Load 9 history floats -> R20..R28
    S_LDG_E             R20, R10, 0,  CTRL_WR(1, 1)
    S_LDG_E             R21, R10, 4,  CTRL_WR(1, 1)
    S_LDG_E             R22, R10, 8,  CTRL_WR(1, 1)
    S_LDG_E             R23, R10, 12, CTRL_WR(1, 1)
    S_LDG_E             R24, R10, 16, CTRL_WR(1, 1)
    S_LDG_E             R25, R10, 20, CTRL_WR(1, 1)
    S_LDG_E             R26, R10, 24, CTRL_WR(1, 1)
    S_LDG_E             R27, R10, 28, CTRL_WR(1, 1)
    S_LDG_E             R28, R10, 32, CTRL_WR(1, 2)

    S_F16_TO_F32_H0     R16, R30, CTRL_WAIT(1, 1)       ; w0
    S_F16_TO_F32_H1     R17, R30, CTRL_ALU(1)           ; w1
    S_F16_TO_F32_H0     R18, R31, CTRL_ALU(1)           ; w2
    S_F16_TO_F32_H1     R19, R31, CTRL_ALU(1)           ; w3
    S_SHL_I             R36, R14, 2, CTRL_ALU(1)        ; row_stride_bytes = hc_dim * 4
    S_MOV_I             R37, 0, CTRL_WAIT(2, 4)         ; b = 0, wait bar 1 (hist)

.pc_lp:
    S_LDG_E             R29, R8, 0, CTRL_WR(0, 1)       ; h9 = norm[b, ch]
    S_LDG_E             R32, R6, 0, CTRL_WR(1, 1)       ; g  = gated[b, ch]
    S_LDG_E             R33, R4, 0, CTRL_WR(2, 2)       ; r  = R[b, ch]

    ; acc = w0*h0 + w1*h3 + w2*h6 + w3*h9
    S_FMUL_R            R34, R16, R20, CTRL_ALU(4)
    S_FFMA_R            R34, R17, R23, R34, CTRL_ALU(4)
    S_FFMA_R            R34, R18, R26, R34, CTRL_ALU(4)
    S_FFMA_R            R34, R19, R29, R34, CTRL_WAIT(1, 6) ; wait bar 0 (h9)

    ; silu(acc) = acc * sigmoid(acc)
    S_FMUL_I            R35, R34, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(3, 4)
    S_FADD_I            R35, R35, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R35, R35, CTRL_WR(3, 4)
    S_FMUL_R            R34, R34, R35, CTRL_WAIT(8, 6)  ; conv

    ; R[b, ch] = r + g + conv
    S_FADD_R            R33, R33, R32, CTRL_WAIT(6, 6)  ; wait bars 1+2 (g, r)
    S_FADD_R            R33, R33, R34, CTRL_ALU(6)
    S_STG_E             R4, 0, R33, CTRL_RD(5, 2)

    ; Shift history in registers: h0..h7 <- h1..h8, h8 <- h9
    S_MOV_R             R20, R21, CTRL_ALU(1)
    S_MOV_R             R21, R22, CTRL_ALU(1)
    S_MOV_R             R22, R23, CTRL_ALU(1)
    S_MOV_R             R23, R24, CTRL_ALU(1)
    S_MOV_R             R24, R25, CTRL_ALU(1)
    S_MOV_R             R25, R26, CTRL_ALU(1)
    S_MOV_R             R26, R27, CTRL_ALU(1)
    S_MOV_R             R27, R28, CTRL_ALU(1)
    S_MOV_R             R28, R29, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R4, R36, 1, R4, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R6, R36, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R36, 1, R8, CTRL_ALU(1)
    S_IADD3_I           R37, R37, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R37, R15, CTRL_YLD(13)
    S_BRA               .pc_lp, PRED_P0, CTRL_ALU(5)

    ; Write back updated 9 history floats
    S_STG_E             R10, 0,  R20, CTRL_ALU(1)
    S_STG_E             R10, 4,  R21, CTRL_ALU(1)
    S_STG_E             R10, 8,  R22, CTRL_ALU(1)
    S_STG_E             R10, 12, R23, CTRL_ALU(1)
    S_STG_E             R10, 16, R24, CTRL_ALU(1)
    S_STG_E             R10, 20, R25, CTRL_ALU(1)
    S_STG_E             R10, 24, R26, CTRL_ALU(1)
    S_STG_E             R10, 28, R27, CTRL_ALU(1)
    S_STG_E             R10, 32, R28, CTRL_ALU(6)
    FINISH

; ============================================================================
; 8. k_moe_gate_up_swiglu_iq4xs
;    High-throughput 4-warp/CTA fused IQ4_XS Gate+Up+SwiGLU for MoE experts!
;    Reads x ONCE per warp for both Gate and Up projections.
;    IQ4_XS block (256 elems = 136 bytes):
;      +0: d (fp16), +2: scales_h (u16), +4: scales_l (u32), +8: qs (128B)
;      8 sub-blocks of 32 elems (ib=0..7):
;        ls = ((sl >> (4*ib)) & 15) | (((sh >> (2*ib)) & 3) << 4)
;        dl = d * (float)(ls - 32)
;        lane 0..15 -> low nibble of qs[16*ib + lane], lane 16..31 -> high nibble of qs[16*ib + lane-16]
;    grid = ((N + 3) / 4, topk, batch), block = 128, regs = 64, shmem = 0x400
;    Same ABI as k_moe_gate_up_swiglu_q4k:
;      c0[0x160] u64 w_gate_va
;      c0[0x168] u64 w_up_va
;      c0[0x170] u64 x_va
;      c0[0x178] u64 y_va
;      c0[0x180] u64 ids_va
;      c0[0x188] u32 N (ffwidth)
;      c0[0x18c] u32 K (dim, mult of 256)
;      c0[0x190] u32 row_stride ((K / 256) * 136)
;      c0[0x194] u32 topk
; ============================================================================
KERNEL k_moe_gate_up_swiglu_iq4xs
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)  ; rank (0..topk-1)
    S_S2R               R3,  SR_CTAID_Z, CTRL_WR(3, 1)  ; tok (0..batch-1)

    ; Initialize 16-entry float kvalues_iq4nl LUT in SMEM[0..63]
    S_NOP               CTRL_WAIT(1, 1)                 ; wait R0 (tid)
    EMIT_INIT_IQ4NL_SMEM

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; w_gate_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; w_up_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R41, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)         ; ids_va
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_C0            R46, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x194, CTRL_ALU(4)         ; topk

    ; warp = tid >> 5, lane = tid & 31, row = cta_x*4 + warp
    S_SHF_R_U32_I       R12, R0, 5, CTRL_WAIT(14, 1)    ; wait bars 1..3
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R12, CTRL_ALU(6)     ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R44, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Load expert id = ids[tok * topk + rank]
    S_IMAD_R            R13, R3, R47, R2, CTRL_ALU(6)   ; slot = tok*topk + rank
    S_IMAD_WIDE_U32_I   R42, R13, 4, R42, CTRL_ALU(6)
    S_LDG_E             R14, R42, 0, CTRL_WR(0, 1)      ; eid (bar 0)

    ; y_ptr = y_va + (slot * N + row) * 4
    S_IMAD_R            R15, R13, R44, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R15, 4, R40, CTRL_ALU(1)

    ; x_ptr = x_va + (tok * K + lane) * 4
    S_IMAD_R            R15, R3, R45, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)

    ; Persistent lane helpers: R48 = lane & 15, P1 = (lane >= 16)
    S_LOP3_I            R48, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P1, R0, 16, CTRL_ALU(1)
    S_MOV_I             R49, 136, CTRL_ALU(1)           ; IQ4_XS block bytes
    S_MOV_I             R50, 1024, CTRL_ALU(1)          ; 256 floats = 1024 bytes

    ; w_gate_ptr & w_up_ptr = base + (eid * N + row) * row_stride
    S_IMAD_R            R14, R14, R44, R1, CTRL_WAIT(1, 6) ; wait bar 0 (eid)
    S_IMAD_WIDE_U32_R   R4, R14, R46, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R14, R46, R6, CTRL_ALU(4)

    S_MOV_I             R28, F32_ZERO, CTRL_ALU(1)      ; acc_gate
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)      ; acc_up
    S_MOV_I             R51, 0, CTRL_ALU(4)             ; k = 0

%assign Q4_IQ_PIPELINE 0
%ifdef SASS_SM120
%ifdef PP_Q4_IQ
    %assign Q4_IQ_PIPELINE 1
%endif
%endif
%if Q4_IQ_PIPELINE
    S_IADD3_I           R56, R48, 8, RZ, CTRL_ALU(1)    ; invariant qs lane offset
    S_MOV_I             R15, 0x4b000000, CTRL_ALU(1)   ; exact scale conversion bias

    ; Four slots per warp. Refill each slot for ib+4 after both FFMAs read x.
    ; Each slot has its own LDG barrier (1..4); LDS uses 0 and 5.
    %macro IQ4GU_LOAD 2
        S_LDG_E         (57 + %1), R8,  (%2)*128, CTRL_WR(1 + %1, 2)
        S_LDG_E_U8      (32 + %1), R52, (%2)*16,  CTRL_WR(1 + %1, 2)
        S_LDG_E_U8      (36 + %1), R54, (%2)*16,  CTRL_WR(1 + %1, 2)
    %endmacro

.iq4gu_blk:
    ; Keep the original 4-byte alignment. H0 is d; H1 holds scales_h.
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 2)
    S_LDG_E             R17, R4, 4, CTRL_WR(0, 2)
    S_LDG_E             R20, R6, 0, CTRL_WR(0, 2)
    S_LDG_E             R21, R6, 4, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R52, R56, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R56, 1, R6, CTRL_ALU(3)
    %assign _j 0
    %rep 4
        IQ4GU_LOAD _j, _j
        %assign _j _j+1
    %endrep
    S_F16_TO_F32_H0     R18, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R19, R20, CTRL_ALU(1)

    %assign _ib 0
    %rep 8
        %assign _j (_ib & 3)
        S_NOP               CTRL_WAIT(2 << _j, 1)       ; x and both qs for this slot
        ; Interleave nibble addressing and scale extraction. Shift the packed
        ; header's bits 16+2*ib directly into bits 4:5 of the mantissa.
        S_SHF_R_U32_I       (32 + _j), (32 + _j), 4, CTRL_ALU(1), PRED_P1
        S_SHF_R_U32_I       (36 + _j), (36 + _j), 4, CTRL_ALU(1), PRED_P1
        S_SHF_R_U32_I       R10, R16, 12+2*_ib, CTRL_ALU(1)
        S_SHF_R_U32_I       R11, R20, 12+2*_ib, CTRL_ALU(2)
        S_LOP3_I            R23, (32 + _j), 15, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I            R24, (36 + _j), 15, LOP3_AND, CTRL_ALU(1)
        S_SHF_R_U32_I       R12, R17, 4*_ib, CTRL_ALU(1)
        S_SHF_R_U32_I       R13, R21, 4*_ib, CTRL_ALU(2)
        S_SHL_I             R23, R23, 2, CTRL_ALU(1)
        S_SHL_I             R24, R24, 2, CTRL_ALU(1)
        S_LOP3_3I           R25, R12, 15, R15, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I           R26, R13, 15, R15, LOP3_AB_OR_C, CTRL_ALU(2)
        S_LDS               R30, R23, 0, CTRL_WR(0, 2)
        S_LDS               R31, R24, 0, CTRL_WR(5, 2)
        S_LOP3_3I           R25, R10, 0x30, R25, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I           R26, R11, 0x30, R26, LOP3_AB_OR_C, CTRL_ALU(4)
        S_FADD_I            R25, R25, 0xcb000020, CTRL_ALU(1)
        S_FADD_I            R26, R26, 0xcb000020, CTRL_ALU(3)
        S_FMUL_R            R25, R25, R18, CTRL_ALU(1)
        S_FMUL_R            R26, R26, R19, CTRL_ALU(3)
        S_FMUL_R            R30, R30, R25, CTRL_WAIT(1, 1)
        S_FMUL_R            R31, R31, R26, CTRL_WAIT(32, 3)
        S_FFMA_R            R28, R30, (57 + _j), R28, CTRL_ALU(1)
        S_FFMA_R            R29, R31, (57 + _j), R29, CTRL_ALU(1)
        %if _ib < 4
            IQ4GU_LOAD _j, _ib+4
        %endif
        %assign _ib _ib+1
    %endrep
    %unmacro IQ4GU_LOAD 2
%else
.iq4gu_blk:
    ; Load headers of Gate (R4) and Up (R6) super-blocks (136 B each)
    S_LDG_E_U16         R16, R4, 0, CTRL_WR(0, 1)       ; g_d (fp16)
    S_LDG_E_U16         R17, R4, 2, CTRL_WR(0, 1)       ; g_sh (u16)
    S_LDG_E             R18, R4, 4, CTRL_WR(0, 1)       ; g_sl (u32)
    S_LDG_E_U16         R19, R6, 0, CTRL_WR(1, 1)       ; u_d (fp16)
    S_LDG_E_U16         R20, R6, 2, CTRL_WR(1, 1)       ; u_sh (u16)
    S_LDG_E             R21, R6, 4, CTRL_WR(1, 2)       ; u_sl (u32)

    ; Lane qs pointers: R52 = R4 + 8 + (lane&15), R54 = R6 + 8 + (lane&15)
    S_IADD3_I           R56, R48, 8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R56, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R56, 1, R6, CTRL_ALU(2)

    S_F16_TO_F32_H0     R16, R16, CTRL_WAIT(1, 1)       ; g_d f32
    S_F16_TO_F32_H0     R19, R19, CTRL_WAIT(2, 4)       ; u_d f32

    ; Process 8 sub-blocks in 2 waves of 4 (batch-issue 12 LDGs per wave to hide VRAM latency!)
    %assign _half 0
    %rep 2
        %assign _base (_half * 4)
        %assign _j 0
        %rep 4
            %assign _ib (_base + _j)
            S_LDG_E     (57 + _j), R8,  _ib*128, CTRL_WR(2, 1)
            S_LDG_E_U8  (32 + _j), R52, _ib*16,  CTRL_WR(3, 1)
            S_LDG_E_U8  (36 + _j), R54, _ib*16,  CTRL_WR(4, 1)
            %assign _j _j+1
        %endrep

        %assign _j 0
        %rep 4
            %assign _ib (_base + _j)
            ; Compute g_ls = ((g_sl >> 4*ib) & 15) | (((g_sh >> 2*ib) & 3) << 4)
            %if _ib == 0
                S_LOP3_I    R25, R18, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R26, R17, 3,  LOP3_AND, CTRL_ALU(6)
            %else
                S_SHF_R_U32_I R25, R18, _ib*4, CTRL_ALU(1)
                S_SHF_R_U32_I R26, R17, _ib*2, CTRL_ALU(6)
                S_LOP3_I    R25, R25, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R26, R26, 3,  LOP3_AND, CTRL_ALU(6)
            %endif
            S_SHL_I         R26, R26, 4, CTRL_ALU(6)
            S_LOP3_R        R25, R25, R26, LOP3_OR, CTRL_ALU(6)
            ; Exact float(ls - 32) without XU pipe: (0x4b000000 | ls) + (-8388640.0f)
            S_LOP3_I        R25, R25, 0x4b000000, LOP3_OR, CTRL_ALU(6)
            S_FADD_I        R25, R25, 0xcb000020, CTRL_ALU(1)

            ; Compute u_ls = ((u_sl >> 4*ib) & 15) | (((u_sh >> 2*ib) & 3) << 4)
            %if _ib == 0
                S_LOP3_I    R26, R21, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R27, R20, 3,  LOP3_AND, CTRL_ALU(6)
            %else
                S_SHF_R_U32_I R26, R21, _ib*4, CTRL_ALU(1)
                S_SHF_R_U32_I R27, R20, _ib*2, CTRL_ALU(6)
                S_LOP3_I    R26, R26, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R27, R27, 3,  LOP3_AND, CTRL_ALU(6)
            %endif
            S_SHL_I         R27, R27, 4, CTRL_ALU(6)
            S_LOP3_R        R26, R26, R27, LOP3_OR, CTRL_ALU(6)
            S_LOP3_I        R26, R26, 0x4b000000, LOP3_OR, CTRL_ALU(6)
            S_FADD_I        R26, R26, 0xcb000020, CTRL_ALU(6)

            ; Decode nibbles -> SMEM LUT byte offset (code * 4); wait bars 3+4 once per wave
            %if _j == 0
                S_NOP       CTRL_WAIT(24, 1)
            %endif
            S_SHF_R_U32_I   (32 + _j), (32 + _j), 4, CTRL_ALU(1), PRED_P1
            S_SHF_R_U32_I   (36 + _j), (36 + _j), 4, CTRL_ALU(6), PRED_P1
            S_LOP3_I        R23, (32 + _j), 15, LOP3_AND, CTRL_ALU(1)
            S_LOP3_I        R24, (36 + _j), 15, LOP3_AND, CTRL_ALU(6)
            S_SHL_I         R23, R23, 2, CTRL_ALU(1)
            S_SHL_I         R24, R24, 2, CTRL_ALU(6)
            S_LDS           R30, R23, 0, CTRL_WR(0, 1)      ; kvalues[g_q] (bar 0)
            S_LDS           R31, R24, 0, CTRL_WR(5, 2)      ; kvalues[u_q] (bar 5)

            ; dl = d * (ls - 32), val = dl * kvalue, acc += val * x
            S_FMUL_R        R25, R25, R16, CTRL_ALU(1)      ; g_dl
            S_FMUL_R        R26, R26, R19, CTRL_ALU(6)      ; u_dl
            S_FMUL_R        R30, R30, R25, CTRL_WAIT(1, 1)  ; g_w (wait bar 0)
            S_FMUL_R        R31, R31, R26, CTRL_WAIT(32, 4) ; u_w (wait bar 5)
            S_FFMA_R        R28, R30, (57 + _j), R28, CTRL_WAIT((_j == 0) * 4, 1)
            S_FFMA_R        R29, R31, (57 + _j), R29, CTRL_ALU(4)
            %assign _j _j+1
        %endrep
        %assign _half _half+1
    %endrep
%endif
%undef Q4_IQ_PIPELINE

    S_IMAD_WIDE_U32_I   R4, R49, 1, R4, CTRL_ALU(1)     ; +136
    S_IMAD_WIDE_U32_I   R6, R49, 1, R6, CTRL_ALU(1)     ; +136
    S_IMAD_WIDE_U32_I   R8, R50, 1, R8, CTRL_ALU(1)     ; +1024
    S_IADD3_I           R51, R51, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R51, R45, CTRL_YLD(13)
    S_BRA               .iq4gu_blk, PRED_P0, CTRL_ALU(5)

    ; Warp reductions of R28 (gate) and R29 (up)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R28, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R28, R28, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R29, R29, R21, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; silu(gate) * up -> y_ptr
    S_FMUL_I            R20, R28, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(0, 4)
    S_FADD_I            R20, R20, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R20, R20, CTRL_WR(0, 4)
    S_FMUL_R            R28, R28, R20, CTRL_WAIT(1, 6)
    S_FMUL_R            R28, R28, R29, CTRL_ALU(6)
    S_STG_E             R40, 0, R28, CTRL_ALU(6)
    FINISH

%ifdef SASS_SM120 ; launched only by the SM120 host path
; ============================================================================
; 8b. k_moe_gate_up_swiglu_iq4xs_pairs
;    Same ABI, grid and block as k_moe_gate_up_swiglu_iq4xs, shmem = 0x900.
;    There a lane takes one weight of every sub-block, so all 32 lanes decode the
;    same eight scales. Here a lane takes eight weights of one sub-block: one
;    scale, one 32-bit word of codes, four table reads. The table maps a byte of
;    qs to the FP32 values of its two nibbles. The FP32 summation order differs.
;    Two block buffers: while one is computed, the next one loads.
; ============================================================================
%define IQ4_BLOCK_BYTES 136
%define IQ4_PAIRS 64            ; table offset, after the 16 code values
; %1 = buffer (0, 1), %2 = block offset, %3 = read barrier, %4 = predicate
%macro IQ4P_LOAD 4
    S_LDG_E_64  (16+16*%1), R4,  (%2*IQ4_BLOCK_BYTES), CTRL_WR_RD_WAIT((2*%1), %3, 0, 1), %4
    S_LDG_E_64  (18+16*%1), R6,  (%2*IQ4_BLOCK_BYTES), CTRL_WR_RD_WAIT((2*%1), %3, 0, 1), %4
    S_LDG_E     (20+16*%1), R12, (%2*IQ4_BLOCK_BYTES), CTRL_WR_RD_WAIT((2*%1), %3, 0, 1), %4
    S_LDG_E     (21+16*%1), R14, (%2*IQ4_BLOCK_BYTES), CTRL_WR_RD_WAIT((2*%1), %3, 0, 1), %4
    S_LDG_E_128 (24+16*%1), R8,  (%2*1024),      CTRL_WR_RD_WAIT((2*%1+1), %3, 0, 1), %4
    S_LDG_E_128 (28+16*%1), R8,  (%2*1024+64),   CTRL_WR_RD_WAIT((2*%1+1), %3, 0, 2), %4
%endmacro
; Add buffer %1 to R0 (gate) and R1 (up). Clobbers R22, R23, R38, R39, R48..63.
%macro IQ4P_BLOCK 1
    %assign _h (16+16*%1)
    %assign _x (24+16*%1)
    %assign _w 0
    %rep 2
        S_SHL_I         (48+8*_w), (_h+4+_w), 3, CTRL_WAIT((_w==0) << (2*%1), 1)
        S_SHF_R_U32_I   (50+8*_w), (_h+4+_w), 5,  CTRL_ALU(1)
        S_SHF_R_U32_I   (52+8*_w), (_h+4+_w), 13, CTRL_ALU(1)
        S_SHF_R_U32_I   (54+8*_w), (_h+4+_w), 21, CTRL_ALU(1)
        %assign _w _w+1
    %endrep
    ; Scale = d * (6-bit ls - 32)
    S_SHF_R_U32_R       R22, _h,     R10, CTRL_ALU(1)
    S_SHF_R_U32_R       R23, (_h+1), R11, CTRL_ALU(1)
    S_SHF_R_U32_R       R38, (_h+2), R10, CTRL_ALU(1)
    S_SHF_R_U32_R       R39, (_h+3), R11, CTRL_ALU(1)
    %assign _i 0
    %rep 8
        S_LOP3_I        (48+2*_i), (48+2*_i), 0x7f8, LOP3_AND, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_LOP3_I            R22, R22, 0x30, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 15,   LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x30, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 15,   LOP3_AND, CTRL_ALU(1)
    %assign _i 0
    %rep 8
        S_LDS_64        (48+2*_i), (48+2*_i), IQ4_PAIRS, CTRL_WR(4, 1)
        %assign _i _i+1
    %endrep
    S_LOP3_3I           R22, R22, 0x4b000000, R23, 0xfe, CTRL_ALU(1)
    S_LOP3_3I           R38, R38, 0x4b000000, R39, 0xfe, CTRL_ALU(1)
    S_F16_TO_F32_H0     _h, _h, CTRL_ALU(1)
    S_F16_TO_F32_H0     (_h+2), (_h+2), CTRL_ALU(4)
    S_FADD_I            R22, R22, 0xcb000020, CTRL_ALU(1)
    S_FADD_I            R38, R38, 0xcb000020, CTRL_ALU(6)
    S_FMUL_R            _h, _h, R22, CTRL_ALU(1)
    S_FMUL_R            (_h+2), (_h+2), R38, CTRL_ALU(6)
    S_FMUL_R            R22, R48, _x,     CTRL_WAIT(16 | (2 << (2*%1)), 1)
    S_FMUL_R            R23, R49, (_x+4), CTRL_ALU(1)
    S_FMUL_R            R38, R56, _x,     CTRL_ALU(1)
    S_FMUL_R            R39, R57, (_x+4), CTRL_ALU(2)
    %assign _i 1
    %rep 3
        S_FFMA_R        R22, (48+2*_i), (_x+_i),   R22, CTRL_ALU(1)
        S_FFMA_R        R23, (49+2*_i), (_x+4+_i), R23, CTRL_ALU(1)
        S_FFMA_R        R38, (56+2*_i), (_x+_i),   R38, CTRL_ALU(1)
        S_FFMA_R        R39, (57+2*_i), (_x+4+_i), R39, CTRL_ALU(2+(_i==3)*3)
        %assign _i _i+1
    %endrep
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FFMA_R            R0, R22, _h,     R0, CTRL_ALU(1)
    S_FFMA_R            R1, R38, (_h+2), R1, CTRL_ALU(4)
%endmacro

KERNEL k_moe_gate_up_swiglu_iq4xs_pairs
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)  ; rank
    S_S2R               R3,  SR_CTAID_Z, CTRL_WR(3, 1)  ; tok
    S_NOP               CTRL_WAIT(15, 1)
    EMIT_INIT_IQ4NL_SMEM
    ; Thread t fills the table's entries t and t + 128.
    S_LOP3_I            R16, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 4, CTRL_ALU(6)
    S_SHL_I             R16, R16, 2, CTRL_ALU(1)
    S_SHL_I             R17, R17, 2, CTRL_ALU(1)
    S_SHL_I             R22, R0, 3, CTRL_ALU(6)
    S_LDS               R18, R16, 0,  CTRL_WR(0, 2)
    S_LDS               R19, R17, 0,  CTRL_WR(0, 2)
    S_LDS               R21, R17, 32, CTRL_WR(0, 2)
    S_MOV_R             R20, R18, CTRL_WAIT(1, 6)
    S_STS_64            R22, IQ4_PAIRS,        R18, CTRL_RD(RB120(5), 2)
    S_STS_64            R22, (IQ4_PAIRS+1024), R20, CTRL_RD(RB120(5), 2)
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; w_gate_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; w_up_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)         ; ids_va
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_C0            R46, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x194, CTRL_ALU(4)         ; topk
    S_SHF_R_U32_I       R12, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R1, R1, 4, R12, CTRL_ALU(6)     ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R44, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R3, R47, R2, CTRL_ALU(6)   ; slot = tok*topk + rank
    S_IMAD_WIDE_U32_I   R42, R13, 4, R42, CTRL_ALU(6)
    S_LDG_E             R14, R42, 0, CTRL_WR(0, 1)      ; expert
    S_IMAD_R            R2, R13, R44, R1, CTRL_ALU(1)   ; output index
    S_SHF_R_U32_I       R16, R0, 2, CTRL_ALU(1)         ; sub-block
    S_LOP3_I            R17, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 16, RZ, CTRL_ALU(1)
    S_IMAD_R            R15, R3, R45, RZ, CTRL_ALU(6)
    S_IMAD_I            R17, R16, 128, R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R17, 1, R8, CTRL_ALU(1)     ; lane's first x
    S_SHL_I             R11, R16, 2, CTRL_ALU(1)        ; shift of the low scale bits
    S_IMAD_R            R14, R14, R44, R1, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_R   R4, R14, R46, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R14, R46, R6, CTRL_ALU(1)
    S_SHL_I             R10, R16, 1, CTRL_ALU(1)
    S_SHL_I             R17, R0, 2, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 12, RZ, CTRL_ALU(1)   ; shift of the high scale bits
    S_IADD3_I           R17, R17, 8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R17, 1, R4, CTRL_ALU(1)    ; lane's word of codes
    S_IMAD_WIDE_U32_I   R14, R17, 1, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R45, 8, CTRL_ALU(1)         ; blocks left
    S_ISETP_U32_I       CMP_NE, P3, R0, 0, CTRL_YLD(13)
    S_MOV_I             R0, F32_ZERO, CTRL_ALU(1)       ; acc_gate
    S_MOV_I             R1, F32_ZERO, CTRL_ALU(6)       ; acc_up
    IQ4P_LOAD 0, 0, 7, PRED_PT
.pair:
    S_ISETP_U32_I       CMP_GT, P1, R3, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R3, 2, CTRL_YLD(13)
    IQ4P_LOAD 1, 1, 7, PRED_P1
    IQ4P_BLOCK 0
    S_BRA               .sum, PRED_NP1, CTRL_ALU(5)
    IQ4P_LOAD 0, 2, RB120(5), PRED_P2
    IQ4P_BLOCK 1
    S_BRA               .sum, PRED_NP2, CTRL_ALU(5)
    ; Buffer 1 is consumed and the pending loads have read their pointers.
    S_MOV_I             R22, 1, CTRL_WAIT(WB120(32), 6)
    S_IMAD_WIDE_U32_I   R4,  R22, (2*IQ4_BLOCK_BYTES), R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R22, (2*IQ4_BLOCK_BYTES), R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R22, (2*IQ4_BLOCK_BYTES), R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R22, (2*IQ4_BLOCK_BYTES), R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R22, 2048, R8, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -2, RZ, CTRL_ALU(6)
    S_BRA               .pair, PRED_PT, CTRL_ALU(5)

.sum:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R0, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R1, _d, CTRL_WR(1, 4)
        S_FADD_R        R0, R0, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R1, R1, R21, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_EXIT              PRED_P3, CTRL_ALU(5)
    S_MOV_C0            R4, 0x178, CTRL_WAIT(15, 1)          ; y_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_FMUL_I            R20, R0, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(6)
    S_FADD_I            R20, R20, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R20, R20, CTRL_WR(0, 4)
    S_FMUL_R            R0, R0, R20, CTRL_WAIT(1, 6)
    S_FMUL_R            R0, R0, R1, CTRL_ALU(6)
    S_STG_E             R4, 0, R0, CTRL_ALU(6)
    FINISH

%endif

; ============================================================================
; 9. k_mtp_eh_combine
;    For MTP input: R_out[b, c, d] = e2[b, d] + h2[b, c, d]
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 e2_va          ([batch, dim])
;    c0[0x168] u64 h2_va          ([batch, 4*dim])
;    c0[0x170] u64 out_va         ([batch, 4*dim])
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_mtp_eh_combine
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)       ; e2[b, d]

    S_SHL_I             R14, R2, 2, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)

    %assign _c 0
    %rep 4
        S_LDG_E         R17, R6, 0, CTRL_WR(1, 4)
        %if _c == 0
            S_FADD_R    R17, R17, R16, CTRL_WAIT(3, 6)
        %else
            S_FADD_R    R17, R17, R16, CTRL_WAIT(2, 6)
        %endif
        S_STG_E         R8, 0, R17, CTRL_RD(5, 2)
        %if _c < 3
            S_IMAD_WIDE_U32_I R6, R15, 1, R6, CTRL_ALU(1)
            S_IMAD_WIDE_U32_I R8, R15, 1, R8, CTRL_WAIT(32, 6)
        %endif
        %assign _c _c+1
    %endrep
    FINISH

; ============================================================================
; 10. k_rmsnorm_sigmoid_heads
;     Qwen4 GDN output norm: y = rms_norm(o, eps) * ssm_norm * sigmoid(z)
;     grid = (hvalue, T, 1), block = 128, regs = 32, shmem = 0x400
; ============================================================================
KERNEL k_rmsnorm_sigmoid_heads
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(4)

    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(7, 6)
    S_IMAD_R            R14, R2, R12, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R0,  4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)

    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 1)
    S_LDG_E             R18, R8, 0, CTRL_WR(2, 1)

    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)

    ; Start sigmoid(z) = 1 / (1 + exp(-z))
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
    S_FFMA_I            R22, R22, 0x3c000000, R13, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R22, R22, CTRL_WR(4, 1)

    ; Finish sigmoid(z) = 1 / (1 + exp(-z)) (wait bar 3)
    S_FADD_I            R21, R21, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(3, 4)

    ; out = sout * inv_rms * w * sigmoid(z) (wait bars 1+3+4 = mask 26)
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(26, 4)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R21, CTRL_ALU(6)
    S_STG_E             R10, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; 11. k_gemv_q5k_1w
;     Turbo 4-warp/CTA (1 warp/row, 2-stage software pipelined) Q5_K GEMV!
;     Reuses EMIT_Q5K_COMPUTE_STAGE from kernels_decode.asm.
;     grid = ((M + 3) / 4, batch, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags (bit0=add_res)
; ============================================================================
KERNEL k_gemv_q5k_1w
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

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)      ; warp = tid >> 5
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane = tid & 31
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)      ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    ; Weight pointers: R6 = w_hdr, R10 = w_hdr + 48 + lane*4, R42 = w_hdr + 16 + (lane&7)*4
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_SHL_I             R5, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R12, 1, R6, CTRL_ALU(2)

    ; X pointer: x_va + (tok * K + (lane>>3)*64 + (lane&7)*4) * 4
    S_IMAD_R            R12, R37, R3, RZ, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(6)

    ; Prologue: load Stage A (hdr->R12..15, qs->R30, qh->R31) + x (R16..23)
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

.q5_1w_lp:
    S_LDG_E_128         R48, R6,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R52, R10, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R53, R42, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2), PRED_P1
    EMIT_Q5K_COMPUTE_STAGE 12, 30, 31, 2, 0
    S_BRA               .q5_1w_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R31, R42, 0, CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1
    EMIT_Q5K_COMPUTE_STAGE 48, 52, 53, 4, 0
    S_BRA               .q5_1w_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q5_1w_lp, PRED_PT, CTRL_ALU(5)

.q5_1w_done:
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
    S_BRA               .q5_1w_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q5_1w_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; 12. k_mtp_pack_eh
;     Pack [enorm(emb) (dim) | hnorm(R)[c] (dim)] into dst[b*4 + c, 2*dim]
;     so blk.40.nextn.eh_proj.weight (Q5_K, K=2*dim, N=dim) runs in ONE GEMV!
;     grid = ((dim + 255) / 256, 4, batch), block = 256, regs = 32, shmem = 0x400
;     c0[0x160] u64 emb_norm_va    ([batch, dim])
;     c0[0x168] u64 hid_norm_va    ([batch, 4*dim])
;     c0[0x170] u64 dst_va         ([batch*4, 2*dim])
;     c0[0x178] u32 dim
; ============================================================================
KERNEL k_mtp_pack_eh
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; c (0..3)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 1)   ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(15, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; emb_ptr = emb_va + (b * dim + d) * 4
    S_IMAD_R            R13, R3, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    ; stream = b * 4 + c
    S_IMAD_I            R14, R3, 4, R2, CTRL_ALU(6)
    ; hid_ptr = hid_va + (stream * dim + d) * 4
    S_IMAD_R            R15, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)
    ; dst_ptr = dst_va + (stream * 2*dim + d) * 4
    S_SHL_I             R16, R14, 1, CTRL_ALU(6)        ; stream * 2
    S_IMAD_R            R16, R16, R10, R12, CTRL_ALU(6) ; stream * 2*dim + d
    S_IMAD_WIDE_U32_I   R8, R16, 4, R8, CTRL_ALU(1)
    S_SHL_I             R17, R10, 2, CTRL_ALU(4)        ; dim * 4 bytes

    S_LDG_E             R18, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R19, R6, 0, CTRL_WR(1, 2)
    S_STG_E             R8, 0, R18, CTRL_WR_RD_WAIT(7, 5, 1, 2)
    S_IMAD_WIDE_U32_I   R8, R17, 1, R8, CTRL_WAIT(32, 6)
    S_STG_E             R8, 0, R19, CTRL_WAIT(2, 6)
    FINISH

; ============================================================================
; 13. k_vram_copy_128
;     High-bandwidth 128-bit GPU->GPU copy for MTP state snapshots/rollbacks.
;     grid = ((n_f32 + 1023) / 1024, 1, 1), block = 256, regs = 32, shmem = 0x400
;     c0[0x160] u64 dst_va
;     c0[0x168] u64 src_va
;     c0[0x170] u32 n_f32          (multiple of 4)
; ============================================================================
KERNEL k_vram_copy_128
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; dst_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; src_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(4)         ; n_f32

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)        ; idx = (cta*256 + tid) * 4
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 4)
    S_STG_E_128         R4, 0, R16, CTRL_WAIT(1, 6)
    FINISH

; ============================================================================
; 14. k_gemv_q8_b4
;     4-token shared-weight Q8_0 GEMV (reads every weight byte ONCE for batch=4!).
;     Supports any K % 32 == 0, flags bit0=add_res, bit1=mul_sigmoid(scale_va).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 48, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K, c0[0x180] u32 row_stride, c0[0x184] u32 flags
;     c0[0x188] u64 scale_va
; ============================================================================
%macro GEMV_Q8_BN 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R25, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R27, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

    S_SHF_R_U32_I       R23, R0, 5, CTRL_WAIT(3, 1)     ; warp = tid >> 5
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane = tid & 31
    S_IMAD_I            R1, R1, 4, R23, CTRL_ALU(6)     ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Weight pointers: R4 = w_va + row*row_stride, R6 = R4 + 2 + lane
    S_IMAD_WIDE_U32_R   R4, R1, R22, R4, CTRL_ALU(6)
    S_IADD3_I           R23, R0, 2, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R23, 1, R4, CTRL_ALU(1)

    ; X pointers: x0..x{NB-1} spaced by K*4 bytes
    S_SHL_I             R22, R3, 2, CTRL_ALU(6)         ; K * 4
    S_IMAD_WIDE_U32_I   R8, R0, 4, R8, CTRL_ALU(6)      ; x0
    S_IMAD_WIDE_U32_I   R10, R22, 1, R8, CTRL_ALU(6)    ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R12, R22, 1, R10, CTRL_ALU(6)   ; x2
    S_IMAD_WIDE_U32_I   R14, R22, 1, R12, CTRL_ALU(2)   ; x3
%endif
    S_SHF_R_U32_I       R3, R3, 5, CTRL_ALU(4)          ; n_blocks = K / 32

%%lp:
    S_LDG_E_U16         R16, R4,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_S8          R17, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R18, R8,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R19, R10, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
%if %2 == 4
    S_LDG_E             R20, R12, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R21, R14, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2)
%endif

    S_IMAD_WIDE_U32_I   R4,  R28, 34,  R4,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6,  R28, 34,  R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 128, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 128, R10, CTRL_ALU(1)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R12, R28, 128, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, 128, R14, CTRL_ALU(1)
%endif
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    S_F16_TO_F32_H0     R16, R16, CTRL_WAIT(2, 1)
    ; Exact float(s8) without XU pipe: ((q + 128) | 0x4b000000) + (-8388736.0f)
    S_IADD3_I           R17, R17, 128, RZ, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 0x4b000000, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R17, R17, 0xcb000080, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(6)      ; w = d * float(q)
    S_FFMA_R            R24, R16, R18, R24, CTRL_WAIT(4, 1)
%if %2 == 4
    S_FFMA_R            R25, R16, R19, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R16, R20, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R16, R21, R27, CTRL_ALU(4)
%else
    S_FFMA_R            R25, R16, R19, R25, CTRL_ALU(4)
%endif
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R24, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R25, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R26, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R27, _d, CTRL_WR(4, 4)
        S_FADD_R        R24, R24, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R25, R25, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R26, R26, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R27, R27, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R25, _d, CTRL_WR(2, 4)
        S_FADD_R        R24, R24, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R25, R25, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R22, 0x184, CTRL_ALU(1)         ; flags
    S_MOV_C0            R30, 0x188, CTRL_ALU(1)         ; scale_va
    S_MOV_C0            R31, 0x18c, CTRL_ALU(6)

    ; Optional mul_sigmoid(scale_va[0..NB-1]) when flags & 2
    S_LOP3_I            R23, R22, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R23, 0, CTRL_YLD(13)
    S_BRA               %%no_sig, PRED_P2, CTRL_ALU(5)
%if %2 == 4
    S_LDG_E_128         R16, R30, 0, CTRL_WR(1, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R18, R18, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R19, R19, CTRL_WR(4, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R18, R18, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R19, R19, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R19, R19, CTRL_WR(4, 4)
    S_FMUL_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R17, CTRL_WAIT(4, 1)
    S_FMUL_R            R26, R26, R18, CTRL_WAIT(8, 1)
    S_FMUL_R            R27, R27, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E_64          R16, R30, 0, CTRL_WR(1, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 4)
    S_FMUL_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R17, CTRL_WAIT(4, 6)
%endif
%%no_sig:
    ; Compute y0..y{NB-1} pointers
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)         ; M * 4
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)   ; y0
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)   ; y1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)   ; y2
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)   ; y3
%endif

    S_LOP3_I            R23, R22, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R23, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R25, R25, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R26, R26, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R27, R27, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R25, R25, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R24, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R25, CTRL_ALU(1)
    S_STG_E             R10, 0, R26, CTRL_ALU(1)
    S_STG_E             R12, 0, R27, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R25, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q8_BN k_gemv_q8_b4, 4
GEMV_Q8_BN k_gemv_q8_b2, 2

; ============================================================================
; 15. k_gemv_q5k_b4
;     4-token shared-weight Q5_K GEMV (reads every Q5_K block ONCE for batch=4!).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags
; ============================================================================
; Third argument: Qwen4 one-token EH projection. The four inputs share
; the first 2048 elements; c0[0x188] points at four 2048-wide hidden rows.
%macro GEMV_Q5K_BN 2-3 0
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    ; Weight pointers: R6 = w_hdr, R10 = w_qs, R42 = w_qh
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_SHL_I             R5, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R12, 1, R6, CTRL_ALU(2)

    ; X pointers: x0..x{NB-1} at lane offset + b * K * 4
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(6)      ; x0
%if %3
    ; Keep the lane offset. R54:R55 takes over from x0 after block 7.
    S_MOV_C0            R54, 0x188, CTRL_ALU(1)
    S_MOV_C0            R55, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R5, 1, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R28, 8192, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R28, 8192, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R28, 8192, R50, CTRL_ALU(2)
%else
    S_SHL_I             R5, R3, 2, CTRL_ALU(6)          ; K * 4
    S_IMAD_WIDE_U32_I   R48, R5, 1, R8,  CTRL_ALU(6)    ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R5, 1, R48, CTRL_ALU(6)    ; x2
    S_IMAD_WIDE_U32_I   R52, R5, 1, R50, CTRL_ALU(2)    ; x3
%endif
%endif

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(6)

%%lp:
    ; Load Q5_K weight block ONCE + x0
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    ; Wait bar 1 (mask 2): decode scales + mins + 8 float weights into R32..R39!
    S_SHF_R_U32_I       R31, R31, 4, CTRL_WAIT(2, PAD120(4, 1)), PRED_P4
    S_SHF_R_U32_I       R31, R31, 2, CTRL_ALU(PAD120(4, 1)), PRED_P5

    S_LOP3_I            R24, R31, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R31, 0x02020202, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R24, R24, 4, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R30, 4, CTRL_ALU(4)
    S_LOP3_3I           R30, R30, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1) ; 4x 5-bit q_lo
    S_LOP3_3I           R31, R26, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4) ; 4x 5-bit q_hi

    ; Decode header scales/mins (R12=d|dmin, R13..15=scales[0..11])
    S_SHF_R_U32_I       R24, R13, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, R14, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R58, R15, 4, CTRL_ALU(4), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(4), PRED_P4
    S_F16_TO_F32_H0     R26, R12, CTRL_ALU(1)           ; d
    S_LOP3_3I           R13, R15, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, R12, CTRL_ALU(1)           ; dmin
    S_LOP3_3I           R14, R58, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4), PRED_P4

    S_SHF_R_U32_I       R13, R13, 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R24, R13, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R14, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R58, R13, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R59, R14, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; sc_lo
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; m_lo
    S_FADD_I            R58, R58, F32_NEG_MAGIC_B1, CTRL_ALU(1) ; sc_hi
    S_FADD_I            R59, R59, F32_NEG_MAGIC_B1, CTRL_ALU(4) ; m_hi

    ; ds_lo = d*sc_lo (R24), dm_lo = -dmin*m_lo (R25), ds_hi = d*sc_hi (R58), dm_hi = -dmin*m_hi (R59)
    S_FMUL_R            R24, R26, R24, CTRL_ALU(1)
    S_FMUL_R            R25, R27, R25, CTRL_ALU(1)
    S_FMUL_R            R58, R26, R58, CTRL_ALU(1)
    S_FMUL_R            R59, R27, R59, CTRL_ALU(4)
    S_LOP3_I            R25, R25, 0x80000000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 0x80000000, LOP3_XOR, CTRL_ALU(6)

    ; Materialize 8 dequantized float weights: w_lo[0..3] -> R32..35, w_hi[0..3] -> R36..39
    S_SHF_R_U32_I       R12, R30, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R13, R31, 16, CTRL_ALU(4)
    S_LOP3_3I           R32, R30, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R30, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R12, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R12, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R31, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R37, R31, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R38, R13, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R39, R13, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(4)

    S_FADD_I            R32, R32, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R34, R34, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R37, R37, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R38, R38, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R39, R39, F32_NEG_MAGIC_B1, CTRL_ALU(4)

    S_FFMA_R            R32, R24, R32, R25, CTRL_ALU(1)
    S_FFMA_R            R33, R24, R33, R25, CTRL_ALU(1)
    S_FFMA_R            R34, R24, R34, R25, CTRL_ALU(1)
    S_FFMA_R            R35, R24, R35, R25, CTRL_ALU(1)
    S_FFMA_R            R36, R58, R36, R59, CTRL_ALU(1)
    S_FFMA_R            R37, R58, R37, R59, CTRL_ALU(1)
    S_FFMA_R            R38, R58, R38, R59, CTRL_ALU(1)
    S_FFMA_R            R39, R58, R39, R59, CTRL_ALU(4)

%if %3
    ; R3 already counts the remaining blocks. P2 is the switch point.
    S_ISETP_U32_I       CMP_EQ, P2, R3, 8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P3, R3, 8, CTRL_ALU(1)
%endif
    ; Token 0 dot product (wait bar 3 & 4 = mask 24)
    S_FFMA_R            R44, R32, R16, R44, CTRL_WAIT(24, 4)
    S_FFMA_R            R44, R33, R17, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R34, R18, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R19, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R20, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R37, R21, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R38, R22, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R39, R23, R44, CTRL_ALU(4)

%if %3
    ; All four lane accumulators are identical at the midpoint. Copy
    ; before any hidden-state FFMA, preserving the original summation.
    S_MOV_R             R8, R54, CTRL_ALU(1), PRED_P2
    S_MOV_R             R9, R55, CTRL_ALU(1), PRED_P2
    S_MOV_R             R45, R44, CTRL_ALU(1), PRED_P2
    S_MOV_R             R46, R44, CTRL_ALU(1), PRED_P2
    S_MOV_R             R47, R44, CTRL_ALU(1), PRED_P2
    S_BRA               %%lp, PRED_P3, CTRL_ALU(5)
%endif
    ; Token 1
    S_LDG_E_128         R16, R48, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R48, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R48, R28, 1024, R48, CTRL_WAIT(1, 2)
    S_FFMA_R            R45, R32, R16, R45, CTRL_WAIT(24, 4)
    S_FFMA_R            R45, R33, R17, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R34, R18, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R35, R19, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R36, R20, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R37, R21, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R38, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R39, R23, R45, CTRL_ALU(4)

%if %2 == 4
    ; Token 2
    S_LDG_E_128         R16, R50, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R50, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R50, R28, 1024, R50, CTRL_WAIT(1, 2)
    S_FFMA_R            R46, R32, R16, R46, CTRL_WAIT(24, 4)
    S_FFMA_R            R46, R33, R17, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R34, R18, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R35, R19, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R20, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R37, R21, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R38, R22, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R39, R23, R46, CTRL_ALU(4)

    ; Token 3
    S_LDG_E_128         R16, R52, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R52, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R52, R28, 1024, R52, CTRL_WAIT(1, 2)
    S_FFMA_R            R47, R32, R16, R47, CTRL_WAIT(24, 4)
    S_FFMA_R            R47, R33, R17, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R34, R18, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R35, R19, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R36, R20, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R37, R21, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R38, R22, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R39, R23, R47, CTRL_ALU(4)
%endif
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R44, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R46, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R47, _d, CTRL_WR(4, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R46, R46, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R47, R47, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)
%endif
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R46, R46, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R47, R47, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R44, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R45, CTRL_ALU(1)
    S_STG_E             R10, 0, R46, CTRL_ALU(1)
    S_STG_E             R12, 0, R47, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R45, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q5K_BN k_gemv_q5k_b4, 4
GEMV_Q5K_BN k_gemv_q5k_b2, 2
%ifdef SASS_SM120
%ifdef PP_Q4_MTP
GEMV_Q5K_BN k_mtp_eh_q5k, 4, 1
%endif
%endif

; ============================================================================
; 16. k_gemv_q6k_b4
;     4-token shared-weight Q6_K GEMV (reads lm_head / hc_up ONCE for batch=4!).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags
; ============================================================================
%macro GEMV_Q6K_BN 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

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
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(2)    ; ql ptr

    S_IMAD_I            R20, R16, 32, R19, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(2)    ; qh ptr

    S_IMAD_I            R20, R16, 8, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(2)    ; sc ptr

    S_SHL_I             R20, R17, 3, CTRL_ALU(6)
    S_IMAD_I            R20, R16, 512, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1, R8,  CTRL_ALU(6)   ; x0
    S_SHL_I             R20, R3, 2, CTRL_ALU(6)         ; K * 4
    S_IMAD_WIDE_U32_I   R48, R20, 1, R8,  CTRL_ALU(6)   ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R20, 1, R48, CTRL_ALU(6)   ; x2
    S_IMAD_WIDE_U32_I   R52, R20, 1, R50, CTRL_ALU(2)   ; x3
%endif

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

%%lp:
    S_LDG_E_U16         R16, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R17, R10, 32,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R18, R12, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_S8          R30, R14, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R31, R14, 2,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R32, R14, 4,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R33, R14, 6,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_U16         R34, R6,  208, CTRL_WR_RD_WAIT(2, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R28, Q6K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q6K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R28, Q6K_BLOCK_BYTES, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, Q6K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    ; Convert scales * d -> R30..R33
    S_IADD3_I           R30, R30, I32_MAGIC_S8_BIAS, RZ, CTRL_WAIT(4, 1)
    S_IADD3_I           R31, R31, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R32, R32, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R33, R33, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R34, CTRL_ALU(2)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(4)
    S_FMUL_R            R30, R30, R34, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R34, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R34, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(4)

    ; Group 1 (offset 0, scale R30)
    S_LDG_E_64          R20, R8,  0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 0, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 0, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_LOP3_I            R19, R18, 0x0303, LOP3_AND, CTRL_WAIT(2, 6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_LOP3_3I           R19, R16, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R30, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R30, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 2 (offset 128, scale R31)
    S_LDG_E_64          R20, R8,  128, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 128, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 128, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 128, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_LOP3_I            R19, R18, 0x0c0c, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)
    S_LOP3_3I           R19, R17, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R31, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R31, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 3 (offset 256, scale R32)
    S_LDG_E_64          R20, R8,  256, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 256, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 256, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 256, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_SHF_R_U32_I       R16, R16, 4, CTRL_ALU(1)
    S_LOP3_I            R19, R18, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R19, R16, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R32, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R32, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 4 (offset 384, scale R33) + advance x0..x{NB-1}
    S_LDG_E_64          R20, R8,  384, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 384, CTRL_WR_RD_WAIT(3, 0, 0, 2)
%if %2 == 4
    S_LDG_E_64          R24, R50, 384, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 384, CTRL_WR_RD_WAIT(4, 0, 0, 2)
%endif
    S_IMAD_WIDE_U32_I   R8,  R28, 1024, R8,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R48, R28, 1024, R48, CTRL_ALU(1)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R28, 1024, R50, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R28, 1024, R52, CTRL_ALU(1)
%endif
    S_SHF_R_U32_I       R17, R17, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R18, 2, CTRL_ALU(6)
    S_LOP3_I            R19, R18, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R19, R17, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R33, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R33, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R44, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R46, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R47, _d, CTRL_WR(4, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R46, R46, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R47, R47, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)
%endif
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R46, R46, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R47, R47, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R44, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R45, CTRL_ALU(1)
    S_STG_E             R10, 0, R46, CTRL_ALU(1)
    S_STG_E             R12, 0, R47, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R45, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q6K_BN k_gemv_q6k_b4, 4
GEMV_Q6K_BN k_gemv_q6k_b2, 2
