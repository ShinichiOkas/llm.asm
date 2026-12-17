; [GHI] Default-off P20 cuts that regressed on RTX 5090 silicon (opt-in via -DP20_*)
%ifndef P20_MOE_UNROLL
%define NO_P20_MOE_UNROLL
%endif
%ifndef P20_IMMA_64X64
%define NO_P20_IMMA_64X64
%endif
; P21: HADD2 Rd, Ra, imm_lo, imm_hi (two FP16 immediates as one u32; nvdisasm -b SM120
; prints HADD2 R0, R0, -1024, -1024 for 0xe400e400).
%macro S_HADD2_I 4-5 PRED_PT
    dq (0x0430 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (%4)
%endmacro
; ============================================================================
; [GHI] SM120-Specific Kernels for qwen35-moe (included under %ifdef SASS_SM120)
; Placed at the end of kernels.asm right after k_gemm_q4k_hmma_sm86 so
; existing SM120 kernel offsets do not shift.
; ============================================================================

; ============================================================================
; 4-col/warp DeltaNet prefill: 2x CTAs on 170 SMs (256 on 35B, 128 on 0.8B)
; and <=116 regs (+2=118 <= 128 -> 4 CTAs/SM).
; ============================================================================
DELTA_PREFILL k_delta128_prefill_c4, 4

; ============================================================================
; 2-col/warp DeltaNet prefill: 4x CTAs on 170 SMs (512 on 35B, 256 on 0.8B)
; Uses 64-bit (8B-aligned) v/out transfers so every warp is alignment-safe.
; ============================================================================
%macro DELTA_READ_C2 3
    S_LDG_E_128        %1, R6, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
    S_LDG_E_128        (%1+4), R4, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
    S_LDG_E            (%1+16), R10, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
    S_LDG_E            (%1+17), R12, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
    S_LDG_E_64         (%1+8), R8, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
%endmacro

%macro DELTA_DOT_C2 1
    S_FMUL_R R104, %1,     R32, CTRL_ALU(1)
    S_FMUL_R R105, %1,     R36, CTRL_ALU(3)
    S_FFMA_R R104, (%1+1), R33, R104, CTRL_ALU(1)
    S_FFMA_R R105, (%1+1), R37, R105, CTRL_ALU(3)
    S_FFMA_R R104, (%1+2), R34, R104, CTRL_ALU(1)
    S_FFMA_R R105, (%1+2), R38, R105, CTRL_ALU(3)
    S_FFMA_R R104, (%1+3), R35, R104, CTRL_ALU(1)
    S_FFMA_R R105, (%1+3), R39, R105, CTRL_ALU(4)
    %assign _mask 16
    %rep 5
        S_SHFL_BFLY R112, R104, _mask, CTRL_WR(0, 1)
        S_SHFL_BFLY R113, R105, _mask, CTRL_WR(0, 1)
        S_FADD_R R104, R104, R112, CTRL_WAIT(1, 1)
        S_FADD_R R105, R105, R113, CTRL_ALU(4)
        %assign _mask _mask >> 1
    %endrep
%endmacro

%macro DELTA_STEP_C2 2
    S_ISETP_U32_I      CMP_GT, P4, R3, 1, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I  R4, R18, 512, R4, CTRL_WAIT(34, 1)
    S_IMAD_WIDE_U32_I  R6, R18, 512, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I  R8, R20, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I  R10, R19, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I  R12, R19, 4, R12, CTRL_ALU(6)
    DELTA_READ_C2 %2, 2, PRED_P4
    DELTA_DOT_C2 %1
    S_FMUL_R R104, R104, (%1+16), CTRL_ALU(1)
    S_FMUL_R R105, R105, (%1+16), CTRL_ALU(4)
    S_FSUB_R R104, (%1+8), R104, CTRL_ALU(1)
    S_FSUB_R R105, (%1+9), R105, CTRL_ALU(4)
    S_FMUL_R R104, R104, (%1+17), CTRL_ALU(1)
    S_FMUL_R R105, R105, (%1+17), CTRL_ALU(4)
    %assign _i 0
    %rep 8
        S_FMUL_R (32+_i), (32+_i), (%1+16), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_FFMA_R (32+_i), (%1+(_i & 3)), (104+_i/4), (32+_i), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(4)
    DELTA_DOT_C2 (%1+4)
    S_FMUL_I R104, R104, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I R105, R105, F32_INV_SQRT128, CTRL_ALU(6)
    S_STG_E_64 R16, 0, R104, CTRL_RD(0, 1), PRED_P5
    S_IADD3_I R3, R3, -1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R19, 512, R16, CTRL_WAIT(1, 6)
%endmacro

KERNEL k_delta128_prefill_c2
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_C0            R18, 0x198, CTRL_ALU(1)
    S_MOV_C0            R19, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R3,  0x1a4, CTRL_ALU(4)

    S_SHF_R_U32_I       R22, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1,  R1, 4, R22, CTRL_ALU(6)
    S_SHL_I             R1,  R1, 1, CTRL_ALU(6)             ; v_base = warp_global * 2
    S_SHF_R_U32_I       R2,  R1, 7, CTRL_ALU(6)             ; h = v_base >> 7

    S_IADD3_I           R23, R18, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R23, R2, R23, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R21, R0, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R23, 128, R21, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R4,  R23, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R23, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R1,  4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R2,  4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R1,  4, R16, CTRL_ALU(1)
    S_IMAD_I            R23, R1, 128, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R23, 4, R14, CTRL_ALU(6)

    S_LDG_E_128         R32, R14, 0,   CTRL_WR(2, 1)
    S_LDG_E_128         R36, R14, 512, CTRL_WR(2, 1)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_ALU(6)
    DELTA_READ_C2       64, 2, PRED_PT
    S_NOP               CTRL_WAIT(4, 1)
.c2_loop:
    DELTA_STEP_C2       64, 84
    S_BRA               .c2_done, PRED_NP4, CTRL_ALU(5)
    DELTA_STEP_C2       84, 64
    S_BRA               .c2_loop, PRED_P4, CTRL_ALU(5)
.c2_done:
    S_STG_E_128         R14, 0,   R32, CTRL_ALU(4)
    S_STG_E_128         R14, 512, R36, CTRL_ALU(4)
    FINISH

; ============================================================================
; 128-bit vectorized FP32 SwiGLU (out[b, i] = silu(gate[b, i]) * up[b, i])
; grid = ((H + 1023) / 1024, B, 1), block = 256, regs = 32, shmem = 0x400
; c0[0x160] u64 out_va, 0x168 u64 gate_va, 0x170 u64 up_va, 0x178 u32 H
; ============================================================================
KERNEL k_swiglu_batch_f32
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 4)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; up_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)             ; H

    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R11, R11, 2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R11, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R12, R2, R10, R11, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)

    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R8, 0, CTRL_WR(1, 2)
    S_MOV_I             R14, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R15, F32_POS_80, CTRL_ALU(4)

    S_FMUL_I            R24, R16, F32_NEG_LOG2E, CTRL_WAIT(1, 1)
    S_FMUL_I            R25, R17, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R26, R18, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R27, R19, F32_NEG_LOG2E, CTRL_ALU(3)
    S_FMAX_R            R24, R24, R14, CTRL_ALU(1)
    S_FMAX_R            R25, R25, R14, CTRL_ALU(1)
    S_FMAX_R            R26, R26, R14, CTRL_ALU(1)
    S_FMAX_R            R27, R27, R14, CTRL_ALU(3)
    S_FMIN_R            R24, R24, R15, CTRL_ALU(1)
    S_FMIN_R            R25, R25, R15, CTRL_ALU(1)
    S_FMIN_R            R26, R26, R15, CTRL_ALU(1)
    S_FMIN_R            R27, R27, R15, CTRL_ALU(3)
    S_MUFU              MUFU_EX2, R24, R24, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(5, 2)
    S_FADD_I            R24, R24, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(16, 1)
    S_FADD_I            R27, R27, F32_ONE, CTRL_WAIT(32, 3)
    S_MUFU              MUFU_RCP, R24, R24, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R27, R27, CTRL_WR(5, 2)
    S_FMUL_R            R16, R16, R24, CTRL_WAIT(4, 1)
    S_FMUL_R            R17, R17, R25, CTRL_WAIT(8, 1)
    S_FMUL_R            R18, R18, R26, CTRL_WAIT(16, 1)
    S_FMUL_R            R19, R19, R27, CTRL_WAIT(32, 3)
    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(4)
    S_STG_E_128         R4, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; Split-K 64x64 HMMA Helpers (supports splits = 2, 4, 8; deterministic reduce)
; c0[0x160..0x190]: standard dense HMMA ABI
; c0[0x198] u32 k_slice   (K / splits; multiple of 256 for Q4/5/6K, 32 for F32)
; c0[0x19c] u32 splits_m1 (splits - 1)
; c0[0x1a0] u64 sk_part_va (tile * splits * 16384 + split * 16384 bytes)
; c0[0x1a8] u64 sk_ctr_va  (zero-init u32[tile]; auto-wraps via ATOMG.INC)
; ============================================================================
%macro EMIT_PF_GEMM_64x64_SETUP_SK 2
    EMIT_PF_GEMM_64x64_SETUP
    S_S2R               R17, SR_CTAID_Z, CTRL_WR(5, 1)      ; split
    S_MOV_C0            R15, 0x198, CTRL_ALU(6)             ; k_slice (replaces K!)
    S_IMAD_R            R18, R17, R15, RZ, CTRL_WAIT(32, 6) ; k_off = split * k_slice
    S_IMAD_WIDE_U32_I   R104, R18, 4, R104, CTRL_ALU(1)     ; g_x_ptr += k_off * 4
%if %2 > 0
    S_SHF_R_U32_I       R18, R18, %2, CTRL_ALU(6)           ; blk_off = k_off >> k_shift
%endif
    S_IMAD_WIDE_U32_I   R106, R18, %1, R106, CTRL_ALU(6)    ; g_blk_ptr += blk_off * blk_bytes
%endmacro

%macro EMIT_PF_GEMM_64x64_EPILOGUE_SK 1
    EMIT_PF_TRANSPOSE_TO_SMEM

    S_S2R               R24, SR_CTAID_Z, CTRL_WR(5, 1)      ; split (bar 5)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; scale_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; flags
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)             ; B
    S_MOV_C0            R38, 0x19c, CTRL_ALU(1)             ; splits_m1
    S_MOV_C0            R26, 0x1a0, CTRL_ALU(1)             ; P_va
    S_MOV_C0            R27, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R36, 0x1a8, CTRL_ALU(1)             ; ctr_va
    S_MOV_C0            R37, 0x1ac, CTRL_ALU(6)

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)  ; m4_idx (0..15)
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; b_loc  (0..7)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4,..,60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)   ; m_glob (wait bar 1+2)
    S_SHL_I             R22, R2, 6, CTRL_ALU(1)             ; b_base
    S_IMAD_I            R39, R1, 8, R2, CTRL_ALU(6)         ; tile = bm*8 + bn
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)       ; &Y[0, m_glob]
    S_IMAD_R            R40, R39, R38, R39, CTRL_ALU(1)     ; tile * splits
    S_IMAD_I            R30, R20, 64, R19, CTRL_ALU(6)      ; b_loc*64 + m_loc
    S_IADD3_R           R41, R40, R24, RZ, CTRL_WAIT(32, 6) ; tile*splits + split (wait bar 5)
    S_IMAD_I            R40, R40, 4096, R30, CTRL_ALU(1)
    S_IMAD_I            R41, R41, 4096, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R40, 4, R26, CTRL_ALU(1)       ; &P[tile*splits + 0, b_loc, m_loc]
    S_IMAD_WIDE_U32_I   R44, R41, 4, R26, CTRL_ALU(1)       ; &P[tile*splits + split, b_loc, m_loc]

    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)
%assign _ski 0
%rep 8
    S_LDS_128           (R64 + 4*_ski), R23, (2048*_ski), CTRL_WR(0, 1)
%assign _ski _ski + 1
%endrep
    S_STG_E_128         R44, 0, R64, CTRL_RD_WAIT(2, 1, 1)
%assign _ski 1
%rep 7
    S_STG_E_128         R44, (2048*_ski), (R64 + 4*_ski), CTRL_RD(2, 1)
%assign _ski _ski + 1
%endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R36, R39, 4, R36, CTRL_ALU(6)
    S_MEMBAR_ALL_GPU    CTRL_WAIT(4, 6)
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ATOMG_E_INC_STRONG_GPU R42, R36, R38, CTRL_WR(0, 2), PRED_P0
    S_STS               RZ, 0, R42, CTRL_RD_WAIT(3, 1, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_LDS               R42, RZ, 0, CTRL_WR(0, 2)
    S_ISETP_U32_R       CMP_NE, P1, R42, R38, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P1, CTRL_ALU(5)

    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R17, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)     ; P5 = add_res
    S_ISETP_U32_I       CMP_NE, P4, R27, 0, CTRL_YLD(13)    ; P4 = mul_sigmoid
    S_MOV_I             R25, 0, CTRL_ALU(1)                 ; b_iter = 0..7
    S_MOV_I             R50, 1, CTRL_ALU(6)

%ifdef PP_SPLIT_BURST
    ; The native K-quant launches use exactly two splits. For complete
    ; tiles, overlap four pairs of partial reads with residual loads.
    ; Keep the scalar loop for tails, sigmoid and other split counts.
    S_ISETP_U32_I       CMP_NE, P1, R38, 1, CTRL_YLD(13)
    S_BRA               .%1_sk_lp, PRED_P1, CTRL_ALU(5)
    S_BRA               .%1_sk_lp, PRED_P4, CTRL_ALU(5)
    S_IADD3_I           R26, R22, 64, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P1, R26, R18, CTRL_YLD(13)
    S_BRA               .%1_sk_lp, PRED_P1, CTRL_ALU(5)
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)

.%1_sk_four:
    S_NOP               CTRL_WAIT(4, 1)                    ; previous stores
%assign _i 0
%rep 4
    S_LDG_E_128_STRONG_GPU (R52+4*_i), R46, (2048*_i), CTRL_WR(0, 1)
    S_LDG_E_128_STRONG_GPU (R68+4*_i), R46, (16384+2048*_i), CTRL_WR(0, 1)
%if _i > 0
    S_IMAD_WIDE_U32_I   (R28+2*_i), R16, (32*_i), R28, CTRL_ALU(6)
%endif
    S_LDG_E_128         (R84+4*_i), (R28+2*_i), 0, CTRL_WR(1, 1), PRED_P5
%assign _i _i + 1
%endrep
    S_NOP               CTRL_WAIT(3, 1)
%assign _i 0
%rep 16
    S_FADD_R            (R52+_i), (R52+_i), (R68+_i), CTRL_ALU(1)
%assign _i _i + 1
%endrep
%assign _i 0
%rep 16
    S_FADD_R            (R52+_i), (R52+_i), (R84+_i), CTRL_ALU(1), PRED_P5
%assign _i _i + 1
%endrep
    S_IADD3_I           R25, R25, 4, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 8, CTRL_YLD(13)
%assign _i 0
%rep 4
    S_STG_E_128         (R28+2*_i), 0, (R52+4*_i), CTRL_RD(2, 1)
%assign _i _i + 1
%endrep
    S_IMAD_WIDE_U32_I   R46, R50, 8192, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R16, 128, R28, CTRL_WAIT(4, 6)
    S_BRA               .%1_sk_four, PRED_P1, CTRL_ALU(5)
    S_BRA               .%1_sk_done, PRED_PT, CTRL_ALU(5)
%endif

.%1_sk_lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)      ; b_glob
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)
    S_BRA               .%1_sk_done, PRED_NP0, CTRL_ALU(5)

    S_MOV_R             R4, R46, CTRL_WAIT(4, 1)            ; wait prev STG rd bar 2
    S_MOV_R             R5, R47, CTRL_ALU(6)
    S_LDG_E_128_STRONG_GPU R32, R4, 0, CTRL_WR_RD_WAIT(0, 4, 0, 2)
    S_MOV_R             R48, R38, CTRL_ALU(6)               ; rem = splits - 1
.%1_sk_slp:
    S_IMAD_WIDE_U32_I   R4, R50, 16384, R4, CTRL_WAIT(16, 6) ; wait rd bar 4
    S_LDG_E_128_STRONG_GPU R64, R4, 0, CTRL_WR_RD_WAIT(1, 4, 0, 2)
    S_IADD3_I           R48, R48, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R48, 0, CTRL_YLD(13)
    S_FADD_R            R32, R32, R64, CTRL_WAIT(3, 1)
    S_FADD_R            R33, R33, R65, CTRL_ALU(1)
    S_FADD_R            R34, R34, R66, CTRL_ALU(1)
    S_FADD_R            R35, R35, R67, CTRL_ALU(4)
    S_BRA               .%1_sk_slp, PRED_P2, CTRL_ALU(5)

    S_IMAD_R            R30, R26, R16, RZ, CTRL_WAIT(16, 6) ; wait rd bar 4
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[b_glob, m_glob]

    S_BRA               .%1_sk_chk_add, PRED_NP4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R42, R26, 4, R14, CTRL_ALU(6)
    S_LDG_E             R40, R42, 0, CTRL_WR(3, 4)
    S_FMUL_I            R40, R40, F32_NEG_LOG2E, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_EX2, R40, R40, CTRL_WR(3, 4)
    S_FADD_I            R40, R40, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R40, R40, CTRL_WR(3, 4)
    S_FMUL_R            R32, R32, R40, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R33, R40, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R40, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R40, CTRL_ALU(4)

.%1_sk_chk_add:
    S_BRA               .%1_sk_store, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R64, R28, 0, CTRL_WR(1, 4)
    S_FADD_R            R32, R32, R64, CTRL_WAIT(2, 1)
    S_FADD_R            R33, R33, R65, CTRL_ALU(1)
    S_FADD_R            R34, R34, R66, CTRL_ALU(1)
    S_FADD_R            R35, R35, R67, CTRL_ALU(4)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)
    S_BRA               .%1_sk_next, PRED_PT, CTRL_ALU(5)

.%1_sk_store:
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)

.%1_sk_next:
    S_IADD3_I           R20, R20, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R50, 2048, R46, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 8, CTRL_YLD(13)
    S_BRA               .%1_sk_lp, PRED_P1, CTRL_ALU(5)

.%1_sk_done:
    S_NOP               CTRL_WAIT(4, 1)
    FINISH
%endmacro

; --- Split-K Q4_K HMMA ---
KERNEL k_gemm_q4k_hmma_sk
    EMIT_PF_GEMM_64x64_SETUP_SK Q4K_BLOCK_BYTES, 8

    S_SHL_I             R20, R14, 4, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 6, CTRL_ALU(1)
    S_MOV_I             R110, 0, CTRL_ALU(1)
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)
    S_MOV_I             R115, 0xe400e400, CTRL_ALU(1)
    S_MOV_I             R116, 0x54005400, CTRL_ALU(1)
    S_MOV_I             R117, 0xd400d400, CTRL_ALU(1)
    S_MOV_I             R118, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R119, F32_MAGIC_B1, CTRL_ALU(6)

    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1)
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_Q4K_UNPACK_HDR 2
    EMIT_PF_Q4K_DEQUANT_16_STORE 0, 1, 0, Q4K_STREAM
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

.q4sk_lp:
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_HMMA_64x64_BK32_DB 0
    EMIT_PF_Q4K_DEQUANT_16_STORE 1, 0, 0x2000, Q4K_STREAM
    EMIT_PF_PACK_STORE_X16 16, 0x2000

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

%if !Q4K_STREAM
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
%endif
    S_BRA               .q4sk_no_pf, PRED_NP4, CTRL_ALU(5)

%if !Q4K_STREAM
    S_LOP3_I            R0, R110, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R106, R112, Q4K_BLOCK_BYTES, R106, CTRL_WAIT(WB120(2), 1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 48, R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(6), PRED_NP5

%endif
    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1), PRED_P5
%if !Q4K_STREAM
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
%endif
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.q4sk_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB 0x2000
    S_BRA               .q4sk_ep, PRED_NP4, CTRL_ALU(5)

    S_BRA               .q4sk_same_sb, PRED_NP5, CTRL_ALU(5)
    EMIT_PF_Q4K_UNPACK_HDR 2
.q4sk_same_sb:
    EMIT_PF_Q4K_DEQUANT_16_STORE 0, 1, 0, Q4K_STREAM
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .q4sk_lp, PRED_PT, CTRL_ALU(5)

.q4sk_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE_SK q4sk

; --- Split-K Q5_K HMMA ---
KERNEL k_gemm_q5k_hmma_sk
    EMIT_PF_GEMM_64x64_SETUP_SK Q5K_BLOCK_BYTES, 8

%if !PF_Q5K_PACKED
    S_ISETP_U32_I       CMP_NE, P6, R14, 0, CTRL_ALU(1)
%endif
    S_SHL_I             R20, R14, 4, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 48, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 6, CTRL_ALU(1)
    S_MOV_I             R110, 0, CTRL_ALU(1)
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)
    S_MOV_I             R115, 0xe400e400, CTRL_ALU(1)
%if PF_Q5K_PACKED
    S_MOV_I             R116, 0x54545454, CTRL_ALU(1)
%else
    S_MOV_I             R116, 0x54005400, CTRL_ALU(1)
%endif
    S_MOV_I             R117, 0xd400d400, CTRL_ALU(1)
    S_MOV_I             R118, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R119, F32_MAGIC_B1, CTRL_ALU(6)

%if PF_Q5K_PACKED
    EMIT_PF_Q5K_PREFETCH
%else
    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1)
%endif
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_Q4K_UNPACK_HDR 2
%if !PF_Q5K_PACKED
    S_LDG_E_128         R52, R106, 16, CTRL_WR(1, 1), PRED_NP6
    S_LDG_E_128         R52, R106, 32, CTRL_WR(1, 1), PRED_P6
%endif
    EMIT_PF_Q5K_DEQUANT_16_STORE 0, 3, 0, PF_Q5K_PACKED
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

.q5sk_lp:
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_HMMA_64x64_BK32_DB 0
%if PF_Q5K_PACKED
    EMIT_PF_Q5K_HIGH_STAGE
%else
    EMIT_PF_Q5K_DEQUANT_16_STORE 1, 0, 0x2000
%endif
    EMIT_PF_PACK_STORE_X16 16, 0x2000

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

%if !PF_Q5K_PACKED
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
%endif
    S_BRA               .q5sk_no_pf, PRED_NP4, CTRL_ALU(5)

%if !PF_Q5K_PACKED
    S_LOP3_I            R0, R110, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
%endif

    S_IMAD_WIDE_U32_I   R106, R112, Q5K_BLOCK_BYTES, R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 80, R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(6), PRED_NP5

%if PF_Q5K_PACKED
    EMIT_PF_Q5K_PREFETCH PRED_P5
%else
    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1), PRED_P5
%endif
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.q5sk_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB 0x2000
    S_BRA               .q5sk_ep, PRED_NP4, CTRL_ALU(5)

    S_BRA               .q5sk_same_sb, PRED_NP5, CTRL_ALU(5)
    EMIT_PF_Q4K_UNPACK_HDR 2
%if !PF_Q5K_PACKED
    S_LDG_E_128         R52, R106, 16, CTRL_WR(1, 1), PRED_NP6
    S_LDG_E_128         R52, R106, 32, CTRL_WR(1, 1), PRED_P6
%endif
.q5sk_same_sb:
    EMIT_PF_Q5K_DEQUANT_16_STORE 0, 3, 0, PF_Q5K_PACKED
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .q5sk_lp, PRED_PT, CTRL_ALU(5)

.q5sk_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE_SK q5sk

; --- Split-K Q6_K HMMA ---
KERNEL k_gemm_q6k_hmma_sk
    EMIT_PF_GEMM_64x64_SETUP_SK Q6K_BLOCK_BYTES, 8

    S_MOV_R             R113, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 5, CTRL_ALU(1)
    S_MOV_I             R110, 0, CTRL_ALU(1)
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)
    S_MOV_I             R115, 0xe420e420, CTRL_ALU(6)

    EMIT_PF_Q6K_LOAD
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_Q6K_DEQUANT_16_STORE
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.q6sk_lp:
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .q6sk_no_pf, PRED_NP4, CTRL_ALU(5)

    S_LOP3_I            R0, R110, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R106, R112, Q6K_BLOCK_BYTES, R106, CTRL_ALU(6), PRED_P5
    EMIT_PF_Q6K_LOAD
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.q6sk_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .q6sk_ep, PRED_NP4, CTRL_ALU(5)

    EMIT_PF_Q6K_DEQUANT_16_STORE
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
    S_BRA               .q6sk_lp, PRED_PT, CTRL_ALU(5)

.q6sk_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE_SK q6sk

; --- Split-K F32 HMMA (attacks 35B 256x2048 router: 32 CTAs -> 256 CTAs!) ---
KERNEL k_gemm_f32_hmma_sk
    EMIT_PF_GEMM_64x64_SETUP_SK 4, 0

    S_SHL_I             R20, R14, 6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R106, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 5, CTRL_ALU(1)
    S_MOV_I             R110, 0, CTRL_ALU(6)

    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R56, R106, 32, CTRL_WR(0, 1)
    S_LDG_E_128         R60, R106, 48, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_F32_W_PACK_STORE
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.f32sk_lp:
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .f32sk_no_pf, PRED_NP4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R106, R112, 128, R106, CTRL_ALU(6)
    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R56, R106, 32, CTRL_WR(0, 1)
    S_LDG_E_128         R60, R106, 48, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.f32sk_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .f32sk_ep, PRED_NP4, CTRL_ALU(5)

    EMIT_PF_F32_W_PACK_STORE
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
    S_BRA               .f32sk_lp, PRED_PT, CTRL_ALU(5)

.f32sk_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE_SK f32sk

; ============================================================================
; Zero-Atomic Deterministic Fast MoE Bucketing (32 CTAs x 128 slots = 4096)
; Preserves 100% bit-exact ascending slot order per expert & compact tile table.
; Every load of a buffer an earlier kernel of the chain wrote (router ids and
; probabilities, pass 1 counts, pass 2 offsets) is .STRONG.GPU: on SM120 the
; chained QMD's L1 invalidate can land after a CTA's first loads (PORTING_SM120 3.6).
; ============================================================================
; Pass 1: block histogram (grid=(nblk,1,1), block=128, regs=32, shmem=0x400)
;   c0[0x160] u64 sids_va, c0[0x168] u64 bhist_va ([nblk, 256] u32), c0[0x170] u32 total_slots
KERNEL k_moe_bucket_fast_p1
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; sids_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; bhist_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(4)              ; total_slots

    S_IMAD_I            R9, R1, 128, R0, CTRL_WAIT(3, 6)    ; slot = cta*128 + tid
    S_ISETP_U32_R       CMP_LT, P0, R9, R8, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R4, R9, 4, R4, CTRL_ALU(6), PRED_P0
    S_LDG_E_STRONG_GPU  R10, R4, 0, CTRL_WR(0, 4), PRED_P0  ; router output: L2, not a stale L1 line
    S_MOV_I             R10, 0xffffffff, CTRL_ALU(6), PRED_NP0
    S_SHL_I             R11, R0, 2, CTRL_ALU(6)
    S_STS               R11, 0, R10, CTRL_RD_WAIT(RB120(3), 1, 4)
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)

    ; Each thread tid counts expert e0 = tid and e1 = tid + 128 via broadcast LDS.128
    S_MOV_R             R12, R0, CTRL_ALU(1)                ; e0
    S_IADD3_I           R13, R0, 128, RZ, CTRL_ALU(1)       ; e1
    S_MOV_I             R14, 0, CTRL_ALU(1)                 ; c0
    S_MOV_I             R15, 0, CTRL_ALU(1)                 ; c1
    S_MOV_I             R20, 0, CTRL_ALU(6)                 ; j_off = 0..508 step 16
.bp1_lp:
    S_LDS_128           R16, R20, 0, CTRL_WR_RD_WAIT(0, RB120(3), 0, 2)
    S_IADD3_I           R20, R20, 16, RZ, CTRL_WAIT(WB120(8), 1)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _bi 0
    %rep 4
        S_ISETP_U32_R   CMP_EQ, P1, (16+_bi), R12, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_EQ, P2, (16+_bi), R13, CTRL_YLD(13)
        S_IADD3_I       R14, R14, 1, RZ, CTRL_ALU(1), PRED_P1
        S_IADD3_I       R15, R15, 1, RZ, CTRL_ALU(6), PRED_P2
        %assign _bi _bi + 1
    %endrep
    S_ISETP_U32_I       CMP_LT, P3, R20, 512, CTRL_YLD(13)
    S_BRA               .bp1_lp, PRED_P3, CTRL_ALU(5)

    S_IMAD_I            R22, R1, 256, R0, CTRL_ALU(6)       ; cta*256 + e0
    S_IMAD_WIDE_U32_I   R6, R22, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0,   R14, CTRL_ALU(1)
    S_STG_E             R6, 512, R15, CTRL_ALU(6)
    FINISH

; Pass 2: per-block exclusive scan + global Kogge-Stone + compact tile table
;   grid=(1,1,1), block=256, regs=32, shmem=0x800
;   c0[0x160] u64 bhist_va, c0[0x168] u64 s_exp_cnt_va, c0[0x170] u64 s_exp_off_va
;   c0[0x178] u32 experts, c0[0x17c] u32 nblk
KERNEL k_moe_bucket_fast_p2
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)              ; bhist_va
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; s_exp_cnt_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; s_exp_off_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)              ; experts
    S_MOV_C0            R9, 0x17c, CTRL_ALU(4)              ; nblk

    S_SHL_I             R12, R0, 2, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LT, P0, R0, R8, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R2, R0, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_ALU(1)                 ; running sum
    S_MOV_I             R28, 1, CTRL_ALU(6)
    S_BRA               .bp2_scan, PRED_NP0, CTRL_ALU(5)

.bp2_blk:
    S_LDG_E_STRONG_GPU  R11, R2, 0, CTRL_WR(0, 4)           ; pass 1 counts (L2)
    S_STG_E             R2, 0, R10, CTRL_RD_WAIT(4, 1, 1)   ; wait LDG bar 0 before overwriting [R2]!
    S_IADD3_I           R9, R9, -1, RZ, CTRL_ALU(6)
    S_IADD3_R           R10, R10, R11, RZ, CTRL_WAIT(16, 6) ; wait STG rd bar 4 before R10/R2 update!
    S_IMAD_WIDE_U32_I   R2, R28, 1024, R2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R9, 0, CTRL_YLD(13)
    S_BRA               .bp2_blk, PRED_P1, CTRL_ALU(5)
    S_STG_E             R4, 0, R10, CTRL_ALU(6)

.bp2_scan:
    S_MOV_R             R11, R10, CTRL_ALU(1)               ; orig_cnt
    S_STS               R12, 0, R10, CTRL_RD(RB120(3), 6)
    S_MOV_I             R13, 0,     CTRL_ALU(1)
    S_MOV_I             R14, 0x400, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)

    %assign _d 1
    %rep 8
        S_ISETP_U32_I   CMP_GE, P1, R0, _d, CTRL_YLD(13)
        S_IADD3_R       R15, R13, R12, RZ, CTRL_ALU(6)
        S_IADD3_I       R16, R15, -(_d * 4), RZ, CTRL_ALU(6)
        S_LDS           R17, R15, 0, CTRL_WR(0, 1)
        S_LDS           R18, R16, 0, CTRL_WR(0, 4), PRED_P1
        S_NOP           CTRL_WAIT(1, 1)
        S_IADD3_R       R17, R17, R18, RZ, CTRL_ALU(6), PRED_P1
        S_IADD3_R       R19, R14, R12, RZ, CTRL_ALU(6)
        S_STS           R19, 0, R17, CTRL_RD(RB120(3), 6)
        S_LOP3_I        R13, R13, 0x400, LOP3_XOR, CTRL_ALU(1)
        S_LOP3_I        R14, R14, 0x400, LOP3_XOR, CTRL_ALU(6)
        S_BAR_SYNC      CTRL_WAIT(WB120(8), 6)
        %assign _d (_d << 1)
    %endrep

    S_ISUB_R            R17, R17, R11, CTRL_ALU(6)          ; exclusive s_exp_off[e]
    S_STG_E             R6, 0, R17, CTRL_ALU(6), PRED_P0
    S_EXIT              PRED_NP0, CTRL_ALU(4)
    S_SHF_R_U32_I       R18, R17, 6, CTRL_ALU(1)
    S_IADD3_R           R19, R17, R11, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R19, 6, CTRL_ALU(1)
    S_IADD3_R           R21, R18, R0, RZ, CTRL_ALU(6)
    S_ISUB_R            R19, R19, R18, CTRL_ALU(1)
    S_MOV_C0            R22, 0x170, CTRL_ALU(1)
    S_MOV_C0            R23, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R21, 16, R22, CTRL_ALU(1)
    S_MOV_R             R24, R0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_R             R26, R11, CTRL_ALU(1)
    S_MOV_R             R27, R17, CTRL_ALU(6)
.bp2_jobs:
    S_STG_E_128         R22, 2048, R24, CTRL_RD(2, 1)
    S_IADD3_I           R19, R19, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R19, 0xffffffff, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_IADD3_I           R25, R25, 64, RZ, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R22, R28, 16, R22, CTRL_ALU(6)
    S_BRA               .bp2_jobs, PRED_PT, CTRL_ALU(5)
    FINISH

%ifndef NO_P22_BUCKET_FUSE
; ============================================================================
; P22 router + bucket pass 1 in one QMD (-DNO_P22_BUCKET_FUSE drops them).
; k_moe_router_topk_bkt: k_moe_router_topk_256 (same ids and probabilities), and
;   each of the topk threads adds its slot to hist[slot >> 7][id] (ATOMG.INC at L2):
;   the block histogram k_moe_bucket_fast_p1 built. c0[0x188] u64 hist_va
;   ([nblk, 256] u32, zero on entry).
; k_moe_bucket_fast_p2z: k_moe_bucket_fast_p2 reading the counts from hist
;   (c0[0x160]) and writing the per-block offsets to c0[0x180] (the bhist that
;   k_moe_bucket_fast_p3 reads) instead of in place, zeroing hist behind it for
;   the next layer's router.
; ============================================================================
KERNEL k_moe_router_topk_bkt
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
    S_STG_E             R8, 0, R20, CTRL_ALU(1)
    ; P22: count this slot in its 128-slot block: hist[slot >> 7][id] += 1 (INC
    ; with limit 2^32 - 1 is +1). Integer adds, so the counts do not depend on order.
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)         ; hist_va
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R23, 7, CTRL_ALU(6)        ; block of slot b*topk + tid
    S_IMAD_I            R26, R26, 256, R18, CTRL_ALU(6) ; block*256 + id
    S_IMAD_WIDE_U32_I   R24, R26, 4, R24, CTRL_ALU(1)
    S_MOV_I             R27, 0xffffffff, CTRL_ALU(5)
    S_ATOMG_E_INC_STRONG_GPU R28, R24, R27, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)                 ; the atomic has returned
    FINISH

KERNEL k_moe_bucket_fast_p2z
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)              ; bhist_va
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; s_exp_cnt_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; s_exp_off_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)              ; experts
    S_MOV_C0            R9, 0x17c, CTRL_ALU(1)              ; nblk
    S_MOV_C0            R30, 0x180, CTRL_ALU(1)             ; P22: bhist_va (offsets out)
    S_MOV_C0            R31, 0x184, CTRL_ALU(4)

    S_SHL_I             R12, R0, 2, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_LT, P0, R0, R8, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R2, R0, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R0, 4, R30, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_ALU(1)                 ; running sum
    S_MOV_I             R28, 1, CTRL_ALU(6)
    S_BRA               .bp2_scan, PRED_NP0, CTRL_ALU(5)

.bp2_blk:
    S_LDG_E_STRONG_GPU  R11, R2, 0, CTRL_WR(0, 4)           ; router counts (L2)
    S_STG_E             R30, 0, R10, CTRL_RD_WAIT(4, 1, 1)  ; block offset (wait the count)
    S_STG_E             R2, 0, RZ, CTRL_RD(4, 1)            ; zero hist for the next layer
    S_IADD3_I           R9, R9, -1, RZ, CTRL_ALU(6)
    S_IADD3_R           R10, R10, R11, RZ, CTRL_WAIT(16, 6) ; wait STG rd bar 4 before R10/R2/R30 update
    S_IMAD_WIDE_U32_I   R2, R28, 1024, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R28, 1024, R30, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R9, 0, CTRL_YLD(13)
    S_BRA               .bp2_blk, PRED_P1, CTRL_ALU(5)
    S_STG_E             R4, 0, R10, CTRL_ALU(6)

.bp2_scan:
    S_MOV_R             R11, R10, CTRL_ALU(1)               ; orig_cnt
    S_STS               R12, 0, R10, CTRL_RD(RB120(3), 6)
    S_MOV_I             R13, 0,     CTRL_ALU(1)
    S_MOV_I             R14, 0x400, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)

    %assign _d 1
    %rep 8
        S_ISETP_U32_I   CMP_GE, P1, R0, _d, CTRL_YLD(13)
        S_IADD3_R       R15, R13, R12, RZ, CTRL_ALU(6)
        S_IADD3_I       R16, R15, -(_d * 4), RZ, CTRL_ALU(6)
        S_LDS           R17, R15, 0, CTRL_WR(0, 1)
        S_LDS           R18, R16, 0, CTRL_WR(0, 4), PRED_P1
        S_NOP           CTRL_WAIT(1, 1)
        S_IADD3_R       R17, R17, R18, RZ, CTRL_ALU(6), PRED_P1
        S_IADD3_R       R19, R14, R12, RZ, CTRL_ALU(6)
        S_STS           R19, 0, R17, CTRL_RD(RB120(3), 6)
        S_LOP3_I        R13, R13, 0x400, LOP3_XOR, CTRL_ALU(1)
        S_LOP3_I        R14, R14, 0x400, LOP3_XOR, CTRL_ALU(6)
        S_BAR_SYNC      CTRL_WAIT(WB120(8), 6)
        %assign _d (_d << 1)
    %endrep

    S_ISUB_R            R17, R17, R11, CTRL_ALU(6)          ; exclusive s_exp_off[e]
    S_STG_E             R6, 0, R17, CTRL_ALU(6), PRED_P0
    S_EXIT              PRED_NP0, CTRL_ALU(4)
    S_SHF_R_U32_I       R18, R17, 6, CTRL_ALU(1)
    S_IADD3_R           R19, R17, R11, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R19, 6, CTRL_ALU(1)
    S_IADD3_R           R21, R18, R0, RZ, CTRL_ALU(6)
    S_ISUB_R            R19, R19, R18, CTRL_ALU(1)
    S_MOV_C0            R22, 0x170, CTRL_ALU(1)
    S_MOV_C0            R23, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R21, 16, R22, CTRL_ALU(1)
    S_MOV_R             R24, R0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_R             R26, R11, CTRL_ALU(1)
    S_MOV_R             R27, R17, CTRL_ALU(6)
.bp2_jobs:
    S_STG_E_128         R22, 2048, R24, CTRL_RD(2, 1)
    S_IADD3_I           R19, R19, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R19, 0xffffffff, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_IADD3_I           R25, R25, 64, RZ, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R22, R28, 16, R22, CTRL_ALU(6)
    S_BRA               .bp2_jobs, PRED_PT, CTRL_ALU(5)
    FINISH
%endif

; Pass 3: deterministic 1-pass block scatter (grid=(nblk,1,1), block=128, regs=40, shmem=0x400)
;   c0[0x160] sids, [0x168] sprob, [0x170] bhist, [0x178] s_exp_off,
;   c0[0x180] sorted_tok, [0x188] sorted_slot, [0x190] sorted_prob,
;   c0[0x198] total_slots, [0x19c] topk, [0x1a0] topk_magic
KERNEL k_moe_bucket_fast_p3
%ifndef NO_P20_BUCKET_DELTA
    S_CCTL_IVALL                                            ; P20: one invalidate, then L1-cached loads
%endif
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sids
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sprob
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x198, CTRL_ALU(4)             ; total_slots

    S_IMAD_I            R9, R1, 128, R0, CTRL_WAIT(3, 6)    ; slot
    S_ISETP_U32_R       CMP_LT, P0, R9, R8, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R4, R9, 4, R4, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R6, R9, 4, R6, CTRL_ALU(6), PRED_P0
%ifndef NO_P20_BUCKET_DELTA
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1), PRED_P0  ; eid
    S_LDG_E             R11, R6, 0, CTRL_WR(1, 4), PRED_P0  ; prob
%else
    S_LDG_E_STRONG_GPU  R10, R4, 0, CTRL_WR(0, 1), PRED_P0  ; eid
    S_LDG_E_STRONG_GPU  R11, R6, 0, CTRL_WR(1, 4), PRED_P0  ; prob
%endif
    S_MOV_I             R10, 0xffffffff, CTRL_ALU(6), PRED_NP0
    S_SHL_I             R12, R0, 2, CTRL_ALU(6)
    S_STS               R12, 0, R10, CTRL_RD_WAIT(RB120(3), 1, 4)
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)
    S_EXIT              PRED_NP0, CTRL_ALU(4)

%ifndef NO_P22_BUCKET_FUSE
    ; P22: local_rank = tid - sum over j < tid of min(smem[j] ^ eid, 1), four slots
    ; per LDS.128 and no predicate in the loop (the serial loop waited two 13-cycle
    ; ISETP yields per slot). Full quads j < 4 (tid >> 2), then the 0..3 slots of
    ; tid's own quad below it under P4..P6.
    S_SHF_R_U32_I       R31, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R30, R0, 3, LOP3_AND, CTRL_ALU(1)   ; slots of tid's quad below tid
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(1)                 ; sum of min(xor, 1)
    S_MOV_I             R14, 0, CTRL_ALU(1)                 ; byte offset of the quad
    S_SHL_I             R31, R31, 4, CTRL_ALU(2)            ; end of the full quads (IMAD.SHL)
    S_ISETP_U32_I       CMP_GT, P4, R30, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P5, R30, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P6, R30, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R31, 0, CTRL_YLD(13)
    S_BRA               .bp3_tail, PRED_P1, CTRL_ALU(5)
.bp3_rlp:
    S_LDS_128           R16, R14, 0, CTRL_WR_RD_WAIT(0, RB120(3), 0, 2)
    S_IADD3_I           R14, R14, 16, RZ, CTRL_WAIT(WB120(8), 5) ; LDS has read R14
    S_ISETP_U32_R       CMP_LT, P3, R14, R31, CTRL_ALU(1)
    S_LOP3_R            R16, R16, R10, LOP3_XOR, CTRL_WAIT(1, 1)
    S_LOP3_R            R17, R17, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R19, R19, R10, LOP3_XOR, CTRL_ALU(2)
    S_IMIN_U32_R        R16, R16, R28, CTRL_ALU(1)
    S_IMIN_U32_R        R17, R17, R28, CTRL_ALU(1)
    S_IMIN_U32_R        R18, R18, R28, CTRL_ALU(1)
    S_IMIN_U32_R        R19, R19, R28, CTRL_ALU(4)
    S_IADD3_R           R15, R16, R17, R18, CTRL_ALU(5)
    S_IADD3_R           R13, R13, R15, R19, CTRL_YLD(13)
    S_BRA               .bp3_rlp, PRED_P3, CTRL_ALU(5)
.bp3_tail:
    S_LDS_128           R16, R31, 0, CTRL_WR_RD_WAIT(0, RB120(3), 0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_LOP3_R            R16, R16, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R17, R17, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R10, LOP3_XOR, CTRL_ALU(3)
    S_IMIN_U32_R        R16, R16, R28, CTRL_ALU(1)
    S_IMIN_U32_R        R17, R17, R28, CTRL_ALU(1)
    S_IMIN_U32_R        R18, R18, R28, CTRL_ALU(5)
    S_IADD3_R           R13, R13, R16, RZ, CTRL_ALU(5), PRED_P4
    S_IADD3_R           R13, R13, R17, RZ, CTRL_ALU(5), PRED_P5
    S_IADD3_R           R13, R13, R18, RZ, CTRL_ALU(5), PRED_P6
    S_ISUB_R            R13, R0, R13, CTRL_ALU(6)           ; rank
%else
    ; Count local_rank = #{j < tid : smem[j] == eid}
    S_MOV_I             R13, 0, CTRL_ALU(1)                 ; rank
    S_MOV_I             R14, 0, CTRL_ALU(6)                 ; j_off = 0..tid*4-4
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_BRA               .bp3_rank_done, PRED_P1, CTRL_ALU(5)
.bp3_rlp:
    S_LDS               R15, R14, 0, CTRL_WR_RD_WAIT(0, RB120(3), 0, 2)
    S_IADD3_I           R14, R14, 4, RZ, CTRL_WAIT(WB120(8), 6)
    S_ISETP_U32_R       CMP_EQ, P2, R15, R10, CTRL_WAIT_YLD(1, 13)
    S_IADD3_I           R13, R13, 1, RZ, CTRL_ALU(1), PRED_P2
    S_ISETP_U32_R       CMP_LT, P3, R14, R12, CTRL_YLD(13)
    S_BRA               .bp3_rlp, PRED_P3, CTRL_ALU(5)

%endif
.bp3_rank_done:
    S_MOV_C0            R16, 0x170, CTRL_ALU(1)             ; bhist
    S_MOV_C0            R17, 0x174, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)             ; s_exp_off
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)             ; sorted_tok
    S_MOV_C0            R21, 0x184, CTRL_ALU(1)
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)             ; sorted_slot
    S_MOV_C0            R23, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x190, CTRL_ALU(1)             ; sorted_prob
    S_MOV_C0            R25, 0x194, CTRL_ALU(1)
    S_MOV_C0            R26, 0x19c, CTRL_ALU(1)             ; topk
    S_MOV_C0            R27, 0x1a0, CTRL_ALU(6)             ; topk_magic

    S_IMAD_I            R28, R1, 256, R10, CTRL_ALU(6)      ; cta*256 + eid
    S_IMAD_WIDE_U32_I   R16, R28, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R10, 4, R18, CTRL_ALU(6)
%ifndef NO_P20_BUCKET_DELTA
    S_LDG_E             R29, R16, 0, CTRL_WR(2, 1)          ; block_off (pass 2)
    S_LDG_E             R30, R18, 0, CTRL_WR(2, 1)          ; exp_off (pass 2)
%else
    S_LDG_E_STRONG_GPU  R29, R16, 0, CTRL_WR(2, 1)          ; block_off (pass 2, L2)
    S_LDG_E_STRONG_GPU  R30, R18, 0, CTRL_WR(2, 1)          ; exp_off (pass 2, L2)
%endif
    S_ISETP_U32_I       CMP_EQ, P4, R26, 1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R32, R9, R27, RZ, CTRL_ALU(6)       ; R33 = slot / topk
    S_SEL_R             R33, R9, R33, P4, CTRL_ALU(1)       ; tok
    S_IADD3_R           R29, R29, R30, R13, CTRL_WAIT(4, 6) ; pos = block_off + exp_off + rank

    S_IMAD_WIDE_U32_I   R20, R29, 4, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R29, 4, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R29, 4, R24, CTRL_WAIT(2, 6)   ; wait prob (bar 1)
    S_STG_E             R20, 0, R33, CTRL_ALU(1)
    S_STG_E             R22, 0, R9,  CTRL_ALU(1)
    S_STG_E             R24, 0, R11, CTRL_ALU(6)
    FINISH

; ============================================================================
; k_gemm_imma_64x128_sk_q8_0 (SM120, -DNO_IMMA_SK drops it)
; Split-K = 2 Q8_0 IMMA 64x128x64 tile, ported from dense/kernels_prefill_sm86.asm.
; CTA z of a grid of depth 2 takes BK=64 steps [z * c0[0x198], (z + 1) * c0[0x198])
; and stores its partial tile to P[z][b][m] (c0[0x1a0], row stride M, split stride
; 512 rows), then counts itself on the tile's u32 at c0[0x1a8] (ATOMG.INC, limit
; c0[0x19c] = 1 wraps it back to 0). The last CTA adds P[0] + P[1] from L2, applies
; sigmoid(c0[0x1b0][b]) when flags bit 1 and adds Y when flags bit 0, so the result
; does not depend on which CTA comes last. X_q8, X_sc, batch_B, Y and the scale load
; .STRONG.GPU (L2) in place of an entry CCTL.IVALL (PORTING_SM120 3.6).
; grid = (ceil(B / 128), M / 64, 2), block = 256, regs = 120 (max R119), shmem = 0x7800
; c0[0x160] Y, 0x168 W, 0x170 X_q8, 0x178 X_sc, 0x180 state - 8, 0x188 M, 0x18c K,
; 0x190 W_row_stride, 0x194 flags, 0x198 n_iters (K / 128), 0x19c splits - 1 = 1,
; 0x1a0 P_va, 0x1a8 ctr_va, 0x1b0 scale_va (flags bit 1)
; ============================================================================
%ifndef NO_IMMA_SK
; Partial store: the 64 rows of this pass to P[split][b_glob][m_glob]
; (R40:R41 = &P[0][0][m_glob], R43 = split * 512 * M), no residual.
%macro EMIT_IMMA64x128_EP_BLAST_SK 1
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(1)             ; b_loc = 0..15
    S_MOV_I             R25, 0, CTRL_ALU(4)                 ; iter = 0..3
.%1_lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)      ; b_glob = b_half_base + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)  ; b_glob < batch_B
    S_BRA               .%1_done, PRED_NP0, CTRL_ALU(5)
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)            ; sw = ((b_loc>>1)&3)*8
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6); m_swiz
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)     ; s_off
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)  ; wait prev STG rd_bar 2
    S_IMAD_R            R30, R26, R16, R43, CTRL_ALU(6)     ; (split * 512 + b_glob) * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R40, CTRL_ALU(6)       ; &P[split][b_glob][m_glob]
    S_STG_E_128         R28, 0, R32, CTRL_RD_WAIT(2, 1, 4)
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 4, CTRL_YLD(13)
    S_BRA               .%1_lp, PRED_P1, CTRL_ALU(5)
.%1_done:
%endmacro

; P22: k_gemm_imma_64x128_sk_q8_0 as a macro. IMMA64x128_SK name, mode:
;   0  the P21 kernel (two splits, reduce P[0] + P[1]); -DNO_P22_SHARED_NOSK
;   1  any number of splits: ((P[0] + P[1]) + P[2]) + ... in split order, so two
;      splits give the mode 0 result bit for bit
;   2  k_gemm_imma_64x128_sig_q8_0: one split (grid depth 1, c0[0x198] = K / 64), the
;      epilogue applies sigmoid(scale[b]) (flags bit 1) and adds Y (bit 0) straight
;      from the tile, with the reduce's instruction sequence, so it equals mode 0 at
;      one split with a zero P[1]; no P round trip, no arrival counter
; ----------------------------------------------------------------------------
; IMMA_SK_MORE_SPLITS tag: R96..R103 += P[s][b_0], P[s][b_1] (P1) for s = 2 .. splits - 1
; (R39 = splits - 1, R42 = split stride, R56/R58 = &P[1][b_0] / &P[1][b_1]).
%macro IMMA_SK_MORE_SPLITS 1
    S_IADD3_I           R38, R39, -1, RZ, CTRL_ALU(6)       ; splits - 2 more
    S_ISETP_S32_I       CMP_GT, P2, R38, 0, CTRL_YLD(13)
    S_BRA               %1_xs_done, PRED_NP2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R42, 1, R56, CTRL_ALU(1)       ; &P[2][b_0]
    S_IMAD_WIDE_U32_I   R34, R42, 1, R58, CTRL_ALU(5)       ; &P[2][b_1]
%1_xs:
    S_LDG_E_128_STRONG_GPU R104, R36, 0, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU R108, R34, 0, CTRL_WR(1, 2), PRED_P1
    S_IADD3_I           R38, R38, -1, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_GT, P2, R38, 0, CTRL_ALU(1)
    S_FADD_R            R96,  R96,  R104, CTRL_WAIT(2, 1)   ; wait bar 1
    S_FADD_R            R97,  R97,  R105, CTRL_ALU(1)
    S_FADD_R            R98,  R98,  R106, CTRL_ALU(1)
    S_FADD_R            R99,  R99,  R107, CTRL_ALU(1)
    S_FADD_R            R100, R100, R108, CTRL_ALU(1)
    S_FADD_R            R101, R101, R109, CTRL_ALU(1)
    S_FADD_R            R102, R102, R110, CTRL_ALU(1)
    S_FADD_R            R103, R103, R111, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R42, 1, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R42, 1, R34, CTRL_ALU(5)
    S_BRA               %1_xs, PRED_P2, CTRL_ALU(5)
%1_xs_done:
%endmacro

; EMIT_IMMA64x128_EP_BLAST_SIG tag: the 64 rows of this pass straight to
; Y[b_glob][m_glob] = acc * sigmoid(scale[b_glob]) (P6) + Y (P5), the order and
; instructions of the split-K reduce.
%macro EMIT_IMMA64x128_EP_BLAST_SIG 1
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(1)             ; b_loc = 0..15
    S_MOV_I             R25, 0, CTRL_ALU(4)                 ; iter = 0..3
.%1_lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)      ; b_glob = b_half_base + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)  ; b_glob < batch_B
    S_BRA               .%1_done, PRED_NP0, CTRL_ALU(5)
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)            ; sw = ((b_loc>>1)&3)*8
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6); m_swiz
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)     ; s_off
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)  ; wait prev STG rd_bar 2
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; b_glob * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(1)       ; &Y[b_glob, m_glob]
    S_IMAD_WIDE_U32_I   R44, R26, 4, R52, CTRL_ALU(5)       ; &scale[b_glob]
    S_LDG_E_128_STRONG_GPU R36, R28, 0, CTRL_WR(1, 1), PRED_P5
    S_LDG_E_STRONG_GPU  R27, R44, 0, CTRL_WR(3, 2), PRED_P6
    S_FMUL_I            R27, R27, F32_NEG_LOG2E, CTRL_WAIT(8, 5)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(3, 2)
    S_FADD_I            R27, R27, F32_ONE, CTRL_WAIT(8, 5)
    S_MUFU              MUFU_RCP, R27, R27, CTRL_WR(3, 2)
    S_FMUL_R            R32, R32, R27, CTRL_WAIT(9, 1), PRED_P6 ; wait the LDS and the RCP
    S_FMUL_R            R33, R33, R27, CTRL_ALU(1), PRED_P6
    S_FMUL_R            R34, R34, R27, CTRL_ALU(1), PRED_P6
    S_FMUL_R            R35, R35, R27, CTRL_ALU(1), PRED_P6
    S_FADD_R            R32, R32, R36, CTRL_WAIT(2, 1), PRED_P5 ; wait Y
    S_FADD_R            R33, R33, R37, CTRL_ALU(1), PRED_P5
    S_FADD_R            R34, R34, R38, CTRL_ALU(1), PRED_P5
    S_FADD_R            R35, R35, R39, CTRL_ALU(5), PRED_P5
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 1)
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 4, CTRL_YLD(13)
    S_BRA               .%1_lp, PRED_P1, CTRL_ALU(5)
.%1_done:
%endmacro

%macro IMMA64x128_SK 2
%define _SKS0 R55
KERNEL %1
    S_CCTL_IVALL
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = 0..255
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)       ; bm_idx = ctaid.y (slow -> L2 W reuse!)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(2, 1)       ; bn_idx = ctaid.x (fast)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)        ; lane = 0..31
    S_S2R               R60, SR_CTAID_Z, CTRL_WR(4, 1)      ; split (R60 persists to the epilogue)

    ; Zero all 32 FP32 accumulators R64..R95 while S2R completes!
    %assign _g64_acc 64
    %rep 32
        S_MOV_I         _g64_acc, F32_ZERO, CTRL_ALU(1)
        %assign _g64_acc (_g64_acc + 1)
    %endrep

    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)              ; K
    S_MOV_C0            R5, 0x190, CTRL_ALU(1)              ; W_row_stride
    S_MOV_I             R115, 1, CTRL_ALU(1)                ; const 1
    S_MOV_I             R116, 0x4b400000, CTRL_ALU(1)       ; Magic-Float +1.5*2^23
    S_MOV_I             R117, 0xcb400000, CTRL_ALU(4)       ; Magic-Float -1.5*2^23
    S_MOV_C0            R114, 0x198, CTRL_ALU(1)            ; n_iters = BK=64 steps per split
    S_SHF_R_U32_I       R6,   R4, 5, CTRL_ALU(4)            ; n_k_blks = K >> 5
    S_IMAD_R            R62, R60, R114, RZ, CTRL_WAIT(16, 6) ; k_start = split * n_iters (wait bar 4)

    ; Wait bar 0..3 (mask=15): persistent scale loader predicates
    S_ISETP_U32_I       CMP_LT, P2, R0, 64,  CTRL_WAIT(15, 1) ; P2: warps 0..1 load sw
    S_ISETP_U32_I       CMP_GE, P3, R0, 128, CTRL_ALU(2)      ; P3: warps 4..7 load sx

    ; Cooperative 256-thread load coords for [64, 64B]: row_ld = tid>>2 (0..63), chunk_ld = tid&3 (0..3)
    S_SHF_R_U32_I       R8, R0, 2, CTRL_ALU(1)              ; row_ld
    S_LOP3_I            R9, R0, 3, LOP3_AND, CTRL_ALU(6)    ; chunk_ld

    ; XOR-swizzled SMEM store offsets (Stage 0):
    ;   c_swiz = chunk_ld ^ ((row_ld >> 1) & 3)
    ;   R104 = s_st_a = row_ld*64 + c_swiz*16, R105 = s_st_b0 = R104 + 0x1000
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R10, R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R10, R10, 4, CTRL_ALU(6)
    S_IMAD_I            R104, R8, 64, R10, CTRL_ALU(6)      ; s_st_a
    S_IADD3_I           R105, R104, 0x1000, RZ, CTRL_ALU(2) ; s_st_b0 (b1 at +0x1000)

    ; Global A ptr (R96:R97) = W_va + (bm_idx*64 + row_ld)*W_row_stride + chunk_ld*16
    S_MOV_C0            R96, 0x168, CTRL_ALU(1)
    S_MOV_C0            R97, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R1, 64, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R96, R11, R5, R96, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R9, 16, R96, CTRL_ALU(2)

    ; Global B0 ptr (R98:R99) = X_q8_va + (bn_idx*128 + row_ld)*K + chunk_ld*16
    ; Global B1 ptr (R100:R101) = B0 + 64*K
    S_MOV_C0            R98, 0x170, CTRL_ALU(1)
    S_MOV_C0            R99, 0x174, CTRL_ALU(1)
    S_IMAD_I            R11, R2, 128, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R98, R11, R4, R98, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R9, 16, R98, CTRL_ALU(6)
    S_SHL_I             R12, R4, 6, CTRL_ALU(6)             ; 64 * K
    S_IMAD_WIDE_U32_I   R100, R12, 1, R98, CTRL_ALU(2)      ; g_b1_ptr
    ; A, B0 and B1 start at k_start * 64 bytes
    S_IMAD_WIDE_U32_I   R96,  R62, 64, R96,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R98,  R62, 64, R98,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R100, R62, 64, R100, CTRL_ALU(2)

    ; Global scale ptr (R102:R103) & SMEM scale store offset (R106)
    S_BRA               .g64x128_sc_sx, PRED_P3, CTRL_ALU(5)
    ; Warps 0..1 (P2): sw_ptr = W_va + (bm_idx*64 + tid)*W_row_stride + K; s_st_sc = 0x3000 + tid*4
    S_MOV_C0            R102, 0x168, CTRL_ALU(1)
    S_MOV_C0            R103, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R1, 64, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R102, R11, R5, R102, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R102, R4, 1, R102, CTRL_ALU(2)
    S_SHL_I             R106, R0, 2, CTRL_ALU(6)
    S_IADD3_I           R106, R106, 0x3000, RZ, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R102, R62, 4, R102, CTRL_ALU(2)     ; two FP16 scales per BK=64 step
    S_BRA               .g64x128_ldsm_setup, PRED_PT, CTRL_ALU(5)

.g64x128_sc_sx:
    ; Warps 4..7 (P3): t_b = tid - 128 (0..127); sx_ptr = X_sc_va + (bn_idx*128 + t_b)*n_k_blks*4
    S_MOV_C0            R102, 0x178, CTRL_ALU(1)
    S_MOV_C0            R103, 0x17c, CTRL_ALU(1)
    S_IADD3_I           R11, R0, -128, RZ, CTRL_ALU(6)      ; t_b
    S_IMAD_I            R12, R2, 128, R11, CTRL_ALU(6)      ; b_sc
    S_IMAD_R            R12, R12, R6, RZ, CTRL_ALU(6)       ; b_sc * n_k_blks
    S_IMAD_WIDE_U32_I   R102, R12, 4, R102, CTRL_ALU(2)
    S_SHL_I             R106, R11, 2, CTRL_ALU(6)
    S_IADD3_I           R106, R106, 0x3200, RZ, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R102, R62, 8, R102, CTRL_ALU(2)     ; two FP32 scales per BK=64 step

.g64x128_ldsm_setup:
    ; Warp coords (2x4 grid): warp = tid>>5, warp_m = warp>>2 (0..1), warp_n = warp&3 (0..3)
    S_SHF_R_U32_I       R14, R0, 5, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R14, 2, CTRL_ALU(1)            ; warp_m (0..1)
    S_LOP3_I            R16, R14, 3, LOP3_AND, CTRL_ALU(6)  ; warp_n (0..3)

    ; LDSM A offsets (Stage 0): r_a = lane&15, h_a = lane>>4, c_swiz = h_a ^ ((r_a>>1)&3)
    S_LOP3_I            R17, R3, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R3, 4, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 64, R19, CTRL_ALU(6)
    S_IMAD_I            R107, R15, 0x800, R19, CTRL_ALU(6)  ; s_ldsm_a_k0
    S_LOP3_I            R108, R107, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_a_k1

    ; LDSM B offsets (Stage 0): r_b = (lane&7) + (lane>>4)*8, h_b = (lane>>3)&1
    S_LOP3_I            R17, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R17, R18, 8, R17, CTRL_ALU(1)       ; r_b (R18 = lane>>4)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)  ; h_b
    S_SHF_R_U32_I       R20, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 64, R20, CTRL_ALU(6)
    S_IMAD_I            R109, R16, 0x800, R20, CTRL_ALU(6)
    S_IADD3_I           R109, R109, 0x1000, RZ, CTRL_ALU(6) ; s_ldsm_b_k0
    S_LOP3_I            R110, R109, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_b_k1

    ; Scale LDS offsets: R111 = 0x3000 + (warp_m*32 + g)*4, R112 = 0x3200 + (warp_n*32 + t*2)*4
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)             ; g (0..7)
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)   ; t (0..3)
    S_IMAD_I            R111, R15, 32, R17, CTRL_ALU(6)
    S_SHL_I             R111, R111, 2, CTRL_ALU(6)
    S_IADD3_I           R111, R111, 0x3000, RZ, CTRL_ALU(2)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)            ; t * 2
    S_IMAD_I            R112, R16, 32, R18, CTRL_ALU(6)
    S_SHL_I             R112, R112, 2, CTRL_ALU(6)
    S_IADD3_I           R112, R112, 0x3200, RZ, CTRL_ALU(2)

    S_MOV_I             R113, 0, CTRL_ALU(4)                ; k_iter = 0

    ; --- PROLOGUE: Load k=0 (BK=64) into Stage 0, flip write stage -> Stage 1, BAR.SYNC ---
    S_LDG_E_128         R32, R96,  0, CTRL_WR(0, 1)         ; A
    S_LDG_E_128 R36, R98,  0, CTRL_WR(0, 1)         ; B0
    S_LDG_E_128 R40, R100, 0, CTRL_WR(0, 1)         ; B1
    S_LDG_E             R44, R102, 0, CTRL_WR(1, 1), PRED_P2 ; sw (2x FP16)
    S_LDG_E_64 R44, R102, 0, CTRL_WR(1, 2), PRED_P3 ; sx (2x FP32)

    S_STS_128           R104, 0,      R32, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128           R105, 0,      R36, CTRL_RD(5, 1)
    S_STS_128           R105, 0x1000, R40, CTRL_RD(5, 1)
    S_NOP               CTRL_WAIT(2, 1)                     ; wait bar 1 unconditionally
    S_F16_TO_F32_H1     R45, R44, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R44, R44, CTRL_ALU(6), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R45, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x200, R45, CTRL_RD(5, 2), PRED_P3

    ; Wait bar 5 (mask=32): advance global ptrs, flip write stage -> Stage 1 (0x4000), BAR.SYNC
    S_IMAD_WIDE_U32_I   R96,  R115, 64, R96,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R98,  R115, 64, R98,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R115, 64, R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R115, 4,  R102, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R102, R115, 8,  R102, CTRL_ALU(1), PRED_P3
    S_LOP3_I            R104, R104, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R105, R105, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R106, R106, 0x4000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; MAIN 2-STAGE PIPELINED K-LOOP (BK = 64 -> 16 IMMAs/warp per BAR.SYNC!)
    ; ========================================================================
.g64x128_k_lp:
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R113, R114, CTRL_YLD(13)
    S_BRA               .g64x128_no_pf, PRED_NP4, CTRL_ALU(5)

    ; Prefetch next BK=64 into R32..R45 (bars 0,1) while computing 16 IMMAs!
    S_LDG_E_128         R32, R96,  0, CTRL_WR(0, 1)
    S_LDG_E_128 R36, R98,  0, CTRL_WR(0, 1)
    S_LDG_E_128 R40, R100, 0, CTRL_WR(0, 1)
    S_LDG_E             R44, R102, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_64 R44, R102, 0, CTRL_WR(1, 2), PRED_P3

.g64x128_no_pf:
    ; --- SUB-STEP k0 (bytes 0..31): 4x LDSM.x4 + 4x LDS + 4x LDS.64 -> 8 IMMAs ---
    S_LDSM_16_M88_4     R0,  R107, 0x000, CTRL_WR(2, 1)     ; A0_k0
    S_LDSM_16_M88_4     R4,  R107, 0x400, CTRL_WR(2, 1)     ; A1_k0
    S_LDSM_16_M88_4     R8,  R109, 0x000, CTRL_WR(2, 1)     ; B01_k0
    S_LDSM_16_M88_4     R12, R109, 0x400, CTRL_WR(2, 1)     ; B23_k0
    S_LDS               R46, R111, 0,  CTRL_WR(3, 1)        ; sw00
    S_LDS               R47, R111, 32, CTRL_WR(3, 1)        ; sw01
    S_LDS               R48, R111, 64, CTRL_WR(3, 1)        ; sw10
    S_LDS               R49, R111, 96, CTRL_WR(3, 1)        ; sw11
    S_LDS_64            R50, R112, 0,  CTRL_WR(3, 1)        ; sx0, sx1
    S_LDS_64            R52, R112, 32, CTRL_WR(3, 1)        ; sx2, sx3
    S_LDS_64            R54, R112, 64, CTRL_WR(3, 1)        ; sx4, sx5
    S_LDS_64            R56, R112, 96, CTRL_WR(3, 2)        ; sx6, sx7

    ; Fire k0 IMMA #0..#3 (6*4 = 24c cover -> #0 ready immediately!)
    S_IMMA_16832_S8     R16, R0, R8,  RZ, CTRL_WAIT(4, 6)
    S_IMMA_16832_S8     R20, R0, R10, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8     R24, R0, R12, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8     R28, R0, R14, RZ, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(8, 1)                     ; wait bar 3 (scales)

    EMIT_IMMA64x128_ACC8 64, 16, R50, R51, 68, 20, R52, R53, R46, R47
    S_IMMA_16832_S8     R16, R4, R8,  RZ, CTRL_ALU(1)       ; IMMA #4
    S_IMMA_16832_S8     R20, R4, R10, RZ, CTRL_ALU(1)       ; IMMA #5
    EMIT_IMMA64x128_ACC8 72, 24, R54, R55, 76, 28, R56, R57, R46, R47
    S_IMMA_16832_S8     R24, R4, R12, RZ, CTRL_ALU(1)       ; IMMA #6
    S_IMMA_16832_S8     R28, R4, R14, RZ, CTRL_ALU(1)       ; IMMA #7

    ; IMMA #4 & #5 are >=30c old; accumulate them, then overlap k1 LDSMs!
    EMIT_IMMA64x128_ACC8 80, 16, R50, R51, 84, 20, R52, R53, R48, R49
    S_LDSM_16_M88_4     R0,  R108, 0x000, CTRL_WR(2, 1)     ; A0_k1
    S_LDSM_16_M88_4     R4,  R108, 0x400, CTRL_WR(2, 1)     ; A1_k1
    S_LDSM_16_M88_4     R8,  R110, 0x000, CTRL_WR(2, 1)     ; B01_k1
    S_LDSM_16_M88_4     R12, R110, 0x400, CTRL_WR(2, 1)     ; B23_k1
    EMIT_IMMA64x128_ACC8 88, 24, R54, R55, 92, 28, R56, R57, R48, R49

    ; --- SUB-STEP k1 (bytes 32..63): load k1 scales -> 8 IMMAs (k1 LDSMs already done!) ---
    S_LDS               R46, R111, (0x100 + 0),  CTRL_WR(3, 1)
    S_LDS               R47, R111, (0x100 + 32), CTRL_WR(3, 1)
    S_LDS               R48, R111, (0x100 + 64), CTRL_WR(3, 1)
    S_LDS               R49, R111, (0x100 + 96), CTRL_WR(3, 1)
    S_LDS_64            R50, R112, (0x200 + 0),  CTRL_WR(3, 1)
    S_LDS_64            R52, R112, (0x200 + 32), CTRL_WR(3, 1)
    S_LDS_64            R54, R112, (0x200 + 64), CTRL_WR(3, 1)
    S_LDS_64            R56, R112, (0x200 + 96), CTRL_WR(3, 2)

    S_IMMA_16832_S8     R16, R0, R8,  RZ, CTRL_WAIT(4, 6)
    S_IMMA_16832_S8     R20, R0, R10, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8     R24, R0, R12, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8     R28, R0, R14, RZ, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(8, 1)

    EMIT_IMMA64x128_ACC8 64, 16, R50, R51, 68, 20, R52, R53, R46, R47
    S_IMMA_16832_S8     R16, R4, R8,  RZ, CTRL_ALU(1)
    S_IMMA_16832_S8     R20, R4, R10, RZ, CTRL_ALU(1)
    EMIT_IMMA64x128_ACC8 72, 24, R54, R55, 76, 28, R56, R57, R46, R47
    S_IMMA_16832_S8     R24, R4, R12, RZ, CTRL_ALU(1)
    S_IMMA_16832_S8     R28, R4, R14, RZ, CTRL_ALU(1)

    EMIT_IMMA64x128_ACC8 80, 16, R50, R51, 84, 20, R52, R53, R48, R49
    EMIT_IMMA64x128_ACC8 88, 24, R54, R55, 92, 28, R56, R57, R48, R49

    S_BRA               .g64x128_k_done, PRED_NP4, CTRL_ALU(5)

    ; Store prefetched next BK=64 into Write Stage, advance ptrs, flip stage, BAR.SYNC!
    S_STS_128           R104, 0,      R32, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128           R105, 0,      R36, CTRL_RD(5, 1)
    S_STS_128           R105, 0x1000, R40, CTRL_RD(5, 1)
    S_NOP               CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R45, R44, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R44, R44, CTRL_ALU(6), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R45, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x200, R45, CTRL_RD(5, 2), PRED_P3

    S_IMAD_WIDE_U32_I   R96,  R115, 64, R96,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R98,  R115, 64, R98,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R115, 64, R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R115, 4,  R102, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R102, R115, 8,  R102, CTRL_ALU(1), PRED_P3

    S_LOP3_I            R104, R104, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R105, R105, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R106, R106, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R107, R107, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R108, R108, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R109, R109, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R110, R110, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R111, R111, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R112, R112, 0x4000, LOP3_XOR, CTRL_ALU(6)

    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .g64x128_k_lp, PRED_PT, CTRL_ALU(5)

.g64x128_k_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; 2-PASS 16KB XOR-SWIZZLED SMEM EPILOGUE -> 128-BIT COALESCED STG.E.128!
    ; ========================================================================
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)       ; bm_idx
    S_S2R               R2, SR_CTAID_X, CTRL_WR(2, 1)       ; bn_idx
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)

    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)          ; warp (0..7)
    S_SHF_R_U32_I       R5, R4, 2, CTRL_ALU(1)              ; warp_m (0..1)
    S_LOP3_I            R6, R4, 3, LOP3_AND, CTRL_ALU(1)    ; warp_n (0..3)
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t (0..3)
    S_ISETP_U32_I       CMP_LT, P4, R6, 2, CTRL_ALU(1)      ; P4 = (warp_n < 2) (pass 0)
    S_LOP3_I            R6, R6, 1, LOP3_AND, CTRL_ALU(6)    ; sub_wn = warp_n & 1 (0..1)

    ; Precompute XOR-swizzled ep0..ep3 in R48..R51 (preserved across Pass 0 & Pass 1!)
    S_IMAD_I            R9,  R5, 32, R7, CTRL_ALU(1)        ; m0
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)             ; t * 2
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)             ; sw = t * 8
    S_IMAD_I            R10, R6, 32, R10, CTRL_ALU(1)       ; b0 = sub_wn*32 + t*2
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6) ; m0_swiz
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)
    S_IMAD_I            R48, R10, 256, R9, CTRL_ALU(6)      ; ep0
    S_LOP3_I            R49, R48, 32, LOP3_XOR, CTRL_ALU(1) ; ep1
    S_LOP3_I            R50, R48, 64, LOP3_XOR, CTRL_ALU(1) ; ep2
    S_LOP3_I            R51, R48, 96, LOP3_XOR, CTRL_ALU(2) ; ep3

    ; Load Y_va, state_va -> batch_B, M, add_res
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x194, CTRL_ALU(6)             ; add_res
    S_LDG_E  R18, R14, 16, CTRL_WR(4, 1)         ; batch_B (bar 4)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(2)     ; P5 = (add_res != 0)
%if %2 == 2
    ; P22 one-split epilogue: P5 = add_res (bit 0), P6 = mul_sigmoid (bit 1), R52:R53 = scale_va
    S_MOV_C0            R52, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R53, 0x1b4, CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R17, 2, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P6, R25, 0, CTRL_ALU(1)
%endif

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(6)  ; m4_idx (0..15)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4..60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)   ; m_glob (wait bar 1+2)
    S_SHL_I             R22, R2, 7, CTRL_ALU(6)             ; b_base = bn_idx * 128
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_WAIT(16, 6)  ; &Y[0, m_glob] (wait bar 4 = B!)
    ; R40:R41 = &P[0][0][m_glob], R43 = split * MAX_PREFILL_CHUNK * M (row offset of P[split])
    S_MOV_C0            R40, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R41, 0x1a4, CTRL_ALU(1)
    S_SHL_I             R43, R60, 9, CTRL_ALU(6)
    S_IMAD_R            R43, R43, R16, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R21, 4, R40, CTRL_ALU(6)

    ; --- PASS 0: warp_n in {0, 1} -> b_base + 0..63 ---
    S_BRA               .g64x128_p0_sync, PRED_NP4, CTRL_ALU(5)
    EMIT_IMMA64x128_EP_STS
.g64x128_p0_sync:
    S_BAR_SYNC          CTRL_ALU(6)
%if %2 == 2
    EMIT_IMMA64x128_EP_BLAST_SIG g64x128_p0
%else
    EMIT_IMMA64x128_EP_BLAST_SK g64x128_p0
%endif
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- PASS 1: warp_n in {2, 3} -> b_base + 64..127 ---
    S_IADD3_I           R22, R22, 64, RZ, CTRL_ALU(4)       ; b_half_base = bn_idx*128 + 64
    S_BRA               .g64x128_p1_sync, PRED_P4, CTRL_ALU(5)
    EMIT_IMMA64x128_EP_STS
.g64x128_p1_sync:
    S_BAR_SYNC          CTRL_ALU(6)
%if %2 == 2
    EMIT_IMMA64x128_EP_BLAST_SIG g64x128_p1
    S_EXIT              PRED_PT, CTRL_ALU(5)
%else
    EMIT_IMMA64x128_EP_BLAST_SK g64x128_p1

    ; Count this CTA on the tile's u32 once every thread's partial stores are
    ; visible at gpu scope (MEMBAR.ALL.GPU, then BAR.SYNC), and broadcast the
    ; old count through shared memory (0x4000 is outside the epilogue tile).
    S_MOV_C0            R36, 0x1a8, CTRL_ALU(1)             ; tile counters
    S_MOV_C0            R37, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R39, 0x19c, CTRL_ALU(1)             ; splits - 1
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)      ; thread 0 counts
    S_IMAD_I            R38, R1, 8, R2, CTRL_ALU(6)         ; tile = bm_idx * 8 + bn_idx
    S_IMAD_WIDE_U32_I   R36, R38, 4, R36, CTRL_ALU(6)
    S_MEMBAR_ALL_GPU    CTRL_WAIT(4, 6)                     ; last STG has read its registers
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ATOMG_E_INC_STRONG_GPU R38, R36, R39, CTRL_WR(0, 2), PRED_P0
    S_STS               RZ, 0x4000, R38, CTRL_RD_WAIT(4, 1, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(16, 6)                    ; STS has read R38
    S_LDS               R38, RZ, 0x4000, CTRL_WR(0, 2)
    S_ISETP_U32_R       CMP_NE, P1, R38, R39, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P1, CTRL_ALU(5)

    ; Last CTA: Y = P[0] + P[1], times sigmoid(scale[b]) when flags bit 1, plus Y
    ; when flags bit 0, in that order (the k_gemm_*_hmma_sk epilogue's order). 16
    ; threads per row x 4 floats; a batch is rows b_loc + 32j and + 16 with all
    ; loads in flight, four batches per 128-row tile, so nothing above R119 is used.
    ; The epilogue STS still read R48..R51 and R64..R95; this stays off them.
    S_MOV_C0            R14, 0x1b0, CTRL_ALU(1)             ; scale_va
    S_MOV_C0            R15, 0x1b4, CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R17, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)     ; P5 = add_res
    S_ISETP_U32_I       CMP_NE, P6, R25, 0, CTRL_ALU(1)     ; P6 = mul_sigmoid
    S_SHL_I             R42, R16, 11, CTRL_ALU(1)           ; split stride = 512 * M * 4 bytes
    S_SHL_I             R24, R16, 6, CTRL_ALU(1)            ; 16 rows = 16 * M * 4 bytes
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(1)             ; b_loc = 0..15
    S_SHL_I             R22, R2, 7, CTRL_ALU(1)             ; b_base = bn_idx * 128
    S_MOV_I             R25, 4, CTRL_ALU(6)                 ; batches left
.g64x128_sk_lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)      ; b_0
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_ALU(1)   ; b_0 < batch_B
    S_ISUB_R            R23, R18, R26, CTRL_ALU(5)          ; rows left from b_0
    S_ISETP_U32_I       CMP_GE, P1, R23, 17, CTRL_YLD(13)   ; b_1 = b_0 + 16 < batch_B
    S_BRA               .g64x128_sk_done, PRED_NP0, CTRL_ALU(5)
    ; Wait the previous batch's STGs (rd bar 2) before their registers are rewritten.
    S_IMAD_R            R27, R26, R16, RZ, CTRL_WAIT(4, 6)  ; b_0 * M
    S_IMAD_WIDE_U32_I   R44, R27, 4, R40, CTRL_ALU(1)       ; &P[0][b_0][m_glob]
    S_IMAD_WIDE_U32_I   R4,  R27, 4, R12, CTRL_ALU(1)       ; &Y[b_0, m_glob]
    S_IMAD_WIDE_U32_I   R52, R26, 4, R14, CTRL_ALU(2)       ; &scale[b_0]
    S_IMAD_WIDE_U32_I   R56, R42, 1, R44, CTRL_ALU(1)       ; &P[1][b_0]
    S_IMAD_WIDE_U32_I   R46, R24, 1, R44, CTRL_ALU(1)       ; &P[0][b_1]
    S_IMAD_WIDE_U32_I   R6,  R24, 1, R4,  CTRL_ALU(1)       ; &Y[b_1]
    S_LDG_E_128_STRONG_GPU R96,  R44, 0, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU R112, R4,  0, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU R104, R56, 0, CTRL_WR(1, 1)
    S_IMAD_WIDE_U32_I   R58, R42, 1, R46, CTRL_ALU(1)       ; &P[1][b_1]
    S_LDG_E_128_STRONG_GPU R100, R46, 0, CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128_STRONG_GPU R116, R6,  0, CTRL_WR(1, 1), PRED_P1
    S_NOP               CTRL_ALU(2)
    S_LDG_E_128_STRONG_GPU R108, R58, 0, CTRL_WR(1, 2), PRED_P1
    S_BRA               .g64x128_sk_nosig, PRED_NP6, CTRL_ALU(5)
    ; sigmoid(scale[b_0]) in R55, not R53 (the high half of the R52:R53 address
    ; both loads read), so no load writes a register another load may still read.
    S_LDG_E_STRONG_GPU  _SKS0, R52, 0,  CTRL_WR(3, 1)
    S_LDG_E_STRONG_GPU  R54, R52, 64, CTRL_WR(3, 2), PRED_P1
    S_FMUL_I            _SKS0, _SKS0, F32_NEG_LOG2E, CTRL_WAIT(8, 1)
    S_FMUL_I            R54, R54, F32_NEG_LOG2E, CTRL_ALU(5)
    S_MUFU              MUFU_EX2, _SKS0, _SKS0, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R54, R54, CTRL_WR(4, 2)
    S_FADD_I            _SKS0, _SKS0, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R54, R54, F32_ONE, CTRL_WAIT(16, 5)
    S_MUFU              MUFU_RCP, _SKS0, _SKS0, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R54, R54, CTRL_WR(4, 2)
    S_FADD_R            R96,  R96,  R104, CTRL_WAIT(26, 1)  ; p0 + p1 (wait bars 1, 3 and 4)
    S_FADD_R            R97,  R97,  R105, CTRL_ALU(1)
    S_FADD_R            R98,  R98,  R106, CTRL_ALU(1)
    S_FADD_R            R99,  R99,  R107, CTRL_ALU(1)
    S_FADD_R            R100, R100, R108, CTRL_ALU(1)
    S_FADD_R            R101, R101, R109, CTRL_ALU(1)
    S_FADD_R            R102, R102, R110, CTRL_ALU(1)
    S_FADD_R            R103, R103, R111, CTRL_ALU(1)
%if %2 == 1
    IMMA_SK_MORE_SPLITS %%sig
%endif
    S_FMUL_R            R96,  R96,  _SKS0, CTRL_ALU(1)
    S_FMUL_R            R97,  R97,  _SKS0, CTRL_ALU(1)
    S_FMUL_R            R98,  R98,  _SKS0, CTRL_ALU(1)
    S_FMUL_R            R99,  R99,  _SKS0, CTRL_ALU(1)
    S_FMUL_R            R100, R100, R54, CTRL_ALU(1)
    S_FMUL_R            R101, R101, R54, CTRL_ALU(1)
    S_FMUL_R            R102, R102, R54, CTRL_ALU(1)
    S_FMUL_R            R103, R103, R54, CTRL_ALU(1)
    S_BRA               .g64x128_sk_addy, PRED_PT, CTRL_ALU(5)
.g64x128_sk_nosig:
    S_FADD_R            R96,  R96,  R104, CTRL_WAIT(2, 1)   ; p0 + p1 (wait bar 1)
    S_FADD_R            R97,  R97,  R105, CTRL_ALU(1)
    S_FADD_R            R98,  R98,  R106, CTRL_ALU(1)
    S_FADD_R            R99,  R99,  R107, CTRL_ALU(1)
    S_FADD_R            R100, R100, R108, CTRL_ALU(1)
    S_FADD_R            R101, R101, R109, CTRL_ALU(1)
    S_FADD_R            R102, R102, R110, CTRL_ALU(1)
    S_FADD_R            R103, R103, R111, CTRL_ALU(1)
%if %2 == 1
    IMMA_SK_MORE_SPLITS %%nosig
%endif
.g64x128_sk_addy:
    S_FADD_R            R96,  R96,  R112, CTRL_ALU(1), PRED_P5
    S_FADD_R            R97,  R97,  R113, CTRL_ALU(1), PRED_P5
    S_FADD_R            R98,  R98,  R114, CTRL_ALU(1), PRED_P5
    S_FADD_R            R99,  R99,  R115, CTRL_ALU(1), PRED_P5
    S_FADD_R            R100, R100, R116, CTRL_ALU(1), PRED_P5
    S_FADD_R            R101, R101, R117, CTRL_ALU(1), PRED_P5
    S_FADD_R            R102, R102, R118, CTRL_ALU(1), PRED_P5
    S_FADD_R            R103, R103, R119, CTRL_ALU(4), PRED_P5
    S_STG_E_128         R4, 0, R96,  CTRL_RD(2, 1)
    S_STG_E_128         R6, 0, R100, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R20, R20, 32, RZ, CTRL_ALU(1)       ; next batch (read by the next IADD3)
    S_IADD3_I           R25, R25, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_BRA               .g64x128_sk_lp, PRED_P2, CTRL_ALU(5)
.g64x128_sk_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endif
    S_END_KERNEL
%undef _SKS0
%endmacro

%ifdef NO_P22_SHARED_NOSK
IMMA64x128_SK k_gemm_imma_64x128_sk_q8_0, 0
%else
IMMA64x128_SK k_gemm_imma_64x128_sk_q8_0, 1
IMMA64x128_SK k_gemm_imma_64x128_sig_q8_0, 2
%endif
%endif

; ============================================================================
; Chunkwise WY Gated DeltaNet prefill (SM120, -DNO_DELTA_WY drops it)
;
; k_delta128_prefill_c2 walks T tokens one at a time per value column. With
; C = 32 tokens per chunk and gamma_t = prod(g) inside the chunk (cum = log2 gamma):
;   A[i][j] = beta_i * 2^(cum_i - cum_j) * k_i.k_j     (i > j)
;   M[i][j] =          2^(cum_i - cum_j) * q_i.k_j     (i >= j)
;   (I + A) W = beta * 2^cum * K,  (I + A) U = beta * V
;   V_new = U - W S,  O = (Q_dec S + M V_new) / sqrt(128),  Q_dec = 2^cum * Q
;   S' = 2^cum_31 * S + K_end^T V_new,  K_end = 2^(cum_31 - cum) * K
; which is the token recurrence exactly. k_delta_chunk_prep builds the per-(head,
; chunk) record (forward substitution per column instead of an explicit inverse),
; k_delta_chunk_state carries S through the chunks on HMMA.16816.F32.F16.
; tests/test_delta_wy.py models both kernels (FP16 rounding, record layout, lane
; fragments) against the recurrence.
;
; Record per (head h, chunk c), at rec_va + (h * nC + c) * 34832, all FP16 except gtot:
;   +0     W    [32 i][128 k]     +8192  Q_dec [32 i][128 k]
;   +16384 K_end^T [128 k][32 i]  +24576 U^T [128 v][32 i]
;   +32768 M    [32 i][32 j]      +34816 gtot f32
; Every row's 32-entry segments store column 16s + (2tq, 2tq+1, 2tq+8, 2tq+9)[e] at
; position 8tq + 4s + e, so lane tq of the state kernel reads both k16 steps of its
; m16n8k16 B fragments (or its V_new^T rows) with one LDG.128.
; ============================================================================
%ifndef NO_DELTA_WY
%define DWY_REC     34832
%define DWY_OFF_Q   8192
%define DWY_OFF_KE  16384
%define DWY_OFF_U   24576
%define DWY_OFF_M   32768
%define DWY_OFF_G   34816

; ============================================================================
; k_delta_gates_log_precompute: k_delta_gates_precompute that also stores
; log2(g) = A * softplus(alpha + dt_bias) * log2(e) (the EX2 input), so the chunk
; kernels form 2^(cum_i - cum_j) without dividing two underflowed decays.
; grid = (ceil(T * Hv / 128), 1, 1), block = 128, regs = 32, shmem = 0x400
; c0[0x160] u64 sa_va (alpha -> g), 0x168 u64 sb_va (beta -> beta_sig),
; 0x170 u64 acoef_va, 0x178 u64 dt_va, 0x180 u32 T * Hv, 0x184 u32 Hv - 1,
; 0x188 u64 lg_va ([T * Hv] f32), 0x190 u64 ab_va (P20: 0, or [T, 2 Hv] alpha | beta)
; ============================================================================
KERNEL k_delta_gates_log_precompute
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sa_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sb_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; acoef_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; dt_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; total_elems
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)             ; hv_mask
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; lg_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(4)

    S_IMAD_I            R2, R1, 128, R0, CTRL_WAIT(3, 6)    ; idx = cta*128 + tid
    S_ISETP_U32_R       CMP_GE, P0, R2, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LOP3_R            R3, R2, R13, LOP3_AND, CTRL_ALU(6)  ; h = idx & hv_mask
    S_IMAD_WIDE_U32_I   R4,  R2, 4, R4,  CTRL_ALU(1)        ; &sa[idx]
    S_IMAD_WIDE_U32_I   R6,  R2, 4, R6,  CTRL_ALU(1)        ; &sb[idx]
    S_IMAD_WIDE_U32_I   R8,  R3, 4, R8,  CTRL_ALU(1)        ; &acoef[h]
    S_IMAD_WIDE_U32_I   R10, R3, 4, R10, CTRL_ALU(1)        ; &dt_bias[h]
    S_IMAD_WIDE_U32_I   R14, R2, 4, R14, CTRL_ALU(6)        ; &lg[idx]

%ifndef NO_P20_AB_FUSE
    ; P20: ab_va != 0 holds alpha | beta as one [T, 2 Hv] GEMM output:
    ; alpha at ab[2 idx - h], beta Hv floats later. g and beta_sig still go to sa, sb.
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)             ; ab_va
    S_MOV_C0            R27, 0x194, CTRL_ALU(1)
    S_LOP3_R            R28, R26, R27, LOP3_OR, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(1)     ; SELs below are >= 13 cycles on
    S_SHL_I             R29, R2, 1, CTRL_ALU(5)
    S_ISUB_R            R29, R29, R3, CTRL_ALU(5)           ; 2 idx - h
    S_IMAD_WIDE_U32_I   R30, R29, 4, R26, CTRL_ALU(1)       ; &alpha
    S_IADD3_I           R29, R13, 1, RZ, CTRL_ALU(5)        ; Hv
    S_IMAD_WIDE_U32_I   R26, R29, 4, R30, CTRL_ALU(5)       ; &beta
    S_SEL_R             R30, R30, R4, P1, CTRL_ALU(1)
    S_SEL_R             R31, R31, R5, P1, CTRL_ALU(1)
    S_SEL_R             R26, R26, R6, P1, CTRL_ALU(1)
    S_SEL_R             R27, R27, R7, P1, CTRL_ALU(5)
    S_LDG_E_STRONG_GPU  R16, R30, 0, CTRL_WR(0, 1)          ; alpha (chain output: L2)
    S_LDG_E_STRONG_GPU  R17, R26, 0, CTRL_WR(0, 1)          ; beta
%else
    S_LDG_E_STRONG_GPU  R16, R4,  0, CTRL_WR(0, 1)          ; alpha (chain output: L2)
    S_LDG_E_STRONG_GPU  R17, R6,  0, CTRL_WR(0, 1)          ; beta
%endif
    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)          ; A
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)          ; dt_bias

    ; Kahan softplus + beta_sig, as k_delta_gates_precompute
    S_FADD_R            R16, R16, R19, CTRL_WAIT(1, 1)      ; x = alpha + dt_bias
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(4)
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(2)           ; |x|
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(1, 6)   ; exp(-beta)
    S_FMUL_I            R20, R20, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)   ; u = exp(-|x|)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R21, R20, F32_ONE, CTRL_WAIT(4, 5)  ; 1 + u
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(1, 1)   ; beta_sig
    S_FADD_I            R22, R21, 0xbf800000, CTRL_ALU(4)   ; (1+u) - 1
    S_MUFU              MUFU_RCP, R23, R21, CTRL_WR(2, 1)   ; 1/(1+u)
    S_FSUB_R            R22, R20, R22, CTRL_ALU(4)          ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, R20, R21, CTRL_WR(3, 1)   ; log2(1+u)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(4, 1)      ; lo / (1+u)
    S_FMAX_R            R16, R16, RZ, CTRL_ALU(6)           ; max(x, 0)
    S_FFMA_I            R20, R20, F32_LN2, R22, CTRL_WAIT(8, 6) ; ln(1+u)
    S_FADD_R            R16, R16, R20, CTRL_ALU(4)          ; softplus(x)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(4)          ; A * softplus(x)
    S_FMUL_I            R16, R16, F32_LOG2E, CTRL_ALU(6)    ; log2(g)
    S_MUFU              MUFU_EX2, R24, R16, CTRL_WR(2, 4)   ; g

    S_STG_E             R6, 0, R17, CTRL_WAIT(2, 1)         ; beta_sig (wait bar 1)
    S_STG_E             R14, 0, R16, CTRL_ALU(1)            ; log2(g)
    S_STG_E             R4, 0, R24, CTRL_WAIT(4, 6)         ; g (wait bar 2)
    FINISH

; ============================================================================
; k_delta_chunk_prep: one CTA per (head h, chunk c) builds the chunk record.
; grid = (Hv, nC, 1), block = 128, regs = 96 (max R95), shmem = 0xAB00
; c0[0x160] u64 sq_va ([T, Hk*128] f32, L2-normalized), 0x168 u64 sk_va,
; 0x170 u64 sv_va ([T, v_stride] f32), 0x178 u64 lg_va ([T, Hv] log2 g),
; 0x180 u64 beta_va ([T, Hv] beta_sig), 0x188 u64 rec_va, 0x190 u32 Hk (pow2),
; 0x194 u32 Hv, 0x198 u32 v_stride, 0x19c u32 nC (WY records, excluding any C2 suffix)
; WY_MASK_TAIL: 0x1a0 u32 T. Missing rows have Q = K = V = beta = log2 g = 0,
; so cum_31 ends at the last real token and the extra rows add nothing to S.
; SMEM: Ks [32][132] f32 at 0 (V, then W staging), Qs [32][132] at 0x4200
; (Q_dec staging), A [32][36] at 0x8400, M [32][36] at 0x9600 (permuted
; columns), per-token lg, beta, cum, 2^cum, beta*2^cum, 2^(cum_31-cum) at 0xA800.
; Phases: gram (thread i = tid/4 takes j = tid%4 + 4m, m = 0..7, 128-wide FP32
; dots from SMEM), then one value/key column per thread: forward substitution
; of (I + A) over W and U in registers, A rows streamed through a 4-deep LDS.128
; ring on barriers 2..5.
; ============================================================================
%define DWY_KS      0x0000
%define DWY_QS      0x4200
%define DWY_AS      0x8400
%define DWY_MS      0x9600
%define DWY_LGS     0xA800
%define DWY_BES     0xA880
%define DWY_CUMS    0xA900
%define DWY_EGS     0xA980
%define DWY_BGS     0xAA00
%define DWY_EES     0xAA80

; Forward-substitution A-row ring: load cursor (row, quad, slot).
%macro DWY_FS_LOAD 0
%if dwy_li < 32
    S_LDS_128           (16 + 4*dwy_ls), RZ, (DWY_AS + dwy_li*144 + dwy_lq*16), CTRL_WR(2 + dwy_ls, 1)
    %assign dwy_lq dwy_lq + 1
    %if dwy_lq*4 >= dwy_li
        %assign dwy_lq 0
        %assign dwy_li dwy_li + 1
    %endif
    %assign dwy_ls (dwy_ls + 1) % 4
%endif
%endmacro

; Pack the 32 per-token values in R(%2)..R(%2+31) (FP32, token order) into
; 16 FP16x2 registers at R(%1) in record order: R(%1 + 4tq + 2s + h) holds
; tokens 16s + 2tq + 8h (low) and + 1 (high).
%macro DWY_PACK32 2
%assign _tq 0
%rep 4
%assign _s 0
%rep 2
    S_F32_TO_F16_PACK   (%1 + 4*_tq + 2*_s),     (%2 + 16*_s + 2*_tq + 1), (%2 + 16*_s + 2*_tq),     CTRL_ALU(1)
    S_F32_TO_F16_PACK   (%1 + 4*_tq + 2*_s + 1), (%2 + 16*_s + 2*_tq + 9), (%2 + 16*_s + 2*_tq + 8), CTRL_ALU(1)
%assign _s _s + 1
%endrep
%assign _tq _tq + 1
%endrep
%endmacro

%ifdef WY_MASK_TAIL
%define DWY_ROW PRED_P4
%define DWY_GATE PRED_P5
%define DWY_EVEN PRED_P1
%define DWY_ODD PRED_P2

; R16..R19 feed the shared stores for rows that skipped LDG.
%macro DWY_ZERO_STRIPE 0
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(6)
%endmacro
%else
%define DWY_ROW PRED_PT
%define DWY_GATE PRED_P0
%define DWY_EVEN PRED_PT
%define DWY_ODD PRED_PT
%endif

KERNEL k_delta_chunk_prep
    S_CCTL_IVALL
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; c
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sk_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; lg_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; beta_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)             ; Hk
    S_MOV_C0            R17, 0x194, CTRL_ALU(4)             ; Hv

    S_IADD3_I           R18, R16, -1, RZ, CTRL_WAIT(7, 6)   ; Hk - 1 (S2R bars 0..2)
    S_LOP3_R            R18, R1, R18, LOP3_AND, CTRL_ALU(6) ; kh = h & (Hk - 1)
    S_SHL_I             R19, R2, 5, CTRL_ALU(6)             ; t0 = c * 32
%ifdef WY_MASK_TAIL
    S_MOV_C0            R30, 0x1a0, CTRL_ALU(6)
    S_ISUB_R            R30, R30, R19, CTRL_ALU(6)
    S_IMIN_S32_I        R30, R30, 32, CTRL_ALU(6)          ; rows in this chunk
    S_ISETP_U32_R       CMP_LT, P5, R0, R30, CTRL_ALU(1)
%endif
    S_SHL_I             R20, R16, 7, CTRL_ALU(6)            ; keywidth = Hk * 128
    S_SHF_R_U32_I       R21, R0, 2, CTRL_ALU(6)             ; r = tid / 4
%ifdef WY_MASK_TAIL
    S_ISETP_U32_R       CMP_LT, P4, R21, R30, CTRL_ALU(1)  ; tid / 4 owns the same row for Q, K and V
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
%endif
    S_LOP3_I            R22, R0, 3, LOP3_AND, CTRL_ALU(6)   ; q = tid % 4
    S_IADD3_R           R23, R19, R21, RZ, CTRL_ALU(6)      ; t0 + r
    S_SHL_I             R24, R22, 5, CTRL_ALU(6)            ; q * 32
    S_IMAD_I            R24, R18, 128, R24, CTRL_ALU(6)     ; kh*128 + q*32
    S_IMAD_R            R23, R23, R20, R24, CTRL_ALU(6)     ; (t0 + r)*keywidth + kh*128 + q*32
    S_IMAD_WIDE_U32_I   R24, R23, 4, R6, CTRL_ALU(1)        ; pK
    S_IMAD_WIDE_U32_I   R26, R23, 4, R4, CTRL_ALU(6)        ; pQ
    S_IADD3_R           R28, R19, R0, RZ, CTRL_ALU(6)       ; t0 + tid
    S_IMAD_R            R28, R28, R17, R1, CTRL_ALU(6)      ; (t0 + tid)*Hv + h
    S_IMAD_WIDE_U32_I   R12, R28, 4, R8, CTRL_ALU(1)        ; &lg
    S_IMAD_WIDE_U32_I   R14, R28, 4, R10, CTRL_ALU(1)       ; &beta
    S_ISETP_U32_I       CMP_LT, P0, R0, 32, CTRL_ALU(1)     ; P0: tid < 32 (token tid)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(6)      ; P1: tid == 0

%assign _k 0
%rep 8
    S_LDG_E_128 (R32 + 4*_k), R24, (16*_k), CTRL_WR(0, 1), DWY_ROW
%assign _k _k + 1
%endrep
%assign _k 0
%rep 8
    S_LDG_E_128 (R64 + 4*_k), R26, (16*_k), CTRL_WR(0, 1), DWY_ROW
%assign _k _k + 1
%endrep
    S_LDG_E  R30, R12, 0, CTRL_WR(1, 1), DWY_GATE ; lg[t0 + tid]
    S_LDG_E  R31, R14, 0, CTRL_WR(1, 2), DWY_GATE ; beta[t0 + tid]

    S_SHL_I             R3, R0, 2, CTRL_ALU(1)              ; tid * 4
    S_IMAD_I            R29, R21, 528, RZ, CTRL_ALU(6)      ; r * 528
    S_IMAD_I            R29, R22, 128, R29, CTRL_ALU(6)     ; Ks/Qs store: r*528 + q*128
    S_STS               R3, DWY_LGS, R30, CTRL_RD_WAIT(RB120(2), 2, 1), PRED_P0
    S_STS               R3, DWY_BES, R31, CTRL_RD(RB120(2), 1), PRED_P0
%ifdef WY_MASK_TAIL
    DWY_ZERO_STRIPE
%endif
%assign _k 0
%rep 8
%if _k == 0
    S_STS_128           R29, (DWY_KS + 16*_k), (R32 + 4*_k), CTRL_RD_WAIT(RB120(2), 1, 1), DWY_ROW
%else
    S_STS_128           R29, (DWY_KS + 16*_k), (R32 + 4*_k), CTRL_RD(RB120(2), 1), DWY_ROW
%endif
%ifdef WY_MASK_TAIL
    S_STS_128           R29, (DWY_KS + 16*_k), R16, CTRL_RD(RB120(2), 1), PRED_NP4
%endif
%assign _k _k + 1
%endrep
%assign _k 0
%rep 8
    S_STS_128           R29, (DWY_QS + 16*_k), (R64 + 4*_k), CTRL_RD(RB120(2), 1), DWY_ROW
%ifdef WY_MASK_TAIL
    S_STS_128           R29, (DWY_QS + 16*_k), R16, CTRL_RD(RB120(2), 1), PRED_NP4
%endif
%assign _k _k + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    ; --- cum = running FP32 sum of log2 g in token order; thread 0 stores it ---
%assign _k 0
%rep 8
    S_LDS_128           (R32 + 4*_k), RZ, (DWY_LGS + 16*_k), CTRL_WR(0, 1)
%assign _k _k + 1
%endrep
    S_FADD_R            R64, RZ, R32, CTRL_WAIT(1, 4)
%assign _k 1
%rep 31
    S_FADD_R            (R64 + _k), (R64 + _k - 1), (R32 + _k), CTRL_ALU(4)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 8
    S_STS_128           RZ, (DWY_CUMS + 16*_k), (R64 + 4*_k), CTRL_RD(RB120(2), 1), PRED_P1
%assign _k _k + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    ; --- per-token scalars (tid < 32): 2^cum, beta * 2^cum, 2^(cum_31 - cum) ---
    S_LDS               R32, R3, DWY_CUMS, CTRL_WR(0, 1)    ; cum_i
    S_LDS               R33, R3, DWY_BES,  CTRL_WR(0, 1)    ; beta_i
    S_LDS               R34, RZ, (DWY_CUMS + 124), CTRL_WR(0, 2) ; cum_31
    S_MUFU              MUFU_EX2, R35, R32, CTRL_WR_WAIT(1, 1, 1) ; 2^cum_i
    S_FSUB_R            R36, R34, R32, CTRL_ALU(5)          ; cum_31 - cum_i
    S_MUFU              MUFU_EX2, R37, R36, CTRL_WR(3, 1)   ; 2^(cum_31 - cum_i)
    S_MUFU              MUFU_EX2, R38, R34, CTRL_WR(4, 2)   ; gtot = 2^cum_31
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; rec_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R19, 0x19c, CTRL_ALU(4)             ; nC
    S_IMAD_R            R19, R1, R19, R2, CTRL_ALU(6)       ; h * nC + c
    S_IMAD_WIDE_U32_I   R12, R19, DWY_REC, R12, CTRL_ALU(1) ; pRec (R12:R13 from here on)
    S_FMUL_R            R39, R33, R35, CTRL_WAIT(26, 6)     ; beta * 2^cum (wait bars 1, 3, 4)
    S_STS               R3, DWY_EGS, R35, CTRL_RD(RB120(2), 1), PRED_P0
    S_STS               R3, DWY_BGS, R39, CTRL_RD(RB120(2), 1), PRED_P0
    S_STS               R3, DWY_EES, R37, CTRL_RD(RB120(2), 1), PRED_P0
    S_STG_E             R12, DWY_OFF_G, R38, CTRL_RD(RB120(2), 1), PRED_P1

    ; --- gram: KK[m] = k_i.k_j, QK[m] = q_i.k_j for j = jg + 4m ---
    S_SHF_R_U32_I       R24, R0, 2, CTRL_ALU(1)             ; i
    S_LOP3_I            R25, R0, 3, LOP3_AND, CTRL_ALU(6)   ; jg
    S_IMAD_I            R26, R24, 528, RZ, CTRL_ALU(1)      ; Ks row i
    S_IMAD_I            R27, R25, 528, RZ, CTRL_ALU(1)      ; Ks row jg
    S_MOV_I             R28, 32, CTRL_ALU(1)
%assign _k 0
%rep 16
    S_MOV_I             (R72 + _k), F32_ZERO, CTRL_ALU(1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(WB120(4), 4)              ; scalar STS/STG have read R35..R39
.dwy_gram:
    S_LDS_128           R32, R26, DWY_KS, CTRL_WR(0, 1)     ; k_i[d..d+3]
    S_LDS_128           R36, R26, DWY_QS, CTRL_WR(0, 1)     ; q_i[d..d+3]
%assign _m 0
%rep 8
    S_LDS_128           (R40 + 4*_m), R27, (DWY_KS + 2112*_m), CTRL_WR(0, 1) ; k_(jg+4m)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_WAIT(1, 1)
%assign _e 0
%rep 4
%assign _m 0
%rep 8
    S_FFMA_R            (R72 + _m), (R32 + _e), (R40 + 4*_m + _e), (R72 + _m), CTRL_ALU(1)
    S_FFMA_R            (R80 + _m), (R36 + _e), (R40 + 4*_m + _e), (R80 + _m), CTRL_ALU(1)
%assign _m _m + 1
%endrep
%assign _e _e + 1
%endrep
    S_IADD3_I           R26, R26, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R28, 0, CTRL_YLD(13)
    S_BRA               .dwy_gram, PRED_P2, CTRL_ALU(5)

    ; --- A[i][j] = (i > j) beta_i e KK, M[i][j] = (i >= j) e QK, e = 2^min(cum_i - cum_j, 0) ---
    S_SHL_I             R29, R24, 2, CTRL_ALU(1)            ; i * 4
    S_SHL_I             R30, R25, 2, CTRL_ALU(6)            ; jg * 4
    S_LDS               R31, R29, DWY_BES, CTRL_WR(0, 1)    ; beta_i
    S_LDS               R48, R29, DWY_CUMS, CTRL_WR(0, 1)   ; cum_i
%assign _m 0
%rep 8
    S_LDS               (R32 + _m), R30, (DWY_CUMS + 16*_m), CTRL_WR(0, 1) ; cum_(jg+4m)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_WAIT(1, 1)                     ; loads have read R29, R30
    S_ISUB_R            R26, R24, R25, CTRL_ALU(1)          ; i - jg
    S_IMAD_I            R27, R24, 144, R30, CTRL_ALU(1)     ; i*144 + jg*4
    S_SHF_R_U32_I       R28, R25, 1, CTRL_ALU(1)            ; jg >> 1
    S_LOP3_I            R29, R25, 1, LOP3_AND, CTRL_ALU(6)  ; jg & 1
    S_IMAD_I            R28, R28, 8, R29, CTRL_ALU(6)       ; position of column jg
    S_IMAD_I            R29, R24, 36, R28, CTRL_ALU(6)      ; i*36 + pos(jg)
    S_SHL_I             R29, R29, 2, CTRL_ALU(1)            ; M store base (bytes)
%assign _m 0
%rep 8
    S_FSUB_R            (R40 + _m), R48, (R32 + _m), CTRL_ALU(1)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_ALU(3)
%assign _m 0
%rep 8
    S_FMIN_R            (R40 + _m), (R40 + _m), RZ, CTRL_ALU(1)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _m 0
%rep 4
    S_MUFU              MUFU_EX2, (R40 + _m), (R40 + _m), CTRL_WR(_m, 1)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_WAIT(15, 1)
%assign _m 4
%rep 4
    S_MUFU              MUFU_EX2, (R40 + _m), (R40 + _m), CTRL_WR((_m - 4), 1)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_WAIT(15, 1)
%assign _m 0
%rep 8
    S_FMUL_R            (R48 + _m), (R40 + _m), (R72 + _m), CTRL_ALU(1) ; e * KK
    S_FMUL_R            (R56 + _m), (R40 + _m), (R80 + _m), CTRL_ALU(1) ; e * QK
%assign _m _m + 1
%endrep
    S_NOP               CTRL_ALU(3)
%assign _m 0
%rep 8
    S_FMUL_R            (R48 + _m), (R48 + _m), R31, CTRL_ALU(1)        ; * beta_i
%assign _m _m + 1
%endrep
%assign _m 0
%rep 8
    S_ISETP_S32_I       CMP_GT, P2, R26, (4*_m), CTRL_ALU(1)            ; i > jg + 4m
    S_ISETP_S32_I       CMP_GE, P3, R26, (4*_m), CTRL_YLD(13)           ; i >= jg + 4m
    S_FSEL_R            (R48 + _m), (R48 + _m), RZ, P2, CTRL_ALU(1)
    S_FSEL_R            (R56 + _m), (R56 + _m), RZ, P3, CTRL_ALU(5)
    S_STS               R27, (DWY_AS + 16*_m), (R48 + _m), CTRL_RD(RB120(2), 1)
    S_STS               R29, (DWY_MS + 4*(16*(_m & 1) + 2*((_m >> 1) & 1) + 4*(_m >> 2))), (R56 + _m), CTRL_RD(RB120(2), 1)
%assign _m _m + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    ; --- one column d = tid per thread: K_end^T row, W = beta 2^cum K ---
%assign _i 0
%rep 32
    S_LDS               (R32 + _i), R3, (DWY_KS + 528*_i), CTRL_WR(0, 1) ; k[i][d]
%assign _i _i + 1
%endrep
%assign _k 0
%rep 4
    S_LDS_128           (R80 + 4*_k), RZ, (DWY_EES + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(3, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R80 + _i), (R80 + _i), (R32 + _i), CTRL_ALU(1)
%assign _i _i + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _tq 0
%rep 4
    S_F32_TO_F16_PACK   (R64 + 4*_tq),     (R80 + 2*_tq + 1), (R80 + 2*_tq),     CTRL_ALU(1)
    S_F32_TO_F16_PACK   (R64 + 4*_tq + 1), (R80 + 2*_tq + 9), (R80 + 2*_tq + 8), CTRL_ALU(1)
%assign _tq _tq + 1
%endrep
%assign _k 0
%rep 4
    S_LDS_128           (R80 + 4*_k), RZ, (DWY_EES + 64 + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(2, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R80 + _i), (R80 + _i), (R48 + _i), CTRL_ALU(1)
%assign _i _i + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _tq 0
%rep 4
    S_F32_TO_F16_PACK   (R64 + 4*_tq + 2), (R80 + 2*_tq + 1), (R80 + 2*_tq),     CTRL_ALU(1)
    S_F32_TO_F16_PACK   (R64 + 4*_tq + 3), (R80 + 2*_tq + 9), (R80 + 2*_tq + 8), CTRL_ALU(1)
%assign _tq _tq + 1
%endrep
    S_SHL_I             R4, R0, 6, CTRL_ALU(6)              ; d * 64
    S_IMAD_WIDE_U32_I   R14, R4, 1, R12, CTRL_ALU(6)
%assign _tq 0
%rep 4
    S_STG_E_128         R14, (DWY_OFF_KE + 16*_tq), (R64 + 4*_tq), CTRL_RD(2, 1) ; K_end^T row d
%assign _tq _tq + 1
%endrep
%assign _h 0
%rep 2
%assign _k 0
%rep 4
    S_LDS_128           (R80 + 4*_k), RZ, (DWY_BGS + 64*_h + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(2, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R32 + 16*_h + _i), (R32 + 16*_h + _i), (R80 + _i), CTRL_ALU(1) ; W init
%assign _i _i + 1
%endrep
%assign _h _h + 1
%endrep

    ; --- Q_dec column: 2^cum q (after the K_end^T stores read R64..R79) ---
%assign _i 0
%rep 32
%if _i == 0
    S_LDS               (R64 + _i), R3, (DWY_QS + 528*_i), CTRL_WR_WAIT(0, 4, 1)
%else
    S_LDS               (R64 + _i), R3, (DWY_QS + 528*_i), CTRL_WR(0, 1)
%endif
%assign _i _i + 1
%endrep
%assign _h 0
%rep 2
%assign _k 0
%rep 4
    S_LDS_128           (R16 + 4*_k), RZ, (DWY_EGS + 64*_h + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(3, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R64 + 16*_h + _i), (R64 + 16*_h + _i), (R16 + _i), CTRL_ALU(1)
%assign _i _i + 1
%endrep
%assign _h _h + 1
%endrep
    ; position of column d in its 32-segment (record order), as a byte offset
    S_LOP3_I            R4, R0, 96, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R0, 6, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6, R0, 24, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R4, R4, 4, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R5, 16, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R7, 4, R4, CTRL_ALU(6)          ; R4 = 4 * position(d)
    S_BAR_SYNC          CTRL_ALU(6)                         ; Ks and Qs reads done
%assign _i 0
%rep 32
    S_STS               R4, (DWY_QS + 528*_i), (R64 + _i), CTRL_RD(RB120(2), 1) ; Q_dec staging
%assign _i _i + 1
%endrep

    ; --- V chunk through Ks: thread (r, q) loads row r, columns q*32 .. +31 ---
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; sv_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(4)              ; v_stride
    S_SHL_I             R9, R2, 5, CTRL_ALU(1)              ; t0
    S_SHF_R_U32_I       R10, R0, 2, CTRL_ALU(6)             ; r
    S_IADD3_R           R9, R9, R10, RZ, CTRL_ALU(6)        ; t0 + r
    S_LOP3_I            R11, R0, 3, LOP3_AND, CTRL_ALU(6)   ; q
    S_IMAD_I            R5, R1, 4, R11, CTRL_ALU(6)         ; h*4 + q
    S_SHL_I             R5, R5, 5, CTRL_ALU(6)              ; h*128 + q*32
    S_IMAD_R            R5, R9, R8, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R5, 4, R6, CTRL_ALU(6)         ; pV
%assign _k 0
%rep 8
%if _k == 0
    S_LDG_E_128 (R64 + 4*_k), R14, (16*_k), CTRL_WR_WAIT(0, 4, 1), DWY_ROW
%else
    S_LDG_E_128 (R64 + 4*_k), R14, (16*_k), CTRL_WR(0, 1), DWY_ROW
%endif
%assign _k _k + 1
%endrep
    S_IMAD_I            R5, R10, 528, RZ, CTRL_ALU(6)
    S_IMAD_I            R5, R11, 128, R5, CTRL_ALU(6)       ; r*528 + q*128
%ifdef WY_MASK_TAIL
    DWY_ZERO_STRIPE
%endif
%assign _k 0
%rep 8
%if _k == 0
    S_STS_128           R5, (DWY_KS + 16*_k), (R64 + 4*_k), CTRL_RD_WAIT(RB120(2), 1, 1), DWY_ROW
%else
    S_STS_128           R5, (DWY_KS + 16*_k), (R64 + 4*_k), CTRL_RD(RB120(2), 1), DWY_ROW
%endif
%ifdef WY_MASK_TAIL
    S_STS_128           R5, (DWY_KS + 16*_k), R16, CTRL_RD(RB120(2), 1), PRED_NP4
%endif
%assign _k _k + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
%assign _i 0
%rep 32
    S_LDS               (R64 + _i), R3, (DWY_KS + 528*_i), CTRL_WR(0, 1) ; v[i][d]
%assign _i _i + 1
%endrep
%assign _h 0
%rep 2
%assign _k 0
%rep 4
    S_LDS_128           (R16 + 4*_k), RZ, (DWY_BES + 64*_h + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(3, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R64 + 16*_h + _i), (R64 + 16*_h + _i), (R16 + _i), CTRL_ALU(1) ; U init
%assign _i _i + 1
%endrep
%assign _h _h + 1
%endrep
    S_NOP               CTRL_ALU(4)

    ; --- (I + A) [W U] = [W U]: row i -= A[i][j] * row j, j ascending ---
%assign dwy_li 1
%assign dwy_lq 0
%assign dwy_ls 0
%rep 4
    DWY_FS_LOAD
%endrep
%assign dwy_ci 1
%assign dwy_cq 0
%assign dwy_cs 0
%rep 136
%assign _j0 (dwy_cq*4)
%assign _jn (dwy_ci - _j0)
%if _jn > 4
%assign _jn 4
%endif
%assign _e 0
%rep _jn
%if _e == 0
    S_FFMA_NEGA_R       (R32 + dwy_ci), (R16 + 4*dwy_cs + _e), (R32 + _j0 + _e), (R32 + dwy_ci), CTRL_WAIT((1 << (2 + dwy_cs)), 2)
%else
    S_FFMA_NEGA_R       (R32 + dwy_ci), (R16 + 4*dwy_cs + _e), (R32 + _j0 + _e), (R32 + dwy_ci), CTRL_ALU(2)
%endif
    S_FFMA_NEGA_R       (R64 + dwy_ci), (R16 + 4*dwy_cs + _e), (R64 + _j0 + _e), (R64 + dwy_ci), CTRL_ALU(2)
%assign _e _e + 1
%endrep
    DWY_FS_LOAD
%assign dwy_cq dwy_cq + 1
%if dwy_cq*4 >= dwy_ci
%assign dwy_cq 0
%assign dwy_ci dwy_ci + 1
%endif
%assign dwy_cs (dwy_cs + 1) % 4
%endrep
%if dwy_ci != 32
%error "DeltaNet WY forward substitution: group count"
%endif
    S_NOP               CTRL_ALU(4)

    ; --- U^T row d ---
    DWY_PACK32          R16, R64
    S_SHL_I             R5, R0, 6, CTRL_ALU(6)              ; d * 64
    S_IMAD_WIDE_U32_I   R14, R5, 1, R12, CTRL_ALU(6)
%assign _tq 0
%rep 4
    S_STG_E_128         R14, (DWY_OFF_U + 16*_tq), (R16 + 4*_tq), CTRL_RD(2, 1)
%assign _tq _tq + 1
%endrep
    S_BAR_SYNC          CTRL_ALU(6)                         ; V column reads done
%assign _i 0
%rep 32
    S_STS               R4, (DWY_KS + 528*_i), (R32 + _i), CTRL_RD(RB120(3), 1) ; W staging
%assign _i _i + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(12), 6)

    ; --- copy W, Q_dec (FP32 staging, record order) and M out as FP16 ---
    S_SHF_R_U32_I       R5, R0, 4, CTRL_ALU(1)              ; row (+ 8k)
    S_LOP3_I            R6, R0, 15, LOP3_AND, CTRL_ALU(6)   ; 8-column group
    S_IMAD_I            R7, R5, 528, RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R6, 32, R7, CTRL_ALU(6)         ; staging row*528 + group*32
    S_SHL_I             R5, R5, 8, CTRL_ALU(6)
    S_IMAD_I            R5, R6, 16, R5, CTRL_ALU(6)         ; record row*256 + group*16
    S_IMAD_WIDE_U32_I   R14, R5, 1, R12, CTRL_ALU(6)
%assign _k 0
%rep 4
    S_LDS_128           (R32 + 8*_k), R7, (DWY_KS + 4224*_k), CTRL_WR(0, 1)
    S_LDS_128           (R36 + 8*_k), R7, (DWY_KS + 4224*_k + 16), CTRL_WR(0, 1)
    S_LDS_128           (R64 + 8*_k), R7, (DWY_QS + 4224*_k), CTRL_WR(0, 1)
    S_LDS_128           (R68 + 8*_k), R7, (DWY_QS + 4224*_k + 16), CTRL_WR(0, 1)
%assign _k _k + 1
%endrep
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(1)              ; M row
    S_LOP3_I            R6, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R8, R5, 144, RZ, CTRL_ALU(6)
    S_IMAD_I            R8, R6, 32, R8, CTRL_ALU(6)         ; row*144 + group*32
    S_LDS_128           R24, R8, DWY_MS, CTRL_WR(1, 1)
    S_LDS_128           R28, R8, (DWY_MS + 16), CTRL_WR(1, 1)
    S_SHL_I             R5, R5, 6, CTRL_ALU(6)
    S_IMAD_I            R5, R6, 16, R5, CTRL_ALU(6)
    S_IADD3_I           R5, R5, DWY_OFF_M, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R12, CTRL_ALU(1)        ; M record row
    S_NOP               CTRL_WAIT(1, 1)
%assign _k 0
%rep 4
%assign _e 0
%rep 4
    S_F32_TO_F16_PACK   (R16 + _e), (R32 + 8*_k + 2*_e + 1), (R32 + 8*_k + 2*_e), CTRL_ALU(1)
%assign _e _e + 1
%endrep
%assign _e 0
%rep 4
    S_F32_TO_F16_PACK   (R20 + _e), (R64 + 8*_k + 2*_e + 1), (R64 + 8*_k + 2*_e), CTRL_ALU(1)
%assign _e _e + 1
%endrep
%ifdef WY_MASK_TAIL
    S_NOP               CTRL_ALU(2)                     ; finish FP16 packing before the vector store
%endif
    S_STG_E_128         R14, (2048*_k), R16, CTRL_RD(2, 1)
    S_STG_E_128         R14, (DWY_OFF_Q + 2048*_k), R20, CTRL_RD(2, 1)
    S_NOP               CTRL_WAIT(4, 1)                     ; R16..R23 read before the next pack
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(2, 1)
%assign _e 0
%rep 4
    S_F32_TO_F16_PACK   (R16 + _e), (R24 + 2*_e + 1), (R24 + 2*_e), CTRL_ALU(1)
%assign _e _e + 1
%endrep
%ifdef WY_MASK_TAIL
    S_NOP               CTRL_ALU(4)                     ; finish FP16 packing before the vector store
%endif
    S_STG_E_128         R10, 0, R16, CTRL_RD(2, 2)
    FINISH

; ============================================================================
; k_delta_chunk_state: one CTA per (head h, 16 value columns vb), S^T[16 v][128 k]
; held as HMMA C fragments (warp w owns k = 32w .. 32w+31, n-tile n = 8 keys),
; carried through the nC chunk records in order:
;   P1_w = S^T_w W^T_w, P2_w = S^T_w Q_dec^T_w        (S^T rounded to FP16)
;   V_new^T = U^T - sum_w P1_w,  O^T = sum_w P2_w + V_new^T M^T,  out = O / sqrt(128)
;   S^T_w = gtot * S^T_w + V_new^T K_end_w             (FP32 accumulate)
; The warp partials meet in shared memory (double buffered by chunk parity) and
; every warp sums them in warp order, so all four hold the same V_new^T.
; grid = (Hv, 8, 1), block = 128, regs = 120 (max R119), shmem = 0x8000
; c0[0x160] u64 rec_va, 0x168 u64 state_va ([Hv][128 v][128 k] f32),
; 0x170 u64 out_va ([T, valuewidth] f32), 0x178 u32 valuewidth, 0x17c u32 nC
; WY_MASK_TAIL: 0x180 u32 T
; Registers: R16..R31 S, R32..R39 S^T / V_new^T A fragments, R40..R55 W then
; K_end B fragments, R56..R71 Q_dec B fragments, R72..R79 U^T, R80..R83 M,
; R84 gtot, R88..R103 P1, R104..R119 P2. HMMA operand reads set read barrier 4.
; ============================================================================
KERNEL k_delta_chunk_state
    S_CCTL_IVALL
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; vb
    S_MOV_C0            R32, 0x160, CTRL_ALU(1)             ; rec_va
    S_MOV_C0            R33, 0x164, CTRL_ALU(1)
    S_MOV_C0            R34, 0x168, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R35, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R36, 0x170, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R37, 0x174, CTRL_ALU(1)
    S_MOV_C0            R85, 0x178, CTRL_ALU(1)             ; valuewidth
    S_MOV_C0            R3,  0x17c, CTRL_ALU(4)             ; nC (chunks left)

    S_SHF_R_U32_I       R40, R0, 5, CTRL_WAIT(7, 6)         ; w
    S_LOP3_I            R41, R0, 31, LOP3_AND, CTRL_ALU(6)  ; lane
    S_SHF_R_U32_I       R42, R41, 2, CTRL_ALU(6)            ; g
    S_LOP3_I            R43, R41, 3, LOP3_AND, CTRL_ALU(6)  ; tq
    S_IMAD_R            R44, R1, R3, RZ, CTRL_ALU(6)        ; h * nC
    S_IMAD_WIDE_U32_I   R32, R44, DWY_REC, R32, CTRL_ALU(6) ; record of (h, chunk 0)
    S_SHL_I             R45, R43, 4, CTRL_ALU(6)            ; tq * 16
    S_IMAD_I            R46, R42, 64, R45, CTRL_ALU(6)      ; g*64 + tq*16
    S_IMAD_I            R47, R42, 256, R45, CTRL_ALU(6)
    S_IMAD_I            R47, R40, 64, R47, CTRL_ALU(6)      ; W row g, warp w, lane tq
    S_IMAD_WIDE_U32_I   R4, R47, 1, R32, CTRL_ALU(6)        ; pA (W, Q_dec)
    S_IMAD_I            R47, R40, 2048, R46, CTRL_ALU(6)
    S_IADD3_I           R47, R47, DWY_OFF_KE, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R47, 1, R32, CTRL_ALU(6)        ; pB (K_end^T rows 32w + g)
    S_IMAD_I            R47, R2, 1024, R46, CTRL_ALU(6)
    S_IADD3_I           R47, R47, DWY_OFF_U, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R47, 1, R32, CTRL_ALU(6)        ; pC (U^T rows vb*16 + g)
    S_IMAD_I            R47, R40, 512, R46, CTRL_ALU(6)
    S_IADD3_I           R47, R47, DWY_OFF_M, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R47, 1, R32, CTRL_ALU(6)       ; pD (M rows 8w + g)
    S_MOV_I             R86, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R86, DWY_OFF_G, R32, CTRL_ALU(6) ; pG
    S_IMAD_I            R48, R1, 8, R2, CTRL_ALU(6)         ; h*8 + vb
    S_IMAD_I            R48, R48, 16, R42, CTRL_ALU(6)      ; h*128 + vb*16 + g (value column)
    S_SHL_I             R47, R48, 7, CTRL_ALU(6)
    S_IMAD_I            R47, R40, 32, R47, CTRL_ALU(6)
    S_IMAD_I            R47, R43, 2, R47, CTRL_ALU(6)       ; column*128 + 32w + 2tq
    S_IMAD_WIDE_U32_I   R72, R47, 4, R34, CTRL_ALU(6)       ; state row g, keys 32w + 2tq
    S_IMAD_I            R47, R40, 8, RZ, CTRL_ALU(6)
    S_IMAD_I            R47, R43, 2, R47, CTRL_ALU(6)       ; token 8w + 2tq
%ifdef WY_MASK_TAIL
    S_MOV_C0            R87, 0x180, CTRL_ALU(6)
    S_ISUB_R            R87, R87, R47, CTRL_ALU(1)         ; T - first token of this lane
%endif
    S_IMAD_R            R47, R47, R85, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R47, 4, R36, CTRL_ALU(6)       ; pO
    S_SHL_I             R2, R41, 4, CTRL_ALU(6)             ; sL = lane*16
    S_IMAD_I            R0, R40, 2048, R2, CTRL_ALU(6)      ; sW = w*2048 + lane*16
    S_IMAD_I            R1, R40, 512, R2, CTRL_ALU(6)
    S_IADD3_I           R1, R1, 8192, RZ, CTRL_ALU(6)       ; sL2 = 8192 + w*512 + lane*16

%assign _n 0
%rep 4
    S_LDG_E_64 (R16 + 4*_n), R72, (32*_n), CTRL_WR(5, 1)
    S_LDG_E_64 (R18 + 4*_n), R72, (4096 + 32*_n), CTRL_WR(5, 1)
%assign _n _n + 1
%endrep
%assign _n 0
%rep 4
    S_LDG_E_128 (R40 + 4*_n), R4, (2048*_n), CTRL_WR(0, 1)
    S_LDG_E_128 (R56 + 4*_n), R4, (DWY_OFF_Q + 2048*_n), CTRL_WR(0, 1)
%assign _n _n + 1
%endrep
    S_NOP               CTRL_WAIT(32, 1)                    ; S loaded

.dwy_chunk:
    S_LDG_E_128 R72, R8, 0,   CTRL_WR(1, 1)      ; U^T row vb*16 + g
    S_LDG_E_128 R76, R8, 512, CTRL_WR(1, 1)      ; U^T row vb*16 + g + 8
    S_LDG_E_128 R80, R10, 0,  CTRL_WR(1, 1)      ; M row 8w + g
    S_LDG_E  R84, R12, 0,     CTRL_WR(1, 1)      ; gtot

    ; S^T -> FP16 A fragments (k16 step s = n-tiles 2s, 2s + 1)
    S_F32_TO_F16_PACK   R32, R17, R16, CTRL_WAIT(16, 1)     ; previous chunk's HMMAs read R32..R39
    S_F32_TO_F16_PACK   R33, R19, R18, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R34, R21, R20, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R35, R23, R22, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R36, R25, R24, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R37, R27, R26, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R38, R29, R28, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R39, R31, R30, CTRL_ALU(6)

    ; P1 = S^T W^T, P2 = S^T Q_dec^T over this warp's 32 keys (wait W/Q and the
    ; previous O stores, which read R96..R99)
%assign _n 0
%rep 4
%if _n == 0
    S_HMMA_16816_F32    (R88 + 4*_n),  R32, (R40 + 4*_n), RZ, CTRL_WR_RD_WAIT(7, 4, 9, 4)
%else
    S_HMMA_16816_F32    (R88 + 4*_n),  R32, (R40 + 4*_n), RZ, CTRL_RD(4, 4)
%endif
    S_HMMA_16816_F32    (R104 + 4*_n), R32, (R56 + 4*_n), RZ, CTRL_RD(4, 4)
%assign _n _n + 1
%endrep
%assign _n 0
%rep 4
    S_HMMA_16816_F32    (R88 + 4*_n),  R36, (R42 + 4*_n), (R88 + 4*_n),  CTRL_RD(4, 4)
    S_HMMA_16816_F32    (R104 + 4*_n), R36, (R58 + 4*_n), (R104 + 4*_n), CTRL_RD(4, 4)
%assign _n _n + 1
%endrep

    ; K_end^T B fragments into R40..R55 once the HMMAs have read W
%assign _n 0
%rep 4
%if _n == 0
    S_LDG_E_128 (R40 + 4*_n), R6, (512*_n), CTRL_WR_WAIT(0, 16, 1)
%else
    S_LDG_E_128 (R40 + 4*_n), R6, (512*_n), CTRL_WR(0, 1)
%endif
%assign _n _n + 1
%endrep
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)                        ; >= 36c after the last HMMA
%assign _n 0
%rep 4
    S_STS_128           R0, (512*_n), (R88 + 4*_n), CTRL_RD(RB120(5), 1)
    S_STS_128           R0, (8192 + 512*_n), (R104 + 4*_n), CTRL_RD(RB120(5), 1)
%assign _n _n + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    ; sum P1 over warps 0..3 in order; P2 of n-tile w over warps 0..3
%assign _n 0
%rep 4
    S_LDS_128           (R88 + 4*_n),  R2, (512*_n), CTRL_WR(2, 1)
    S_LDS_128           (R104 + 4*_n), R2, (2048 + 512*_n), CTRL_WR(2, 1)
    S_LDS_128           (R56 + 4*_n),  R2, (4096 + 512*_n), CTRL_WR(2, 1)
%assign _n _n + 1
%endrep
    S_NOP               CTRL_WAIT(4, 1)
%assign _k 0
%rep 16
    S_FADD_R            (R88 + _k), (R88 + _k), (R104 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 16
    S_FADD_R            (R88 + _k), (R88 + _k), (R56 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _n 0
%rep 4
    S_LDS_128           (R104 + 4*_n), R2, (6144 + 512*_n), CTRL_WR(2, 1)
    S_LDS_128           (R56 + 4*_n),  R1, (2048*_n), CTRL_WR(3, 1)
%assign _n _n + 1
%endrep
    S_NOP               CTRL_WAIT(4, 1)
%assign _k 0
%rep 16
    S_FADD_R            (R88 + _k), (R88 + _k), (R104 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(8, 1)
%assign _k 0
%rep 4
    S_FADD_R            (R56 + _k), (R56 + _k), (R60 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 4
    S_FADD_R            (R56 + _k), (R56 + _k), (R64 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 4
    S_FADD_R            (R56 + _k), (R56 + _k), (R68 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep

    ; V_new^T = U^T - P1 (FP32), then FP16 A fragments
%assign _n 0
%rep 4
%if _n == 0
    S_F16_TO_F32_H0     (R104 + 4*_n), (R72 + _n), CTRL_WAIT(2, 1)
%else
    S_F16_TO_F32_H0     (R104 + 4*_n), (R72 + _n), CTRL_ALU(1)
%endif
    S_F16_TO_F32_H1     (R105 + 4*_n), (R72 + _n), CTRL_ALU(1)
    S_F16_TO_F32_H0     (R106 + 4*_n), (R76 + _n), CTRL_ALU(1)
    S_F16_TO_F32_H1     (R107 + 4*_n), (R76 + _n), CTRL_ALU(1)
%assign _n _n + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _k 0
%rep 16
    S_FSUB_R            (R104 + _k), (R104 + _k), (R88 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _k 0
%rep 8
    S_F32_TO_F16_PACK   (R32 + _k), (R105 + 2*_k), (R104 + 2*_k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 16
    S_FMUL_R            (R16 + _k), (R16 + _k), R84, CTRL_ALU(1) ; S *= gtot
%assign _k _k + 1
%endrep

    ; S^T += V_new^T K_end (4 n-tiles x 2 k16 steps); O^T = P2 + V_new^T M^T
    S_HMMA_16816_F32    R16, R32, R40, R16, CTRL_WR_RD_WAIT(7, 4, 1, 6)
    S_HMMA_16816_F32    R20, R32, R44, R20, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R24, R32, R48, R24, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R28, R32, R52, R28, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R96, R32, R80, R56, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R16, R36, R42, R16, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R20, R36, R46, R20, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R24, R36, R50, R24, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R28, R36, R54, R28, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R96, R36, R82, R96, CTRL_RD(4, 6)

    ; next chunk's record (loads read their pointers before they complete: all waited)
    S_IMAD_WIDE_U32_I   R4,  R86, DWY_REC, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R86, DWY_REC, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R86, DWY_REC, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R86, DWY_REC, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R86, DWY_REC, R12, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
%ifdef WY_MASK_TAIL
    S_ISETP_S32_I       CMP_GT, P1, R87, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P2, R87, 1, CTRL_ALU(1)
    S_IADD3_I           R87, R87, -32, RZ, CTRL_ALU(1)
%endif
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13)     ; P0: another chunk
%assign _n 0
%rep 4
%if _n == 0
    S_LDG_E_128 (R40 + 4*_n), R4, (2048*_n), CTRL_WR_WAIT(0, 16, 1), PRED_P0
%else
    S_LDG_E_128 (R40 + 4*_n), R4, (2048*_n), CTRL_WR(0, 1), PRED_P0
%endif
    S_LDG_E_128 (R56 + 4*_n), R4, (DWY_OFF_Q + 2048*_n), CTRL_WR(0, 1), PRED_P0
%assign _n _n + 1
%endrep
    S_LOP3_I            R0, R0, 16384, LOP3_XOR, CTRL_ALU(1) ; other partial buffer
    S_LOP3_I            R1, R1, 16384, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R2, R2, 16384, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R85, 4, R14, CTRL_ALU(1)      ; pO + valuewidth*4 (token + 1)
    S_NOP               CTRL_YLD(12)                        ; >= 36c after the O HMMA
    S_FMUL_I            R96, R96, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I            R97, R97, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I            R98, R98, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I            R99, R99, F32_INV_SQRT128, CTRL_ALU(4)
    S_STG_E             R14,  0,  R96, CTRL_RD(3, 1), DWY_EVEN ; (token 8w + 2tq,     value g)
    S_STG_E             R100, 0,  R97, CTRL_RD(3, 1), DWY_ODD  ; (token 8w + 2tq + 1, value g)
    S_STG_E             R14,  32, R98, CTRL_RD(3, 1), DWY_EVEN ; value g + 8
    S_STG_E             R100, 32, R99, CTRL_RD(3, 1), DWY_ODD
    S_IMAD_WIDE_U32_I   R14, R85, 128, R14, CTRL_WAIT(8, 1) ; next 32 tokens (stores read pO)
    S_NOP               CTRL_YLD(12)                        ; S HMMAs done before the next pack
    S_BRA               .dwy_chunk, PRED_P0, CTRL_ALU(5)

    ; final state
    S_S2R               R88, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R89, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R90, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R92, 0x168, CTRL_ALU(1)
    S_MOV_C0            R93, 0x16c, CTRL_ALU(4)
    S_SHF_R_U32_I       R91, R88, 5, CTRL_WAIT(7, 6)        ; w
    S_LOP3_I            R94, R88, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_SHF_R_U32_I       R95, R94, 2, CTRL_ALU(6)            ; g
    S_LOP3_I            R94, R94, 3, LOP3_AND, CTRL_ALU(6)  ; tq
    S_IMAD_I            R89, R89, 8, R90, CTRL_ALU(6)
    S_IMAD_I            R89, R89, 16, R95, CTRL_ALU(6)      ; value column
    S_SHL_I             R89, R89, 7, CTRL_ALU(6)
    S_IMAD_I            R89, R91, 32, R89, CTRL_ALU(6)
    S_IMAD_I            R89, R94, 2, R89, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R92, R89, 4, R92, CTRL_ALU(6)
%assign _n 0
%rep 4
    S_STG_E_64          R92, (32*_n), (R16 + 4*_n), CTRL_ALU(1)
    S_STG_E_64          R92, (4096 + 32*_n), (R18 + 4*_n), CTRL_ALU(1)
%assign _n _n + 1
%endrep
    FINISH
%endif

; ============================================================================
; Grouped MoE HMMA, 32 tokens per pass (SM120 only)
;   k_moe_grouped_q4k_hmma_sm120       Q4_K Gate + Up + SwiGLU  (-DNO_MOE_Q4K_128 drops it)
;   k_moe_grouped_q5k_hmma_sm120       Q5_K Down + prob scatter (-DNO_MOE_Q5K_128 drops both downs)
;   k_moe_grouped_q4k_down_hmma_sm120  Q4_K Down + prob scatter
; At pp512 an expert sees 16 tokens on average and more than 32 almost never, so
; the 64-token tile of k_moe_grouped_*_hmma leaves half its warps without HMMA work
; while they hold registers and shared memory. These kernels keep the 64-token
; descriptors and the c0 ABI of the kernels they replace, and run each descriptor
; as up to two 32-token passes.
;   A tile: 64 weight rows x 32 K (FP16). Gate/Up stacks 32 Gate rows (0..31) over
;           the same 32 Up rows (32..63), so both projections share one X tile.
;   B tile: 32 tokens x 32 K (FP16). Warp w (0..3) multiplies A rows 16w..16w+15 by
;           all 32 tokens: 4 n8 HMMA tiles, 16 accumulators per thread.
;   Loader: thread (row = tid >> 1, half = tid & 1) dequantizes 16 weights of its row
;           per stage, as k_moe_grouped_*_hmma; thread (tid >> 2, tid & 3) packs 8
;           activations. Each thread loads the qs of two 64-wide K chunks at once.
;   SMEM:   two 6 KiB stages (A at +0, B at +0x1000); the epilogue transposes the
;           64 x 32 FP32 tile into the first 8 KiB.
;   grid = (M / 32 [Gate/Up] or M / 64 [Down], descriptor count, 1), block = 128,
;   regs = 92 (+2 = 94 -> 96 allocated -> 5 CTAs/SM), shmem = 0x3000 (5 CTAs in 64 KiB)
; Descriptors, sorted_tok/slot/prob and X are read .STRONG.GPU (from L2), so the
; kernels need no CCTL.IVALL (PORTING_SM120 3.6). Weights use plain loads.
; ============================================================================
%macro MZ_REGMAP 1
%if %1 == 0
%define MZ_F16 0
%define MZ_P22 0
%define MZ_P22S 0
%define MZ_XF    24                 ; R24..R31 eight FP32 activations
%define MZ_ACC   32                 ; R32..R47 accumulators, n8 tiles 0..3
%define MZ_QA    48                 ; R48..R51 qs of the even chunk
%define MZ_QB    52                 ; R52..R55 qs of the odd chunk
%define MZ_HDR   56                 ; R56..R59 raw super-block header, then Q5_K qh
%define MZ_D     60                 ; R60 d, R61 dmin, R62 sc03, R63 sc47, R64 m03, R65 m47
%define MZ_KC    66                 ; k_chunk - K / 64 (low two bits = chunk within super-block)
%define MZ_ONE   67
%define MZ_C1024 68                 ; +1024h2
%define MZ_N1024 69                 ; -1024h2
%define MZ_C64   70                 ; +64h2
%define MZ_N64   71                 ; -64h2
%define MZ_MB0   72                 ; F32_MAGIC_B0
%define MZ_MB1   73                 ; F32_MAGIC_B1
%define MZ_LA0   74                 ; LDSM A, k 0..15
%define MZ_LA1   75                 ; LDSM A, k 16..31
%define MZ_LB0   76                 ; LDSM B, k 0..15 (includes the 0x1000 B base)
%define MZ_LB1   77                 ; LDSM B, k 16..31
%define MZ_AS0   78                 ; STS A, weights 0..7 of this thread's 16
%define MZ_AS1   79                 ; STS A, weights 8..15
%define MZ_XS    80                 ; STS B (includes the 0x1000 B base)
%define MZ_QOFF  81                 ; qs offset in the block: 16 (Q4_K) or 48 (Q5_K) + half * 16
%define MZ_GX    82                 ; R82:R83 X pointer
%define MZ_GB    84                 ; R84:R85 super-block pointer
%define MZ_GQ    86                 ; R86:R87 qs pointer of the even chunk
%define MZ_BB    88                 ; R88:R89 row base
%define MZ_REM   90                 ; tokens left in this descriptor from this pass on
%define MZ_IDX0  91                 ; off + t_base + pass * 32
%else
; P21 FP16X map (k_moe_grouped_*_f16): 78 registers (+2 = 80 -> 6 CTAs/SM). X is FP16
; (four registers), the k1 LDSM and second weight STS addresses are formed in place
; (MZ_LDSM_K1, MZ_BIAS_FMA_STORE), the HADD2 biases are immediates, and the row base,
; rem and idx0 live in shared memory at MZ_SPILL + tid * 16 between passes.
%define MZ_F16 1
%ifdef NO_P22_MOE_SMEM5
%define MZ_P22 0
%else
%define MZ_P22 1
%endif
%ifdef NO_P22_MOE_SCALE
%define MZ_P22S 0
%else
%define MZ_P22S 1
%endif
%undef MZ_N1024
%undef MZ_N64
%undef MZ_LA1
%undef MZ_LB1
%undef MZ_AS1
%undef MZ_QOFF
%undef MZ_BB
%define MZ_XF    24                 ; R24..R27 eight FP16 activations
%define MZ_ACC   28                 ; R28..R43 accumulators, n8 tiles 0..3
%define MZ_QA    44                 ; R44..R47 qs of the even chunk
%define MZ_QB    48                 ; R48..R51 qs of the odd chunk
%define MZ_HDR   52                 ; R52..R55 raw super-block header, then Q5_K qh
%define MZ_D     56                 ; R56 d, R57 dmin, R58 sc03, R59 sc47, R60 m03, R61 m47
%define MZ_KC    62
%define MZ_ONE   63
%define MZ_C1024 64
%define MZ_C64   65
%define MZ_MB0   66
%define MZ_MB1   67
%define MZ_LA0   68
%define MZ_LB0   69
%define MZ_AS0   70
%define MZ_XS    71
%define MZ_GX    72                 ; R72:R73 X pointer
%define MZ_GB    74                 ; R74:R75 super-block pointer
%define MZ_GQ    76                 ; R76:R77 qs pointer of the even chunk
%define MZ_REM   46                 ; epilogue only (R46, R47 are QA in the k-loop)
%define MZ_IDX0  47
%endif
%endmacro
%define MZ_SPILL 0x3000
MZ_REGMAP 0
%define MZ_STAGE1 0x1800
; P22 (MZ_P22): A stages at 0x0000 and 0x1000, one B tile at 0x2000 and a 16-byte CTA
; record {e, -, rem, idx0} at MZ_REC; shmem 0x2880 (10 KiB + the record, so five CTAs
; with the 1 KiB reserve fit the 64 KiB carveout). The B tile is rewritten only after
; a BAR.SYNC that follows every warp's LDSMs of it (end of MZ_HMMA).
%define MZ_REC   0x2800
%define MZ_B_P22 0x2000

; MZ_UNPACK_HDR wait: EMIT_PF_Q4K_UNPACK_HDR on the MZ registers.
%macro MZ_UNPACK_HDR 1
    S_F16_TO_F32_H0     MZ_D+0, MZ_HDR+0, CTRL_WAIT(%1, 1)  ; d
    S_F16_TO_F32_H1     MZ_D+1, MZ_HDR+0, CTRL_ALU(1)       ; dmin
    S_LOP3_I            MZ_D+2, MZ_HDR+1, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1) ; sc03
    S_LOP3_I            MZ_D+4, MZ_HDR+2, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1) ; m03
    S_SHF_R_U32_I       R0,  MZ_HDR+1, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R1,  MZ_HDR+2, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R2,  MZ_HDR+3, 4, CTRL_ALU(4)
    S_LOP3_I            R0,  R0,  0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1,  R1,  0x30303030, LOP3_AND, CTRL_ALU(4)
    S_LOP3_3I           MZ_D+3, MZ_HDR+3, 0x0f0f0f0f, R0, LOP3_AB_OR_C, CTRL_ALU(1) ; sc47
    S_LOP3_3I           MZ_D+5, R2,  0x0f0f0f0f, R1, LOP3_AB_OR_C, CTRL_ALU(4) ; m47
%endmacro

; MZ_SCALE hi, odd: R14 = d * sc, R15 = dmin * m (FP16x2) of sub-block
; 2 * (chunk & 3) + hi. The chunk's parity is static in the unrolled loop.
%macro MZ_SCALE 2
    S_LOP3_I            R12, MZ_KC, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R12, 0, CTRL_YLD(13)
    S_SEL_R             R14, MZ_D+3, MZ_D+2, P2, CTRL_ALU(1)
    S_SEL_R             R15, MZ_D+5, MZ_D+4, P2, CTRL_ALU(6)
%if %2
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R15, R15, 16, CTRL_ALU(6)
%endif
%if %1 == 0
    S_LOP3_3I           R14, R14, 0x00ff, MZ_MB0, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0x00ff, MZ_MB0, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B0, CTRL_ALU(4)
%else
    S_LOP3_3I           R14, R14, 0xff00, MZ_MB1, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0xff00, MZ_MB1, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B1, CTRL_ALU(4)
%endif
    S_FMUL_R            R14, MZ_D+0, R14, CTRL_ALU(1)
    S_FMUL_R            R15, MZ_D+1, R15, CTRL_ALU(4)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)
%endmacro

; P22 MZ_SCALE_NIB hi, odd, qs, wait: MZ_SCALE then MZ_NIBBLES as one stream, with
; P2 (sub-block pair, (MZ_KC & 2) != 0) set when MZ_KC changes, so no LOP3/ISETP here.
; Every instruction stalls 1; each dependent pair is >= 5 cycles apart (>= 4 for
; FMA -> FMA), PORTING_SM120 3.2. Only the first PRMT reads qs, so it alone waits.
%macro MZ_SCALE_NIB 4
%if %1 == 0
%define _MZC MZ_C1024
%define _MZM 0x000f000f
%define _MZB MZ_MB0
%define _MZS 0x00ff
%define _MZF F32_NEG_MAGIC_B0
%else
%define _MZC MZ_C64
%define _MZM 0x00f000f0
%define _MZB MZ_MB1
%define _MZS 0xff00
%define _MZF F32_NEG_MAGIC_B1
%endif
    S_SEL_R             R14, MZ_D+3, MZ_D+2, P2, CTRL_ALU(1)
    S_SEL_R             R15, MZ_D+5, MZ_D+4, P2, CTRL_ALU(1)
    S_PRMT_I            R0, (%3)+0, 0x4140, RZ, CTRL_WAIT(%4, 1)
    S_PRMT_I            R1, (%3)+0, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R2, (%3)+1, 0x4140, RZ, CTRL_ALU(1)
%if %2
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R15, R15, 16, CTRL_ALU(1)
    S_PRMT_I            R3, (%3)+1, 0x4342, RZ, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R1, R1, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R14, R14, _MZS, _MZB, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, _MZS, _MZB, LOP3_AB_OR_C, CTRL_ALU(1)
    S_PRMT_I            R4, (%3)+2, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, (%3)+2, 0x4342, RZ, CTRL_ALU(1)
    S_LOP3_3I           R2, R2, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R14, R14, _MZF, CTRL_ALU(1)
    S_FADD_I            R15, R15, _MZF, CTRL_ALU(1)
    S_LOP3_3I           R3, R3, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_PRMT_I            R6, (%3)+3, 0x4140, RZ, CTRL_ALU(1)
    S_FMUL_R            R14, MZ_D+0, R14, CTRL_ALU(1)
    S_FMUL_R            R15, MZ_D+1, R15, CTRL_ALU(1)
    S_PRMT_I            R7, (%3)+3, 0x4342, RZ, CTRL_ALU(1)
    S_LOP3_3I           R4, R4, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R5, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)
    S_LOP3_3I           R6, R6, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R7, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
%else
    S_LOP3_3I           R14, R14, _MZS, _MZB, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, _MZS, _MZB, LOP3_AB_OR_C, CTRL_ALU(1)
    S_PRMT_I            R3, (%3)+1, 0x4342, RZ, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R1, R1, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R14, R14, _MZF, CTRL_ALU(1)
    S_FADD_I            R15, R15, _MZF, CTRL_ALU(1)
    S_PRMT_I            R4, (%3)+2, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, (%3)+2, 0x4342, RZ, CTRL_ALU(1)
    S_FMUL_R            R14, MZ_D+0, R14, CTRL_ALU(1)
    S_FMUL_R            R15, MZ_D+1, R15, CTRL_ALU(1)
    S_PRMT_I            R6, (%3)+3, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, (%3)+3, 0x4342, RZ, CTRL_ALU(1)
    S_LOP3_3I           R2, R2, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)
    S_LOP3_3I           R3, R3, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R4, R4, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R5, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R6, R6, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R7, _MZM, _MZC, LOP3_AB_OR_C, CTRL_ALU(1)
%endif
%undef _MZC
%undef _MZM
%undef _MZB
%undef _MZS
%undef _MZF
%endmacro

; MZ_NIBBLES hi, qs, wait: R0..R7 = FP16x2 nibbles (lo: value + 1024, hi: value/16 + 64
; scaled by the mantissa position), before the bias is removed.
%macro MZ_NIBBLES 3
    S_PRMT_I            R0, (%2)+0, 0x4140, RZ, CTRL_WAIT(%3, 1)
    S_PRMT_I            R1, (%2)+0, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R2, (%2)+1, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R3, (%2)+1, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R4, (%2)+2, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, (%2)+2, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R6, (%2)+3, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, (%2)+3, 0x4342, RZ, CTRL_ALU(1)
    %assign _r 0
    %rep 8
%if %1 == 0
        S_LOP3_3I       _r, _r, 0x000f000f, MZ_C1024, LOP3_AB_OR_C, CTRL_ALU(1)
%else
        S_LOP3_3I       _r, _r, 0x00f000f0, MZ_C64, LOP3_AB_OR_C, CTRL_ALU(1)
%endif
        %assign _r _r+1
    %endrep
%endmacro

; MZ_BIAS_FMA_STORE hi, stage: remove the 1024/64 bias, apply d*sc and -dmin*m,
; store 16 FP16 weights of this thread's A row (read barrier 5).
%macro MZ_BIAS_FMA_STORE 2
%if MZ_F16
    ; FP16X: immediate biases; R12 (free after MZ_SCALE) = the second STS address.
    S_LOP3_I            R12, MZ_AS0, 16, LOP3_XOR, CTRL_ALU(1)
    %assign _r 0
    %rep 8
%if %1 == 0
        S_HADD2_I       _r, _r, 0xe400e400, CTRL_ALU(1)
%else
        S_HADD2_I       _r, _r, 0xd400d400, CTRL_ALU(1)
%endif
        %assign _r _r+1
    %endrep
%else
    %assign _r 0
    %rep 8
%if %1 == 0
        S_HADD2_R       _r, _r, MZ_N1024, CTRL_ALU(1)
%else
        S_HADD2_R       _r, _r, MZ_N64, CTRL_ALU(1)
%endif
        %assign _r _r+1
    %endrep
%endif
    %assign _r 0
    %rep 7
        S_HFMA2_NEGC_R  _r, R14, _r, R15, CTRL_ALU(1)
        %assign _r _r+1
    %endrep
    S_HFMA2_NEGC_R      R7, R14, R7, R15, CTRL_ALU(6)
    S_STS_128           MZ_AS0, %2, R0, CTRL_RD(5, 1)
%if MZ_F16
    S_STS_128           R12, %2, R4, CTRL_RD(5, 2)
%else
    S_STS_128           MZ_AS1, %2, R4, CTRL_RD(5, 2)
%endif
%endmacro

; MZ_Q4K_DEQ hi, wait, qs, odd, stage: EMIT_PF_Q4K_DEQUANT_16_STORE on the MZ registers.
%macro MZ_Q4K_DEQ 5
%if MZ_P22S
    MZ_SCALE_NIB        %1, %4, %3, %2
%else
    MZ_SCALE            %1, %4
    MZ_NIBBLES          %1, %3, %2
%endif
    MZ_BIAS_FMA_STORE   %1, %5
%endmacro

; MZ_Q5K_DEQ hi, wait, qs, odd, stage: EMIT_PF_Q5K_DEQUANT_16_STORE on the MZ registers.
; Bit 0 of each byte of MZ_HDR..+3 (qh) is the 5th bit; the registers shift right by one.
%macro MZ_Q5K_DEQ 5
%if MZ_P22S == 0
    MZ_SCALE            %1, %4
%endif
    S_LOP3_I            R8,  MZ_HDR+0, 0x01010101, LOP3_AND, CTRL_WAIT(%2, 1)
    S_LOP3_I            R9,  MZ_HDR+1, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, MZ_HDR+2, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, MZ_HDR+3, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       MZ_HDR+0, MZ_HDR+0, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       MZ_HDR+1, MZ_HDR+1, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       MZ_HDR+2, MZ_HDR+2, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       MZ_HDR+3, MZ_HDR+3, 1, CTRL_ALU(4)
%if %1 == 0
    S_SHL_I             R8,  R8,  4, CTRL_ALU(1)
    S_SHL_I             R9,  R9,  4, CTRL_ALU(1)
    S_SHL_I             R10, R10, 4, CTRL_ALU(1)
    S_SHL_I             R11, R11, 4, CTRL_ALU(4)
    S_PRMT_I            R16, R8,  0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R17, R8,  0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R18, R9,  0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R19, R9,  0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R20, R10, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R10, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R11, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R11, 0x4342, RZ, CTRL_ALU(1)
%else
    S_PRMT_I            R16, R8,  0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R17, R8,  0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R18, R9,  0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R19, R9,  0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R20, R10, 0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R10, 0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R11, 0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R11, 0x3424, RZ, CTRL_ALU(1)
%endif
%if MZ_P22S
    MZ_SCALE_NIB        %1, %4, %3, 0
%else
    MZ_NIBBLES          %1, %3, 0
%endif
    %assign _r 0
    %rep 8
        S_LOP3_R        _r, _r, (16+_r), LOP3_OR, CTRL_ALU(1)
        %assign _r _r+1
    %endrep
    MZ_BIAS_FMA_STORE   %1, %5
%endmacro

; MZ_DEQ q5, hi, wait, qs, odd, stage
%macro MZ_DEQ 6
%if %1
    MZ_Q5K_DEQ          %2, %3, %4, %5, %6
%else
    MZ_Q4K_DEQ          %2, %3, %4, %5, %6
%endif
%endmacro

; MZ_X_LOAD: 8 activations of this thread's token for the next stage (write barrier 4).
%macro MZ_X_LOAD 0
%if MZ_F16
    MZ_LDGX                MZ_XF,   MZ_GX, 0,  CTRL_WR(4, 2), PRED_P0
%else
    MZ_LDGX                MZ_XF,   MZ_GX, 0,  CTRL_WR(4, 1), PRED_P0
    MZ_LDGX                MZ_XF+4, MZ_GX, 16, CTRL_WR(4, 2), PRED_P0
%endif
%endmacro

; MZ_X_STORE stage: pack the 8 activations to FP16 into R0..R3 and store them to B
; (waits for the X loads and for the weight STS to read R0..R3), then advance X by 32.
%macro MZ_X_STORE 1
%if MZ_F16
    ; FP16X: the 8 activations are already FP16; store them as loaded (wait the X load).
    ; The IMAD waits every STS read (X and weights) before the barrier and before the
    ; next stage's X load and LDSMs overwrite their registers.
%if MZ_P22
    S_STS_128           MZ_XS, 0, MZ_XF, CTRL_RD_WAIT(5, 16, 4), PRED_P0
%else
    S_STS_128           MZ_XS, %1, MZ_XF, CTRL_RD_WAIT(5, 16, 4), PRED_P0
%endif
    S_IMAD_WIDE_U32_I   MZ_GX, MZ_ONE, 64, MZ_GX, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)
%else
    S_NOP               CTRL_WAIT(16 | 32, 1)
    S_F32_TO_F16_PACK   R0, MZ_XF+1, MZ_XF+0, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R1, MZ_XF+3, MZ_XF+2, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R2, MZ_XF+5, MZ_XF+4, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R3, MZ_XF+7, MZ_XF+6, CTRL_ALU(6), PRED_P0
    S_STS_128           MZ_XS, %1, R0, CTRL_RD(5, 4), PRED_P0
    S_IMAD_WIDE_U32_I   MZ_GX, MZ_ONE, 128, MZ_GX, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)
%endif
%endmacro

; MZ_HMMA stage: one 32-wide K stage. A k0 frag R4, B k0 frags R8/R12, A k1 R0, B k1
; R16/R20, so the dequantizer's first writes (R12..R15) land on k0 operands.
; P1 (no more than 16 tokens left) skips n8 tiles 2 and 3. HMMAs that chain on one
; accumulator stay 16 cycles apart, as in EXPERT_HMMA's narrow path.
%macro MZ_HMMA 1
%if MZ_P22
%define _MZB0 0
%else
%define _MZB0 (%1)
%endif
    S_BRA               %%narrow, PRED_P1, CTRL_ALU(5)
%if MZ_F16
    ; FP16X: each k1 LDSM address (k0 address ^ 0x20) is formed in its own destination
    ; six or more cycles before the LDSM reads it.
    S_LOP3_I            R0,  MZ_LA0, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R16, MZ_LB0, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R20, MZ_LB0, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LDSM_16_M88_4     R4,  MZ_LA0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  MZ_LB0, (_MZB0),       CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, MZ_LB0, (_MZB0 + 0x400), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R0,  R0,  (%1),             CTRL_WR(3, 1)
    S_LDSM_16_M88_4     R16, R16, (_MZB0),          CTRL_WR(3, 1)
    S_LDSM_16_M88_4     R20, R20, (_MZB0 + 0x400),  CTRL_WR(3, 2)
%else
    S_LDSM_16_M88_4     R4,  MZ_LA0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  MZ_LB0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, MZ_LB0, (%1 + 0x400),  CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R0,  MZ_LA1, (%1),          CTRL_WR(3, 1)
    S_LDSM_16_M88_4     R16, MZ_LB1, (%1),          CTRL_WR(3, 1)
    S_LDSM_16_M88_4     R20, MZ_LB1, (%1 + 0x400),  CTRL_WR(3, 2)
%endif
    S_HMMA_16816_F32    MZ_ACC+0,  R4, R8,  MZ_ACC+0,  CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    MZ_ACC+4,  R4, R10, MZ_ACC+4,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+8,  R4, R12, MZ_ACC+8,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+12, R4, R14, MZ_ACC+12, CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+0,  R0, R16, MZ_ACC+0,  CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    MZ_ACC+4,  R0, R18, MZ_ACC+4,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+8,  R0, R20, MZ_ACC+8,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+12, R0, R22, MZ_ACC+12, CTRL_ALU(4)
    S_BRA               %%done, PRED_PT, CTRL_ALU(5)
%%narrow:
%if MZ_F16
    S_LOP3_I            R0,  MZ_LA0, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R16, MZ_LB0, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LDSM_16_M88_4     R4,  MZ_LA0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  MZ_LB0, (_MZB0),       CTRL_WR(2, 3)
    S_LDSM_16_M88_4     R0,  R0,  (%1),             CTRL_WR(3, 1)
    S_LDSM_16_M88_4     R16, R16, (_MZB0),          CTRL_WR(3, 2)
%else
    S_LDSM_16_M88_4     R4,  MZ_LA0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  MZ_LB0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R0,  MZ_LA1, (%1),          CTRL_WR(3, 1)
    S_LDSM_16_M88_4     R16, MZ_LB1, (%1),          CTRL_WR(3, 2)
%endif
    S_HMMA_16816_F32    MZ_ACC+0,  R4, R8,  MZ_ACC+0,  CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    MZ_ACC+4,  R4, R10, MZ_ACC+4,  CTRL_ALU(4)
    S_NOP               CTRL_ALU(8)
    S_HMMA_16816_F32    MZ_ACC+0,  R0, R16, MZ_ACC+0,  CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    MZ_ACC+4,  R0, R18, MZ_ACC+4,  CTRL_ALU(4)
%%done:
%if MZ_P22
    ; P22: every warp's LDSMs of the one B tile have landed (the k1 HMMAs waited on
    ; them), so MZ_X_STORE may rewrite it after this barrier.
    S_BAR_SYNC          CTRL_ALU(6)
%endif
%undef _MZB0
%endmacro

; MZ_TRANSPOSE: drain the HMMAs (>= 24 cycles), then store the accumulators as
; ep[token][row] FP32 (256 B per token, row XOR ((token >> 1) & 3) * 8), the layout of
; EMIT_PF_TRANSPOSE_TO_SMEM. Leaves R0 = tid, R1 = ctaid.x (barrier 1), R3 = lane.
%macro MZ_TRANSPOSE 0
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)
    S_BAR_SYNC          CTRL_ALU(6)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)          ; warp
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t (0..3)
    S_IMAD_I            R9, R4, 16, R7, CTRL_ALU(1)         ; m0 = warp * 16 + g
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)             ; b0 = t * 2
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)             ; sw = t * 8
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6) ; m0 ^ sw
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)
    S_IMAD_I            R12, R10, 256, R9, CTRL_ALU(6)      ; ep0
    S_LOP3_I            R13, R12, 32, LOP3_XOR, CTRL_ALU(6) ; ep1 (row + 8)
    %assign _j 0
    %rep 4
        S_STS           R12, (_j * 2048),       (MZ_ACC + _j * 4 + 0), CTRL_RD(RB120(4), 1)
        S_STS           R12, (_j * 2048 + 256), (MZ_ACC + _j * 4 + 1), CTRL_RD(RB120(4), 1)
        S_STS           R13, (_j * 2048),       (MZ_ACC + _j * 4 + 2), CTRL_RD(RB120(4), 1)
%if _j == 3
        S_STS           R13, (_j * 2048 + 256), (MZ_ACC + _j * 4 + 3), CTRL_RD(RB120(4), 6)
%else
        S_STS           R13, (_j * 2048 + 256), (MZ_ACC + _j * 4 + 3), CTRL_RD(RB120(4), 1)
%endif
        %assign _j _j+1
    %endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)             ; STS read R12, R13, accumulators (3.7)
%endmacro

; MZ_EP_SWIZZLE: R23 = ep byte offset of token R20, row R19 (multiple of 4).
%macro MZ_EP_SWIZZLE 0
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)
%endmacro

%ifndef NO_P20_MOE_UNROLL
; ----------------------------------------------------------------------------
; P20 super-block k-loop (-DNO_P20_MOE_UNROLL restores the two-chunk loop above).
; One trip covers a 256-wide super-block in 8 stages, so stage j's sub-block is
; static: its 6-bit scale and min are byte (j & 3) of sc03/m03 (j < 4) or sc47/m47,
; turned into floats by one PRMT into 2^23 + byte and one FADD of -2^23. No MZ_KC
; test, ISETP or SEL per stage. MZ_HMMA_P20 issues that PRMT/FADD half in the
; narrow path's 16-cycle HMMA spacing (in place of its NOP); MZ_TAIL interleaves
; the FMUL/F2FP half with the nibble PRMTs. The qs of chunk c + 2 load two stages
; ahead: QA (chunks 0, 2) on barrier 0, QB (chunks 1, 3) on barrier 3, so every
; LDSM uses barrier 2.
; ----------------------------------------------------------------------------

; MZ_UNPACK_HDR_P20 wait, src: MZ_UNPACK_HDR on the header words at src..src+3.
%macro MZ_UNPACK_HDR_P20 2
    S_F16_TO_F32_H0     MZ_D+0, (%2)+0, CTRL_WAIT(%1, 1)    ; d
    S_F16_TO_F32_H1     MZ_D+1, (%2)+0, CTRL_ALU(1)         ; dmin
    S_LOP3_I            MZ_D+2, (%2)+1, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1) ; sc03
    S_LOP3_I            MZ_D+4, (%2)+2, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1) ; m03
    S_SHF_R_U32_I       R0,  (%2)+1, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R1,  (%2)+2, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R2,  (%2)+3, 4, CTRL_ALU(4)
    S_LOP3_I            R0,  R0,  0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1,  R1,  0x30303030, LOP3_AND, CTRL_ALU(4)
    S_LOP3_3I           MZ_D+3, (%2)+3, 0x0f0f0f0f, R0, LOP3_AB_OR_C, CTRL_ALU(1) ; sc47
    S_LOP3_3I           MZ_D+5, R2,  0x0f0f0f0f, R1, LOP3_AB_OR_C, CTRL_ALU(4) ; m47
%endmacro

; MZ_SCALE_PRE j, stall: R14 = sc, R15 = m of sub-block j as FP32. The last FADD
; stalls `stall` (>= 4 so an FMUL may read R15 next).
%macro MZ_SCALE_PRE 2
%if (%1) < 4
    S_PRMT_I            R14, MZ_D+2, (0x7540 | (%1)), MZ_MB0, CTRL_ALU(1)
    S_PRMT_I            R15, MZ_D+4, (0x7540 | (%1)), MZ_MB0, CTRL_ALU(4)
%else
    S_PRMT_I            R14, MZ_D+3, (0x7540 | ((%1) - 4)), MZ_MB0, CTRL_ALU(1)
    S_PRMT_I            R15, MZ_D+5, (0x7540 | ((%1) - 4)), MZ_MB0, CTRL_ALU(4)
%endif
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B0, CTRL_ALU(%2)
%endmacro

; MZ_HMMA_P20 stage, j: MZ_HMMA with every LDSM on barrier 2, then MZ_SCALE_PRE j
; (j < 0: none). Narrow: HMMA k0 pair, scale (fills the 16 cycles to k1), k1 pair.
%macro MZ_HMMA_P20 2
    S_BRA               %%narrow, PRED_P1, CTRL_ALU(5)
    S_LDSM_16_M88_4     R4,  MZ_LA0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  MZ_LB0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, MZ_LB0, (%1 + 0x400),  CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R0,  MZ_LA1, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R16, MZ_LB1, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R20, MZ_LB1, (%1 + 0x400),  CTRL_WR(2, 2)
    S_HMMA_16816_F32    MZ_ACC+0,  R4, R8,  MZ_ACC+0,  CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    MZ_ACC+4,  R4, R10, MZ_ACC+4,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+8,  R4, R12, MZ_ACC+8,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+12, R4, R14, MZ_ACC+12, CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+0,  R0, R16, MZ_ACC+0,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+4,  R0, R18, MZ_ACC+4,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+8,  R0, R20, MZ_ACC+8,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+12, R0, R22, MZ_ACC+12, CTRL_ALU(4)
%if (%2) >= 0
    MZ_SCALE_PRE        %2, 4
%endif
    S_BRA               %%done, PRED_PT, CTRL_ALU(5)
%%narrow:
    S_LDSM_16_M88_4     R4,  MZ_LA0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  MZ_LB0, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R0,  MZ_LA1, (%1),          CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R16, MZ_LB1, (%1),          CTRL_WR(2, 2)
    S_HMMA_16816_F32    MZ_ACC+0,  R4, R8,  MZ_ACC+0,  CTRL_WAIT(4, 4)
%if (%2) >= 0
    S_HMMA_16816_F32    MZ_ACC+4,  R4, R10, MZ_ACC+4,  CTRL_ALU(1)
    MZ_SCALE_PRE        %2, 5
%else
    S_HMMA_16816_F32    MZ_ACC+4,  R4, R10, MZ_ACC+4,  CTRL_ALU(4)
    S_NOP               CTRL_ALU(8)
%endif
    S_HMMA_16816_F32    MZ_ACC+0,  R0, R16, MZ_ACC+0,  CTRL_ALU(4)
    S_HMMA_16816_F32    MZ_ACC+4,  R0, R18, MZ_ACC+4,  CTRL_ALU(4)
%%done:
%endmacro

; MZ_TAIL q5, hi, wait, qs, stage: the rest of MZ_DEQ after MZ_SCALE_PRE. The first
; instruction waits `wait` (the qs barrier, and for a super-block's first stage of
; Q5_K the qh barrier).
%macro MZ_TAIL 5
%if %1
    S_LOP3_I            R8,  MZ_HDR+0, 0x01010101, LOP3_AND, CTRL_WAIT(%3, 1)
    S_FMUL_R            R14, MZ_D+0, R14, CTRL_ALU(1)
    S_LOP3_I            R9,  MZ_HDR+1, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_FMUL_R            R15, MZ_D+1, R15, CTRL_ALU(1)
    S_LOP3_I            R10, MZ_HDR+2, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, MZ_HDR+3, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       MZ_HDR+0, MZ_HDR+0, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       MZ_HDR+1, MZ_HDR+1, 1, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       MZ_HDR+2, MZ_HDR+2, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       MZ_HDR+3, MZ_HDR+3, 1, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(4)
%if %2 == 0
    S_SHL_I             R8,  R8,  4, CTRL_ALU(1)
    S_SHL_I             R9,  R9,  4, CTRL_ALU(1)
    S_SHL_I             R10, R10, 4, CTRL_ALU(1)
    S_SHL_I             R11, R11, 4, CTRL_ALU(4)
    S_PRMT_I            R16, R8,  0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R17, R8,  0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R18, R9,  0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R19, R9,  0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R20, R10, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R10, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R11, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R11, 0x4342, RZ, CTRL_ALU(1)
%else
    S_PRMT_I            R16, R8,  0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R17, R8,  0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R18, R9,  0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R19, R9,  0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R20, R10, 0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R10, 0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R11, 0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R11, 0x3424, RZ, CTRL_ALU(1)
%endif
    MZ_NIBBLES          %2, %4, 0
    %assign _r 0
    %rep 8
        S_LOP3_R        _r, _r, (16+_r), LOP3_OR, CTRL_ALU(1)
        %assign _r _r+1
    %endrep
%else
    S_PRMT_I            R0, (%4)+0, 0x4140, RZ, CTRL_WAIT(%3, 1)
    S_FMUL_R            R14, MZ_D+0, R14, CTRL_ALU(1)
    S_PRMT_I            R1, (%4)+0, 0x4342, RZ, CTRL_ALU(1)
    S_FMUL_R            R15, MZ_D+1, R15, CTRL_ALU(1)
    S_PRMT_I            R2, (%4)+1, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R3, (%4)+1, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R4, (%4)+2, 0x4140, RZ, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_PRMT_I            R5, (%4)+2, 0x4342, RZ, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)
    S_PRMT_I            R6, (%4)+3, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, (%4)+3, 0x4342, RZ, CTRL_ALU(1)
    %assign _r 0
    %rep 8
%if %2 == 0
        S_LOP3_3I       _r, _r, 0x000f000f, MZ_C1024, LOP3_AB_OR_C, CTRL_ALU(1)
%else
        S_LOP3_3I       _r, _r, 0x00f000f0, MZ_C64, LOP3_AB_OR_C, CTRL_ALU(1)
%endif
        %assign _r _r+1
    %endrep
%endif
    MZ_BIAS_FMA_STORE   %2, %5
%endmacro
%endif

; ----------------------------------------------------------------------------
; MOE_GROUPED_HMMA_SM120 name, q5, gu
;   gu = 1: Q4_K Gate + Up + SwiGLU, c0 ABI of k_moe_grouped_q4k_hmma:
;     0x160 Y, 0x168 W(gate), 0x170 X (sx_norm), 0x178 W(up), 0x188 exp_off (+2048
;     descriptors), 0x190 sorted_tok, 0x198 M (ffwidth), 0x19c K (dim), 0x1a0 row stride
;   gu = 0: Down + prob scatter, c0 ABI of k_moe_grouped_q5k_hmma:
;     0x160 moe_out, 0x168 W, 0x170 X (sup), 0x178 sorted_slot, 0x188 exp_off,
;     0x190 sorted_prob, 0x198 M (dim), 0x19c K (ffwidth), 0x1a0 row stride
;   Descriptor (16 B): e, t_base (multiple of 64), cnt, off.
; ----------------------------------------------------------------------------
%macro MOE_GROUPED_HMMA_SM120 3
%if %2
%define MZ_BLK_BYTES Q5K_BLOCK_BYTES
%define MZ_QS_BASE 48
%else
%define MZ_BLK_BYTES Q4K_BLOCK_BYTES
%define MZ_QS_BASE 16
%endif
; P23 L2 policies: X (sx_norm_f16 / sup) on L2::evict_last; Q5_K weights evict-first
; without the 256-byte sector fetch (176-byte blocks), the others as S_LDG_E_128.
%ifdef SASS_SM120_L2POL
%define MZ_LDGX S_LDG_E_128_L2EL
%if %2
%define MZ_LDGW S_LDG_E_128_L2EF_NO256
%else
%define MZ_LDGW S_LDG_E_128
%endif
%else
%define MZ_LDGX S_LDG_E_128
%define MZ_LDGW S_LDG_E_128
%endif
%if MZ_F16
%define MZ_BBX  16                  ; FP16X setup and pass start: R16:R17 row base,
%define MZ_REMX 18                  ; R18 rem, R19 idx0 (the MZ_SPILL record)
%define MZ_IDXX 19
%else
%define MZ_BBX  MZ_BB
%define MZ_REMX MZ_REM
%define MZ_IDXX MZ_IDX0
%endif
KERNEL %1
    S_CCTL_IVALL
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; descriptor index
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)              ; exp_off_va
    S_MOV_C0            R7, 0x18c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R2, 16, R6, CTRL_WAIT(4, 6)
    S_LDG_E_128_STRONG_GPU R8, R6, 2048, CTRL_WR(4, 4)      ; R8 e, R9 t_base, R10 cnt, R11 off

    S_MOV_I             MZ_ONE, 1, CTRL_ALU(1)
    S_MOV_I             MZ_C1024, 0x64006400, CTRL_ALU(1)
%if MZ_F16 == 0
    S_MOV_I             MZ_N1024, 0xe400e400, CTRL_ALU(1)
%endif
    S_MOV_I             MZ_C64, 0x54005400, CTRL_ALU(1)
%if MZ_F16 == 0
    S_MOV_I             MZ_N64, 0xd400d400, CTRL_ALU(1)
%endif
    S_MOV_I             MZ_MB0, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             MZ_MB1, F32_MAGIC_B1, CTRL_ALU(4)

    ; A store: row = tid >> 1, half = tid & 1, chunk (half * 2) ^ ((row >> 1) & 3)
    S_SHF_R_U32_I       R4, R0, 1, CTRL_WAIT(9, 1)          ; row (wait tid, lane)
    S_LOP3_I            R5, R0, 1, LOP3_AND, CTRL_ALU(6)    ; half
    S_SHF_R_U32_I       R20, R4, 1, CTRL_ALU(1)
    S_SHL_I             R21, R5, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R21, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            MZ_AS0, R4, 64, R20, CTRL_ALU(6)
%if MZ_F16 == 0
    S_LOP3_I            MZ_AS1, MZ_AS0, 16, LOP3_XOR, CTRL_ALU(1)
%endif

    ; B store: token xt = tid >> 2, chunk xq = tid & 3, at chunk xq ^ ((xt >> 1) & 3)
    S_SHF_R_U32_I       R22, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R23, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R22, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R23, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R20, R22, 64, R20, CTRL_ALU(6)
%if MZ_P22
    S_IADD3_I           MZ_XS, R20, MZ_B_P22, RZ, CTRL_ALU(1)
%else
    S_IADD3_I           MZ_XS, R20, 0x1000, RZ, CTRL_ALU(1)
%endif

    ; LDSM A: rows warp * 16 + (lane & 15), chunk lane >> 4
    S_SHF_R_U32_I       R22, R0, 5, CTRL_ALU(1)             ; warp
    S_LOP3_I            R25, R3, 15, LOP3_AND, CTRL_ALU(1)  ; r_a
    S_SHF_R_U32_I       R26, R3, 4, CTRL_ALU(6)             ; h_a
    S_SHF_R_U32_I       R27, R25, 1, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R27, R26, R27, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R27, R25, 64, R27, CTRL_ALU(6)
    S_IMAD_I            MZ_LA0, R22, 0x400, R27, CTRL_ALU(6)
%if MZ_F16 == 0
    S_LOP3_I            MZ_LA1, MZ_LA0, 0x20, LOP3_XOR, CTRL_ALU(1)
%endif

    ; LDSM B: tokens (lane >> 4) * 8 + (lane & 7), chunk (lane >> 3) & 1
    S_LOP3_I            R25, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R25, R26, 8, R25, CTRL_ALU(1)       ; r_b
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(6)  ; h_b
    S_SHF_R_U32_I       R27, R25, 1, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R27, R28, R27, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R27, R25, 64, R27, CTRL_ALU(6)
%if MZ_P22
    S_IADD3_I           MZ_LB0, R27, MZ_B_P22, RZ, CTRL_ALU(6)
%else
    S_IADD3_I           MZ_LB0, R27, 0x1000, RZ, CTRL_ALU(6)
%endif
%if MZ_F16 == 0
    S_LOP3_I            MZ_LB1, MZ_LB0, 0x20, LOP3_XOR, CTRL_ALU(1)
%endif

    ; Descriptor: rem = min(cnt - t_base, 64), idx0 = off + t_base
    S_ISUB_R            MZ_REMX, R10, R9, CTRL_WAIT(16, 6)
    S_IADD3_R           MZ_IDXX, R11, R9, RZ, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LE, P0, MZ_REMX, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMIN_S32_I        MZ_REMX, MZ_REMX, 64, CTRL_ALU(1)   ; the next descriptor owns tokens 64..

%if MZ_P22
    ; P22: the CTA record {e, -, rem, idx0}; every thread stores the same 16 bytes.
    ; Each pass rebuilds this thread's row base from it (P3 = second pass).
%if %3
    S_ISETP_U32_I       CMP_GE, P6, R4, 32, CTRL_ALU(1)     ; P6 = Up row (kept)
%endif
    S_MOV_R             MZ_BBX, R8, CTRL_ALU(1)             ; e
    S_ISETP_U32_I       CMP_NE, P3, RZ, 0, CTRL_ALU(5)      ; P3 = second pass (false)
    S_STS_128           RZ, MZ_REC, MZ_BBX, CTRL_RD(5, 1)
%else
    ; Row base = W + (e * M + m_row) * W_row_stride
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)             ; M
    S_MOV_C0            R13, 0x1a0, CTRL_ALU(1)             ; W_row_stride
    S_MOV_C0            MZ_BBX, 0x168, CTRL_ALU(1)          ; W_va
    S_MOV_C0            MZ_BBX+1, 0x16c, CTRL_ALU(4)
%if %3
    ; Gate/Up: A rows 32..63 are the same 32 rows of the Up weights.
    S_ISETP_U32_I       CMP_GE, P6, R4, 32, CTRL_YLD(13)
    S_MOV_C0            MZ_BBX, 0x178, CTRL_ALU(1), PRED_P6 ; up_weights_va
    S_MOV_C0            MZ_BBX+1, 0x17c, CTRL_ALU(1), PRED_P6
    S_LOP3_I            R14, R4, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 32, R14, CTRL_WAIT(2, 6)   ; m_row = bm * 32 + (row & 31)
%else
    S_IMAD_I            R14, R1, 64, R4, CTRL_WAIT(2, 6)    ; m_row = bm * 64 + row
%endif
    S_IMAD_R            R14, R8, R12, R14, CTRL_ALU(6)      ; e * M + m_row
%if MZ_F16
    ; FP16X: the row base, rem and idx0 go to this thread's MZ_SPILL record.
    S_IMAD_WIDE_U32_R   MZ_BBX, R14, R13, MZ_BBX, CTRL_ALU(1)
    S_SHL_I             R21, R0, 4, CTRL_ALU(6)
    S_STS_128           R21, MZ_SPILL, MZ_BBX, CTRL_RD(5, 1)
%else
    S_IMAD_WIDE_U32_R   MZ_BB, R14, R13, MZ_BB, CTRL_ALU(1)
    S_SHL_I             R20, R5, 4, CTRL_ALU(6)
    S_IADD3_I           MZ_QOFF, R20, MZ_QS_BASE, RZ, CTRL_ALU(1)
%endif
%endif
%if %2
    S_ISETP_U32_I       CMP_NE, P6, R5, 0, CTRL_ALU(6)      ; P6 = half (qh bytes 16..31)
%endif

    ; ========================================================================
    ; One pass per 32 tokens of the descriptor (a second pass only when cnt > 32).
    ; ========================================================================
%%t_lp:
    %assign _acc_i MZ_ACC
    %rep 16
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep
%if MZ_P22
    ; P22: row base from the CTA record; rem and idx0 move by 32 on the second pass.
    S_S2R               R9, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R21, SR_CTAID_X, CTRL_WR(1, 1)      ; bm
    S_LDS_128           MZ_BBX, RZ, MZ_REC, CTRL_WR_WAIT(3, 32, 1) ; e, -, rem, idx0 (bar 3)
    S_MOV_C0            R8, 0x19c, CTRL_ALU(1)              ; K
    S_MOV_C0            R22, 0x198, CTRL_ALU(1)             ; M
    S_MOV_C0            R23, 0x1a0, CTRL_ALU(1)             ; W_row_stride
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)             ; W_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(1)
%if %3
    S_MOV_C0            R14, 0x178, CTRL_ALU(1), PRED_P6    ; up_weights_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1), PRED_P6
%endif
    S_SHF_R_U32_I       R13, R9, 1, CTRL_WAIT(1, 1)         ; row (wait tid)
    S_LOP3_I            R20, R9, 1, LOP3_AND, CTRL_ALU(1)   ; half
    S_SHF_R_U32_I       R11, R9, 2, CTRL_ALU(1)             ; xt
    S_LOP3_I            R12, R9, 3, LOP3_AND, CTRL_ALU(1)   ; xq
    S_SHF_R_U32_I       R10, R8, 6, CTRL_ALU(1)             ; K / 64
%if %3
    S_LOP3_I            R13, R13, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R13, R21, 32, R13, CTRL_WAIT(2, 6)  ; m_row = bm * 32 + (row & 31)
%else
    S_IMAD_I            R13, R21, 64, R13, CTRL_WAIT(2, 6)  ; m_row = bm * 64 + row
%endif
    S_SHL_I             R20, R20, 4, CTRL_ALU(1)
    S_ISUB_R            MZ_KC, RZ, R10, CTRL_ALU(1)
%if MZ_P22S
    S_ISETP_U32_I       CMP_NE, P2, RZ, 0, CTRL_ALU(1)      ; P2 = (MZ_KC & 2) != 0: K % 256 == 0
%else
    S_NOP               CTRL_ALU(1)
%endif
    S_IMAD_R            R13, MZ_BBX, R22, R13, CTRL_WAIT(8, 6) ; e * M + m_row (wait the LDS)
    S_IADD3_I           R20, R20, MZ_QS_BASE, RZ, CTRL_ALU(1) ; qs offset
    S_IADD3_I           MZ_REMX, MZ_REMX, -32, RZ, CTRL_ALU(1), PRED_P3
    S_IADD3_I           MZ_IDXX, MZ_IDXX, 32, RZ, CTRL_ALU(4), PRED_P3
    S_IMAD_WIDE_U32_R   MZ_GB, R13, R23, R14, CTRL_ALU(6)   ; row base
    S_ISETP_S32_I       CMP_LE, P1, MZ_REMX, 16, CTRL_ALU(1) ; P1 = at most 16 tokens (PERSISTENT)
    S_IADD3_R           R10, MZ_IDXX, R11, RZ, CTRL_ALU(1)  ; idx = idx0 + xt
    S_SHL_I             R12, R12, 3, CTRL_ALU(1)            ; xq * 8
    S_IMAD_WIDE_U32_I   MZ_GQ, R20, 1, MZ_GB, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P0, R11, MZ_REMX, CTRL_YLD(13) ; P0 = xt < rem (PERSISTENT)
%elif MZ_F16
    ; FP16X: reload the row base, rem and idx0 (wait the STS that wrote them, bar 5).
    S_S2R               R9, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R8, 0x19c, CTRL_ALU(6)              ; K
    S_SHL_I             R13, R9, 4, CTRL_WAIT(1, 1)
    S_LOP3_I            R20, R9, 1, LOP3_AND, CTRL_ALU(1)   ; half
    S_SHF_R_U32_I       R10, R8, 6, CTRL_ALU(4)             ; K / 64
    S_LDS_128           MZ_BBX, R13, MZ_SPILL, CTRL_WR_WAIT(3, 32, 1)
    S_SHL_I             R20, R20, 4, CTRL_ALU(1)
%if MZ_P22S
    S_ISUB_R            MZ_KC, RZ, R10, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, RZ, 0, CTRL_ALU(4)      ; P22: P2 = (MZ_KC & 2) != 0
%else
    S_ISUB_R            MZ_KC, RZ, R10, CTRL_ALU(5)
%endif
    S_IADD3_I           R20, R20, MZ_QS_BASE, RZ, CTRL_ALU(1) ; qs offset
    S_SHF_R_U32_I       R11, R9, 2, CTRL_ALU(1)             ; xt
    S_LOP3_I            R12, R9, 3, LOP3_AND, CTRL_ALU(4)   ; xq
    S_MOV_R             MZ_GB, MZ_BBX, CTRL_WAIT(8, 1)
    S_MOV_R             MZ_GB+1, MZ_BBX+1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   MZ_GQ, R20, 1, MZ_BBX, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LE, P1, MZ_REMX, 16, CTRL_ALU(1) ; P1 = at most 16 tokens (PERSISTENT)
    S_IADD3_R           R10, MZ_IDXX, R11, RZ, CTRL_ALU(1)  ; idx = idx0 + xt
    S_SHL_I             R12, R12, 3, CTRL_ALU(1)            ; xq * 8
    S_ISETP_S32_R       CMP_LT, P0, R11, MZ_REMX, CTRL_YLD(13) ; P0 = xt < rem (PERSISTENT)
%else
    S_MOV_R             MZ_GB, MZ_BB, CTRL_ALU(1)
    S_MOV_R             MZ_GB+1, MZ_BB+1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   MZ_GQ, MZ_QOFF, 1, MZ_BB, CTRL_ALU(1)
    S_S2R               R9, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R8, 0x19c, CTRL_ALU(6)              ; K
%ifdef NO_P20_MOE_UNROLL
    S_SHF_R_U32_I       R10, R8, 6, CTRL_ALU(6)             ; K / 64
%else
    S_SHF_R_U32_I       R10, R8, 8, CTRL_ALU(6)             ; K / 256 (super-blocks)
%endif
    S_ISUB_R            MZ_KC, RZ, R10, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LE, P1, MZ_REM, 16, CTRL_ALU(1) ; P1 = at most 16 tokens (PERSISTENT)
    S_SHF_R_U32_I       R11, R9, 2, CTRL_WAIT(1, 1)         ; xt
    S_LOP3_I            R12, R9, 3, LOP3_AND, CTRL_ALU(6)   ; xq
    S_IADD3_R           R10, MZ_IDX0, R11, RZ, CTRL_ALU(1)  ; idx = idx0 + xt
    S_SHL_I             R12, R12, 3, CTRL_ALU(1)            ; xq * 8
    S_ISETP_S32_R       CMP_LT, P0, R11, MZ_REM, CTRL_YLD(13) ; P0 = xt < rem (PERSISTENT)
%endif
%if %3
    S_MOV_C0            R14, 0x190, CTRL_ALU(1)             ; sorted_tok_va
    S_MOV_C0            R15, 0x194, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R14, R10, 4, R14, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_ALU(6)
    S_LDG_E_STRONG_GPU  R10, R14, 0, CTRL_WR(4, 2), PRED_P0 ; tok (bar 4)
%endif
    S_MOV_C0            MZ_GX, 0x170, CTRL_ALU(1)           ; X_va
    S_MOV_C0            MZ_GX+1, 0x174, CTRL_ALU(4)
    S_IMAD_R            R10, R10, R8, R12, CTRL_WAIT(16, 6) ; row * K + xq * 8
%if MZ_F16
    S_IMAD_WIDE_U32_I   MZ_GX, R10, 2, MZ_GX, CTRL_ALU(6)   ; FP16 X
%else
    S_IMAD_WIDE_U32_I   MZ_GX, R10, 4, MZ_GX, CTRL_ALU(6)
%endif

%ifndef NO_P20_MOE_UNROLL
    ; Prologue: header (bar 1), qs of chunks 0 (QA, bar 0) and 1 (QB, bar 3), X of
    ; K 0..31; build sub-block 0 in stage 0.
    MZ_LDGW             MZ_HDR, MZ_GB, 0,  CTRL_WR(1, 1)
    MZ_LDGW             MZ_QA, MZ_GQ, 0,   CTRL_WR(0, 1)
    MZ_LDGW             MZ_QB, MZ_GQ, 32,  CTRL_WR(3, 1)
    MZ_X_LOAD
    MZ_UNPACK_HDR_P20   2, MZ_HDR
%if %2
    MZ_LDGW             MZ_HDR, MZ_GB, 16, CTRL_WR(1, 1), PRED_NP6
    MZ_LDGW             MZ_HDR, MZ_GB, 32, CTRL_WR(1, 1), PRED_P6
    MZ_SCALE_PRE        0, 4
    MZ_TAIL             %2, 0, 3, MZ_QA, 0
%else
    MZ_SCALE_PRE        0, 4
    MZ_TAIL             %2, 0, 1, MZ_QA, 0
%endif
    MZ_X_STORE          0

    ; One trip per super-block: stage s holds sub-block s - 1 while sub-block s
    ; (s = 8: the next super-block's 0) is built in the other stage.
%%k_lp:
    ; S1: build sub-block 1 (hi of chunk 0). P4 = another super-block follows.
    S_IADD3_I           MZ_KC, MZ_KC, 1, RZ, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P4, MZ_KC, 0, CTRL_ALU(1)   ; first guard is in S6
    MZ_X_LOAD
    MZ_HMMA_P20         0, 1
    MZ_TAIL             %2, 1, 0, MZ_QA, MZ_STAGE1
    MZ_X_STORE          MZ_STAGE1
    ; S2: chunk 2 -> QA; build sub-block 2 (lo of chunk 1)
    MZ_LDGW             MZ_QA, MZ_GQ, 64,  CTRL_WR(0, 1)
    MZ_X_LOAD
    MZ_HMMA_P20         MZ_STAGE1, 2
    MZ_TAIL             %2, 0, 8, MZ_QB, 0
    MZ_X_STORE          0
    ; S3: sub-block 3 (hi of chunk 1)
    MZ_X_LOAD
    MZ_HMMA_P20         0, 3
    MZ_TAIL             %2, 1, 0, MZ_QB, MZ_STAGE1
    MZ_X_STORE          MZ_STAGE1
    ; S4: chunk 3 -> QB; sub-block 4 (lo of chunk 2)
    MZ_LDGW             MZ_QB, MZ_GQ, 96,  CTRL_WR(3, 1)
    MZ_X_LOAD
    MZ_HMMA_P20         MZ_STAGE1, 4
    MZ_TAIL             %2, 0, 1, MZ_QA, 0
    MZ_X_STORE          0
    ; S5: sub-block 5 (hi of chunk 2)
    MZ_X_LOAD
    MZ_HMMA_P20         0, 5
    MZ_TAIL             %2, 1, 0, MZ_QA, MZ_STAGE1
    MZ_X_STORE          MZ_STAGE1
    ; S6: sub-block 6 (lo of chunk 3); then the next super-block's chunk 0 -> QA
    ; (Q4_K: and its header). The TAIL waited the QB load, the last reader of MZ_GQ.
    MZ_X_LOAD
    MZ_HMMA_P20         MZ_STAGE1, 6
    MZ_TAIL             %2, 0, 8, MZ_QB, 0
    S_IMAD_WIDE_U32_I   MZ_GB, MZ_ONE, MZ_BLK_BYTES, MZ_GB, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   MZ_GQ, MZ_ONE, MZ_BLK_BYTES, MZ_GQ, CTRL_ALU(5)
    MZ_LDGW             MZ_QA, MZ_GQ, 0,   CTRL_WR(0, 1), PRED_P4
%if %2 == 0
    MZ_LDGW             MZ_HDR, MZ_GB, 0,  CTRL_WR(1, 1), PRED_P4
%endif
    MZ_X_STORE          0
    ; S7: sub-block 7 (hi of chunk 3)
    MZ_X_LOAD
    MZ_HMMA_P20         0, 7
    MZ_TAIL             %2, 1, 0, MZ_QB, MZ_STAGE1
    MZ_X_STORE          MZ_STAGE1
    ; S8: stage 1 holds sub-block 7. Last super-block: one more HMMA, then out.
    S_BRA               %%k_last, PRED_NP4, CTRL_ALU(5)
%if %2
    ; Q5_K: qh is free since S7; QB holds the next header until UNPACK.
    MZ_LDGW             MZ_QB, MZ_GB, 0,   CTRL_WR(3, 1)
    MZ_LDGW             MZ_HDR, MZ_GB, 16, CTRL_WR(1, 1), PRED_NP6
    MZ_LDGW             MZ_HDR, MZ_GB, 32, CTRL_WR(1, 1), PRED_P6
    MZ_X_LOAD
    MZ_HMMA_P20         MZ_STAGE1, -1
    MZ_UNPACK_HDR_P20   8, MZ_QB
    MZ_LDGW             MZ_QB, MZ_GQ, 32,  CTRL_WR(3, 1)
    MZ_SCALE_PRE        0, 4
    MZ_TAIL             %2, 0, 3, MZ_QA, 0
%else
    MZ_LDGW             MZ_QB, MZ_GQ, 32,  CTRL_WR(3, 1)
    MZ_X_LOAD
    MZ_HMMA_P20         MZ_STAGE1, -1
    MZ_UNPACK_HDR_P20   2, MZ_HDR
    MZ_SCALE_PRE        0, 4
    MZ_TAIL             %2, 0, 1, MZ_QA, 0
%endif
    MZ_X_STORE          0
    S_BRA               %%k_lp, PRED_PT, CTRL_ALU(5)
%%k_last:
    MZ_HMMA_P20         MZ_STAGE1, -1
%else
    ; Prologue: header, qs of chunks 0 and 1, X of K 0..31 -> stage 0
    MZ_LDGW             MZ_HDR, MZ_GB, 0,  CTRL_WR(1, 1)
    MZ_LDGW             MZ_QA, MZ_GQ, 0,   CTRL_WR(0, 1)
    MZ_LDGW             MZ_QB, MZ_GQ, 32,  CTRL_WR(0, 1)
    MZ_X_LOAD
    MZ_UNPACK_HDR 2
%if %2
    MZ_LDGW             MZ_HDR, MZ_GB, 16, CTRL_WR(1, 1), PRED_NP6
    MZ_LDGW             MZ_HDR, MZ_GB, 32, CTRL_WR(1, 1), PRED_P6
    MZ_DEQ              %2, 0, 3, MZ_QA, 0, 0
%else
    MZ_DEQ              %2, 0, 1, MZ_QA, 0, 0
%endif
    MZ_X_STORE          0

    ; Each trip covers chunks c (MZ_QA) and c + 1 (MZ_QB): four 32-wide stages.
%%k_lp:
    ; A: stage 0 holds lo(c); build hi(c) in stage 1
    MZ_X_LOAD
    MZ_HMMA             0
    MZ_DEQ              %2, 1, 0, MZ_QA, 0, MZ_STAGE1
    MZ_X_STORE          MZ_STAGE1
    ; B: stage 1 holds hi(c); build lo(c + 1) in stage 0
    MZ_X_LOAD
    MZ_HMMA             MZ_STAGE1
    MZ_DEQ              %2, 0, 0, MZ_QB, 1, 0
    MZ_X_STORE          0
    ; C: stage 0 holds lo(c + 1); build hi(c + 1) in stage 1
    MZ_X_LOAD
    MZ_HMMA             0
    MZ_DEQ              %2, 1, 0, MZ_QB, 1, MZ_STAGE1
    MZ_X_STORE          MZ_STAGE1
    ; D: stage 1 holds hi(c + 1); load chunks c + 2 and c + 3, build lo(c + 2) in stage 0
    S_IADD3_I           MZ_KC, MZ_KC, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, MZ_KC, 0, CTRL_YLD(13)
    S_BRA               %%no_pf, PRED_NP4, CTRL_ALU(5)
%if MZ_P22S
    S_LOP3_I            R8, MZ_KC, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9, MZ_KC, 2, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P5, R8, 0, CTRL_ALU(1)      ; P5 = next super-block
    S_ISETP_U32_I       CMP_NE, P2, R9, 0, CTRL_YLD(13)     ; P2 = sub-block pair (MZ_SCALE_NIB)
%else
    S_LOP3_I            R8, MZ_KC, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R8, 0, CTRL_YLD(13)     ; P5 = next super-block
%endif
    S_IMAD_WIDE_U32_I   MZ_GB, MZ_ONE, MZ_BLK_BYTES, MZ_GB, CTRL_WAIT(WB120(2), 1), PRED_P5
    S_IMAD_WIDE_U32_I   MZ_GQ, MZ_ONE, (64 + MZ_QS_BASE), MZ_GQ, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   MZ_GQ, MZ_ONE, 64, MZ_GQ, CTRL_ALU(6), PRED_NP5
    MZ_LDGW             MZ_HDR, MZ_GB, 0,  CTRL_WR(1, 1), PRED_P5
    MZ_LDGW             MZ_QA, MZ_GQ, 0,   CTRL_WR(0, 1)
    MZ_LDGW             MZ_QB, MZ_GQ, 32,  CTRL_WR(0, 1)
    MZ_X_LOAD
%%no_pf:
    MZ_HMMA             MZ_STAGE1
    S_BRA               %%ep, PRED_NP4, CTRL_ALU(5)
    S_BRA               %%same_sb, PRED_NP5, CTRL_ALU(5)
    MZ_UNPACK_HDR 2
%if %2
    MZ_LDGW             MZ_HDR, MZ_GB, 16, CTRL_WR(1, 1), PRED_NP6
    MZ_LDGW             MZ_HDR, MZ_GB, 32, CTRL_WR(1, 1), PRED_P6
%endif
%%same_sb:
%if %2
    MZ_DEQ              %2, 0, 3, MZ_QA, 0, 0
%else
    MZ_DEQ              %2, 0, 1, MZ_QA, 0, 0
%endif
    MZ_X_STORE          0
    S_BRA               %%k_lp, PRED_PT, CTRL_ALU(5)

%endif
%%ep:
    MZ_TRANSPOSE
%if MZ_P22
    S_LDS_64            MZ_REM, RZ, (MZ_REC + 8), CTRL_WR(0, 1) ; rem, idx0 of pass 0 (bar 0)
%elif MZ_F16
    S_SHL_I             R2, R0, 4, CTRL_ALU(6)              ; FP16X: this thread's MZ_SPILL record
    S_LDS_64            MZ_REM, R2, (MZ_SPILL + 8), CTRL_WR(0, 1) ; rem, idx0 (bar 0)
%endif
%if %3
    ; out[idx, m] = silu(gate) * up: gate at rows 0..31, up at rows 32..63 (+128 B).
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)             ; M
    S_MOV_I             R44, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R45, F32_POS_80, CTRL_ALU(4)
    S_LOP3_I            R19, R0, 7, LOP3_AND, CTRL_ALU(1)   ; m4 (0..7)
    S_SHF_R_U32_I       R20, R0, 3, CTRL_ALU(6)             ; token (0..15)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; row (0, 4, .., 28)
    S_IMAD_I            R21, R1, 32, R19, CTRL_WAIT(2, 6)   ; m_glob (wait ctaid.x)
%if MZ_F16
    S_IMAD_WIDE_U32_I   R12, R21, 2, R12, CTRL_ALU(1)       ; &Y[0, m_glob] (FP16 Y)
    S_MOV_I             R25, 0, CTRL_WAIT(1, 6)             ; wait rem, idx0
%if MZ_P22
    S_IADD3_I           MZ_REM, MZ_REM, -32, RZ, CTRL_ALU(1), PRED_P3
    S_IADD3_I           MZ_IDX0, MZ_IDX0, 32, RZ, CTRL_ALU(5), PRED_P3
%endif
%else
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)       ; &Y[0, m_glob]
    S_MOV_I             R25, 0, CTRL_ALU(6)
%endif
%%ep_lp:
    S_ISETP_S32_R       CMP_LT, P0, R20, MZ_REM, CTRL_YLD(13)
    S_BRA               %%ep_end, PRED_NP0, CTRL_ALU(5)
    S_IADD3_R           R26, MZ_IDX0, R20, RZ, CTRL_ALU(1)  ; idx
    MZ_EP_SWIZZLE
    S_LDS_128           R32, R23, 128, CTRL_WR_WAIT(0, 4, 4) ; up (wait prev STG rd_bar 2)
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; idx * M
%if MZ_F16
    S_IMAD_WIDE_U32_I   R28, R30, 2, R12, CTRL_ALU(6)       ; &Y[idx, m_glob]
%else
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[idx, m_glob]
%endif
    S_LDS_128           R36, R23, 0, CTRL_WR(1, 4)          ; gate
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
    S_MUFU              MUFU_EX2, R40, R40, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R41, R41, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R42, R42, CTRL_WR(5, 1)
    S_MUFU              MUFU_EX2, R43, R43, CTRL_WR(1, 4)
    S_FADD_I            R40, R40, F32_ONE, CTRL_WAIT(58, 1)
    S_FADD_I            R41, R41, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R42, R42, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R43, R43, F32_ONE, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R40, R40, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R42, R42, CTRL_WR(5, 1)
    S_MUFU              MUFU_RCP, R43, R43, CTRL_WR(1, 4)
    S_FMUL_R            R40, R36, R40, CTRL_WAIT(59, 1)     ; silu(gate) (wait LDS + RCP)
    S_FMUL_R            R41, R37, R41, CTRL_ALU(1)
    S_FMUL_R            R42, R38, R42, CTRL_ALU(1)
    S_FMUL_R            R43, R39, R43, CTRL_ALU(4)
    S_FMUL_R            R32, R32, R40, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R41, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R42, CTRL_ALU(1)
%if MZ_F16
    ; FP16X: Y in FP16 with the down GEMM's own F2FP, so it reads the same B operand.
    S_FMUL_R            R35, R35, R43, CTRL_ALU(6)
    S_F32_TO_F16_PACK   R32, R33, R32, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R33, R35, R34, CTRL_ALU(6)
    S_STG_E_64          R28, 0, R32, CTRL_RD(2, 4)
%else
    S_FMUL_R            R35, R35, R43, CTRL_ALU(4)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)
%endif
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 2, CTRL_YLD(13)
    S_BRA               %%ep_lp, PRED_P1, CTRL_ALU(5)
%else
    ; moe_out[slot, m] = prob * acc
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; moe_out_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; sorted_slot_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)             ; sorted_prob_va
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_C0            R18, 0x198, CTRL_ALU(4)             ; M
    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)  ; m4 (0..15)
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; token (0..7)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; row (0, 4, .., 60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(2, 6)   ; m_glob (wait ctaid.x)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)       ; &moe_out[0, m_glob]
%if MZ_F16
    S_MOV_I             R25, 0, CTRL_WAIT(1, 6)             ; wait rem, idx0
%if MZ_P22
    S_IADD3_I           MZ_REM, MZ_REM, -32, RZ, CTRL_ALU(1), PRED_P3
    S_IADD3_I           MZ_IDX0, MZ_IDX0, 32, RZ, CTRL_ALU(5), PRED_P3
%endif
%else
    S_MOV_I             R25, 0, CTRL_ALU(6)
%endif
%%ep_lp:
    S_ISETP_S32_R       CMP_LT, P0, R20, MZ_REM, CTRL_YLD(13)
    S_BRA               %%ep_end, PRED_NP0, CTRL_ALU(5)
    S_IADD3_R           R26, MZ_IDX0, R20, RZ, CTRL_ALU(6)  ; idx
    S_IMAD_WIDE_U32_I   R40, R26, 4, R14, CTRL_ALU(1)       ; &sorted_slot[idx]
    S_IMAD_WIDE_U32_I   R30, R26, 4, R16, CTRL_ALU(6)       ; &sorted_prob[idx]
    S_LDG_E_STRONG_GPU  R36, R40, 0, CTRL_WR(1, 1)          ; slot (bar 1)
    S_LDG_E_STRONG_GPU  R37, R30, 0, CTRL_WR(3, 1)          ; prob (bar 3)
    MZ_EP_SWIZZLE
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)  ; wait prev STG rd_bar 2
    S_IMAD_R            R38, R36, R18, RZ, CTRL_WAIT(2, 6)  ; slot * M (wait slot)
    S_IMAD_WIDE_U32_I   R28, R38, 4, R12, CTRL_ALU(1)       ; &moe_out[slot, m_glob]
    S_FMUL_R            R32, R32, R37, CTRL_WAIT(9, 1)      ; wait LDS + prob
    S_FMUL_R            R33, R33, R37, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R37, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R37, CTRL_ALU(6)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)
    S_IADD3_I           R20, R20, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 4, CTRL_YLD(13)
    S_BRA               %%ep_lp, PRED_P1, CTRL_ALU(5)
%endif
%%ep_end:
    ; Next 32 tokens of the descriptor, if any.
    S_IADD3_I           MZ_REM, MZ_REM, -32, RZ, CTRL_WAIT(4, 1) ; wait final STG rd_bar 2
    S_IADD3_I           MZ_IDX0, MZ_IDX0, 32, RZ, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_GT, P4, MZ_REM, 0, CTRL_YLD(13)
    S_EXIT              PRED_NP4, CTRL_ALU(5)
%if MZ_P22
    S_ISETP_U32_I       CMP_EQ, P3, RZ, 0, CTRL_ALU(1)      ; P3 = second pass
%elif MZ_F16
    S_STS_64            R2, (MZ_SPILL + 8), MZ_REM, CTRL_RD(5, 1)
%endif
    S_BAR_SYNC          CTRL_ALU(6)                         ; every LDS done before stage 0 is rewritten
    S_BRA               %%t_lp, PRED_PT, CTRL_ALU(5)
    FINISH
%undef MZ_BLK_BYTES
%undef MZ_QS_BASE
%undef MZ_BBX
%undef MZ_REMX
%undef MZ_IDXX
%endmacro

%ifndef NO_MOE_Q4K_128
MOE_GROUPED_HMMA_SM120 k_moe_grouped_q4k_hmma_sm120, 0, 1
%endif
%ifndef NO_MOE_Q5K_128
MOE_GROUPED_HMMA_SM120 k_moe_grouped_q5k_hmma_sm120, 1, 0
MOE_GROUPED_HMMA_SM120 k_moe_grouped_q4k_down_hmma_sm120, 0, 0
%endif

%ifndef NO_P21_MOE_FP16X
; ============================================================================
; P21 FP16X grouped MoE (-DNO_P21_MOE_FP16X drops them): the kernels above on FP16
; activations, so each stage loads X with one LDG.128 and stores it to B as loaded.
;   k_moe_grouped_q4k_hmma_sm120_f16: X = sx_norm_f16 [B, dim] FP16 (written by
;     k_rmsnorm_quant_q8_batch with the F2FP the FP32 kernel applies per stage),
;     Y = sup as [total_slots, ffwidth] FP16 (the F2FP the down kernel applies).
;   k_moe_grouped_q5k_hmma_sm120_f16, k_moe_grouped_q4k_down_hmma_sm120_f16:
;     X = that FP16 sup; output as before.
; The B operands are the FP32 kernels' bit for bit, so Y and moe_out are too.
; Same c0 ABI and grid. regs = 78 (+2 = 80 -> 6 CTAs/SM), shmem = 0x3800 (the
; 12 KiB stages plus 2 KiB of MZ_SPILL records; 6 x 15 KiB in the 100 KiB carveout).
; ============================================================================
MZ_REGMAP 1
%if MZ_P22
%undef MZ_STAGE1
%define MZ_STAGE1 0x1000
%endif
%ifndef NO_MOE_Q4K_128
MOE_GROUPED_HMMA_SM120 k_moe_grouped_q4k_hmma_sm120_f16, 0, 1
%endif
%ifndef NO_MOE_Q5K_128
MOE_GROUPED_HMMA_SM120 k_moe_grouped_q5k_hmma_sm120_f16, 1, 0
MOE_GROUPED_HMMA_SM120 k_moe_grouped_q4k_down_hmma_sm120_f16, 0, 0
%endif
%undef MZ_STAGE1
%define MZ_STAGE1 0x1800
MZ_REGMAP 0
%endif

%ifndef NO_P22_FLASH_PF
; ============================================================================
; k_flash256_half_pf (SM120, -DNO_P22_FLASH_PF drops it): k_flash256_half with the
; next 16-key tile loaded during this one. k_flash256_half waits one global round
; trip for each tile's V rows and one for each of its four K groups. Here the next
; tile's V rows (R208..R223) and K group 0 (R192..R207) load on barrier 5 during
; the softmax and P V of this tile (no softmax or P V instruction uses barrier 5),
; and K groups 1..3 load one group ahead of their HMMAs, alternating R64..R79 and
; R192..R207 on barriers 0..2. P4 (last tile) is set at the top of each trip, 13
; cycles before its guards, so the last trip loads nothing past the CTA's keys.
; K and V pointers advance only after every load that reads them has landed
; (PORTING_SM120 3.8): K after group 3's HMMAs waited it, V at the next trip after
; the STS waited barrier 5. Arithmetic, operand order and stores are the original
; kernel's, so the output is the same bit for bit. Same c0 ABI, grid and launch
; fields (32 threads, k_regs 224: R0..R223).
; ============================================================================
; FPF_LOAD_V advance, pred: (advance = 1: move the four V row pointers to the next
; tile first) load 16 x 64 FP16 V rows into R208..R223 (barrier 5).
%macro FPF_LOAD_V 2
%if %1
    %assign _i 0
    %rep 4
        S_IMAD_WIDE_U32_I (80+2*_i), R7, 32, (80+2*_i), CTRL_ALU(1 + (_i == 3))
        %assign _i _i+1
    %endrep
%endif
    %assign _i 0
    %rep 4
        S_LDG_E_128 (208+4*_i), (80+2*_i), 0, CTRL_WR(5, 1), %2
        %assign _i _i+1
    %endrep
%endmacro
; FPF_LOAD_K base, k, bar, pred: K group k / 4 (k-steps k .. k + 3) into R(base)..+15.
%macro FPF_LOAD_K 4
    %assign _i 0
    %rep 4
        S_LDG_E ((%1)+4*_i), R14, (((%2)+_i)*32), CTRL_WR(%3, 1), %4
        S_LDG_E ((%1)+1+4*_i), R14, (((%2)+_i)*32+16), CTRL_WR(%3, 1), %4
        S_LDG_E ((%1)+2+4*_i), R16, (((%2)+_i)*32), CTRL_WR(%3, 1), %4
        S_LDG_E ((%1)+3+4*_i), R16, (((%2)+_i)*32+16), CTRL_WR(%3, 1), %4
        %assign _i _i+1
    %endrep
%endmacro
; FPF_HMMA_K base, k, wait_mask: the group's eight HMMAs, the first waiting its loads.
%macro FPF_HMMA_K 3
    %assign _i 0
    %rep 4
%if _i == 0
        S_HMMA_16816_F32 R48, (96+4*((%2)+_i)), ((%1)+4*_i), R48, CTRL_WAIT((%3), 4)
%else
        S_HMMA_16816_F32 R48, (96+4*((%2)+_i)), ((%1)+4*_i), R48, CTRL_ALU(4)
%endif
        S_HMMA_16816_F32 R52, (96+4*((%2)+_i)), ((%1)+2+4*_i), R52, CTRL_ALU(4)
        %assign _i _i+1
    %endrep
%endmacro
KERNEL k_flash256_half_pf
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 R14, 0x168, CTRL_ALU(1)
    S_MOV_C0 R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R80, 0x170, CTRL_ALU(1)
    S_MOV_C0 R81, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x178, CTRL_ALU(1)
    S_MOV_C0 R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x180, CTRL_ALU(1)
    S_MOV_C0 R23, 0x184, CTRL_ALU(1)
    S_MOV_C0 R6, 0x1a4, CTRL_ALU(1)     ; qwidth
    S_MOV_C0 R7, 0x1a8, CTRL_ALU(1)     ; kvwidth
    S_MOV_C0 R39, 0x1ac, CTRL_ALU(1)    ; position before this batch
    S_MOV_C0 R9, 0x198, CTRL_ALU(4)     ; log2 GQA group size
    S_SHF_R_U32_I R4, R0, 2, CTRL_WAIT(15, 1)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R5, R5, 1, CTRL_ALU(1)      ; pair column
    S_SHL_I R2, R2, 4, CTRL_ALU(1)      ; tile's first query
    S_SHL_I R3, R3, 6, CTRL_ALU(6)
    S_IADD3_R R39, R39, R2, RZ, CTRL_ALU(1)
    S_IADD3_R R8, R2, R4, RZ, CTRL_ALU(6)
    S_IMAD_R R8, R8, R6, RZ, CTRL_ALU(6)
    S_IMAD_I R8, R1, 256, R8, CTRL_ALU(6)
    S_IADD3_R R32, R8, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R32, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R12, R6, 32, R10, CTRL_ALU(1)
    S_IADD3_R R32, R32, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R32, 4, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R24, R6, 32, R22, CTRL_ALU(1)
    S_IADD3_R R32, R32, R8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R26, R32, 4, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28, R6, 64, R26, CTRL_ALU(1)
    S_MOV_R R8, R1, CTRL_ALU(6)
.kh:
    S_ISETP_U32_I CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA .kh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R8, R8, 1, CTRL_ALU(1)
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(6)
    S_BRA .kh, PRED_PT, CTRL_ALU(5)
.kh_done:
    S_IMAD_I R32, R8, 256, R5, CTRL_ALU(6)
    S_IMAD_R R32, R4, R7, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R32, 2, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R7, 16, R14, CTRL_ALU(1)
    S_SHF_R_U32_I R32, R0, 3, CTRL_ALU(1)
    S_LOP3_I R33, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R33, R33, 8, R3, CTRL_ALU(6)
    S_IMAD_I R33, R8, 256, R33, CTRL_ALU(6)
    S_IMAD_R R32, R32, R7, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R80, R32, 2, R80, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R82, R7, 8, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R84, R7, 16, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R86, R7, 24, R80, CTRL_ALU(1)
    S_SHL_I R30, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R32, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R32, 128, R31, CTRL_ALU(6)
    ; Each lane owns two adjacent channels of query g and query g+8.
    %assign _k 0
    %rep 16
        S_LDG_E_64 R64, R10, (_k*64), CTRL_WR(0, 1)
        S_LDG_E_64 R66, R12, (_k*64), CTRL_WR(1, 1)
        S_LDG_E_64 R68, R10, (_k*64+32), CTRL_WR(2, 1)
        S_LDG_E_64 R70, R12, (_k*64+32), CTRL_WR(3, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 1)
        S_F32_TO_F16_PACK (97+_k*4), R67, R66, CTRL_WAIT(2, 1)
        S_F32_TO_F16_PACK (98+_k*4), R69, R68, CTRL_WAIT(4, 1)
        S_F32_TO_F16_PACK (99+_k*4), R71, R70, CTRL_WAIT(8, 4)
        %assign _k _k+1
    %endrep
    S_MOV_R R32, R4, CTRL_ALU(1)
    S_IADD3_I R33, R4, 8, RZ, CTRL_ALU(1)
    S_MOV_R R34, R5, CTRL_ALU(1)
    S_IADD3_I R35, R5, 1, RZ, CTRL_ALU(1)
    S_IADD3_I R36, R5, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R37, R5, 9, RZ, CTRL_ALU(1)
    S_MOV_I R38, 0, CTRL_ALU(1)
    S_MOV_I R40, 0xff800000, CTRL_ALU(1)
    S_MOV_I R41, 0xff800000, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    S_MOV_I R43, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    ; P22: tile 0's V rows (R208..R223) and K group 0 (R192..R207) on barrier 5.
    FPF_LOAD_V 0, PRED_PT
    FPF_LOAD_K 192, 0, 5, PRED_PT
.tile:
    S_ISETP_U32_R CMP_EQ, P4, R38, R39, CTRL_YLD(13)    ; P4 = last tile (no prefetch)
    ; Stage this tile's 16 V rows (loaded last trip, barrier 5) while the warp
    ; multiplies Q by K: K group 0 is in R192..R207 (barrier 5), groups 1..3
    ; alternate R64..R79 / R192..R207 on barriers 0..2, one group ahead.
    %assign _i 0
    %rep 4
        S_STS_128 R30, (_i*512), (208+4*_i), CTRL_RD_WAIT(4, (_i == 0) * 32, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    FPF_LOAD_K 64, 4, 0, PRED_PT
    FPF_HMMA_K 192, 0, 0
    FPF_LOAD_K 192, 8, 1, PRED_PT
    FPF_HMMA_K 64, 4, 1
    FPF_LOAD_K 64, 12, 2, PRED_PT
    FPF_HMMA_K 192, 8, 2
    FPF_HMMA_K 64, 12, 4
    ; Every K load of this tile has landed: advance K, then (unless this is the last
    ; tile) load the next tile's K group 0 and, once the STS above have read
    ; R208..R223, its V rows, all on barrier 5.
    S_IMAD_WIDE_U32_I R14, R7, 32, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R16, R7, 32, R16, CTRL_ALU(5)
    FPF_LOAD_K 192, 0, 5, PRED_NP4
    S_NOP CTRL_WAIT(16, 1)
    FPF_LOAD_V 1, PRED_NP4
    S_NOP CTRL_YLD(13)
    S_NOP CTRL_YLD(12)
    %assign _i 0
    %rep 8
        S_FMUL_I (48+_i), (48+_i), 0x3d800000, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_BRA .scores, PRED_NP4, CTRL_ALU(5)
    %assign _i 0
    %rep 8
        S_ISETP_U32_R CMP_GT, P0, (34+(_i>>2)*2+(_i&1)), (32+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I (48+_i), 0xff800000, CTRL_ALU(1), PRED_P0
        %assign _i _i+1
    %endrep
.scores:
    ; Softmax statistics are shared by the four lanes of each query row.
    %assign _r 0
    %rep 2
        S_FMAX_R R56, (48+2*_r), (49+2*_r), CTRL_ALU(1)
        S_FMAX_R R57, (52+2*_r), (53+2*_r), CTRL_ALU(6)
        S_FMAX_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FMAX_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FMAX_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FMAX_R R56, R56, (40+_r), CTRL_ALU(6)
        S_FSUB_R R57, (40+_r), R56, CTRL_ALU(1)
        S_MOV_R (40+_r), R56, CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FSUB_R _s, _s, R56, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FMUL_I R57, R57, F32_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R58, R57, CTRL_WR(4, 1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FMUL_I _s, _s, F32_LOG2E, CTRL_ALU(6)
            S_MUFU MUFU_EX2, _s, _s, CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 8
            S_FMUL_R (160+4*_j+2*_r), (160+4*_j+2*_r), R58, CTRL_WAIT((_j==0)*16, 1)
            S_FMUL_R (161+4*_j+2*_r), (161+4*_j+2*_r), R58, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FADD_R R56, (48+2*_r), (49+2*_r), CTRL_WAIT(3, 1)
        S_FADD_R R57, (52+2*_r), (53+2*_r), CTRL_WAIT(12, 6)
        S_FADD_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FADD_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FADD_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FFMA_R (42+_r), (42+_r), R58, R56, CTRL_ALU(6)
        %assign _r _r+1
    %endrep
    S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
    S_F32_TO_F16_PACK R57, R51, R50, CTRL_ALU(1)
    S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK R59, R55, R54, CTRL_ALU(6)
    S_BAR_SYNC CTRL_ALU(6)
    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (64+4*_i), R31, (_i*32), CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMMA_16816_F32 (160+4*_i), R56, (64+2*_i), (160+4*_i), CTRL_WAIT(((_i&1)==0) << (_i/2), 4)
        %assign _i _i+1
    %endrep
    S_IADD3_I R38, R38, 16, RZ, CTRL_ALU(6)
    S_BRA .tile, PRED_NP4, CTRL_ALU(5)
    ; The gate follows its query in the interleaved raw projection.
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 1)
    S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 1)
    S_NOP CTRL_WAIT(3, 1)
    %assign _i 0
    %rep 8
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 1)
        S_LDG_E_64 R66, R28, (1024+32*_i), CTRL_WR(3, 1)
        %assign _j 0
        %rep 4
            S_FMUL_I (64+_j), (64+_j), F32_NEG_LOG2E, CTRL_WAIT(((_j&1)==0) << (2+(_j/2)), 6)
            S_MUFU MUFU_EX2, (68+_j), (64+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FADD_I (68+_j), (68+_j), F32_ONE, CTRL_WAIT(1<<_j, 6)
            S_MUFU MUFU_RCP, (68+_j), (68+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FMUL_R (68+_j), (68+_j), (42+(_j/2)), CTRL_WAIT(1<<_j, 4)
            S_FMUL_R (68+_j), (68+_j), (160+_i*4+_j), CTRL_ALU(6)
            %assign _j _j+1
        %endrep
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 1)
        S_STG_E_64 R24, (_i*32), R70, CTRL_RD(5, 1)
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
    FINISH
%endif

%ifndef NO_P21_IMMA_MULTI
; ============================================================================
; P21 k_gemm_imma_64x128_multi_q8_0 (-DNO_P21_IMMA_MULTI drops it)
;   k_gemm_imma_64x128_q8_0 (base_kernels, PREFILL KERNEL 5A2) over up to three
;   Q8_0 GEMMs that share X, K and the W row stride, in one launch: tile row
;   bm_idx < t1 is segment 0, < t2 segment 1, else segment 2, each with its own W,
;   Y and M (M % 64 == 0). Same inner loop and epilogue per tile, so each Y is
;   what the 64x128 kernel writes for that tensor alone. DeltaNet layers run
;   attn_qkv | attn_gate | ssm_alpha|beta as one grid, attention layers q | k | v.
;   c0: the 64x128 ABI (segment 0 at 0x160 Y, 0x168 W, 0x188 M; add_res = 0), then
;   0x198 u32 t1, 0x19c u32 t2, 0x1a0 Y1, 0x1a8 W1, 0x1b0 u32 M1, 0x1b8 Y2,
;   0x1c0 W2, 0x1c8 u32 M2 (t2 = the tile count when there are two segments).
;   grid = (B_pad / 128, M0/64 + M1/64 [+ M2/64]), block = 256, regs = 126
;   (max R125, +2 = 128 -> 2 CTAs/SM as the 64x128 kernel), shmem = 0x7800
; ============================================================================
KERNEL k_gemm_imma_64x128_multi_q8_0
%ifdef SASS_SM120
    S_CCTL_IVALL                                        ; SM120: L1 invalidate before X loads (PORTING_SM120 3.6)
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = 0..255
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)       ; bm_idx = ctaid.y (slow -> L2 W reuse!)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(2, 1)       ; bn_idx = ctaid.x (fast)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)        ; lane = 0..31

    ; Zero all 32 FP32 accumulators R64..R95 while S2R completes!
    %assign _g64_acc 64
    %rep 32
        S_MOV_I         _g64_acc, F32_ZERO, CTRL_ALU(1)
        %assign _g64_acc (_g64_acc + 1)
    %endrep

    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)              ; K
    S_MOV_C0            R5, 0x190, CTRL_ALU(1)              ; W_row_stride
    S_MOV_I             R115, 1, CTRL_ALU(1)                ; const 1
    S_MOV_I             R116, 0x4b400000, CTRL_ALU(1)       ; Magic-Float +1.5*2^23
    S_MOV_I             R117, 0xcb400000, CTRL_ALU(4)       ; Magic-Float -1.5*2^23
    S_SHF_R_U32_I       R114, R4, 6, CTRL_ALU(1)            ; n_iters = K >> 6
    S_SHF_R_U32_I       R6,   R4, 5, CTRL_ALU(4)            ; n_k_blks = K >> 5

    ; Wait bar 0..3 (mask=15): persistent scale loader predicates
    S_ISETP_U32_I       CMP_LT, P2, R0, 64,  CTRL_WAIT(15, 1) ; P2: warps 0..1 load sw
    S_ISETP_U32_I       CMP_GE, P3, R0, 128, CTRL_ALU(2)      ; P3: warps 4..7 load sx

    ; P21 segment of tile row bm_idx (R1): 0 below t1, 1 below t2, else 2.
    ; R118:R119 W, R120 local bm_idx, R122:R123 Y, R124 M (R121, R125 scratch).
    S_MOV_C0            R120, 0x198, CTRL_ALU(1)            ; t1
    S_MOV_C0            R121, 0x19c, CTRL_ALU(6)            ; t2
    S_ISETP_U32_R       CMP_GE, P5, R1, R120, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P6, R1, R121, CTRL_ALU(1)
    S_MOV_C0            R118, 0x168, CTRL_ALU(1)            ; segment 0: W, Y, M, base 0
    S_MOV_C0            R119, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R122, 0x160, CTRL_ALU(1)
    S_MOV_C0            R123, 0x164, CTRL_ALU(1)
    S_MOV_C0            R124, 0x188, CTRL_ALU(1)
    S_MOV_I             R125, 0, CTRL_YLD(13)
    S_MOV_C0            R118, 0x1a8, CTRL_ALU(1), PRED_P5   ; segment 1
    S_MOV_C0            R119, 0x1ac, CTRL_ALU(1), PRED_P5
    S_MOV_C0            R122, 0x1a0, CTRL_ALU(1), PRED_P5
    S_MOV_C0            R123, 0x1a4, CTRL_ALU(1), PRED_P5
    S_MOV_C0            R124, 0x1b0, CTRL_ALU(1), PRED_P5
    S_MOV_R             R125, R120, CTRL_ALU(1), PRED_P5
    S_MOV_C0            R118, 0x1c0, CTRL_ALU(1), PRED_P6   ; segment 2
    S_MOV_C0            R119, 0x1c4, CTRL_ALU(1), PRED_P6
    S_MOV_C0            R122, 0x1b8, CTRL_ALU(1), PRED_P6
    S_MOV_C0            R123, 0x1bc, CTRL_ALU(1), PRED_P6
    S_MOV_C0            R124, 0x1c8, CTRL_ALU(1), PRED_P6
    S_MOV_R             R125, R121, CTRL_ALU(6), PRED_P6
    S_ISUB_R            R120, R1, R125, CTRL_ALU(1)         ; local bm_idx

    ; Cooperative 256-thread load coords for [64, 64B]: row_ld = tid>>2 (0..63), chunk_ld = tid&3 (0..3)
    S_SHF_R_U32_I       R8, R0, 2, CTRL_ALU(1)              ; row_ld
    S_LOP3_I            R9, R0, 3, LOP3_AND, CTRL_ALU(6)    ; chunk_ld

    ; XOR-swizzled SMEM store offsets (Stage 0):
    ;   c_swiz = chunk_ld ^ ((row_ld >> 1) & 3)
    ;   R104 = s_st_a = row_ld*64 + c_swiz*16, R105 = s_st_b0 = R104 + 0x1000
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R10, R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R10, R10, 4, CTRL_ALU(6)
    S_IMAD_I            R104, R8, 64, R10, CTRL_ALU(6)      ; s_st_a
    S_IADD3_I           R105, R104, 0x1000, RZ, CTRL_ALU(2) ; s_st_b0 (b1 at +0x1000)

    ; Global A ptr (R96:R97) = W_va + (bm_idx*64 + row_ld)*W_row_stride + chunk_ld*16
    S_MOV_R             R96, R118, CTRL_ALU(1)
    S_MOV_R             R97, R119, CTRL_ALU(1)
    S_IMAD_I            R11, R120, 64, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R96, R11, R5, R96, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R9, 16, R96, CTRL_ALU(2)

    ; Global B0 ptr (R98:R99) = X_q8_va + (bn_idx*128 + row_ld)*K + chunk_ld*16
    ; Global B1 ptr (R100:R101) = B0 + 64*K
    S_MOV_C0            R98, 0x170, CTRL_ALU(1)
    S_MOV_C0            R99, 0x174, CTRL_ALU(1)
    S_IMAD_I            R11, R2, 128, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R98, R11, R4, R98, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R9, 16, R98, CTRL_ALU(6)
    S_SHL_I             R12, R4, 6, CTRL_ALU(6)             ; 64 * K
    S_IMAD_WIDE_U32_I   R100, R12, 1, R98, CTRL_ALU(2)      ; g_b1_ptr

    ; Global scale ptr (R102:R103) & SMEM scale store offset (R106)
    S_BRA               .gmul_sc_sx, PRED_P3, CTRL_ALU(5)
    ; Warps 0..1 (P2): sw_ptr = W_va + (bm_idx*64 + tid)*W_row_stride + K; s_st_sc = 0x3000 + tid*4
    S_MOV_R             R102, R118, CTRL_ALU(1)
    S_MOV_R             R103, R119, CTRL_ALU(1)
    S_IMAD_I            R11, R120, 64, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R102, R11, R5, R102, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R102, R4, 1, R102, CTRL_ALU(2)
    S_SHL_I             R106, R0, 2, CTRL_ALU(6)
    S_IADD3_I           R106, R106, 0x3000, RZ, CTRL_ALU(4)
    S_BRA               .gmul_ldsm_setup, PRED_PT, CTRL_ALU(5)

.gmul_sc_sx:
    ; Warps 4..7 (P3): t_b = tid - 128 (0..127); sx_ptr = X_sc_va + (bn_idx*128 + t_b)*n_k_blks*4
    S_MOV_C0            R102, 0x178, CTRL_ALU(1)
    S_MOV_C0            R103, 0x17c, CTRL_ALU(1)
    S_IADD3_I           R11, R0, -128, RZ, CTRL_ALU(6)      ; t_b
    S_IMAD_I            R12, R2, 128, R11, CTRL_ALU(6)      ; b_sc
    S_IMAD_R            R12, R12, R6, RZ, CTRL_ALU(6)       ; b_sc * n_k_blks
    S_IMAD_WIDE_U32_I   R102, R12, 4, R102, CTRL_ALU(2)
    S_SHL_I             R106, R11, 2, CTRL_ALU(6)
    S_IADD3_I           R106, R106, 0x3200, RZ, CTRL_ALU(4)

.gmul_ldsm_setup:
    ; Warp coords (2x4 grid): warp = tid>>5, warp_m = warp>>2 (0..1), warp_n = warp&3 (0..3)
    S_SHF_R_U32_I       R14, R0, 5, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R14, 2, CTRL_ALU(1)            ; warp_m (0..1)
    S_LOP3_I            R16, R14, 3, LOP3_AND, CTRL_ALU(6)  ; warp_n (0..3)

    ; LDSM A offsets (Stage 0): r_a = lane&15, h_a = lane>>4, c_swiz = h_a ^ ((r_a>>1)&3)
    S_LOP3_I            R17, R3, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R3, 4, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 64, R19, CTRL_ALU(6)
    S_IMAD_I            R107, R15, 0x800, R19, CTRL_ALU(6)  ; s_ldsm_a_k0
    S_LOP3_I            R108, R107, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_a_k1

    ; LDSM B offsets (Stage 0): r_b = (lane&7) + (lane>>4)*8, h_b = (lane>>3)&1
    S_LOP3_I            R17, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R17, R18, 8, R17, CTRL_ALU(1)       ; r_b (R18 = lane>>4)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)  ; h_b
    S_SHF_R_U32_I       R20, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 64, R20, CTRL_ALU(6)
    S_IMAD_I            R109, R16, 0x800, R20, CTRL_ALU(6)
    S_IADD3_I           R109, R109, 0x1000, RZ, CTRL_ALU(6) ; s_ldsm_b_k0
    S_LOP3_I            R110, R109, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_b_k1

    ; Scale LDS offsets: R111 = 0x3000 + (warp_m*32 + g)*4, R112 = 0x3200 + (warp_n*32 + t*2)*4
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)             ; g (0..7)
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)   ; t (0..3)
    S_IMAD_I            R111, R15, 32, R17, CTRL_ALU(6)
    S_SHL_I             R111, R111, 2, CTRL_ALU(6)
    S_IADD3_I           R111, R111, 0x3000, RZ, CTRL_ALU(2)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)            ; t * 2
    S_IMAD_I            R112, R16, 32, R18, CTRL_ALU(6)
    S_SHL_I             R112, R112, 2, CTRL_ALU(6)
    S_IADD3_I           R112, R112, 0x3200, RZ, CTRL_ALU(2)

    S_MOV_I             R113, 0, CTRL_ALU(4)                ; k_iter = 0

    ; --- PROLOGUE: Load k=0 (BK=64) into Stage 0, flip write stage -> Stage 1, BAR.SYNC ---
    S_LDG_E_128         R32, R96,  0, CTRL_WR(0, 1)         ; A
    S_LDG_E_128         R36, R98,  0, CTRL_WR(0, 1)         ; B0
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)         ; B1
    S_LDG_E             R44, R102, 0, CTRL_WR(1, 1), PRED_P2 ; sw (2x FP16)
    S_LDG_E_64          R44, R102, 0, CTRL_WR(1, 2), PRED_P3 ; sx (2x FP32)

    S_STS_128           R104, 0,      R32, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128           R105, 0,      R36, CTRL_RD(5, 1)
    S_STS_128           R105, 0x1000, R40, CTRL_RD(5, 1)
    S_NOP               CTRL_WAIT(2, 1)                     ; wait bar 1 unconditionally
    S_F16_TO_F32_H1     R45, R44, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R44, R44, CTRL_ALU(6), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R45, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x200, R45, CTRL_RD(5, 2), PRED_P3

    ; Wait bar 5 (mask=32): advance global ptrs, flip write stage -> Stage 1 (0x4000), BAR.SYNC
    S_IMAD_WIDE_U32_I   R96,  R115, 64, R96,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R98,  R115, 64, R98,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R115, 64, R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R115, 4,  R102, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R102, R115, 8,  R102, CTRL_ALU(1), PRED_P3
    S_LOP3_I            R104, R104, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R105, R105, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R106, R106, 0x4000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; MAIN 2-STAGE PIPELINED K-LOOP (BK = 64 -> 16 IMMAs/warp per BAR.SYNC!)
    ; ========================================================================
.gmul_k_lp:
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R113, R114, CTRL_YLD(13)
    S_BRA               .gmul_no_pf, PRED_NP4, CTRL_ALU(5)

    ; Prefetch next BK=64 into R32..R45 (bars 0,1) while computing 16 IMMAs!
    S_LDG_E_128         R32, R96,  0, CTRL_WR(0, 1)
    S_LDG_E_128         R36, R98,  0, CTRL_WR(0, 1)
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
    S_LDG_E             R44, R102, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_64          R44, R102, 0, CTRL_WR(1, 2), PRED_P3

.gmul_no_pf:
    ; --- SUB-STEP k0 (bytes 0..31): 4x LDSM.x4 + 4x LDS + 4x LDS.64 -> 8 IMMAs ---
    S_LDSM_16_M88_4     R0,  R107, 0x000, CTRL_WR(2, 1)     ; A0_k0
    S_LDSM_16_M88_4     R4,  R107, 0x400, CTRL_WR(2, 1)     ; A1_k0
    S_LDSM_16_M88_4     R8,  R109, 0x000, CTRL_WR(2, 1)     ; B01_k0
    S_LDSM_16_M88_4     R12, R109, 0x400, CTRL_WR(2, 1)     ; B23_k0
    S_LDS               R46, R111, 0,  CTRL_WR(3, 1)        ; sw00
    S_LDS               R47, R111, 32, CTRL_WR(3, 1)        ; sw01
    S_LDS               R48, R111, 64, CTRL_WR(3, 1)        ; sw10
    S_LDS               R49, R111, 96, CTRL_WR(3, 1)        ; sw11
    S_LDS_64            R50, R112, 0,  CTRL_WR(3, 1)        ; sx0, sx1
    S_LDS_64            R52, R112, 32, CTRL_WR(3, 1)        ; sx2, sx3
    S_LDS_64            R54, R112, 64, CTRL_WR(3, 1)        ; sx4, sx5
    S_LDS_64            R56, R112, 96, CTRL_WR(3, 2)        ; sx6, sx7

    ; Fire k0 IMMA #0..#3 (6*4 = 24c cover -> #0 ready immediately!)
    S_IMMA_16832_S8     R16, R0, R8,  RZ, CTRL_WAIT(4, 6)
    S_IMMA_16832_S8     R20, R0, R10, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8     R24, R0, R12, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8     R28, R0, R14, RZ, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(8, 1)                     ; wait bar 3 (scales)

    EMIT_IMMA64x128_ACC8 64, 16, R50, R51, 68, 20, R52, R53, R46, R47
    S_IMMA_16832_S8     R16, R4, R8,  RZ, CTRL_ALU(1)       ; IMMA #4
    S_IMMA_16832_S8     R20, R4, R10, RZ, CTRL_ALU(1)       ; IMMA #5
    EMIT_IMMA64x128_ACC8 72, 24, R54, R55, 76, 28, R56, R57, R46, R47
    S_IMMA_16832_S8     R24, R4, R12, RZ, CTRL_ALU(1)       ; IMMA #6
    S_IMMA_16832_S8     R28, R4, R14, RZ, CTRL_ALU(1)       ; IMMA #7

    ; IMMA #4 & #5 are >=30c old; accumulate them, then overlap k1 LDSMs!
    EMIT_IMMA64x128_ACC8 80, 16, R50, R51, 84, 20, R52, R53, R48, R49
    S_LDSM_16_M88_4     R0,  R108, 0x000, CTRL_WR(2, 1)     ; A0_k1
    S_LDSM_16_M88_4     R4,  R108, 0x400, CTRL_WR(2, 1)     ; A1_k1
    S_LDSM_16_M88_4     R8,  R110, 0x000, CTRL_WR(2, 1)     ; B01_k1
    S_LDSM_16_M88_4     R12, R110, 0x400, CTRL_WR(2, 1)     ; B23_k1
    EMIT_IMMA64x128_ACC8 88, 24, R54, R55, 92, 28, R56, R57, R48, R49

    ; --- SUB-STEP k1 (bytes 32..63): load k1 scales -> 8 IMMAs (k1 LDSMs already done!) ---
    S_LDS               R46, R111, (0x100 + 0),  CTRL_WR(3, 1)
    S_LDS               R47, R111, (0x100 + 32), CTRL_WR(3, 1)
    S_LDS               R48, R111, (0x100 + 64), CTRL_WR(3, 1)
    S_LDS               R49, R111, (0x100 + 96), CTRL_WR(3, 1)
    S_LDS_64            R50, R112, (0x200 + 0),  CTRL_WR(3, 1)
    S_LDS_64            R52, R112, (0x200 + 32), CTRL_WR(3, 1)
    S_LDS_64            R54, R112, (0x200 + 64), CTRL_WR(3, 1)
    S_LDS_64            R56, R112, (0x200 + 96), CTRL_WR(3, 2)

    S_IMMA_16832_S8     R16, R0, R8,  RZ, CTRL_WAIT(4, 6)
    S_IMMA_16832_S8     R20, R0, R10, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8     R24, R0, R12, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8     R28, R0, R14, RZ, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(8, 1)

    EMIT_IMMA64x128_ACC8 64, 16, R50, R51, 68, 20, R52, R53, R46, R47
    S_IMMA_16832_S8     R16, R4, R8,  RZ, CTRL_ALU(1)
    S_IMMA_16832_S8     R20, R4, R10, RZ, CTRL_ALU(1)
    EMIT_IMMA64x128_ACC8 72, 24, R54, R55, 76, 28, R56, R57, R46, R47
    S_IMMA_16832_S8     R24, R4, R12, RZ, CTRL_ALU(1)
    S_IMMA_16832_S8     R28, R4, R14, RZ, CTRL_ALU(1)

    EMIT_IMMA64x128_ACC8 80, 16, R50, R51, 84, 20, R52, R53, R48, R49
    EMIT_IMMA64x128_ACC8 88, 24, R54, R55, 92, 28, R56, R57, R48, R49

    S_BRA               .gmul_k_done, PRED_NP4, CTRL_ALU(5)

    ; Store prefetched next BK=64 into Write Stage, advance ptrs, flip stage, BAR.SYNC!
    S_STS_128           R104, 0,      R32, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128           R105, 0,      R36, CTRL_RD(5, 1)
    S_STS_128           R105, 0x1000, R40, CTRL_RD(5, 1)
    S_NOP               CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R45, R44, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R44, R44, CTRL_ALU(6), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R45, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x200, R45, CTRL_RD(5, 2), PRED_P3

    S_IMAD_WIDE_U32_I   R96,  R115, 64, R96,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R98,  R115, 64, R98,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R115, 64, R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R115, 4,  R102, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R102, R115, 8,  R102, CTRL_ALU(1), PRED_P3

    S_LOP3_I            R104, R104, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R105, R105, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R106, R106, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R107, R107, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R108, R108, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R109, R109, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R110, R110, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R111, R111, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R112, R112, 0x4000, LOP3_XOR, CTRL_ALU(6)

    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .gmul_k_lp, PRED_PT, CTRL_ALU(5)

.gmul_k_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; 2-PASS 16KB XOR-SWIZZLED SMEM EPILOGUE -> 128-BIT COALESCED STG.E.128!
    ; ========================================================================
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_R             R1, R120, CTRL_ALU(1)               ; local bm_idx
    S_S2R               R2, SR_CTAID_X, CTRL_WR(2, 1)       ; bn_idx
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)

    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)          ; warp (0..7)
    S_SHF_R_U32_I       R5, R4, 2, CTRL_ALU(1)              ; warp_m (0..1)
    S_LOP3_I            R6, R4, 3, LOP3_AND, CTRL_ALU(1)    ; warp_n (0..3)
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t (0..3)
    S_ISETP_U32_I       CMP_LT, P4, R6, 2, CTRL_ALU(1)      ; P4 = (warp_n < 2) (pass 0)
    S_LOP3_I            R6, R6, 1, LOP3_AND, CTRL_ALU(6)    ; sub_wn = warp_n & 1 (0..1)

    ; Precompute XOR-swizzled ep0..ep3 in R48..R51 (preserved across Pass 0 & Pass 1!)
    S_IMAD_I            R9,  R5, 32, R7, CTRL_ALU(1)        ; m0
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)             ; t * 2
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)             ; sw = t * 8
    S_IMAD_I            R10, R6, 32, R10, CTRL_ALU(1)       ; b0 = sub_wn*32 + t*2
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6) ; m0_swiz
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)
    S_IMAD_I            R48, R10, 256, R9, CTRL_ALU(6)      ; ep0
    S_LOP3_I            R49, R48, 32, LOP3_XOR, CTRL_ALU(1) ; ep1
    S_LOP3_I            R50, R48, 64, LOP3_XOR, CTRL_ALU(1) ; ep2
    S_LOP3_I            R51, R48, 96, LOP3_XOR, CTRL_ALU(2) ; ep3

    ; Load Y_va, state_va -> batch_B, M, add_res
    S_MOV_R             R12, R122, CTRL_ALU(1)              ; segment Y_va
    S_MOV_R             R13, R123, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)
    S_MOV_R             R16, R124, CTRL_ALU(1)              ; segment M
    S_MOV_C0            R17, 0x194, CTRL_ALU(6)             ; add_res
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 1)         ; batch_B (bar 4)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(2)     ; P5 = (add_res != 0)

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(6)  ; m4_idx (0..15)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4..60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)   ; m_glob (wait bar 1+2)
    S_SHL_I             R22, R2, 7, CTRL_ALU(6)             ; b_base = bn_idx * 128
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_WAIT(16, 6)  ; &Y[0, m_glob] (wait bar 4 = B!)

    ; --- PASS 0: warp_n in {0, 1} -> b_base + 0..63 ---
    S_BRA               .gmul_p0_sync, PRED_NP4, CTRL_ALU(5)
    EMIT_IMMA64x128_EP_STS
.gmul_p0_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    EMIT_IMMA64x128_EP_BLAST gmul_p0, 0
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- PASS 1: warp_n in {2, 3} -> b_base + 64..127 ---
    S_IADD3_I           R22, R22, 64, RZ, CTRL_ALU(4)       ; b_half_base = bn_idx*128 + 64
    S_BRA               .gmul_p1_sync, PRED_P4, CTRL_ALU(5)
    EMIT_IMMA64x128_EP_STS
.gmul_p1_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    EMIT_IMMA64x128_EP_BLAST gmul_p1, 64
    FINISH
%endif

%ifndef NO_P20_RMS_QUANT
; ============================================================================
; P20 k_rmsnorm_quant_q8_batch (-DNO_P20_RMS_QUANT drops it)
;   k_rmsnorm_256's dim = 2048 path (same FP32 sequence, same y) that also packs
;   y as k_quant_q8_batch does: per 32-wide block amax, scale amax / 127 and
;   bytes round(y * (127 * rcp(amax))) clamped to +-127, so the Q8_0 IMMA GEMMs
;   that read y skip their k_quant_q8_batch. Thread t holds y[4t..4t+3] and
;   y[1024+4t..], so 8 lanes cover a block (3 shuffles). The conversion is the
;   same F2I as k_quant_q8_batch's S_F2I_S32_RN, which encodes F2I.NTZ (nvdisasm
;   -b SM86 and SM120: truncation), on four write barriers. CTAs b >= B
;   (B at state + 16, as k_quant_q8_batch) zero their q8 and scale rows.
;   grid = (B rounded up to 128), block = 256, regs = 52, shmem = 0x400
;   c0[0x160] x_va, 0x168 w_va, 0x170 y_va ([B, 2048] f32), 0x178 dim (2048),
;   0x17c eps, 0x180 inv_dim, 0x188 q8_va [B_pad, 2048] s8,
;   0x190 sc_va [B_pad, 64] f32, 0x198 state_va (B at +16)
; P21 (P21_XF16): c0[0x1a0] x16_va, when nonzero, also gets y as [B, 2048] FP16 by
;   the F2FP the FP16X MoE and router kernels would apply to y (regs = 58).
; ============================================================================

; RQ_HALF y, qoff, scoff, amax, tmp, sc, r, prod, stg_bar
%macro RQ_HALF 9
    S_FMAX_ABS_R        %4, RZ, (%1)+0, CTRL_ALU(1)
    S_FMAX_ABS_R        %5, RZ, (%1)+1, CTRL_ALU(4)
    S_FMAX_ABS_R        %4, %4, (%1)+2, CTRL_ALU(1)
    S_FMAX_ABS_R        %5, %5, (%1)+3, CTRL_ALU(5)
    S_FMAX_R            %4, %4, %5, CTRL_ALU(5)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY     %5, %4, _d, CTRL_WR(0, 4)
        S_FMAX_R        %4, %4, %5, CTRL_WAIT(1, 5)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU              MUFU_RCP, %7, %4, CTRL_WR(2, 1)
    S_FMUL_I            %6, %4, F32_INV_127, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P2, %4, RZ, CTRL_YLD(13)
    S_FSEL_R            %7, %7, RZ, P2, CTRL_WAIT(4, 5)
    S_FMUL_I            %7, %7, F32_127, CTRL_ALU(5)
    S_FMUL_R            (%8)+0, (%1)+0, %7, CTRL_ALU(1)
    S_FMUL_R            (%8)+1, (%1)+1, %7, CTRL_ALU(1)
    S_FMUL_R            (%8)+2, (%1)+2, %7, CTRL_ALU(1)
    S_FMUL_R            (%8)+3, (%1)+3, %7, CTRL_ALU(5)
    S_F2I_S32_RN        (%8)+0, (%8)+0, CTRL_WR(0, 1)
    S_F2I_S32_RN        (%8)+1, (%8)+1, CTRL_WR(1, 1)
    S_F2I_S32_RN        (%8)+2, (%8)+2, CTRL_WR(2, 1)
    S_F2I_S32_RN        (%8)+3, (%8)+3, CTRL_WR(5, 1)
    S_IMIN_S32_I        (%8)+0, (%8)+0, 127, CTRL_WAIT(39, 1)
    S_IMIN_S32_I        (%8)+1, (%8)+1, 127, CTRL_ALU(1)
    S_IMIN_S32_I        (%8)+2, (%8)+2, 127, CTRL_ALU(1)
    S_IMIN_S32_I        (%8)+3, (%8)+3, 127, CTRL_ALU(2)
    S_IMAX_S32_I        (%8)+0, (%8)+0, -127, CTRL_ALU(1)
    S_IMAX_S32_I        (%8)+1, (%8)+1, -127, CTRL_ALU(1)
    S_IMAX_S32_I        (%8)+2, (%8)+2, -127, CTRL_ALU(1)
    S_IMAX_S32_I        (%8)+3, (%8)+3, -127, CTRL_ALU(5)
    S_PRMT_I            (%8)+0, (%8)+0, 0x0040, (%8)+1, CTRL_ALU(1)
    S_PRMT_I            (%8)+2, (%8)+2, 0x0040, (%8)+3, CTRL_ALU(5)
    S_PRMT_I            (%8)+0, (%8)+0, 0x5410, (%8)+2, CTRL_ALU(5)
    S_STG_E             R40, %2, (%8)+0, CTRL_RD(%9, 1)
    S_STG_E             R42, %3, %6, CTRL_RD(%9, 1), PRED_P1
%endmacro

KERNEL k_rmsnorm_quant_q8_batch
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; b
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; eps
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; inv_dim
    S_MOV_C0            R40, 0x188, CTRL_ALU(1)         ; q8_va
    S_MOV_C0            R41, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x190, CTRL_ALU(1)         ; sc_va
    S_MOV_C0            R43, 0x194, CTRL_ALU(1)
    S_MOV_C0            R38, 0x198, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R39, 0x19c, CTRL_ALU(4)
    S_LDG_E             R44, R38, 16, CTRL_WR(5, 1)     ; B
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(1)      ; ss

    ; Row bases: x, y + b * dim * 4; q8 + b * dim; sc + b * dim / 8 bytes
    S_IMAD_R            R14, R1, R10, RZ, CTRL_WAIT(3, 6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R14, 1, R40, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R14, 3, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(1)         ; elem = tid * 4
    S_SHF_R_U32_I       R14, R0, 3, CTRL_ALU(1)         ; block = tid / 8
    S_LOP3_I            R37, R0, 7, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R42, R47, 1, R42, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R37, 0, CTRL_ALU(1) ; P1 = block leader (stores the scale)
    S_IMAD_WIDE_U32_I   R40, R15, 1, R40, CTRL_ALU(6)   ; &q8[b, 4t]
    S_IMAD_WIDE_U32_I   R42, R14, 4, R42, CTRL_ALU(1)   ; &sc[b, t / 8]
%ifdef P21_XF16
    S_MOV_C0            R52, 0x1a0, CTRL_ALU(1)         ; x16_va
    S_MOV_C0            R53, 0x1a4, CTRL_ALU(6)
    S_LOP3_R            R48, R52, R53, LOP3_OR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R1, 4096, R52, CTRL_ALU(6) ; + b * 2048 FP16
    S_ISETP_U32_I       CMP_NE, P3, R48, 0, CTRL_ALU(1) ; P3 = write the FP16 copy
    S_IMAD_WIDE_U32_I   R52, R0, 8, R52, CTRL_ALU(6)    ; &x16[b, 4t]
%endif
    S_ISETP_U32_R       CMP_GE, P0, R1, R44, CTRL_WAIT_YLD(32, 13) ; padding row
    S_BRA               .rq_pad, PRED_P0, CTRL_ALU(5)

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

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; STS and the w loads read R13/R14/R34 (3.8)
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

    ; x0..7 (R16..23) and w0..7 (R24..31, bars 3 + 4) are loaded: wait bars 0 + 3 + 4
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
    S_STG_E_128         R36, 0,    R16, CTRL_RD(RB120(4), 1)
    S_STG_E_128         R36, 4096, R20, CTRL_RD(RB120(4), 6)
%ifdef P21_XF16
    S_F32_TO_F16_PACK   R54, R17, R16, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R55, R19, R18, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R56, R21, R20, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R57, R23, R22, CTRL_ALU(6)
    S_STG_E_64          R52, 0,    R54, CTRL_ALU(1), PRED_P3
    S_STG_E_64          R52, 2048, R56, CTRL_ALU(1), PRED_P3
%endif

    ; y0..3 -> blocks t / 8; y4..7 -> blocks 32 + t / 8 (the y stores keep reading
    ; R16..R23, which nothing below writes)
    RQ_HALF             16, 0, 0, R24, R25, R26, R27, 32, 3
    RQ_HALF             20, 1024, 128, R28, R29, R30, R31, 48, 3
    S_EXIT              PRED_PT, CTRL_ALU(5)

.rq_pad:
    S_STG_E             R40, 0, RZ, CTRL_ALU(1)
    S_STG_E             R40, 1024, RZ, CTRL_ALU(1)
    S_STG_E             R42, 0, RZ, CTRL_ALU(1), PRED_P1
    S_STG_E             R42, 128, RZ, CTRL_ALU(1), PRED_P1
    FINISH
%endif

%ifndef NO_P20_SHARED_GU
; ============================================================================
; P20 k_swiglu_quant_q8_batch: the dense pack's SM120 kernel (four Q8_0 blocks per
; trip), from build/swiglu_q8.inc. silu(gate) * up of a [B, Gate | Up] row packed as
; Q8_0 for the shared expert's down projection (-DNO_P20_SHARED_GU drops it).
; ============================================================================
global k_swiglu_quant_q8_batch
%define S_PAD_256
%include "swiglu_q8.inc"
%undef S_PAD_256
%endif

%ifndef NO_P20_ROUTER_F16
; ============================================================================
; P20 FP16 router weights (-DNO_P20_ROUTER_F16 drops both kernels)
; k_f32_to_f16: dst[i] = F2FP(src[i]) (round to nearest even), 8 per thread. At
;   load, router_f16_weights keeps an FP16 copy of each F32 ffn_gate_inp.weight.
;   grid = ceil(n / 2048), block = 256, regs = 32
;   c0[0x160] u64 dst_va, 0x168 u64 src_va, 0x170 u32 n (multiple of 8)
; k_gemm_f16w_hmma_sk: k_gemm_f32_hmma_sk reading that copy: 32 B of FP16 weights
;   per thread and stage stored as loaded, where the F32 kernel loads 64 B and
;   packs them with the same F2FP. Same HMMA operands, so the same Y bit for bit,
;   at half the weight bytes. Same ABI and launch; W_row_stride = 2 K.
; ============================================================================
KERNEL k_f32_to_f16
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(4)              ; n
    S_IMAD_I            R2, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R3, R2, 3, CTRL_ALU(5)              ; first element
    S_ISETP_U32_R       CMP_GE, P0, R3, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R10, R3, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R3, 2, R4, CTRL_ALU(5)
    S_LDG_E_128         R16, R10, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R20, R10, 16, CTRL_WR(1, 2)
    S_F32_TO_F16_PACK   R24, R17, R16, CTRL_WAIT(1, 1)
    S_F32_TO_F16_PACK   R25, R19, R18, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R26, R21, R20, CTRL_WAIT(2, 1)
    S_F32_TO_F16_PACK   R27, R23, R22, CTRL_ALU(5)
    S_STG_E_128         R12, 0, R24, CTRL_ALU(1)
    FINISH

%macro EMIT_PF_F16_W_STORE 0
    S_NOP               CTRL_WAIT(33, 1)                    ; wait bar 0 (W) + bar 5 (prev STS)
    S_STS_128           R100, 0, R48, CTRL_RD(5, 1)
    S_STS_128           R101, 0, R52, CTRL_RD(5, 2)
%endmacro

KERNEL k_gemm_f16w_hmma_sk
    EMIT_PF_GEMM_64x64_SETUP_SK 2, 0

    S_SHL_I             R20, R14, 5, CTRL_ALU(6)            ; half * 16 FP16
    S_IMAD_WIDE_U32_I   R106, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 5, CTRL_ALU(1)
    S_MOV_I             R110, 0, CTRL_ALU(6)

    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_F16_W_STORE
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.f16sk_lp:
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .f16sk_no_pf, PRED_NP4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R106, R112, 64, R106, CTRL_ALU(6)
    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.f16sk_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .f16sk_ep, PRED_NP4, CTRL_ALU(5)

    EMIT_PF_F16_W_STORE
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
    S_BRA               .f16sk_lp, PRED_PT, CTRL_ALU(5)

.f16sk_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE_SK f16sk

%ifndef NO_P21_ROUTER_F16X
; ============================================================================
; P21 k_gemm_f16wx_hmma_sk (-DNO_P21_ROUTER_F16X drops it): k_gemm_f16w_hmma_sk
;   with X = sx_norm_f16 [B, K] FP16 at c0[0x170] (k_rmsnorm_quant_q8_batch's F2FP
;   of the FP32 X the other kernel packs per stage). Each thread loads its 16 FP16
;   activations per stage with two LDG.128 and stores them as loaded: the same B
;   operand, so the same Y bit for bit, at half the X bytes and no F2FP.
;   Same ABI, launch and registers as k_gemm_f16w_hmma_sk.
; ============================================================================
%macro EMIT_PF_X16_LOAD 0
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 2), PRED_P0
%endmacro

%macro EMIT_PF_X16_STORE 0
    S_STS_128           R102, 0, R32, CTRL_RD_WAIT(5, 16, 1), PRED_P0
    S_STS_128           R103, 0, R36, CTRL_RD(5, 4), PRED_P0
%endmacro

KERNEL k_gemm_f16wx_hmma_sk
    EMIT_PF_GEMM_64x64_SETUP_SK 2, 0

    ; X pointer for FP16 rows: X_va + (b_row * K + half * 16 + k_off) * 2
    S_MOV_C0            R104, 0x170, CTRL_ALU(1)
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_IADD3_R           R21, R19, R18, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R104, R21, 2, R104, CTRL_ALU(1)

    S_SHL_I             R20, R14, 5, CTRL_ALU(6)            ; half * 16 FP16
    S_IMAD_WIDE_U32_I   R106, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 5, CTRL_ALU(1)
    S_MOV_I             R110, 0, CTRL_ALU(6)

    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    EMIT_PF_X16_LOAD

    EMIT_PF_F16_W_STORE
    EMIT_PF_X16_STORE

    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.f16x_lp:
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .f16x_no_pf, PRED_NP4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R106, R112, 64, R106, CTRL_ALU(6)
    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    EMIT_PF_X16_LOAD

.f16x_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .f16x_ep, PRED_NP4, CTRL_ALU(5)

    EMIT_PF_F16_W_STORE
    EMIT_PF_X16_STORE

    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R96,  R96,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R97,  R97,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R98,  R98,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R99,  R99,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .f16x_lp, PRED_PT, CTRL_ALU(5)

.f16x_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE_SK f16x
%endif
%endif

%ifndef NO_P20_BUCKET_DELTA
; ============================================================================
; P20 k_moe_scatter_add_t8 (-DNO_P20_BUCKET_DELTA drops it): k_moe_scatter_add for
;   topk = 8 with all eight 16-byte loads in flight instead of one per trip; the
;   sums keep rank order, sx + r0 + r1 + ... + r7, so the result is the same bit for
;   bit. Same ABI and launch (grid = (ceil(dim / 512), B), block = 128), regs = 64.
; ============================================================================
KERNEL k_moe_scatter_add_t8
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; b
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sx_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; moe_out_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; dim
    S_MOV_C0            R15, 0x178, CTRL_ALU(1)             ; overwrite_flag
    S_MOV_I             R10, 1, CTRL_ALU(4)

    S_IMAD_I            R11, R1, 128, R0, CTRL_WAIT(7, 6)   ; tid_glob
    S_SHL_I             R11, R11, 2, CTRL_ALU(5)            ; m
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R12, R2, R8, R11, CTRL_ALU(1)       ; b * dim + m
    S_SHL_I             R13, R2, 3, CTRL_ALU(4)             ; b * 8
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)         ; &sx[b, m]
    S_IMAD_R            R13, R13, R8, R11, CTRL_ALU(1)      ; b * 8 * dim + m
    S_SHL_I             R14, R8, 2, CTRL_ALU(1)             ; stride = dim * 4
    S_ISETP_U32_I       CMP_EQ, P2, R15, 0, CTRL_ALU(4)     ; add_res (guard 13 cycles on)
    S_IMAD_WIDE_U32_I   R40, R13, 4, R6, CTRL_ALU(4)        ; &moe_out[8 b, m]
    S_IMAD_WIDE_U32_R   R42, R10, R14, R40, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R44, R10, R14, R42, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R46, R10, R14, R44, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R48, R10, R14, R46, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R50, R10, R14, R48, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R52, R10, R14, R50, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R54, R10, R14, R52, CTRL_ALU(5)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)
    S_LDG_E_128         R16, R4,  0, CTRL_WR(0, 1), PRED_P2 ; sx[b, m..m+3] if add_res
    S_LDG_E_128         R20, R40, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R42, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R28, R44, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R36, R48, 0, CTRL_WR(2, 1)
    S_LDG_E_128         R56, R50, 0, CTRL_WR(2, 1)
    S_LDG_E_128         R60, R52, 0, CTRL_WR(2, 1)
    S_LDG_E_128         R12, R54, 0, CTRL_WR(3, 1)
    %assign _r 0
    %rep 8
        %if _r == 0
            %define _src 20
        %elif _r == 1
            %define _src 24
        %elif _r == 2
            %define _src 28
        %elif _r == 3
            %define _src 32
        %elif _r == 4
            %define _src 36
        %elif _r == 5
            %define _src 56
        %elif _r == 6
            %define _src 60
        %else
            %define _src 12
        %endif
        %if _r == 0
        S_FADD_R        R16, R16, _src, CTRL_WAIT(3, 1)
        %elif _r == 4
        S_FADD_R        R16, R16, _src, CTRL_WAIT(4, 1)
        %elif _r == 7
        S_FADD_R        R16, R16, _src, CTRL_WAIT(8, 1)
        %else
        S_FADD_R        R16, R16, _src, CTRL_ALU(1)
        %endif
        S_FADD_R        R17, R17, (_src + 1), CTRL_ALU(1)
        S_FADD_R        R18, R18, (_src + 2), CTRL_ALU(1)
        S_FADD_R        R19, R19, (_src + 3), CTRL_ALU(1)
        %undef _src
        %assign _r _r+1
    %endrep
    S_NOP               CTRL_ALU(4)
    S_STG_E_128         R4, 0, R16, CTRL_ALU(6)
    FINISH
%endif

%ifndef NO_P23_RMS_SWIGLU_Q8
; ============================================================================
; P23 k_rmsnorm_swiglu_heads_q8_batch (-DNO_P23_RMS_SWIGLU_Q8 drops it):
;   k_rmsnorm_swiglu_heads, then each warp packs its 32 outputs (one Q8_0 block)
;   with k_quant_q8_batch's instruction sequence, so ssm_out's IMMA GEMM skips the
;   quantizer and the snorm read-back. Rows b >= batch_B pack zeros, as the
;   quantizer pads them. Needs valuewidth % 32 == 0 (one block per warp).
;   grid = (hvalue, T, 1), block = 128, regs = 36, shmem = 0x400
;   c0[0x160..0x184] as k_rmsnorm_swiglu_heads (snorm is still written)
;   c0[0x188] u64 out_q8_va   [T, valuewidth] s8
;   c0[0x190] u64 out_sc_va   [T, valuewidth / 32] f32
;   c0[0x198] u64 state_va - 8 ([+16] = batch_B)
; ============================================================================
KERNEL k_rmsnorm_swiglu_heads_q8_batch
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
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)         ; eps
    S_MOV_C0            R28, 0x188, CTRL_ALU(1)         ; out_q8_va
    S_MOV_C0            R29, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R30, 0x190, CTRL_ALU(1)         ; out_sc_va
    S_MOV_C0            R31, 0x194, CTRL_ALU(1)
    S_MOV_C0            R32, 0x198, CTRL_ALU(1)         ; state_va - 8
    S_MOV_C0            R33, 0x19c, CTRL_ALU(4)

    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(7, 6) ; h*128 + tid
    S_IMAD_R            R14, R2, R12, R14, CTRL_ALU(6)    ; b*vw + h*128 + tid
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R0,  4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)

    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)       ; sout
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 1)       ; norm w
    S_LDG_E             R18, R8, 0, CTRL_WR(2, 1)       ; z
    S_LDG_E             R34, R32, 16, CTRL_WR(1, 1)     ; batch_B (bar 1 with w)

    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(1)         ; warp
    S_SHF_R_U32_I       R15, R14, 5, CTRL_ALU(1)        ; Q8_0 block b*vw/32 + h*4 + warp
    S_IMAD_WIDE_U32_I   R28, R14, 1, R28, CTRL_ALU(6)   ; &q8[b, h*128 + tid]
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R15, 4, R30, CTRL_ALU(1)   ; &sc[block]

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
    S_STS               R20, 0, R22, CTRL_RD(5, 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)                ; STS read R22 (3.7)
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

    ; out = sout * inv_rms * w * silu(z) (wait bar 1+4 = mask 18: w, batch_B, rsqrt)
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(18, 1)
    S_ISETP_U32_R       CMP_GE, P1, R2, R34, CTRL_ALU(3) ; P1 = padding row (b >= batch_B)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(6)
    S_STG_E             R10, 0, R16, CTRL_ALU(1)

    ; Q8_0: k_quant_q8_batch on this warp's 32 outputs (zeros on a padding row)
    S_FSEL_R            R35, RZ, R16, P1, CTRL_ALU(6)
    S_FMAX_ABS_R        R21, RZ, R35, CTRL_ALU(6)
    S_SHFL_BFLY         R26, R21, 16, CTRL_WR(0, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R26, R21, 8, CTRL_WR(0, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R26, R21, 4, CTRL_WR(0, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R26, R21, 2, CTRL_WR(0, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R26, R21, 1, CTRL_WR(0, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(1, 6)

    S_FMUL_I            R26, R21, F32_INV_127, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R27, R21, CTRL_WR(2, 4)
    S_FSETP_R           CMP_GT, P2, R21, RZ, CTRL_YLD(13)
    S_STG_E             R30, 0, R26, CTRL_RD(5, 4), PRED_P0
    S_FSEL_R            R27, R27, RZ, P2, CTRL_WAIT(4, 6)
    S_FMUL_I            R27, R27, F32_127, CTRL_ALU(6)
    S_FMUL_R            R20, R35, R27, CTRL_ALU(6)
    S_F2I_S32_RN        R20, R20, CTRL_WR(3, 4)
    S_IMIN_S32_I        R20, R20, 127, CTRL_WAIT(8, 6)
    S_IMAX_S32_I        R20, R20, -127, CTRL_ALU(6)
    S_STG_E_U8          R28, 0, R20, CTRL_RD(5, 4)
    FINISH
%endif

%ifndef NO_P23_ROUTER_NOSK
; ============================================================================
; P23 k_gemm_f16wx_hmma_router (-DNO_P23_ROUTER_NOSK drops it): the MoE router
;   (FP16 ffn_gate_inp copy x sx_norm_f16, M = 256, K = 2048) without split-K, and
;   the shared-expert gate row (F32 ffn_gate_inp_shexp x sx_norm) in the same launch.
;   Replaces k_gemm_f16wx_hmma_sk (+ sk_part round trip and arrival atomic) and the
;   k_gemv_f32_4w launch, with the same results bit for bit:
;   - CTAs bm < 8: a 32 x 32 tile of Y over all of K. Warp (wm, wn) = (warp >> 1,
;     warp & 1) runs the same HMMA.16816 fragments as the 64x64 split-K tile, in the
;     same K order, into accumulators that restart at +0 every k_slice; each slice's
;     sum is added to a total that starts at -0, so Y = ((P0 + P1) + P2) + P3 as the
;     split-K reduce adds the stored partials (k_slice = 512: split-K 4, 256: 8).
;     K moves in 256-wide stages through two 32 KiB shared buffers (32 rows x 512 B,
;     16-byte chunks XOR-swizzled by row & 7); each thread holds the next stage's 16
;     LDG.128 in R32..R95 while the warps run this stage's 16 k-steps.
;   - CTA bm = 8: k_gemv_f32_4w's arithmetic for each of the 32 tokens of the tile
;     (thread tid: elements tid*4 + 512 i + j, two FFMA chains, butterfly, then
;     (w0 + w1) + (w2 + w3) over the warps), four tokens per trip.
;   grid = (9, B / 32, 1), block = 128, regs = 128, shmem = 0x10000 (cfg 26)
;   Requires M = 256, K = 2048, B % 32 == 0.
;   c0[0x160] u64 Y_va    [B, 256] f32 (sroute)
;   c0[0x168] u64 W_va    [256, 2048] f16
;   c0[0x170] u64 X_va    [B, 2048] f16 (sx_norm_f16)
;   c0[0x178] u64 w1_va   [2048] f32 (ffn_gate_inp_shexp)
;   c0[0x180] u64 x1_va   [B, 2048] f32 (sx_norm)
;   c0[0x188] u64 y1_va   [B] f32 (ssroute)
;   c0[0x190] u32 k_slice (512 or 256)
; ============================================================================
%define RT_T  112                   ; R112..R119 totals (n8 tile 0: R112..115, 1: R116..119)
%define RT_A  120                   ; R120..R127 this slice's accumulators

; RT_LDG stage: the 16 LDG.128 of a 256-wide K stage (bar 2)
%macro RT_LDG 1
%assign _j 0
%rep 8
    S_LDG_E_128         (R32 + 4*_j), R8, ((%1)*512 + _j*16384), CTRL_WR(2, 1)
    S_LDG_E_128         (R64 + 4*_j), R10, ((%1)*512 + _j*16384), CTRL_WR(2, 1)
%assign _j _j + 1
%endrep
%endmacro

; RT_STS buf: store the staged stage to buffer buf (waits the LDGs, read bar 3)
%macro RT_STS 1
%assign _j 0
%rep 8
%if _j & 1
%define _sa R13
%else
%define _sa R12
%endif
%if _j == 0
    S_STS_128           _sa, ((%1)*0x8000 + _j*2048), (R32 + 4*_j), CTRL_RD_WAIT(3, 4, 1)
%else
    S_STS_128           _sa, ((%1)*0x8000 + _j*2048), (R32 + 4*_j), CTRL_RD(3, 1)
%endif
    S_STS_128           _sa, ((%1)*0x8000 + 0x4000 + _j*2048), (R64 + 4*_j), CTRL_RD(3, 1)
%undef _sa
%assign _j _j + 1
%endrep
%endmacro

; RT_LDSM buf, s: A and B fragments of k-step s (F0 = R96/R100 on bar 0 for even s,
; F1 = R104/R108 on bar 1 for odd s)
%macro RT_LDSM 2
%assign _v ((%2) & 3)
%assign _u ((%2) >> 2)
%if (%2) & 1
    S_LDSM_16_M88_4     R104, (R14 + _v), ((%1)*0x8000 + _u*128), CTRL_WR(1, 1)
    S_LDSM_16_M88_4     R108, (R18 + _v), ((%1)*0x8000 + _u*128), CTRL_WR(1, 2)
%else
    S_LDSM_16_M88_4     R96,  (R14 + _v), ((%1)*0x8000 + _u*128), CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R100, (R18 + _v), ((%1)*0x8000 + _u*128), CTRL_WR(0, 2)
%endif
%endmacro

; RT_STAGE st: the 16 k-steps of stage st from buffer st & 1. HMMAs on one
; accumulator stay 16 cycles apart.
%macro RT_STAGE 1
%assign _b ((%1) & 1)
%assign _s 0
%rep 16
%if _s < 15
    RT_LDSM             _b, (_s + 1)
%else
    S_NOP               CTRL_ALU(3)
%endif
%if _s & 1
    S_HMMA_16816_F32    RT_A, R104, R108, RT_A, CTRL_WAIT(2, 4)
    S_HMMA_16816_F32    (RT_A + 4), R104, R110, (RT_A + 4), CTRL_ALU(9)
%else
    S_HMMA_16816_F32    RT_A, R96, R100, RT_A, CTRL_WAIT(1, 4)
    S_HMMA_16816_F32    (RT_A + 4), R96, R102, (RT_A + 4), CTRL_ALU(9)
%endif
%assign _s _s + 1
%endrep
%endmacro

; RT_SLICE_END pred: total += slice, slice = +0 (>= 33 cycles after the last HMMA)
%macro RT_SLICE_END 1
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)
%assign _i 0
%rep 8
    S_FADD_R            (RT_T + _i), (RT_T + _i), (RT_A + _i), CTRL_ALU(1), %1
%assign _i _i + 1
%endrep
%assign _i 0
%rep 8
    S_MOV_I             (RT_A + _i), F32_ZERO, CTRL_ALU(1), %1
%assign _i _i + 1
%endrep
%endmacro

KERNEL k_gemm_f16wx_hmma_router
    S_CCTL_IVALL                                        ; L1 invalidate before X loads (3.6)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm (8: gate row)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; bn (32 tokens)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R24, 0x190, CTRL_ALU(1)             ; k_slice
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(15, 1)         ; warp
    S_ISETP_U32_I       CMP_EQ, P0, R1, 8, CTRL_ALU(1)      ; P0 = gate CTA
    S_ISETP_U32_I       CMP_EQ, P1, R24, 256, CTRL_YLD(13)  ; P1 = slice ends every stage
    S_BRA               .rt_gate, PRED_P0, CTRL_ALU(5)

    ; W and X rows for the stage loads: row j*4 + warp, 16-byte chunk = lane
    S_MOV_C0            R8,  0x168, CTRL_ALU(1)             ; W_va
    S_MOV_C0            R9,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; X_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_IMAD_I            R5, R1, 32, R4, CTRL_ALU(1)         ; m0 + warp
    S_IMAD_I            R6, R2, 32, R4, CTRL_ALU(1)         ; b0 + warp
    S_SHL_I             R7, R3, 4, CTRL_ALU(6)              ; lane * 16
    S_IMAD_I            R5, R5, 4096, R7, CTRL_ALU(1)
    S_IMAD_I            R6, R6, 4096, R7, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R5, 1, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R6, 1, R10, CTRL_ALU(6)
    RT_LDG              0

    ; STS: row*512 + ((lane ^ (row & 7)) << 4), row & 7 = warp (j even) or warp | 4
    S_LOP3_R            R12, R3, R4, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R12, R4, 512, R12, CTRL_ALU(6)
    S_LOP3_I            R13, R12, 64, LOP3_XOR, CTRL_ALU(1)

    ; LDSM A: row wm*16 + (lane & 15), chunk 2s + (lane >> 4), swizzle lane & 7
    S_SHF_R_U32_I       R5, R4, 1, CTRL_ALU(1)              ; wm
    S_LOP3_I            R6, R4, 1, LOP3_AND, CTRL_ALU(1)    ; wn
    S_LOP3_I            R7, R3, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R3, 4, CTRL_ALU(1)             ; lane >> 4
    S_LOP3_I            R26, R3, 7, LOP3_AND, CTRL_ALU(4)   ; lane & 7
    S_IMAD_I            R7, R5, 16, R7, CTRL_ALU(1)         ; row_a
    S_LOP3_R            R27, R25, R26, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R14, R7, 512, R27, CTRL_ALU(6)      ; s & 3 = 0
    S_LOP3_I            R15, R14, 32, LOP3_XOR, CTRL_ALU(1) ; 1
    S_LOP3_I            R16, R14, 64, LOP3_XOR, CTRL_ALU(1) ; 2
    S_LOP3_I            R17, R14, 96, LOP3_XOR, CTRL_ALU(1) ; 3
    ; LDSM B: token wn*16 + (lane >> 4)*8 + (lane & 7), chunk 2s + ((lane >> 3) & 1)
    S_SHF_R_U32_I       R28, R3, 3, CTRL_ALU(1)
    S_IMAD_I            R29, R25, 8, R26, CTRL_ALU(4)
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R29, R6, 16, R29, CTRL_ALU(5)       ; row_b
    S_LOP3_R            R28, R28, R26, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R28, R28, 4, CTRL_ALU(6)
    S_IMAD_I            R18, R29, 512, R28, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 0x4000, RZ, CTRL_ALU(6)
    S_LOP3_I            R19, R18, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R21, R18, 96, LOP3_XOR, CTRL_ALU(1)

%assign _i 0
%rep 8
    S_MOV_I             (RT_T + _i), 0x80000000, CTRL_ALU(1)
    S_MOV_I             (RT_A + _i), F32_ZERO, CTRL_ALU(1)
%assign _i _i + 1
%endrep

    RT_STS              0
    S_BAR_SYNC          CTRL_WAIT(8, 6)                     ; STS reads (bar 3)
    RT_LDG              1
    RT_LDSM             0, 0
%assign _st 0
%rep 8
    RT_STAGE            _st
%if _st & 1
    RT_SLICE_END        PRED_PT
%else
    RT_SLICE_END        PRED_P1
%endif
%if _st < 7
    RT_STS              ((_st + 1) & 1)
    S_BAR_SYNC          CTRL_WAIT(8, 6)
%if _st < 6
    RT_LDG              (_st + 2)
%endif
    RT_LDSM             ((_st + 1) & 1), 0
%endif
%assign _st _st + 1
%endrep

    ; Y[b, m]: m = bm*32 + wm*16 + (lane >> 2) (+8), b = bn*32 + wn*16 + 2 (lane & 3) (+1, +8)
    S_MOV_C0            R22, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R23, 0x164, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R3, 2, CTRL_ALU(1)              ; g
    S_LOP3_I            R6, R3, 3, LOP3_AND, CTRL_ALU(1)    ; t
    S_SHF_R_U32_I       R7, R4, 1, CTRL_ALU(1)              ; wm
    S_LOP3_I            R25, R4, 1, LOP3_AND, CTRL_ALU(4)   ; wn
    S_IMAD_I            R5, R7, 16, R5, CTRL_ALU(1)
    S_IMAD_I            R6, R25, 8, R6, CTRL_ALU(4)         ; wn*8 + t
    S_IMAD_I            R5, R1, 32, R5, CTRL_ALU(1)         ; m
    S_SHL_I             R6, R6, 1, CTRL_ALU(6)              ; wn*16 + 2t
    S_IMAD_I            R6, R2, 32, R6, CTRL_ALU(6)         ; b
    S_IMAD_I            R5, R6, 256, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R5, 4, R22, CTRL_ALU(6)
%assign _j 0
%rep 2
    S_STG_E             R22, (_j*8192),        (RT_T + 4*_j + 0), CTRL_ALU(1)
    S_STG_E             R22, (_j*8192 + 1024), (RT_T + 4*_j + 1), CTRL_ALU(1)
    S_STG_E             R22, (_j*8192 + 32),   (RT_T + 4*_j + 2), CTRL_ALU(1)
    S_STG_E             R22, (_j*8192 + 1056), (RT_T + 4*_j + 3), CTRL_ALU(1)
%assign _j _j + 1
%endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)

.rt_gate:
    ; k_gemv_f32_4w per token: thread tid holds w1[tid*4 + 512 i + j] in R32..R47
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; w1_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; x1_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_SHL_I             R6, R0, 4, CTRL_ALU(1)              ; tid * 16
    S_SHL_I             R7, R2, 5, CTRL_ALU(6)              ; b0
    S_IMAD_WIDE_U32_I   R8, R6, 1, R8, CTRL_ALU(1)
    S_IMAD_I            R12, R7, 8192, R6, CTRL_ALU(6)      ; b0 * K * 4 + tid * 16
    S_IMAD_WIDE_U32_I   R10, R12, 1, R10, CTRL_ALU(1)
    S_LOP3_I            R5, R3, 31, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R14, R4, 2, CTRL_ALU(1)             ; smem: token * 16 + warp * 4
    S_MOV_I             R13, 0, CTRL_ALU(1)
    S_MOV_I             R15, 1, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_EQ, P2, R5, 0, CTRL_ALU(1)      ; P2 = lane 0
%assign _i 0
%rep 4
    S_LDG_E_128         (R32 + 4*_i), R8, (_i*2048), CTRL_WR(2, 1)
%assign _i _i + 1
%endrep

.rt_g_lp:
    ; four tokens: X R48 + 16 tt + 4 i  (wait the previous trip's STS reads, bar 3)
%assign _t 0
%rep 4
%assign _i 0
%rep 4
%if _t == 0 && _i == 0
    S_LDG_E_128         R48, R10, 0, CTRL_WR_WAIT(2, 8, 1)
%else
    S_LDG_E_128         (R48 + 16*_t + 4*_i), R10, (_t*8192 + _i*2048), CTRL_WR(2, 1)
%endif
%assign _i _i + 1
%endrep
%assign _t _t + 1
%endrep
    ; R112 + 3 tt: chain 0 (elements 0, 2), R113 + 3 tt: chain 1 (1, 3), R114 + 3 tt: shuffle
%assign _i 0
%rep 4
%assign _jj 0
%rep 2
%assign _t 0
%rep 4
%if _i == 0 && _jj == 0
%define _c0 RZ
%define _c1 RZ
%else
%define _c0 (R112 + 3*_t)
%define _c1 (R113 + 3*_t)
%endif
%if _i == 0 && _jj == 0 && _t == 0
    S_FFMA_R            (R112 + 3*_t), (R32 + 4*_i + 2*_jj), (R48 + 16*_t + 4*_i + 2*_jj), _c0, CTRL_WAIT(4, 1)
%else
    S_FFMA_R            (R112 + 3*_t), (R32 + 4*_i + 2*_jj), (R48 + 16*_t + 4*_i + 2*_jj), _c0, CTRL_ALU(1)
%endif
%if _i == 3 && _jj == 1 && _t == 3
    S_FFMA_R            (R113 + 3*_t), (R32 + 4*_i + 2*_jj + 1), (R48 + 16*_t + 4*_i + 2*_jj + 1), _c1, CTRL_ALU(4)
%else
    S_FFMA_R            (R113 + 3*_t), (R32 + 4*_i + 2*_jj + 1), (R48 + 16*_t + 4*_i + 2*_jj + 1), _c1, CTRL_ALU(1)
%endif
%undef _c0
%undef _c1
%assign _t _t + 1
%endrep
%assign _jj _jj + 1
%endrep
%assign _i _i + 1
%endrep
%assign _t 0
%rep 4
%if _t == 3
    S_FADD_R            (R112 + 3*_t), (R112 + 3*_t), (R113 + 3*_t), CTRL_ALU(6)
%else
    S_FADD_R            (R112 + 3*_t), (R112 + 3*_t), (R113 + 3*_t), CTRL_ALU(1)
%endif
%assign _t _t + 1
%endrep
%assign _d 16
%rep 5
%assign _t 0
%rep 4
    S_SHFL_BFLY         (R114 + 3*_t), (R112 + 3*_t), _d, CTRL_WR(4, 1)
%assign _t _t + 1
%endrep
%assign _t 0
%rep 4
%if _t == 0
    S_FADD_R            (R112 + 3*_t), (R112 + 3*_t), (R114 + 3*_t), CTRL_WAIT(16, 1)
%elif _t == 3
    S_FADD_R            (R112 + 3*_t), (R112 + 3*_t), (R114 + 3*_t), CTRL_ALU(6)
%else
    S_FADD_R            (R112 + 3*_t), (R112 + 3*_t), (R114 + 3*_t), CTRL_ALU(1)
%endif
%assign _t _t + 1
%endrep
%assign _d (_d >> 1)
%endrep
%assign _t 0
%rep 4
    S_STS               R14, (_t*16), (R112 + 3*_t), CTRL_RD(3, 1), PRED_P2
%assign _t _t + 1
%endrep
    S_IADD3_I           R13, R13, 1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 32768, R10, CTRL_ALU(1)   ; next four tokens (loads waited)
    S_IADD3_I           R14, R14, 64, RZ, CTRL_WAIT(8, 4)   ; after the STS read R14 (bar 3)
    S_ISETP_U32_I       CMP_LT, P3, R13, 8, CTRL_YLD(13)
    S_BRA               .rt_g_lp, PRED_P3, CTRL_ALU(5)

    ; (w0 + w1) + (w2 + w3) per token, as k_gemv_f32_4w's thread 0
    S_BAR_SYNC          CTRL_WAIT(8, 6)                     ; STS reads (bar 3)
    S_ISETP_U32_I       CMP_NE, P4, R4, 0, CTRL_YLD(13)
    S_EXIT              PRED_P4, CTRL_ALU(5)
    S_SHL_I             R5, R0, 4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)              ; y1_va
    S_MOV_C0            R9, 0x18c, CTRL_ALU(1)
    S_LDS_128           R20, R5, 0, CTRL_WR(0, 1)
    S_IADD3_R           R6, R7, R0, RZ, CTRL_ALU(6)         ; b0 + tid
    S_IMAD_WIDE_U32_I   R8, R6, 4, R8, CTRL_ALU(2)
    S_FADD_R            R29, R20, R21, CTRL_WAIT(1, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)
    S_STG_E             R8, 0, R29, CTRL_ALU(6)
    FINISH
%endif

%ifndef NO_P23_FLASH_4W
; ============================================================================
; P23 k_flash256_half_4w (-DNO_P23_FLASH_4W drops it): k_flash256_half with four
;   warps per CTA, one 16-query tile each (64 queries), sharing every 16-key K tile
;   (16 x 256 FP16) and V panel (16 x 64 FP16) through shared memory: each tile is
;   loaded once per CTA instead of once per warp. The 128 threads load the next
;   tile (four K and one V LDG.128 each, barrier 5) while the warps run this one,
;   two buffers of 0x2800 bytes at 0 and 0x4000 (K rows 512 B with 16-byte chunks
;   XOR-swizzled by row & 7, then V rows of 128 B as k_flash256_half stores them).
;   A warp runs the tiles up to its own diagonal (causal), the CTA up to its last
;   valid warp's; a warp past B only helps load. Per warp the arithmetic is
;   k_flash256_half's (same Q, K and V fragments, same order), so the output is the
;   same bit for bit. Same ABI; B and position multiples of 16.
;   grid = (nhead, ceil(B / 64), 4), block = 128, regs = 224, shmem = 0x6800
; ============================================================================
KERNEL k_flash256_half_4w
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 R14, 0x168, CTRL_ALU(1)
    S_MOV_C0 R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R80, 0x170, CTRL_ALU(1)
    S_MOV_C0 R81, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x178, CTRL_ALU(1)
    S_MOV_C0 R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x180, CTRL_ALU(1)
    S_MOV_C0 R23, 0x184, CTRL_ALU(1)
    S_MOV_C0 R6, 0x1a4, CTRL_ALU(1)     ; qwidth
    S_MOV_C0 R7, 0x1a8, CTRL_ALU(1)     ; kvwidth
    S_MOV_C0 R39, 0x1ac, CTRL_ALU(1)    ; position before this batch
    S_MOV_C0 202, 0x1ac, CTRL_ALU(1)
    S_MOV_C0 200, 0x1a0, CTRL_ALU(1)   ; B
    S_MOV_C0 R9, 0x198, CTRL_ALU(4)     ; log2 GQA group size
    S_SHF_R_U32_I 192, R0, 5, CTRL_WAIT(15, 1) ; warp
    S_MOV_R 203, R0, CTRL_ALU(1)       ; tid
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(1)  ; lane
%ifdef PP_FLASH_ORDER
    ; Reverse grid Y so low CTA IDs sweep the longest causal prefixes first.
    S_IADD3_I R8, 200, -1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I R8, R8, 6, CTRL_ALU(6)       ; ceil(B / 64) - 1
    S_ISUB_R R2, R8, R2, CTRL_ALU(6)
%endif
    S_IMAD_I 201, R2, 64, RZ, CTRL_ALU(2)      ; CTA's first query
    S_IMAD_I R2, R2, 4, 192, CTRL_ALU(4)       ; this warp's 16-query tile
    S_SHF_R_U32_I R4, R0, 2, CTRL_ALU(1)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R5, R5, 1, CTRL_ALU(1)      ; pair column
    S_SHL_I R2, R2, 4, CTRL_ALU(1)      ; tile's first query
    S_SHL_I R3, R3, 6, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P6, R2, 200, CTRL_ALU(1) ; P6 = this warp has queries
    S_IADD3_R R39, R39, R2, RZ, CTRL_ALU(1)
    S_IADD3_R R8, R2, R4, RZ, CTRL_ALU(6)
    S_IMAD_R R8, R8, R6, RZ, CTRL_ALU(6)
    S_IMAD_I R8, R1, 256, R8, CTRL_ALU(6)
    S_IADD3_R R32, R8, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R32, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R12, R6, 32, R10, CTRL_ALU(1)
    S_IADD3_R R32, R32, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R32, 4, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R24, R6, 32, R22, CTRL_ALU(1)
    S_IADD3_R R32, R32, R8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R26, R32, 4, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28, R6, 64, R26, CTRL_ALU(1)
    S_MOV_R R8, R1, CTRL_ALU(6)
.kh4:
    S_ISETP_U32_I CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA .kh4_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R8, R8, 1, CTRL_ALU(1)
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(6)
    S_BRA .kh4, PRED_PT, CTRL_ALU(5)
.kh4_done:
    ; V loads: row tid >> 3 of the panel, 16-byte chunk tid & 7 (R16:R17)
    S_SHF_R_U32_I R32, 203, 3, CTRL_ALU(1)
    S_LOP3_I R33, 203, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R33, R33, 8, R3, CTRL_ALU(6)
    S_IMAD_I R33, R8, 256, R33, CTRL_ALU(6)
    S_IMAD_R R32, R32, R7, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R32, 2, R80, CTRL_ALU(1)
    ; K loads: rows warp + 4 j, 16-byte chunk lane (R80, R82, R84, R86)
    S_IMAD_I R33, R8, 256, RZ, CTRL_ALU(1)
    S_SHL_I R34, R0, 4, CTRL_ALU(4)
    S_IMAD_R R32, 192, R7, R33, CTRL_ALU(5)
    S_IMAD_I R32, R32, 2, R34, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R80, R32, 1, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R82, R7, 8, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R84, R7, 16, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R86, R7, 24, R80, CTRL_ALU(6)
    ; K and V of tile 0
    %assign _j 0
    %rep 4
        S_LDG_E_128 (204+4*_j), (80+2*_j), 0, CTRL_WR(5, 1)
        %assign _j _j+1
    %endrep
    S_LDG_E_128 220, R16, 0, CTRL_WR(5, 1)
    ; STS: K row*512 + ((lane ^ (row & 7)) << 4), V 0x2000 + tid*16
    S_LOP3_R 193, R0, 192, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I 193, 193, 4, CTRL_ALU(6)
    S_IMAD_I 193, 192, 512, 193, CTRL_ALU(6)
    S_LOP3_I 194, 193, 64, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I 195, 203, 4, CTRL_ALU(6)
    S_IADD3_I 195, 195, 0x2000, RZ, CTRL_ALU(1)
    ; LDSM K: key (lane >> 4)*8 + (lane & 7), chunk 2s + ((lane >> 3) & 1)
    S_SHF_R_U32_I R32, R0, 4, CTRL_ALU(1)
    S_LOP3_I R33, R0, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I R34, R0, 3, CTRL_ALU(4)
    S_IMAD_I R35, R32, 8, R33, CTRL_ALU(1)
    S_LOP3_I R34, R34, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R R34, R34, R33, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I R34, R34, 4, CTRL_ALU(6)
    S_IMAD_I 196, R35, 512, R34, CTRL_ALU(6)
    S_LOP3_I 197, 196, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I 198, 196, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I 199, 196, 96, LOP3_XOR, CTRL_ALU(1)
    ; LDSM.MT88 V: (lane & 15)*128 + (lane >> 4)*16, as k_flash256_half
    S_LOP3_I R32, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R32, 128, R31, CTRL_ALU(6)
    S_IADD3_I R31, R31, 0x2000, RZ, CTRL_ALU(1)
    ; last tile of the CTA: position + min(first query + 48, B - 16)
    S_IADD3_I 201, 201, 48, RZ, CTRL_ALU(1)
    S_IADD3_I R33, 200, -16, RZ, CTRL_ALU(6)
    S_IMIN_U32_R 201, 201, R33, CTRL_ALU(6)
    S_IADD3_R 202, 202, 201, RZ, CTRL_ALU(6)
    S_IADD3_I 201, R39, 1, RZ, CTRL_ALU(1)     ; tiles with key0 < 201 run in this warp
    S_MOV_I 201, 0, CTRL_ALU(1), PRED_NP6
    S_BRA .q4_done, PRED_NP6, CTRL_ALU(5)
    ; Each lane owns two adjacent channels of query g and query g+8.
    %assign _k 0
    %rep 16
        S_LDG_E_64 R64, R10, (_k*64), CTRL_WR(0, 1)
        S_LDG_E_64 R66, R12, (_k*64), CTRL_WR(1, 1)
        S_LDG_E_64 R68, R10, (_k*64+32), CTRL_WR(2, 1)
        S_LDG_E_64 R70, R12, (_k*64+32), CTRL_WR(3, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 1)
        S_F32_TO_F16_PACK (97+_k*4), R67, R66, CTRL_WAIT(2, 1)
        S_F32_TO_F16_PACK (98+_k*4), R69, R68, CTRL_WAIT(4, 1)
        S_F32_TO_F16_PACK (99+_k*4), R71, R70, CTRL_WAIT(8, 4)
        %assign _k _k+1
    %endrep
.q4_done:
    S_MOV_R R32, R4, CTRL_ALU(1)
    S_IADD3_I R33, R4, 8, RZ, CTRL_ALU(1)
    S_MOV_R R34, R5, CTRL_ALU(1)
    S_IADD3_I R35, R5, 1, RZ, CTRL_ALU(1)
    S_IADD3_I R36, R5, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R37, R5, 9, RZ, CTRL_ALU(1)
    S_MOV_I R38, 0, CTRL_ALU(1)
    S_MOV_I R40, 0xff800000, CTRL_ALU(1)
    S_MOV_I R41, 0xff800000, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    S_MOV_I R43, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    ; tile 0 to buffer 0, then load tile 1 if the CTA needs it
    %assign _j 0
    %rep 4
        %if _j & 1
        S_STS_128 194, (_j*2048), (204+4*_j), CTRL_RD_WAIT(4, (_j==0)*32, 1)
        %else
        S_STS_128 193, (_j*2048), (204+4*_j), CTRL_RD_WAIT(4, (_j==0)*32, 1)
        %endif
        %assign _j _j+1
    %endrep
    S_STS_128 195, 0, 220, CTRL_RD(4, 1)
    S_IADD3_I 203, R38, 16, RZ, CTRL_ALU(1)
    S_BAR_SYNC CTRL_WAIT(16, 6)
    S_ISETP_U32_R CMP_LE, P2, 203, 202, CTRL_ALU(1)
    %assign _j 0
    %rep 4
        S_IMAD_WIDE_U32_I (80+2*_j), R7, 32, (80+2*_j), CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    S_IMAD_WIDE_U32_I R16, R7, 32, R16, CTRL_ALU(4)
    S_NOP CTRL_ALU(4)
    %assign _j 0
    %rep 4
        S_LDG_E_128 (204+4*_j), (80+2*_j), 0, CTRL_WR(5, 1), PRED_P2
        %assign _j _j+1
    %endrep
    S_LDG_E_128 220, R16, 0, CTRL_WR(5, 1), PRED_P2
.tile4:
    S_ISETP_U32_R CMP_LT, P5, R38, 201, CTRL_YLD(13)
    S_BRA .t4_skip, PRED_NP5, CTRL_ALU(5)
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    ; S = Q K^T with the K fragments from shared memory (four k-steps per group)
    %assign _k 0
    %rep 4
        %assign _i 0
        %rep 4
            S_LDSM_16_M88_4 (64+4*_i), (196+((_k+_i)&3)), (((_k+_i)>>2)*128), CTRL_WR(_i, 1)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_HMMA_16816_F32 R48, (96+4*(_k+_i)), (64+4*_i), R48, CTRL_WAIT((1<<_i), 4)
            S_HMMA_16816_F32 R52, (96+4*(_k+_i)), (66+4*_i), R52, CTRL_ALU(4)
            %assign _i _i+1
        %endrep
        %assign _k _k+4
    %endrep
    S_ISETP_U32_R CMP_EQ, P4, R38, R39, CTRL_YLD(13)
    S_NOP CTRL_YLD(12)
    %assign _i 0
    %rep 8
        S_FMUL_I (48+_i), (48+_i), 0x3d800000, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_BRA .scores4, PRED_NP4, CTRL_ALU(5)
    %assign _i 0
    %rep 8
        S_ISETP_U32_R CMP_GT, P0, (34+(_i>>2)*2+(_i&1)), (32+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I (48+_i), 0xff800000, CTRL_ALU(1), PRED_P0
        %assign _i _i+1
    %endrep
.scores4:
    ; Softmax statistics are shared by the four lanes of each query row.
    %assign _r 0
    %rep 2
        S_FMAX_R R56, (48+2*_r), (49+2*_r), CTRL_ALU(1)
        S_FMAX_R R57, (52+2*_r), (53+2*_r), CTRL_ALU(6)
        S_FMAX_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FMAX_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FMAX_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FMAX_R R56, R56, (40+_r), CTRL_ALU(6)
        S_FSUB_R R57, (40+_r), R56, CTRL_ALU(1)
        S_MOV_R (40+_r), R56, CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FSUB_R _s, _s, R56, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FMUL_I R57, R57, F32_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R58, R57, CTRL_WR(4, 1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FMUL_I _s, _s, F32_LOG2E, CTRL_ALU(6)
            S_MUFU MUFU_EX2, _s, _s, CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 8
            S_FMUL_R (160+4*_j+2*_r), (160+4*_j+2*_r), R58, CTRL_WAIT((_j==0)*16, 1)
            S_FMUL_R (161+4*_j+2*_r), (161+4*_j+2*_r), R58, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FADD_R R56, (48+2*_r), (49+2*_r), CTRL_WAIT(3, 1)
        S_FADD_R R57, (52+2*_r), (53+2*_r), CTRL_WAIT(12, 6)
        S_FADD_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FADD_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FADD_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FFMA_R (42+_r), (42+_r), R58, R56, CTRL_ALU(6)
        %assign _r _r+1
    %endrep
    S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
    S_F32_TO_F16_PACK R57, R51, R50, CTRL_ALU(1)
    S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK R59, R55, R54, CTRL_ALU(6)
    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (64+4*_i), R31, (_i*32), CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMMA_16816_F32 (160+4*_i), R56, (64+2*_i), (160+4*_i), CTRL_WAIT(((_i&1)==0) << (_i/2), 4)
        %assign _i _i+1
    %endrep
.t4_skip:
    ; next tile: stage it into the other buffer, then load the one after it
    S_ISETP_U32_R CMP_EQ, P3, R38, 202, CTRL_YLD(13)
    S_BRA .t4_done, PRED_P3, CTRL_ALU(5)
    S_LOP3_I 193, 193, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I 194, 194, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I 195, 195, 0x4000, LOP3_XOR, CTRL_ALU(6)
    %assign _j 0
    %rep 4
        %if _j & 1
        S_STS_128 194, (_j*2048), (204+4*_j), CTRL_RD_WAIT(4, (_j==0)*32, 1)
        %else
        S_STS_128 193, (_j*2048), (204+4*_j), CTRL_RD_WAIT(4, (_j==0)*32, 1)
        %endif
        %assign _j _j+1
    %endrep
    S_STS_128 195, 0, 220, CTRL_RD(4, 1)
    S_IADD3_I R38, R38, 16, RZ, CTRL_ALU(1)
    %assign _j 0
    %rep 4
        S_LOP3_I (196+_j), (196+_j), 0x4000, LOP3_XOR, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    S_LOP3_I R31, R31, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I 203, R38, 16, RZ, CTRL_ALU(1)
    S_BAR_SYNC CTRL_WAIT(16, 6)                 ; STS reads (bar 4)
    S_ISETP_U32_R CMP_LE, P2, 203, 202, CTRL_ALU(1)
    %assign _j 0
    %rep 4
        S_IMAD_WIDE_U32_I (80+2*_j), R7, 32, (80+2*_j), CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    S_IMAD_WIDE_U32_I R16, R7, 32, R16, CTRL_ALU(4)
    S_NOP CTRL_ALU(4)
    %assign _j 0
    %rep 4
        S_LDG_E_128 (204+4*_j), (80+2*_j), 0, CTRL_WR(5, 1), PRED_P2
        %assign _j _j+1
    %endrep
    S_LDG_E_128 220, R16, 0, CTRL_WR(5, 1), PRED_P2
    S_BRA .tile4, PRED_PT, CTRL_ALU(5)
.t4_done:
    S_EXIT PRED_NP6, CTRL_ALU(5)
    ; The gate follows its query in the interleaved raw projection.
    S_NOP CTRL_YLD(12)
    S_NOP CTRL_YLD(12)
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 1)
    S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 1)
    S_NOP CTRL_WAIT(3, 1)
    %assign _i 0
    %rep 8
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 1)
        S_LDG_E_64 R66, R28, (1024+32*_i), CTRL_WR(3, 1)
        %assign _j 0
        %rep 4
            S_FMUL_I (64+_j), (64+_j), F32_NEG_LOG2E, CTRL_WAIT(((_j&1)==0) << (2+(_j/2)), 6)
            S_MUFU MUFU_EX2, (68+_j), (64+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FADD_I (68+_j), (68+_j), F32_ONE, CTRL_WAIT(1<<_j, 6)
            S_MUFU MUFU_RCP, (68+_j), (68+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FMUL_R (68+_j), (68+_j), (42+(_j/2)), CTRL_WAIT(1<<_j, 4)
            S_FMUL_R (68+_j), (68+_j), (160+_i*4+_j), CTRL_ALU(6)
            %assign _j _j+1
        %endrep
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 1)
        S_STG_E_64 R24, (_i*32), R70, CTRL_RD(5, 1)
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
    FINISH
%endif

