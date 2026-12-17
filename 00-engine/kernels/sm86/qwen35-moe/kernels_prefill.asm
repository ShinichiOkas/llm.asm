; ============================================================================
; kernels_prefill.asm - Hand-Assembled Ampere SM86 (GA102) Tensor Core
;                       HMMA.16816.F32.F16 Prefill GEMMs & Grouped MoE Kernels
;                       for Qwen3.5-35B-A3B and Qwen3.5-0.8B
;
; Included directly into kernels.asm before sass_end.
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM86 machine code.
;
; Tile Architecture (all HMMA GEMMs):
;   - Tile: BM = 64, BN = 64, BK = 32
;   - CTA:  128 threads = 4 warps (2x2 warp grid, 32 FP32 accs/warp in R64..R95)
;   - SMEM: 16 KB (0x4000) 2-stage XOR-swizzled double-buffered FP16 tiles
;           (smem_cfg = 17 -> 64 KB SMEM/SM -> 4 CTAs/SM @ 128 regs -> 16 warps/SM)
;   - Epilogue: 16 KB XOR-swizzled bank-conflict-free SMEM transpose + 128-bit
;               coalesced global store with optional sigmoid-scale and add_res.
; ============================================================================

; ============================================================================
; SHARED MACRO: EMIT_PF_HMMA_64x64_BK32_DB
; Double-buffered LDSM (R0..R15 for k0, R16..R31 for k1) + 16x HMMA.16816.F32
; into R64..R95. Reads SMEM offsets from R96..R99. Uses barriers 2 and 3.
; ============================================================================
%macro EMIT_PF_HMMA_64x64_BK32_DB 0-1 0
    S_LDSM_16_M88_4     R0,  R96, (%1 + 0x000), CTRL_WR(2, 1)      ; A0_k0
    S_LDSM_16_M88_4     R4,  R96, (%1 + 0x400), CTRL_WR(2, 1)      ; A1_k0
    S_LDSM_16_M88_4     R8,  R98, (%1 + 0x000), CTRL_WR(2, 1)      ; B01_k0
    S_LDSM_16_M88_4     R12, R98, (%1 + 0x400), CTRL_WR(2, 1)      ; B23_k0

    S_LDSM_16_M88_4     R16, R97, (%1 + 0x000), CTRL_WR(3, 1)      ; A0_k1
    S_LDSM_16_M88_4     R20, R97, (%1 + 0x400), CTRL_WR(3, 1)      ; A1_k1
    S_LDSM_16_M88_4     R24, R99, (%1 + 0x000), CTRL_WR(3, 1)      ; B01_k1
    S_LDSM_16_M88_4     R28, R99, (%1 + 0x400), CTRL_WR(3, 2)      ; B23_k1

    S_HMMA_16816_F32    R64, R0,  R8,  R64, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R68, R0,  R10, R68, CTRL_ALU(4)
    S_HMMA_16816_F32    R72, R0,  R12, R72, CTRL_ALU(4)
    S_HMMA_16816_F32    R76, R0,  R14, R76, CTRL_ALU(4)
    S_HMMA_16816_F32    R80, R4,  R8,  R80, CTRL_ALU(4)
    S_HMMA_16816_F32    R84, R4,  R10, R84, CTRL_ALU(4)
    S_HMMA_16816_F32    R88, R4,  R12, R88, CTRL_ALU(4)
    S_HMMA_16816_F32    R92, R4,  R14, R92, CTRL_ALU(4)

    S_HMMA_16816_F32    R64, R16, R24, R64, CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    R68, R16, R26, R68, CTRL_ALU(4)
    S_HMMA_16816_F32    R72, R16, R28, R72, CTRL_ALU(4)
    S_HMMA_16816_F32    R76, R16, R30, R76, CTRL_ALU(4)
    S_HMMA_16816_F32    R80, R20, R24, R80, CTRL_ALU(4)
    S_HMMA_16816_F32    R84, R20, R26, R84, CTRL_ALU(4)
    S_HMMA_16816_F32    R88, R20, R28, R88, CTRL_ALU(4)
    S_HMMA_16816_F32    R92, R20, R30, R92, CTRL_ALU(4)
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_PF_PACK_STORE_X16
; Packs valid FP32 activations in R32..R47 -> 8 FP16x2 in R0..R7
; and stores to the selected smem_B [R102]/[R103] via 2x STS.128 (rd_bar=5).
; Parameter %1 = X load wait mask (e.g., 16 for bar 4).
; ============================================================================
%macro EMIT_PF_PACK_STORE_X16 1-2 0
    S_NOP               CTRL_WAIT((%1) | 32, 1)
    S_F32_TO_F16_PACK   R0, R33, R32, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R1, R35, R34, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R2, R37, R36, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R3, R39, R38, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R4, R41, R40, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R5, R43, R42, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R6, R45, R44, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R7, R47, R46, CTRL_ALU(6), PRED_P0
    S_STS_128           R102, %2, R0, CTRL_RD(5, 1), PRED_P0
    S_STS_128           R103, %2, R4, CTRL_RD(5, 4), PRED_P0
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_PF_SMEM_SWIZZLE_OFFSETS
; Given R0=tid, R3=lane, R13=row_ld(0..63), R14=half(0..1):
; Sets Stage 0 XOR-swizzled offsets R96..R99 (LDSM) and R100..R103 (STS.128).
; Clobbers R20..R28.
; ============================================================================
%macro EMIT_PF_SMEM_SWIZZLE_OFFSETS 0
    S_SHF_R_U32_I       R20, R13, 1, CTRL_ALU(1)
    S_SHL_I             R21, R14, 1, CTRL_ALU(6)            ; half * 2
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)  ; sw_r
    S_LOP3_R            R20, R21, R20, LOP3_XOR, CTRL_ALU(6); c0_swiz
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)            ; c0_swiz * 16
    S_IMAD_I            R100, R13, 64, R20, CTRL_ALU(6)     ; s_st_a0
    S_LOP3_I            R101, R100, 16, LOP3_XOR, CTRL_ALU(1) ; s_st_a1
    S_IADD3_I           R102, R100, 0x1000, RZ, CTRL_ALU(6) ; s_st_b0
    S_IADD3_I           R103, R101, 0x1000, RZ, CTRL_ALU(2) ; s_st_b1

    S_SHF_R_U32_I       R22, R0, 5, CTRL_ALU(6)             ; warp (0..3)
    S_SHF_R_U32_I       R23, R22, 1, CTRL_ALU(1)            ; warp_m (0..1)
    S_LOP3_I            R24, R22, 1, LOP3_AND, CTRL_ALU(6)  ; warp_n (0..1)

    S_LOP3_I            R25, R3, 15, LOP3_AND, CTRL_ALU(1)  ; r_a
    S_SHF_R_U32_I       R26, R3, 4, CTRL_ALU(6)             ; h_a
    S_SHF_R_U32_I       R27, R25, 1, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R27, R26, R27, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R27, R25, 64, R27, CTRL_ALU(6)
    S_IMAD_I            R96, R23, 0x800, R27, CTRL_ALU(6)   ; s_ldsm_a_k0
    S_LOP3_I            R97, R96, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_a_k1

    S_LOP3_I            R25, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R25, R26, 8, R25, CTRL_ALU(1)       ; r_b
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(6)  ; h_b
    S_SHF_R_U32_I       R27, R25, 1, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R27, R28, R27, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R27, R25, 64, R27, CTRL_ALU(6)
    S_IMAD_I            R98, R24, 0x800, R27, CTRL_ALU(6)
    S_IADD3_I           R98, R98, 0x1000, RZ, CTRL_ALU(6)   ; s_ldsm_b_k0
    S_LOP3_I            R99, R98, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_b_k1
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_PF_GEMM_64x64_SETUP
; Dense HMMA setup (c0 ABI):
;   c0[0x160] u64 Y_va, c0[0x168] u64 W_va, c0[0x170] u64 X_va, c0[0x178] u64 scale_va
;   c0[0x180] u32 M,    c0[0x184] u32 K,    c0[0x188] u32 W_row_stride
;   c0[0x18c] u32 flags (bit0=add_res, bit1=mul_sigmoid), c0[0x190] u32 B
; Outputs:
;   R64..R95 = 0, P0 = (b_row < B), R96..R103 = SMEM offsets,
;   R104:R105 = g_x_ptr, R106:R107 = g_blk_ptr, R112 = 1,
;   R14 = half (0..1), R15 = K, R16 = W_row_stride.
; ============================================================================
%macro EMIT_PF_GEMM_64x64_SETUP 0
%ifdef SASS_SM120
    S_CCTL_IVALL                                        ; SM120: L1 invalidate before X loads (PORTING_SM120 3.6)
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm_idx
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; bn_idx
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)

    %assign _acc_i 64
    %rep 32
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep

    S_MOV_C0            R6,  0x190, CTRL_ALU(1)             ; B
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; W_row_stride
    S_MOV_I             R112, 1, CTRL_ALU(4)

    S_SHF_R_U32_I       R13, R0, 1, CTRL_WAIT(15, 1)        ; row_ld (0..63)
    S_LOP3_I            R14, R0, 1, LOP3_AND, CTRL_ALU(6)   ; half   (0..1)

    S_IMAD_I            R17, R1, 64, R13, CTRL_ALU(1)       ; m_row
    S_IMAD_I            R18, R2, 64, R13, CTRL_ALU(6)       ; b_row
    S_ISETP_U32_R       CMP_LT, P0, R18, R6, CTRL_YLD(13)   ; P0 = (b_row < B)

    S_MOV_C0            R106, 0x168, CTRL_ALU(1)
    S_MOV_C0            R107, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R106, R17, R16, R106, CTRL_ALU(2)   ; g_blk_ptr

    S_MOV_C0            R104, 0x170, CTRL_ALU(1)
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_SHL_I             R19,  R14, 4, CTRL_ALU(6)           ; half * 16
    S_IMAD_R            R19,  R18, R15, R19, CTRL_ALU(6)    ; b_row*K + half*16
    S_IMAD_WIDE_U32_I   R104, R19, 4, R104, CTRL_ALU(2)     ; g_x_ptr

    EMIT_PF_SMEM_SWIZZLE_OFFSETS
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_PF_TRANSPOSE_TO_SMEM
; Drains final HMMA (>=24c), syncs CTA, and writes R64..R95 into smem_ep[64,64]
; with bank-conflict-free XOR swizzle. Clobbers R0..R15. Leaves R1=ctaid_x, R2=ctaid_y.
; ============================================================================
%macro EMIT_PF_TRANSPOSE_TO_SMEM 0-1 0
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)                        ; >=24c after final HMMA
    S_BAR_SYNC          CTRL_ALU(6)

    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)

%if %1
    S_LOP3_I R18, R0, 128, LOP3_AND, CTRL_WAIT(1, 6)
    S_LOP3_I R0, R0, 127, LOP3_AND, CTRL_ALU(1)
    S_SHL_I R18, R18, 7, CTRL_ALU(6)
%endif
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)
    S_SHF_R_U32_I       R5, R4, 1, CTRL_ALU(1)              ; warp_m
    S_LOP3_I            R6, R4, 1, LOP3_AND, CTRL_ALU(1)    ; warp_n
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t (0..3)

    S_IMAD_I            R9,  R5, 32, R7, CTRL_ALU(1)        ; m0
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)             ; t * 2
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)             ; sw = t * 8
    S_IMAD_I            R10, R6, 32, R10, CTRL_ALU(1)       ; b0
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6) ; m0_swiz
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)
    S_IMAD_I            R12, R10, 256, R9, CTRL_ALU(6)      ; ep0
%if %1
    S_IADD3_R R12, R12, R18, RZ, CTRL_ALU(6)
%endif
    S_LOP3_I            R13, R12, 32, LOP3_XOR, CTRL_ALU(1) ; ep1
    S_LOP3_I            R14, R12, 64, LOP3_XOR, CTRL_ALU(1) ; ep2
    S_LOP3_I            R15, R12, 96, LOP3_XOR, CTRL_ALU(6) ; ep3

    S_STS               R12, 0,    R64, CTRL_RD(RB120(4), 1)
    S_STS               R12, 256,  R65, CTRL_RD(RB120(4), 1)
    S_STS               R13, 0,    R66, CTRL_RD(RB120(4), 1)
    S_STS               R13, 256,  R67, CTRL_RD(RB120(4), 1)
    S_STS               R12, 2048, R68, CTRL_RD(RB120(4), 1)
    S_STS               R12, 2304, R69, CTRL_RD(RB120(4), 1)
    S_STS               R13, 2048, R70, CTRL_RD(RB120(4), 1)
    S_STS               R13, 2304, R71, CTRL_RD(RB120(4), 1)
    S_STS               R12, 4096, R72, CTRL_RD(RB120(4), 1)
    S_STS               R12, 4352, R73, CTRL_RD(RB120(4), 1)
    S_STS               R13, 4096, R74, CTRL_RD(RB120(4), 1)
    S_STS               R13, 4352, R75, CTRL_RD(RB120(4), 1)
    S_STS               R12, 6144, R76, CTRL_RD(RB120(4), 1)
    S_STS               R12, 6400, R77, CTRL_RD(RB120(4), 1)
    S_STS               R13, 6144, R78, CTRL_RD(RB120(4), 1)
    S_STS               R13, 6400, R79, CTRL_RD(RB120(4), 1)

    S_STS               R14, 0,    R80, CTRL_RD(RB120(4), 1)
    S_STS               R14, 256,  R81, CTRL_RD(RB120(4), 1)
    S_STS               R15, 0,    R82, CTRL_RD(RB120(4), 1)
    S_STS               R15, 256,  R83, CTRL_RD(RB120(4), 1)
    S_STS               R14, 2048, R84, CTRL_RD(RB120(4), 1)
    S_STS               R14, 2304, R85, CTRL_RD(RB120(4), 1)
    S_STS               R15, 2048, R86, CTRL_RD(RB120(4), 1)
    S_STS               R15, 2304, R87, CTRL_RD(RB120(4), 1)
    S_STS               R14, 4096, R88, CTRL_RD(RB120(4), 1)
    S_STS               R14, 4352, R89, CTRL_RD(RB120(4), 1)
    S_STS               R15, 4096, R90, CTRL_RD(RB120(4), 1)
    S_STS               R15, 4352, R91, CTRL_RD(RB120(4), 1)
    S_STS               R14, 6144, R92, CTRL_RD(RB120(4), 1)
    S_STS               R14, 6400, R93, CTRL_RD(RB120(4), 1)
    S_STS               R15, 6144, R94, CTRL_RD(RB120(4), 1)
    S_STS               R15, 6400, R95, CTRL_RD(RB120(4), 6)
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)   ; SM120: STS read R12..R15 / R64..R95 (3.7)
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_PF_GEMM_64x64_EPILOGUE
; Dense GEMM epilogue with optional flags:
;   bit 0 = add_res (Y += acc)
;   bit 1 = mul_sigmoid (acc *= sigmoid(scale_va[b_glob]))
; Parameter %1 = unique label prefix.
; ============================================================================
%macro EMIT_PF_GEMM_64x64_EPILOGUE 1
    EMIT_PF_TRANSPOSE_TO_SMEM

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; scale_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; flags
    S_MOV_C0            R18, 0x190, CTRL_ALU(6)             ; B

    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(1)  ; add_res bit
    S_LOP3_I            R27, R17, 2, LOP3_AND, CTRL_ALU(6)  ; mul_sigmoid bit
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)     ; P5 = add_res
    S_ISETP_U32_I       CMP_NE, P4, R27, 0, CTRL_YLD(13)    ; P4 = mul_sigmoid

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)  ; m4_idx (0..15)
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; b_loc  (0..7)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4,..,60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)   ; m_glob (wait bar 1+2)
    S_SHL_I             R22, R2, 6, CTRL_ALU(6)             ; b_base
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)       ; &Y[0, m_glob]
    S_MOV_I             R25, 0, CTRL_ALU(6)                 ; iter = 0..7

.%1_ep_lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)      ; b_glob = b_base + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)
    S_BRA               .%1_ep_done, PRED_NP0, CTRL_ALU(5)

    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)

    ; Wait prev STG.128 rd_bar 2 (mask=4) before overwriting R32..35 / R28:R29
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[b_glob, m_glob]

    S_BRA               .%1_ep_chk_add, PRED_NP4, CTRL_ALU(5)
    ; Multiply R32..R35 by sigmoid(scale_va[b_glob])
    S_IMAD_WIDE_U32_I   R42, R26, 4, R14, CTRL_ALU(6)
    S_LDG_E             R40, R42, 0, CTRL_WR(3, 4)
    S_FMUL_I            R40, R40, F32_NEG_LOG2E, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_EX2, R40, R40, CTRL_WR(3, 4)
    S_FADD_I            R40, R40, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R40, R40, CTRL_WR(3, 4)
    S_FMUL_R            R32, R32, R40, CTRL_WAIT(9, 1)      ; wait bar 0 + bar 3
    S_FMUL_R            R33, R33, R40, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R40, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R40, CTRL_ALU(4)

.%1_ep_chk_add:
    S_BRA               .%1_ep_store, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R36, R28, 0, CTRL_WR(1, 4)
    S_FADD_R            R32, R32, R36, CTRL_WAIT(3, 1)      ; wait bar 0 + bar 1
    S_FADD_R            R33, R33, R37, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(1)
    S_FADD_R            R35, R35, R39, CTRL_ALU(4)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)
    S_BRA               .%1_ep_next, PRED_PT, CTRL_ALU(5)

.%1_ep_store:
    S_STG_E_128         R28, 0, R32, CTRL_RD_WAIT(2, 1, 4)

.%1_ep_next:
    S_IADD3_I           R20, R20, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 8, CTRL_YLD(13)
    S_BRA               .%1_ep_lp, PRED_P1, CTRL_ALU(5)

.%1_ep_done:
    FINISH
%endmacro

; ============================================================================
; Q8_0 PREFILL HELPER MACROS (4-Step 8B-Aligned LDG.E.64 + Zero-I2FP + Zero-P2!)
; Assumes K % 128 == 0 and W_va % 8 == 0 (=> row_stride % 8 == 0, every row starts
; 8-byte aligned!). P1 = (half == 1) is persistent across the K-loop.
; Avg ONLY 3.0 weight LDGs per 32 K-cols (down from 10!), 0 OOB, 0 PRMT on odd steps!
; ============================================================================
%macro EMIT_PF_Q8_LOAD_STEP 1
%if (%1) == 0
    ; R106 % 8 == 0, R108 % 8 == 0: 2x LDG.E.64 + 0.5x LDG.E.U16 -> (R48,R49,R50,R51)
    S_LDG_E_64          R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_64          R50, R108, 8,  CTRL_WR(0, 1)
    S_LDG_E_U16         R52, R106, 32, CTRL_WR(0, 1), PRED_P1
%elif (%1) == 1
    ; R106 % 8 == 2, R108+2 % 4 == 0, R108+6 % 8 == 0 -> (R48,R50,R51,R49)
    S_LDG_E             R48, R108, 2,  CTRL_WR(0, 1)
    S_LDG_E_64          R50, R108, 6,  CTRL_WR(0, 1)
    S_LDG_E             R49, R108, 14, CTRL_WR(0, 1)
    S_LDG_E_U16         R52, R106, 0,  CTRL_WR(0, 1), PRED_NP1
%elif (%1) == 2
    ; R106 % 8 == 4, R108+4 % 8 == 0 -> (R48,R50,R51,R49)
    S_LDG_E             R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_64          R50, R108, 4,  CTRL_WR(0, 1)
    S_LDG_E             R49, R108, 12, CTRL_WR(0, 1)
    S_LDG_E_U16         R52, R106, 32, CTRL_WR(0, 1), PRED_P1
%else
    ; R106 % 8 == 6, R108+2 % 8 == 0, R108+10 % 8 == 0 -> (R48,R49,R50,R51)
    S_LDG_E_64          R48, R108, 2,  CTRL_WR(0, 1)
    S_LDG_E_64          R50, R108, 10, CTRL_WR(0, 1)
    S_LDG_E_U16         R52, R106, 0,  CTRL_WR(0, 1), PRED_NP1
%endif
%endmacro

%macro EMIT_PF_Q8_DEQ_TAIL 4
    ; Bias signed int8 -> u8 (s8 + 128) via XOR 0x80808080
    S_LOP3_R            %1, %1, R114, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            %2, %2, R114, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            %3, %3, R114, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            %4, %4, R114, LOP3_XOR, CTRL_ALU(6)

    ; Unpack 16 biased u8 -> 8 halfword pairs R0..R7
    S_PRMT_I            R0, %1, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R1, %1, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R2, %2, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R3, %2, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R4, %3, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, %3, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R6, %4, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, %4, 0x4342, RZ, CTRL_ALU(1)

    ; Zero-I2FP Magic-Float FP16x2: (u8 | 0x64006400) + (-1152.0h2) = f16x2(s8)
    S_LOP3_R            R0, R0, R115, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R1, R1, R115, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R2, R2, R115, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R3, R3, R115, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R4, R4, R115, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R5, R5, R115, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R6, R6, R115, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R7, R7, R115, LOP3_OR, CTRL_ALU(1)

    S_HADD2_R           R0, R0, R116, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R116, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R116, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R116, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R116, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R116, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R116, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R116, CTRL_ALU(1)

    S_HMUL2_R           R0, R0, R14, CTRL_ALU(1)
    S_HMUL2_R           R1, R1, R14, CTRL_ALU(1)
    S_HMUL2_R           R2, R2, R14, CTRL_ALU(1)
    S_HMUL2_R           R3, R3, R14, CTRL_ALU(1)
    S_HMUL2_R           R4, R4, R14, CTRL_ALU(1)
    S_HMUL2_R           R5, R5, R14, CTRL_ALU(1)
    S_HMUL2_R           R6, R6, R14, CTRL_ALU(1)
    S_HMUL2_R           R7, R7, R14, CTRL_ALU(6)

    S_STS_128           R100, 0, R0, CTRL_RD(5, 1)
    S_STS_128           R101, 0, R4, CTRL_RD(5, 4)
%endmacro

%macro EMIT_PF_Q8_DEQ_EVEN 4
    S_SHFL_BFLY         R53, %1, 1, CTRL_WR_WAIT(1, 33, 4)  ; wait bar 0 (Q8) + bar 5 (STS)
    S_SEL_R             R54, R53, %1, P1, CTRL_WAIT(2, 1)   ; d_f16 in [15:0]
    S_SEL_R             R55, R52, R53, P1, CTRL_ALU(6)      ; tail u16
    S_PRMT_I            R14, R54, 0x1010, RZ, CTRL_ALU(1)   ; d_h2 = {d_f16, d_f16}
    S_PRMT_I            %1, %1, 0x5432, %2, CTRL_ALU(1)
    S_PRMT_I            %2, %2, 0x5432, %3, CTRL_ALU(1)
    S_PRMT_I            %3, %3, 0x5432, %4, CTRL_ALU(1)
    S_PRMT_I            %4, %4, 0x5432, R55, CTRL_ALU(6)
    EMIT_PF_Q8_DEQ_TAIL %1, %2, %3, %4
%endmacro

%macro EMIT_PF_Q8_DEQ_ODD 4
    S_SHFL_BFLY         R53, R52, 1, CTRL_WR_WAIT(1, 33, 4) ; wait bar 0 (Q8) + bar 5 (STS)
    S_SEL_R             R54, R53, R52, P1, CTRL_WAIT(2, 6)  ; d_f16 in [15:0]
    S_PRMT_I            R14, R54, 0x1010, RZ, CTRL_ALU(1)   ; d_h2 = {d_f16, d_f16}
    EMIT_PF_Q8_DEQ_TAIL %1, %2, %3, %4
%endmacro

%macro EMIT_PF_Q8_ADVANCE_FLIP 0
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
%endmacro

; ============================================================================
; P1. k_gemm_q8_0_hmma_sm86
;     Ampere SM86 Tensor Core HMMA.16816.F32.F16 GEMM for Native GGUF Q8_0!
;     4-Step Unrolled 8B-Aligned LDG.E.64 Pipeline (K % 128 == 0, W_va % 8 == 0).
;     grid = (M / 64, ceil(B / 64), 1), block = 128, regs = 128, shmem = 0x4000, smem_cfg = 17
; ============================================================================
KERNEL k_gemm_q8_0_hmma_sm86
    EMIT_PF_GEMM_64x64_SETUP

    ; P1 = (half == 1) (PERSISTENT across K-loop!); g_q_ptr (R108:R109) = g_blk_ptr + half * 16
    S_ISETP_U32_I       CMP_NE, P1, R14, 0, CTRL_ALU(1)
    S_SHL_I             R20, R14, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 7, CTRL_ALU(1)           ; n_quads = K / 128
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; k_quad = 0
    S_MOV_I             R114, 0x80808080, CTRL_ALU(1)
    S_MOV_I             R115, 0x64006400, CTRL_ALU(1)       ; +1024.0h2
    S_MOV_I             R116, 0xe480e480, CTRL_ALU(6)       ; -1152.0h2

    ; --- Prologue: Load step 0 (mod8==0) Q8_0 + X -> Stage 0 ---
    EMIT_PF_Q8_LOAD_STEP 0
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 4), PRED_P0

    EMIT_PF_Q8_DEQ_EVEN R48, R49, R50, R51
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.q8g_lp:
    ; --- Phase 0: Compute step 0, prefetch step 1 (mod8==2) ---
    S_IMAD_WIDE_U32_I   R106, R112, Q8_0_BLOCK_BYTES, R106, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R108, R112, Q8_0_BLOCK_BYTES, R108, CTRL_ALU(6)
    EMIT_PF_Q8_LOAD_STEP 1
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0
    EMIT_PF_HMMA_64x64_BK32_DB
    EMIT_PF_Q8_DEQ_ODD  R48, R50, R51, R49
    EMIT_PF_PACK_STORE_X16 16
    EMIT_PF_Q8_ADVANCE_FLIP

    ; --- Phase 1: Compute step 1, prefetch step 2 (mod8==4) ---
    S_IMAD_WIDE_U32_I   R106, R112, Q8_0_BLOCK_BYTES, R106, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R108, R112, Q8_0_BLOCK_BYTES, R108, CTRL_ALU(6)
    EMIT_PF_Q8_LOAD_STEP 2
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0
    EMIT_PF_HMMA_64x64_BK32_DB
    EMIT_PF_Q8_DEQ_EVEN R48, R50, R51, R49
    EMIT_PF_PACK_STORE_X16 16
    EMIT_PF_Q8_ADVANCE_FLIP

    ; --- Phase 2: Compute step 2, prefetch step 3 (mod8==6) ---
    S_IMAD_WIDE_U32_I   R106, R112, Q8_0_BLOCK_BYTES, R106, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R108, R112, Q8_0_BLOCK_BYTES, R108, CTRL_ALU(6)
    EMIT_PF_Q8_LOAD_STEP 3
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0
    EMIT_PF_HMMA_64x64_BK32_DB
    EMIT_PF_Q8_DEQ_ODD  R48, R49, R50, R51
    EMIT_PF_PACK_STORE_X16 16
    EMIT_PF_Q8_ADVANCE_FLIP

    ; --- Phase 3: Compute step 3, check k_quad++, prefetch next step 0 ---
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .q8g_no_pf, PRED_NP4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R106, R112, Q8_0_BLOCK_BYTES, R106, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R108, R112, Q8_0_BLOCK_BYTES, R108, CTRL_ALU(6)
    EMIT_PF_Q8_LOAD_STEP 0
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.q8g_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .q8g_ep, PRED_NP4, CTRL_ALU(5)

    EMIT_PF_Q8_DEQ_EVEN R48, R49, R50, R51
    EMIT_PF_PACK_STORE_X16 16
    EMIT_PF_Q8_ADVANCE_FLIP
    S_BRA               .q8g_lp, PRED_PT, CTRL_ALU(5)

.q8g_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE q8g

; ============================================================================
; P2. k_gemm_f32_hmma_sm86
;     Ampere SM86 Tensor Core HMMA.16816.F32.F16 GEMM for F32 Weights (Router)!
;     grid = (M / 64, ceil(B / 64), 1), block = 128, regs = 128, shmem = 0x4000, smem_cfg = 17
; ============================================================================
%macro EMIT_PF_F32_W_PACK_STORE 0
    S_NOP               CTRL_WAIT(33, 1)                    ; wait bar 0 (W) + bar 5 (prev STS)
    S_F32_TO_F16_PACK   R0, R49, R48, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R1, R51, R50, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R2, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R3, R55, R54, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R4, R57, R56, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R5, R59, R58, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R6, R61, R60, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R7, R63, R62, CTRL_ALU(6)
    S_STS_128           R100, 0, R0, CTRL_RD(5, 1)
    S_STS_128           R101, 0, R4, CTRL_RD(5, 2)
%endmacro

KERNEL k_gemm_f32_hmma_sm86
    EMIT_PF_GEMM_64x64_SETUP

    ; Advance g_blk_ptr by half * 16 * 4 = half * 64 bytes
    S_SHL_I             R20, R14, 6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R106, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 5, CTRL_ALU(1)           ; n_steps = K / 32
    S_MOV_I             R110, 0, CTRL_ALU(6)

    ; --- Prologue ---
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

.f32g_lp:
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .f32g_no_pf, PRED_NP4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R106, R112, 128, R106, CTRL_ALU(6)
    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R56, R106, 32, CTRL_WR(0, 1)
    S_LDG_E_128         R60, R106, 48, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.f32g_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .f32g_ep, PRED_NP4, CTRL_ALU(5)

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
    S_BRA               .f32g_lp, PRED_PT, CTRL_ALU(5)

.f32g_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE f32g

; ============================================================================
; 3. k_moe_bucket_512
;    Atomic-free 3-pass deterministic GPU expert bucketing for up to 256 experts
;    and up to CHUNK*topk assignments (e.g. 512*8 = 4096 slots).
;    100% warp-converged (zero intra-warp branches -> ITS BAR.SYNC safe!).
;    4-way interleaved Pass 1 & Pass 3 for high ILP (~70 us @ 4096 slots).
;    grid = (1, 1, 1), block = 256, regs = 64, shmem = 0x1000
;    c0[0x160] u64 sids_va         ([total_slots] u32)
;    c0[0x168] u64 sprob_va        ([total_slots] f32)
;    c0[0x170] u64 exp_cnt_va      ([experts] u32)
;    c0[0x178] u64 exp_off_va      ([experts+1] u32)
;    c0[0x180] u64 sorted_tok_va   ([total_slots] u32)
;    c0[0x188] u64 sorted_slot_va  ([total_slots] u32)
;    c0[0x190] u64 sorted_prob_va  ([total_slots] f32)
;    c0[0x198] u32 total_slots     (B * topk)
;    c0[0x19c] u32 experts         (E <= 256)
;    c0[0x1a0] u32 topk            (1..32)
;    c0[0x1a4] u32 topk_magic      (ceil(2^32 / topk) for topk >= 2; 0 if topk == 1)
; ============================================================================
KERNEL k_moe_bucket_512
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = expert_id (0..255)
    S_MOV_C0            R2,  0x198, CTRL_ALU(1)             ; total_slots
    S_MOV_C0            R3,  0x19c, CTRL_ALU(1)             ; experts
    S_MOV_C0            R4,  0x1a4, CTRL_ALU(1)             ; topk_magic
    S_MOV_C0            R5,  0x1a0, CTRL_ALU(1)             ; topk
    S_MOV_C0            R6,  0x160, CTRL_ALU(1)             ; sids_va
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R8,  0x168, CTRL_ALU(1)             ; sprob_va
    S_MOV_C0            R9,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)             ; sorted_tok_va
    S_MOV_C0            R25, 0x184, CTRL_ALU(1)
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)             ; sorted_slot_va
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x190, CTRL_ALU(1)             ; sorted_prob_va
    S_MOV_C0            R35, 0x194, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_ALU(1)                 ; cnt0 = 0
    S_MOV_I             R20, 0, CTRL_ALU(1)                 ; cnt1 = 0
    S_MOV_I             R21, 0, CTRL_ALU(1)                 ; cnt2 = 0
    S_MOV_I             R22, 0, CTRL_ALU(1)                 ; cnt3 = 0
    S_MOV_I             R11, 0, CTRL_ALU(4)                 ; base = 0

    S_ISETP_U32_I       CMP_EQ, P6, R5, 1, CTRL_ALU(1)      ; P6 = (topk == 1) (PERSISTENT!)
    S_SHL_I             R1, R0, 2, CTRL_WAIT(1, 6)          ; tid * 4

    ; --- PASS 1: 4-way independent counter pass (zero atomics!) ---
.bk_p1_tile:
    S_IADD3_R           R12, R11, R0, RZ, CTRL_ALU(6)       ; slot = base + tid
    S_ISETP_U32_R       CMP_LT, P0, R12, R2, CTRL_YLD(13)
    S_MOV_I             R13, 0xffffffff, CTRL_ALU(1)        ; sentinel if out-of-range
    S_IMAD_WIDE_U32_I   R28, R12, 4, R6, CTRL_ALU(6), PRED_P0
    S_LDG_E             R13, R28, 0, CTRL_WR(0, 4), PRED_P0
    S_NOP               CTRL_WAIT(1, 1)
    S_STS               R1, 0, R13, CTRL_RD(RB120(3), 4)             ; s_tile_ids[tid]
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)   ; SM120: STS read (3.7)

    S_MOV_I             R15, 0, CTRL_ALU(6)                 ; byte_off = 0..1008 step 16
.bk_p1_in:
    S_LDS_128           R16, R15, 0, CTRL_WR(0, 4)          ; broadcast 4 ids
    S_ISETP_U32_R       CMP_EQ, P0, R16, R0, CTRL_WAIT(1, 1)
    S_ISETP_U32_R       CMP_EQ, P1, R17, R0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P2, R18, R0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P3, R19, R0, CTRL_YLD(13)
    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(1), PRED_P0
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(1), PRED_P1
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(1), PRED_P3
    S_IADD3_I           R15, R15, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P4, R15, 1024, CTRL_YLD(13)
    S_BRA               .bk_p1_in, PRED_P4, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R11, R11, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R11, R2, CTRL_YLD(13)
    S_BRA               .bk_p1_tile, PRED_P4, CTRL_ALU(5)

    ; Sum the 4 independent counters into R10
    S_IADD3_R           R10, R10, R20, R21, CTRL_ALU(6)
    S_IADD3_R           R10, R10, R22, RZ,  CTRL_ALU(6)

    ; --- PASS 2: 256-thread double-buffered Hillis-Steele exclusive prefix sum ---
    S_STS               R1, 0x800, R10, CTRL_RD(RB120(3), 4)
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)   ; SM120: STS read (3.7)

    %assign _hs_step 0
    %assign _hs_d 1
    %rep 8
        %if (_hs_step & 1) == 0
            %assign _hs_src 0x800
            %assign _hs_dst 0xc00
        %else
            %assign _hs_src 0xc00
            %assign _hs_dst 0x800
        %endif
        S_LDS           R16, R1, _hs_src, CTRL_WR(0, 1)
        S_ISETP_U32_I   CMP_GE, P0, R0, _hs_d, CTRL_ALU(1)
        S_IADD3_I       R17, R0, -_hs_d, RZ, CTRL_ALU(6)
        S_SEL_R         R17, R17, RZ, P0, CTRL_ALU(6)
        S_SHL_I         R17, R17, 2, CTRL_ALU(6)
        S_LDS           R18, R17, _hs_src, CTRL_WR(1, 4)
        S_NOP           CTRL_WAIT(3, 1)
        S_IADD3_R       R16, R16, R18, RZ, CTRL_ALU(6), PRED_P0
        S_STS           R1, _hs_dst, R16, CTRL_RD(RB120(3), 4)
        S_BAR_SYNC      CTRL_WAIT(WB120(8), 6)   ; SM120: STS read (3.7)
        %assign _hs_step (_hs_step + 1)
        %assign _hs_d (_hs_d << 1)
    %endrep

    S_LDS               R12, R1, 0x800, CTRL_WR(0, 4)       ; incl_sum[tid]
    S_ISUB_R            R12, R12, R10, CTRL_WAIT(1, 6)      ; excl_off = incl_sum - cnt

    ; Store exp_cnt[e] and exp_off[e] (for e < experts), and exp_off[experts] = total_slots
    S_MOV_C0            R28, 0x170, CTRL_ALU(1)             ; exp_cnt_va
    S_MOV_C0            R29, 0x174, CTRL_ALU(1)
    S_MOV_C0            R30, 0x178, CTRL_ALU(1)             ; exp_off_va
    S_MOV_C0            R31, 0x17c, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R0, R3, CTRL_ALU(1)     ; P0 = (tid < experts)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)     ; P1 = (tid == 0)
    S_IMAD_WIDE_U32_I   R28, R0, 4, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R0, 4, R30, CTRL_ALU(6)
    S_STG_E             R28, 0, R10, CTRL_RD(2, 1), PRED_P0
    S_STG_E             R32, 0, R12, CTRL_RD(2, 1), PRED_P0
    S_IMAD_WIDE_U32_I   R30, R3, 4, R30, CTRL_ALU(6), PRED_P1
    S_STG_E             R30, 0, R2,  CTRL_RD(2, 4), PRED_P1
    S_NOP               CTRL_WAIT(4, 1)                     ; ensure exp_cnt/off STGs read regs

    ; --- PASS 3: 4-way interleaved deterministic scatter (zero intra-warp branches!) ---
    S_MOV_I             R11, 0, CTRL_ALU(6)                 ; base = 0
.bk_p3_tile:
    S_IADD3_R           R13, R11, R0, RZ, CTRL_ALU(6)       ; slot = base + tid
    S_ISETP_U32_R       CMP_LT, P0, R13, R2, CTRL_YLD(13)
    S_MOV_I             R14, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R13, 4, R6, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R30, R13, 4, R8, CTRL_ALU(6), PRED_P0
    S_LDG_E             R14, R28, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R16, R30, 0, CTRL_WR(0, 4), PRED_P0
    S_NOP               CTRL_WAIT(1, 1)
    S_STS               R1, 0x000, R14, CTRL_RD(RB120(3), 1)         ; s_tile_ids[tid]
    S_STS               R1, 0x400, R16, CTRL_RD(RB120(3), 4)         ; s_tile_prob[tid]
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)   ; SM120: STS read (3.7)

    S_MOV_I             R15, 0, CTRL_ALU(6)                 ; byte_off = 0..1008 step 16
.bk_p3_in:
    S_LDS_128           R16, R15, 0x000, CTRL_WR(0, 1)      ; broadcast 4 ids
    S_LDS_128           R20, R15, 0x400, CTRL_WR(1, 1)      ; broadcast 4 probs
    S_SHF_R_U32_I       R36, R15, 2, CTRL_ALU(6)            ; j * 4
    S_IADD3_R           R36, R11, R36, RZ, CTRL_ALU(6)      ; slot0 = base + j*4
    ; Interleave slot1..slot3 (R37..R39) and tok0..tok3 (R41, R43, R45, R47) in parallel!
    S_IADD3_I           R37, R36, 1, RZ, CTRL_ALU(1)        ; slot1
    S_IADD3_I           R38, R36, 2, RZ, CTRL_ALU(1)        ; slot2
    S_IADD3_I           R39, R36, 3, RZ, CTRL_ALU(4)        ; slot3
    ; Wait bar 0+1 (mask=3) on ISETP P0..P3 while slot1..3 finish!
    S_ISETP_U32_R       CMP_EQ, P0, R16, R0, CTRL_WAIT(3, 1)
    S_ISETP_U32_R       CMP_EQ, P1, R17, R0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P2, R18, R0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P3, R19, R0, CTRL_ALU(1)
    ; 4-way interleaved IMAD.WIDE.U32 -> tok0..tok3 in R41, R43, R45, R47!
    S_IMAD_WIDE_U32_R   R40, R36, R4, RZ, CTRL_ALU(1)       ; R41 = tok0
    S_IMAD_WIDE_U32_R   R42, R37, R4, RZ, CTRL_ALU(1)       ; R43 = tok1
    S_IMAD_WIDE_U32_R   R44, R38, R4, RZ, CTRL_ALU(1)       ; R45 = tok2
    S_IMAD_WIDE_U32_R   R46, R39, R4, RZ, CTRL_ALU(4)       ; R47 = tok3
    ; Precompute exact per-element output offsets (off0=R48, off1=R49, off2=R50, off3=R51)
    S_MOV_R             R48, R12, CTRL_ALU(1)
    S_SEL_R             R41, R36, R41, P6, CTRL_ALU(1)      ; tok0 (topk==1 guard)
    S_SEL_R             R43, R37, R43, P6, CTRL_ALU(1)      ; tok1
    S_SEL_R             R45, R38, R45, P6, CTRL_ALU(1)      ; tok2
    S_SEL_R             R47, R39, R47, P6, CTRL_ALU(4)      ; tok3
    ; Advance cur_off chain (4c spacing on IADD3->IADD3, interleaved with elem 0 addr calc!)
    S_MOV_R             R49, R48, CTRL_ALU(PAD120(4, 1))
    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(PAD120(4, 1)), PRED_P0
    S_MOV_R             R50, R49, CTRL_ALU(PAD120(4, 1))
    S_IADD3_I           R50, R50, 1, RZ, CTRL_ALU(PAD120(4, 1)), PRED_P1
    S_MOV_R             R51, R50, CTRL_ALU(PAD120(4, 1))
    S_IADD3_I           R51, R51, 1, RZ, CTRL_ALU(PAD120(4, 1)), PRED_P2
    S_MOV_R             R12, R51, CTRL_ALU(PAD120(4, 1))
    S_IADD3_I           R12, R12, 1, RZ, CTRL_ALU(1), PRED_P3

    ; Batch pair 0 & 1 using dual address banks (R28..33 for elem 0, R52..57 for elem 1) -> 1 single rd_bar wait!
    S_IMAD_WIDE_U32_I   R28, R48, 4, R24, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R30, R48, 4, R26, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R32, R48, 4, R34, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R52, R49, 4, R24, CTRL_ALU(1), PRED_P1
    S_IMAD_WIDE_U32_I   R54, R49, 4, R26, CTRL_ALU(1), PRED_P1
    S_IMAD_WIDE_U32_I   R56, R49, 4, R34, CTRL_ALU(4), PRED_P1
    S_STG_E             R28, 0, R41, CTRL_RD(2, 1), PRED_P0
    S_STG_E             R30, 0, R36, CTRL_RD(2, 1), PRED_P0
    S_STG_E             R32, 0, R20, CTRL_RD(2, 1), PRED_P0
    S_STG_E             R52, 0, R43, CTRL_RD(2, 1), PRED_P1
    S_STG_E             R54, 0, R37, CTRL_RD(2, 1), PRED_P1
    S_STG_E             R56, 0, R21, CTRL_RD(2, 4), PRED_P1
    ; Wait rd_bar 2 once for pair 0+1 before reusing R28..33 & R52..57 for pair 2+3!
    S_NOP               CTRL_WAIT(4, 1)

    ; Batch pair 2 & 3 using R28..33 and R52..57 -> 1 single rd_bar wait!
    S_IMAD_WIDE_U32_I   R28, R50, 4, R24, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R30, R50, 4, R26, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R32, R50, 4, R34, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R52, R51, 4, R24, CTRL_ALU(1), PRED_P3
    S_IMAD_WIDE_U32_I   R54, R51, 4, R26, CTRL_ALU(1), PRED_P3
    S_IMAD_WIDE_U32_I   R56, R51, 4, R34, CTRL_ALU(4), PRED_P3
    S_STG_E             R28, 0, R45, CTRL_RD(2, 1), PRED_P2
    S_STG_E             R30, 0, R38, CTRL_RD(2, 1), PRED_P2
    S_STG_E             R32, 0, R22, CTRL_RD(2, 1), PRED_P2
    S_STG_E             R52, 0, R47, CTRL_RD(2, 1), PRED_P3
    S_STG_E             R54, 0, R39, CTRL_RD(2, 1), PRED_P3
    S_STG_E             R56, 0, R23, CTRL_RD(2, 4), PRED_P3
    ; Wait rd_bar 2 before next iter overwrites R20..23 / R36..47!
    S_IADD3_I           R15, R15, 16, RZ, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_LT, P4, R15, 1024, CTRL_YLD(13)
    S_BRA               .bk_p3_in, PRED_P4, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R11, R11, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R11, R2, CTRL_YLD(13)
    S_BRA               .bk_p3_tile, PRED_P4, CTRL_ALU(5)
    FINISH

; ============================================================================
; SHARED Q4_K / Q5_K PREFILL DEQUANT MACROS (Zero-I2FP FP16x2 -> SMEM)
; ============================================================================
; EMIT_PF_Q4K_UNPACK_HDR: R52..R55 -> R56..R61 (d, dmin, sc03, sc47, m03, m47)
%macro EMIT_PF_Q4K_UNPACK_HDR 1
    S_F16_TO_F32_H0     R56, R52, CTRL_WAIT(%1, 1)          ; d
    S_F16_TO_F32_H1     R57, R52, CTRL_ALU(1)               ; dmin
    S_LOP3_I            R58, R53, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1) ; sc03
    S_LOP3_I            R60, R54, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1) ; m03
    S_SHF_R_U32_I       R0,  R53, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R1,  R54, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R2,  R55, 4, CTRL_ALU(4)
    S_LOP3_I            R0,  R0,  0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1,  R1,  0x30303030, LOP3_AND, CTRL_ALU(4)
    S_LOP3_3I           R59, R55, 0x0f0f0f0f, R0, LOP3_AB_OR_C, CTRL_ALU(1) ; sc47
    S_LOP3_3I           R61, R2,  0x0f0f0f0f, R1, LOP3_AB_OR_C, CTRL_ALU(4) ; m47
%endmacro

; EMIT_PF_Q4K_DEQUANT_16_STORE: %1=0(lo)/1(hi), %2=wait_mask before R48..R51
%macro EMIT_PF_Q4K_DEQUANT_16_STORE 2-4 0, 0
%if %4
    EMIT_PF_Q4K_STREAM_NIBBLES %1, %2
%else
    S_LOP3_I            R12, R110, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R110, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R13, 0, CTRL_YLD(13)

    S_SEL_R             R14, R59, R58, P2, CTRL_ALU(1)
    S_SEL_R             R15, R61, R60, P2, CTRL_ALU(6)
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(1), PRED_P3
    S_SHF_R_U32_I       R15, R15, 16, CTRL_ALU(6), PRED_P3
%if %1 == 0
    S_LOP3_3I           R14, R14, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B0, CTRL_ALU(4)
%else
    S_LOP3_3I           R14, R14, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B1, CTRL_ALU(4)
%endif
    S_FMUL_R            R14, R56, R14, CTRL_ALU(1)
    S_FMUL_R            R15, R57, R15, CTRL_ALU(4)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)

    S_PRMT_I            R0, R48, 0x4140, RZ, CTRL_WAIT(%2, 1)
    S_PRMT_I            R1, R48, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R2, R49, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R3, R49, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R4, R50, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, R50, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R6, R51, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, R51, 0x4342, RZ, CTRL_ALU(1)

%if %1 == 0
    S_LOP3_3I           R0, R0, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R1, R1, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R2, R2, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R3, R3, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R4, R4, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R5, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R6, R6, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R7, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
%else
    S_LOP3_3I           R0, R0, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R1, R1, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R2, R2, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R3, R3, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R4, R4, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R5, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R6, R6, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R7, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
%endif
%endif

%if %1 == 0
    S_HADD2_R           R0, R0, R115, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R115, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R115, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R115, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R115, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R115, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R115, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R115, CTRL_ALU(1)
%else
    S_HADD2_R           R0, R0, R117, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R117, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R117, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R117, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R117, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R117, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R117, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R117, CTRL_ALU(1)
%endif

%if %4 && %1
    ; The last high nibble read has retired. Advance qs while the
    ; previous chunk finishes its FP16 arithmetic. P5 marks header steps.
    S_IMAD_WIDE_U32_I   R106, R112, Q4K_BLOCK_BYTES, R106, CTRL_WAIT(WB120(2), 1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 48, R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(1), PRED_NP5
%endif
    S_HFMA2_NEGC_R      R0, R14, R0, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R1, R14, R1, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R2, R14, R2, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R3, R14, R3, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R4, R14, R4, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R5, R14, R5, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R6, R14, R6, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R7, R14, R7, R15, CTRL_ALU(6)

%if %4 && %1
    ; Skip the next qs load on the final chunk, including split-K tails.
    S_LDG_E_128         R48, R108, 0, CTRL_WR(0, 1), PRED_P4
%endif
    S_STS_128           R100, %3, R0, CTRL_RD(5, 1)
    S_STS_128           R101, %3, R4, CTRL_RD(5, 2)
%endmacro

; EMIT_PF_Q5K_DEQUANT_16_STORE: %1=0(lo)/1(hi), %2=wait_mask before R48..R55
; Bit 0 of each byte in qh holds the fifth bit. Packed GEMMs stream qh in R120..R123; others use R52..R55.
%macro EMIT_PF_Q5K_DEQUANT_16_STORE 2-4 0, 0
%if %4
    ; R58:R59 and R60:R61 hold eight scale/min bytes, consumed in pairs.
%if %1 == 0
    S_LOP3_3I           R14, R58, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R60, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(1)
%else
    S_LOP3_3I           R14, R58, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R60, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(1)
    S_PRMT_I            R58, R58, 0x5432, R59, CTRL_ALU(1)
    S_PRMT_I            R60, R60, 0x5432, R61, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R59, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R61, R61, 16, CTRL_ALU(1)
%endif
    ; Build the two bytes of each half before PRMT: [0x64, q] or [0x54 | qh, qs & 0xf0].
    %assign %%wait %2
    %assign %%i 0
    %rep 4
%if %1 == 0
        S_LOP3_I        R8+%%i, R120+%%i, 0x01010101, LOP3_AND, CTRL_WAIT(%%wait, 1)
%else
        S_LOP3_3I       R8+%%i, R120+%%i, 0x01010101, R116, LOP3_AB_OR_C, CTRL_ALU(1)
%endif
        %assign %%wait 0
        %assign %%i %%i+1
    %endrep
%if %1 == 0
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B0, CTRL_ALU(1)
%else
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B1, CTRL_ALU(1)
%endif
    %assign %%i 0
    %rep 4
%if %1 == 0
        S_LOP3_I        R16+%%i, R48+%%i, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
%else
        S_LOP3_I        R16+%%i, R48+%%i, 0xf0f0f0f0, LOP3_AND, CTRL_ALU(1)
%endif
        %assign %%i %%i+1
    %endrep
    S_FMUL_R            R14, R56, R14, CTRL_ALU(1)
    S_FMUL_R            R15, R57, R15, CTRL_ALU(1)
    %assign %%i 0
    %rep 4
        S_SHF_R_U32_I   R120+%%i, R120+%%i, 1, CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
%if %1 == 0
    %assign %%i 0
    %rep 4
        S_IMAD_I        R8+%%i, R8+%%i, 16, R16+%%i, CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
%endif
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)

    %assign %%i 0
    %rep 4
%if %1 == 0
        S_PRMT_I        2*%%i,   R8+%%i, 0x5150, R114, CTRL_ALU(1)
        S_PRMT_I        2*%%i+1, R8+%%i, 0x5352, R114, CTRL_ALU(1)
%else
        S_PRMT_I        2*%%i,   R16+%%i, 0x5140, R8+%%i, CTRL_ALU(1)
        S_PRMT_I        2*%%i+1, R16+%%i, 0x7362, R8+%%i, CTRL_ALU(1)
%endif
        %assign %%i %%i+1
    %endrep
%else
    S_LOP3_I            R12, R110, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R110, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R13, 0, CTRL_YLD(13)

    S_SEL_R             R14, R59, R58, P2, CTRL_ALU(1)
    S_SEL_R             R15, R61, R60, P2, CTRL_ALU(6)
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(1), PRED_P3
    S_SHF_R_U32_I       R15, R15, 16, CTRL_ALU(6), PRED_P3
%if %1 == 0
    S_LOP3_3I           R14, R14, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(4)
%else
    S_LOP3_3I           R14, R14, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(4)
%endif
%if %1 == 0
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B0, CTRL_ALU(4)
%else
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B1, CTRL_ALU(4)
%endif
    S_FMUL_R            R14, R56, R14, CTRL_ALU(1)
    S_FMUL_R            R15, R57, R15, CTRL_ALU(4)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)

    ; Extract 5th bits (bit 0 of each byte in R52..R55) and advance R52..R55 >>= 1
    S_LOP3_I            R8,  R52, 0x01010101, LOP3_AND, CTRL_WAIT(%2, 1)
    S_LOP3_I            R9,  R53, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R54, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R55, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R52, R52, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R53, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R54, R54, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R55, R55, 1, CTRL_ALU(4)

%if %1 == 0
    ; Low nibble: shift 5th bits to bit 4 of each byte, then PRMT into bits 4 & 20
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
    ; High nibble: zero-shift PRMT places 5th bits directly at bits 8 & 24!
    S_PRMT_I            R16, R8,  0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R17, R8,  0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R18, R9,  0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R19, R9,  0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R20, R10, 0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R10, 0x3424, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R11, 0x1404, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R11, 0x3424, RZ, CTRL_ALU(1)
%endif

    S_PRMT_I            R0, R48, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R1, R48, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R2, R49, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R3, R49, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R4, R50, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, R50, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R6, R51, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, R51, 0x4342, RZ, CTRL_ALU(1)

%if %1 == 0
    S_LOP3_3I           R0, R0, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R1, R1, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R2, R2, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R3, R3, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R4, R4, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R5, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R6, R6, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R7, 0x000f000f, R114, LOP3_AB_OR_C, CTRL_ALU(1)

    S_LOP3_R            R0, R0, R16, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R1, R1, R17, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R2, R2, R18, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R3, R3, R19, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R4, R4, R20, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R5, R5, R21, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R6, R6, R22, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R7, R7, R23, LOP3_OR, CTRL_ALU(1)

%else
    S_LOP3_3I           R0, R0, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R1, R1, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R2, R2, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R3, R3, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R4, R4, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R5, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R6, R6, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R7, 0x00f000f0, R116, LOP3_AB_OR_C, CTRL_ALU(1)

    S_LOP3_R            R0, R0, R16, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R1, R1, R17, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R2, R2, R18, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R3, R3, R19, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R4, R4, R20, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R5, R5, R21, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R6, R6, R22, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R7, R7, R23, LOP3_OR, CTRL_ALU(1)

%endif
%endif

%if %1 == 0
    S_HADD2_R           R0, R0, R115, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R115, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R115, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R115, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R115, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R115, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R115, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R115, CTRL_ALU(1)
%else
    S_HADD2_R           R0, R0, R117, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R117, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R117, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R117, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R117, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R117, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R117, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R117, CTRL_ALU(1)
%endif

    S_HFMA2_NEGC_R      R0, R14, R0, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R1, R14, R1, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R2, R14, R2, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R3, R14, R3, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R4, R14, R4, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R5, R14, R5, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R6, R14, R6, R15, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R7, R14, R7, R15, CTRL_ALU(6)

    S_STS_128           R100, %3, R0, CTRL_RD(5, 1)
    S_STS_128           R101, %3, R4, CTRL_RD(5, 2)
%endmacro

; ============================================================================
; 4. k_moe_grouped_q4k_hmma
;    Grouped Q4_K Gate, Up and SwiGLU. Each half of the CTA computes one projection.
;    grid = (M / 64, descriptor count, 1), block = 256, regs = 128, shmem = 0x8000
;    c0[0x160] u64 Y_va            ([total_slots, M] f32 SwiGLU output)
;    c0[0x168] u64 W_va            ([experts, M, W_row_stride] Q4_K)
;    c0[0x170] u64 X_va            ([B, K] f32: sx_norm)
;    c0[0x178] u64 up_weights_va   ([experts, M, packed row bytes] Q4_K)
;    c0[0x180] u64 exp_cnt_va      ([experts] u32)
;    c0[0x188] u64 exp_off_va      ([experts+1] u32)
;    c0[0x190] u64 sorted_tok_va   ([total_slots] u32)
;    c0[0x198] u32 M               (ffwidth, multiple of 64)
;    c0[0x19c] u32 K               (dim, multiple of 256)
;    c0[0x1a0] u32 W_row_stride    ((K / 256) * 144)
;    Upper warps use W_va for Gate and lower warps use up_weights_va.
; ============================================================================
; R125 is the number of tokens assigned to this warp's 32-token slice.
%macro EXPERT_HMMA 1
    S_ISETP_S32_I CMP_LE, P2, R125, 0, CTRL_YLD(13)
    S_BRA %%done, PRED_P2, CTRL_ALU(5)
    S_BRA %%narrow, PRED_P1, CTRL_ALU(5)
    EMIT_PF_HMMA_64x64_BK32_DB %1
    S_BRA %%done, PRED_PT, CTRL_ALU(5)
%%narrow:
    S_LDSM_16_M88_4     R0,  R96, (%1 + 0x000), CTRL_WR(2, 1)      ; A0_k0
    S_LDSM_16_M88_4     R4,  R96, (%1 + 0x400), CTRL_WR(2, 1)      ; A1_k0
    S_LDSM_16_M88_4     R8,  R98, (%1 + 0x000), CTRL_WR(2, 1)      ; B01_k0

    S_LDSM_16_M88_4     R16, R97, (%1 + 0x000), CTRL_WR(3, 1)      ; A0_k1
    S_LDSM_16_M88_4     R20, R97, (%1 + 0x400), CTRL_WR(3, 1)      ; A1_k1
    S_LDSM_16_M88_4     R24, R99, (%1 + 0x000), CTRL_WR(3, 1)      ; B01_k1

    S_HMMA_16816_F32    R64, R0,  R8,  R64, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R68, R0,  R10, R68, CTRL_ALU(4)
    S_HMMA_16816_F32    R80, R4,  R8,  R80, CTRL_ALU(4)
    S_HMMA_16816_F32    R84, R4,  R10, R84, CTRL_ALU(4)

    S_HMMA_16816_F32    R64, R16, R24, R64, CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    R68, R16, R26, R68, CTRL_ALU(4)
    S_HMMA_16816_F32    R80, R20, R24, R80, CTRL_ALU(4)
    S_HMMA_16816_F32    R84, R20, R26, R84, CTRL_ALU(4)

%%done:
%endmacro
%macro MOE_GROUPED_GU_HMMA 2
KERNEL %1
%ifdef SASS_SM120
    S_CCTL_IVALL                                        ; SM120: L1 invalidate before X loads (PORTING_SM120 3.6)
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm_idx
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; expert e
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    S_LOP3_I R18, R0, 128, LOP3_AND, CTRL_WAIT(1, 6)
    S_LOP3_I R0, R0, 127, LOP3_AND, CTRL_ALU(1)
    S_SHL_I R18, R18, 7, CTRL_ALU(6)
    ; CTA Y indexes compact expert tiles emitted by the prefix scan.
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R2, 16, R6, CTRL_WAIT(4, 6)
    S_LDG_E_128         R116, R6, 2048, CTRL_WR(4, 4)
    S_MOV_R             R2, R116, CTRL_WAIT(16, 1)
    S_MOV_R             R113, R117, CTRL_ALU(1)
    S_MOV_R             R120, R118, CTRL_ALU(1)
    S_MOV_R             R121, R119, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R113, R120, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R15,  0x198, CTRL_ALU(1)            ; M
    S_MOV_C0            R62,  0x19c, CTRL_ALU(1)            ; K
    S_MOV_C0            R16,  0x1a0, CTRL_ALU(1)            ; W_row_stride
    S_MOV_C0            R122, 0x168, CTRL_ALU(1)            ; W_va
    S_MOV_C0            R123, 0x16c, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P6, R18, 0, CTRL_YLD(13)
    S_MOV_C0 R122, 0x178, CTRL_ALU(1), PRED_P6
    S_MOV_C0 R123, 0x17c, CTRL_ALU(1), PRED_P6
    S_MOV_I             R112, 1, CTRL_ALU(1)
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)       ; +1024h2
    S_MOV_I             R115, 0xe400e400, CTRL_ALU(1)       ; -1024h2
    S_MOV_I             R116, 0x54005400, CTRL_ALU(1)       ; +64h2
    S_MOV_I             R117, 0xd400d400, CTRL_ALU(1)       ; -64h2
    S_MOV_I             R118, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R119, F32_MAGIC_B1, CTRL_ALU(4)

    S_SHF_R_U32_I       R124, R0, 1, CTRL_WAIT(11, 1)       ; row_ld (wait bar 0,1,3)
    S_LOP3_I            R63, R0, 1, LOP3_AND, CTRL_ALU(1)  ; half
    S_SHF_R_U32_I       R111, R62, 6, CTRL_ALU(6)          ; n_chunks = K / 64

    ; g_blk_base (R122:R123) = W_va + (e * M + bm_idx * 64 + row_ld) * W_row_stride
    S_IMAD_I            R17, R1, 64, R124, CTRL_ALU(6)      ; m_row
    S_IMAD_R            R17, R2, R15, R17, CTRL_ALU(6)      ; e*M + m_row
    S_IMAD_WIDE_U32_R   R122, R17, R16, R122, CTRL_ALU(6)   ; g_blk_base

    S_MOV_R             R13, R124, CTRL_ALU(1)
    S_MOV_R             R14, R63, CTRL_ALU(4)
    EMIT_PF_SMEM_SWIZZLE_OFFSETS
    ; Both warp groups multiply the same staged activation tile.
    S_IADD3_R R96, R96, R18, RZ, CTRL_ALU(1)
    S_IADD3_R R97, R97, R18, RZ, CTRL_ALU(1)
    S_IADD3_R R100, R100, R18, RZ, CTRL_ALU(1)
    S_IADD3_R R101, R101, R18, RZ, CTRL_ALU(1)
    S_IMAD_I R125, R24, 32, R113, CTRL_ALU(6)
    S_ISUB_R R125, R120, R125, CTRL_ALU(6)
    S_ISETP_S32_I CMP_LE, P1, R125, 16, CTRL_YLD(13)

    ; ========================================================================
    ; One descriptor selects this expert and its 64-token slice.
    ; ========================================================================
%%t_lp:
    %assign _acc_i 64
    %rep 32
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep

    ; Reset SMEM offsets to Stage 0 and Q4_K/Q5_K pointers to k_chunk = 0
    S_MOV_R             R106, R122, CTRL_ALU(1)
    S_MOV_R             R107, R123, CTRL_ALU(1)
    S_SHL_I             R20,  R63, 4, CTRL_ALU(6)          ; half * 16
%if %2
    S_IADD3_I           R20,  R20, 48, RZ, CTRL_ALU(6)      ; 48 + half * 16
%else
    S_IADD3_I           R20,  R20, 16, RZ, CTRL_ALU(6)      ; 16 + half * 16
%endif
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_qs_ptr
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; k_chunk = 0

    ; Gather tok_id = sorted_tok[off + t_base + row_ld] if (t_base + row_ld < cnt)
    S_IADD3_R           R18, R113, R124, RZ, CTRL_ALU(6)    ; t_loc
    S_ISETP_U32_R       CMP_LT, P0, R18, R120, CTRL_YLD(13) ; P0 = (t_loc < cnt) (PERSISTENT!)
    S_ISETP_U32_I CMP_NE, P0, RZ, 0, CTRL_YLD(13), PRED_NP6
    S_IADD3_R           R18, R121, R18, RZ, CTRL_ALU(6)     ; idx = off + t_loc
    S_MOV_C0            R4,  0x190, CTRL_ALU(1)             ; sorted_tok_va
    S_MOV_C0            R5,  0x194, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R4,  R18, 4, R4, CTRL_ALU(6), PRED_P0
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_LDG_E             R19, R4, 0, CTRL_WR(4, 1), PRED_P0  ; tok_id (bar 4)
    S_MOV_C0            R104, 0x170, CTRL_ALU(1)            ; X_va
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_SHL_I             R20,  R63, 4, CTRL_ALU(4)          ; half * 16
    S_NOP               CTRL_WAIT(16, 1)                    ; wait bar 4 (tok_id)
    S_IMAD_R            R19,  R19, R62, R20, CTRL_ALU(6)   ; tok_id * K + half * 16
    S_IMAD_WIDE_U32_I   R104, R19, 4, R104, CTRL_ALU(6)     ; g_x_ptr

    ; --- Prologue: super-block 0 hdr + chunk 0 qs + X_lo -> Stage 0 ---
    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1)
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_Q4K_UNPACK_HDR 2
%if %2
    S_ISETP_U32_I       CMP_NE, P2, R63, 0, CTRL_YLD(13)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(1, 1), PRED_NP2
    S_LDG_E_128         R52, R106, 32, CTRL_WR(1, 1), PRED_P2
    EMIT_PF_Q5K_DEQUANT_16_STORE 0, 3
%else
    EMIT_PF_Q4K_DEQUANT_16_STORE 0, 1
%endif
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

%%k_lp:
    ; Phase A: Compute lo-half (16 HMMAs) while prefetching X_hi
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EXPERT_HMMA 0
%if %2
    EMIT_PF_Q5K_DEQUANT_16_STORE 1, 0, 0x2000
%else
    EMIT_PF_Q4K_DEQUANT_16_STORE 1, 0, 0x2000
%endif
    EMIT_PF_PACK_STORE_X16 16, 0x2000

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Phase B: Compute hi-half (16 HMMAs) while prefetching next chunk
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               %%no_pf, PRED_NP4, CTRL_ALU(5)

    S_LOP3_I            R0, R110, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
%if %2
    S_IMAD_WIDE_U32_I   R106, R112, Q5K_BLOCK_BYTES, R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 80, R108, CTRL_ALU(1), PRED_P5
%else
    S_IMAD_WIDE_U32_I   R106, R112, Q4K_BLOCK_BYTES, R106, CTRL_WAIT(WB120(2), 1), PRED_P5 ; SM120: hdr LDG read R106 (3.8)
    S_IMAD_WIDE_U32_I   R108, R112, 48, R108, CTRL_ALU(1), PRED_P5
%endif
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(6), PRED_NP5

    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1), PRED_P5
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

%%no_pf:
    EXPERT_HMMA 0x2000
    S_BRA               %%ep, PRED_NP4, CTRL_ALU(5)

    S_BRA               %%same_sb, PRED_NP5, CTRL_ALU(5)
    EMIT_PF_Q4K_UNPACK_HDR 2
%if %2
    S_ISETP_U32_I       CMP_NE, P2, R63, 0, CTRL_YLD(13)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(1, 1), PRED_NP2
    S_LDG_E_128         R52, R106, 32, CTRL_WR(1, 1), PRED_P2
%endif
%%same_sb:
%if %2
    EMIT_PF_Q5K_DEQUANT_16_STORE 0, 3
%else
    EMIT_PF_Q4K_DEQUANT_16_STORE 0, 1
%endif
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %%k_lp, PRED_PT, CTRL_ALU(5)

    ; Transpose Gate and Up into neighboring FP32 tiles for the SwiGLU epilogue.
%%ep:
    ; Both projections finish in separate SMEM tiles. The Up warps write SwiGLU.
    EMIT_PF_TRANSPOSE_TO_SMEM 1
    S_ISETP_U32_I CMP_NE, P6, R18, 0, CTRL_WAIT_YLD(6, 13)
    S_EXIT PRED_P6, CTRL_ALU(5)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)             ; M
    S_MOV_I             R44, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R45, F32_POS_80, CTRL_ALU(4)

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)  ; m4_idx
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; b_loc (0..7)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4..60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)   ; m_glob (wait bar 1+2)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)       ; &Y[0, m_glob]
    S_MOV_I             R25, 0, CTRL_ALU(6)                 ; iter = 0..7

%%ep_lp:
    S_IADD3_R           R26, R113, R20, RZ, CTRL_ALU(6)     ; t_loc = t_base + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R120, CTRL_YLD(13)
    S_BRA               %%ep_tile_end, PRED_NP0, CTRL_ALU(5)

    S_IADD3_R           R26, R121, R26, RZ, CTRL_ALU(6)     ; idx = off + t_loc
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)

    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)  ; wait prev STG rd_bar 2
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; idx * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[idx, m_glob]
    S_LDS_128 R36, R23, 0x4000, CTRL_WR(1, 4)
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
    S_FMUL_R            R40, R36, R40, CTRL_WAIT(59, 1)      ; wait bar 0 + bar 3
    S_FMUL_R            R41, R37, R41, CTRL_ALU(1)
    S_FMUL_R            R42, R38, R42, CTRL_ALU(1)
    S_FMUL_R            R43, R39, R43, CTRL_ALU(4)
    S_FMUL_R            R32, R32, R40, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R41, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R42, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R43, CTRL_ALU(4)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)
    S_IADD3_I           R20, R20, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I CMP_LT, P1, R25, 8, CTRL_YLD(13)
    S_BRA %%ep_lp, PRED_P1, CTRL_ALU(5)
%%ep_tile_end:
    S_NOP               CTRL_WAIT(4, 1)                     ; wait final STG rd_bar 2
%%done:
    FINISH
%endmacro

MOE_GROUPED_GU_HMMA k_moe_grouped_q4k_hmma, 0
MOE_GROUPED_GU_HMMA k_moe_grouped_q5k_gu_hmma, 1

; ============================================================================
; 5. k_moe_grouped_q5k_hmma
;    Grouped Q5_K Down multiplies the SwiGLU output and scatters weighted rows.
;    grid = (M / 64, descriptor count, 1), block = 128, regs = 128, shmem = 0x4000, smem_cfg = 17
;    c0[0x160] u64 moe_out_va      ([total_slots, M] f32: s_moe_out)
;    c0[0x168] u64 W_va            ([experts, M, W_row_stride] Q5_K)
;    c0[0x170] u64 X_va            ([total_slots, K] f32: contiguous sup)
;    c0[0x178] u64 sorted_slot_va  ([total_slots] u32)
;    c0[0x180] u64 exp_cnt_va      ([experts] u32)
;    c0[0x188] u64 exp_off_va      ([experts+1] u32)
;    c0[0x190] u64 sorted_prob_va  ([total_slots] f32)
;    c0[0x198] u32 M               (dim, multiple of 64)
;    c0[0x19c] u32 K               (ffwidth, multiple of 256)
;    c0[0x1a0] u32 W_row_stride    ((K / 256) * 176)
; ============================================================================
; ============================================================================
; 5. k_moe_grouped_q5k_hmma / k_moe_grouped_q4k_down_hmma
;    Grouped Q5_K or Q4_K Down HMMA + Routing-Weight Prob Scale + Scatter
; ============================================================================
%macro MOE_GROUPED_DOWN_HMMA 2
KERNEL %1
%ifdef SASS_SM120
    S_CCTL_IVALL                                        ; SM120: L1 invalidate before X loads (PORTING_SM120 3.6)
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm_idx
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; expert e
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    ; CTA Y indexes compact expert tiles emitted by the prefix scan.
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R2, 16, R6, CTRL_WAIT(4, 6)
    S_LDG_E_128         R116, R6, 2048, CTRL_WR(4, 4)
    S_MOV_R             R2, R116, CTRL_WAIT(16, 1)
    S_MOV_R             R113, R117, CTRL_ALU(1)
    S_MOV_R             R120, R118, CTRL_ALU(1)
    S_MOV_R             R121, R119, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R113, R120, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R15,  0x198, CTRL_ALU(1)            ; M
    S_MOV_C0            R62,  0x19c, CTRL_ALU(1)            ; K
    S_MOV_C0            R16,  0x1a0, CTRL_ALU(1)            ; W_row_stride
    S_MOV_C0            R122, 0x168, CTRL_ALU(1)            ; W_va
    S_MOV_C0            R123, 0x16c, CTRL_ALU(1)
    S_MOV_I             R112, 1, CTRL_ALU(1)
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)       ; +1024h2
    S_MOV_I             R115, 0xe400e400, CTRL_ALU(1)       ; -1024h2
    S_MOV_I             R116, 0x54005400, CTRL_ALU(1)       ; +64h2
    S_MOV_I             R117, 0xd400d400, CTRL_ALU(1)       ; -64h2
    S_MOV_I             R118, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R119, F32_MAGIC_B1, CTRL_ALU(4)

    S_SHF_R_U32_I       R124, R0, 1, CTRL_WAIT(11, 1)       ; row_ld (wait bar 0,1,3)
    S_LOP3_I            R63, R0, 1, LOP3_AND, CTRL_ALU(6)  ; half
    S_ISETP_U32_I       CMP_NE, P6, R63, 0, CTRL_ALU(1)    ; P6 = (half != 0) (PERSISTENT!)
    S_SHF_R_U32_I       R111, R62, 6, CTRL_ALU(6)          ; n_chunks = K / 64

    S_IMAD_I            R17, R1, 64, R124, CTRL_ALU(6)      ; m_row
    S_IMAD_R            R17, R2, R15, R17, CTRL_ALU(6)      ; e*M + m_row
    S_IMAD_WIDE_U32_R   R122, R17, R16, R122, CTRL_ALU(6)   ; g_blk_base

    S_MOV_R             R13, R124, CTRL_ALU(1)
    S_MOV_R             R14, R63, CTRL_ALU(4)
    EMIT_PF_SMEM_SWIZZLE_OFFSETS
    S_IMAD_I R125, R24, 32, R113, CTRL_ALU(6)
    S_ISUB_R R125, R120, R125, CTRL_ALU(6)
    S_ISETP_S32_I CMP_LE, P1, R125, 16, CTRL_YLD(13)

    ; ========================================================================
    ; OUTER TOKEN-TILE LOOP: t_base = 0, 64, ... < cnt (R113 < R120)
    ; ========================================================================
%%t_lp:
    %assign _acc_i 64
    %rep 32
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep

    S_MOV_R             R106, R122, CTRL_ALU(1)
    S_MOV_R             R107, R123, CTRL_ALU(1)
    ; Q5_K qs starts at +48 + half*16; Q4_K qs starts at +16 + half*16 (16B aligned!)
    S_SHL_I             R20,  R63, 4, CTRL_ALU(6)
%if %2
    S_IADD3_I           R20,  R20, 48, RZ, CTRL_ALU(6)      ; 48 + half * 16
%else
    S_IADD3_I           R20,  R20, 16, RZ, CTRL_ALU(6)      ; 16 + half * 16
%endif
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_qs_ptr
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; k_chunk = 0

    ; Contiguous X (sup) at idx = off + t_base + row_ld
    S_IADD3_R           R18, R113, R124, RZ, CTRL_ALU(6)    ; t_loc
    S_ISETP_U32_R       CMP_LT, P0, R18, R120, CTRL_YLD(13) ; P0 = (t_loc < cnt) (PERSISTENT!)
    S_IADD3_R           R18, R121, R18, RZ, CTRL_ALU(6)     ; idx = off + t_loc
    S_MOV_C0            R104, 0x170, CTRL_ALU(1)            ; X_va (sup)
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_SHL_I             R20,  R63, 4, CTRL_ALU(6)          ; half * 16
    S_IMAD_R            R19,  R18, R62, R20, CTRL_ALU(6)   ; idx * K + half * 16
    S_IMAD_WIDE_U32_I   R104, R19, 4, R104, CTRL_ALU(6)     ; g_x_ptr

    ; --- Prologue: super-block 0 hdr + qs + X_lo ---
    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1)        ; hdr (bar 1)
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)        ; qs  (bar 0)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_Q4K_UNPACK_HDR 2
%if %2
    ; Load qh[16B] (in same 128B L1 cache line as hdr!) into freed R52..R55 on bar 1
    S_LDG_E_128         R52, R106, 16, CTRL_WR(1, 1), PRED_NP6
    S_LDG_E_128         R52, R106, 32, CTRL_WR(1, 1), PRED_P6

    EMIT_PF_Q5K_DEQUANT_16_STORE 0, 3                       ; wait bar 0 (qs) + bar 1 (qh)
%else
    EMIT_PF_Q4K_DEQUANT_16_STORE 0, 1                       ; wait bar 0 (qs)
%endif
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

%%k_lp:
    ; Phase A: Compute lo-half (16 HMMAs) while prefetching X_hi
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EXPERT_HMMA 0
%if %2
    EMIT_PF_Q5K_DEQUANT_16_STORE 1, 0, 0x2000               ; R48..51 & R52..55 already live!
%else
    EMIT_PF_Q4K_DEQUANT_16_STORE 1, 0, 0x2000               ; R48..51 already live!
%endif
    EMIT_PF_PACK_STORE_X16 16, 0x2000

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Phase B: Compute hi-half (16 HMMAs) while prefetching next chunk
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               %%no_pf, PRED_NP4, CTRL_ALU(5)

    S_LOP3_I            R0, R110, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
%if %2
    ; Q5_K: new super-block -> blk += 176, qs += 80 (skip 16B hdr + 32B qh); else qs += 32
    S_IMAD_WIDE_U32_I   R106, R112, Q5K_BLOCK_BYTES, R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 80, R108, CTRL_ALU(1), PRED_P5
%else
    ; Q4_K: new super-block -> blk += 144, qs += 48 (skip 16B hdr); else qs += 32
    S_IMAD_WIDE_U32_I   R106, R112, Q4K_BLOCK_BYTES, R106, CTRL_WAIT(WB120(2), 1), PRED_P5 ; SM120: hdr LDG read R106 (3.8)
    S_IMAD_WIDE_U32_I   R108, R112, 48, R108, CTRL_ALU(1), PRED_P5
%endif
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(6), PRED_NP5

    S_LDG_E_128         R52, R106, 0,  CTRL_WR(1, 1), PRED_P5 ; next hdr (R52..55 dead at c==3!)
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)          ; next qs
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

%%no_pf:
    EXPERT_HMMA 0x2000
    S_BRA               %%ep, PRED_NP4, CTRL_ALU(5)

    S_BRA               %%same_sb, PRED_NP5, CTRL_ALU(5)
    EMIT_PF_Q4K_UNPACK_HDR 2
%if %2
    S_LDG_E_128         R52, R106, 16, CTRL_WR(1, 1), PRED_NP6
    S_LDG_E_128         R52, R106, 32, CTRL_WR(1, 1), PRED_P6
%endif
%%same_sb:
%if %2
    EMIT_PF_Q5K_DEQUANT_16_STORE 0, 3
%else
    EMIT_PF_Q4K_DEQUANT_16_STORE 0, 1
%endif
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %%k_lp, PRED_PT, CTRL_ALU(5)

    ; --- Tile Epilogue: load slot & prob, multiply prob, scatter to moe_out[slot, m] ---
%%ep:
    EMIT_PF_TRANSPOSE_TO_SMEM

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; moe_out_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; sorted_slot_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)             ; sorted_prob_va (even pair!)
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_C0            R18, 0x198, CTRL_ALU(4)             ; M

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)  ; m4_idx
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; b_loc (0..7)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4..60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)   ; m_glob (wait bar 1+2)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)       ; &moe_out[0, m_glob]
    S_MOV_I             R25, 0, CTRL_ALU(6)                 ; iter = 0..7

%%ep_lp:
    S_IADD3_R           R26, R113, R20, RZ, CTRL_ALU(6)     ; t_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R120, CTRL_YLD(13)
    S_BRA               %%ep_tile_end, PRED_NP0, CTRL_ALU(5)

    S_IADD3_R           R26, R121, R26, RZ, CTRL_ALU(6)     ; idx = off + t_loc
    S_IMAD_WIDE_U32_I   R40, R26, 4, R14, CTRL_ALU(1)       ; &sorted_slot[idx] (does not clobber R28!)
    S_IMAD_WIDE_U32_I   R30, R26, 4, R16, CTRL_ALU(6)       ; &sorted_prob[idx]
    S_LDG_E             R36, R40, 0, CTRL_WR(1, 1)          ; slot (bar 1)
    S_LDG_E             R37, R30, 0, CTRL_WR(3, 1)          ; prob (bar 3)

    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)

    ; Wait prev STG rd_bar 2 (mask=4) before overwriting R32..R35 and R28:R29!
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)

    ; Wait bar 1 (slot) -> compute out_ptr in R28:R29 (safe: bar 2 already waited!)
    S_IMAD_R            R38, R36, R18, RZ, CTRL_WAIT(2, 6)  ; slot * M
    S_IMAD_WIDE_U32_I   R28, R38, 4, R12, CTRL_ALU(1)       ; &moe_out[slot, m_glob]

    ; Wait bar 0 (LDS) + bar 3 (prob) -> scale R32..R35 *= prob
    S_FMUL_R            R32, R32, R37, CTRL_WAIT(9, 1)
    S_FMUL_R            R33, R33, R37, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R37, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R37, CTRL_ALU(6)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)

    S_IADD3_I           R20, R20, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 8, CTRL_YLD(13)
    S_BRA               %%ep_lp, PRED_P1, CTRL_ALU(5)

%%ep_tile_end:
    S_NOP               CTRL_WAIT(4, 1)                     ; wait final STG rd_bar 2
%%done:
    FINISH
%endmacro

MOE_GROUPED_DOWN_HMMA k_moe_grouped_q5k_hmma, 1
MOE_GROUPED_DOWN_HMMA k_moe_grouped_q4k_down_hmma, 0

; ============================================================================
; 6. k_moe_scatter_add
;    Deterministic 128-bit vectorized reduction of topk routed outputs:
;      sx[b, m..m+3] += sum_{r=0..topk-1} moe_out[b*topk + r, m..m+3]
;    grid = (ceil(dim / 512), B, 1), block = 128, regs = 32, shmem = 0x400
;    c0[0x160] u64 sx_va           ([B, dim] f32)
;    c0[0x168] u64 moe_out_va      ([B * topk, dim] f32)
;    c0[0x170] u32 dim             (multiple of 4)
;    c0[0x174] u32 topk            (>= 1)
; ============================================================================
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
    S_MOV_C0            R15, 0x178, CTRL_ALU(1)             ; overwrite_flag (0=add_res, 1=overwrite)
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

    S_ISETP_U32_I       CMP_EQ, P2, R15, 0, CTRL_YLD(13)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)
    S_LDG_E_128         R16, R4, 0, CTRL_WR(0, 1), PRED_P2  ; acc0..3 = sx[b, m..m+3] if add_res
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
    S_FADD_R            R19, R19, R23, CTRL_ALU(PAD120(4, 5)) ; SM120: P1 guard 13 cycles after ISETP (3.9)
    S_BRA               .msa_lp, PRED_P1, CTRL_ALU(5)

    S_STG_E_128         R4, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; 7. k_delta_gates_precompute
;    In-place precomputation of Gated DeltaNet decay g and beta_sig across
;    all [T, Hv] entries once per layer (eliminating 128x redundant MUFUs!).
;    Exact Kahan softplus matching k_delta128_fast bit-for-bit.
;    grid = (ceil(T * Hv / 128), 1, 1), block = 128, regs = 32, shmem = 0x400
;    c0[0x160] u64 sa_va           ([T * Hv] f32, alpha -> g in-place)
;    c0[0x168] u64 sb_va           ([T * Hv] f32, beta  -> beta_sig in-place)
;    c0[0x170] u64 acoef_va        ([Hv] f32)
;    c0[0x178] u64 dt_va           ([Hv] f32)
;    c0[0x180] u32 total_elems     (T * Hv)
;    c0[0x184] u32 hv_mask         (Hv - 1, Hv is power of 2)
;    c0[0x188] u64 ab_va           (0: alpha, beta read from sa, sb; else read
;                                   from [T, 2 Hv] alpha | beta rows, one GEMM's
;                                   output, and written to sa, sb as always)
; ============================================================================
KERNEL k_delta_gates_precompute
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
    S_MOV_C0            R13, 0x184, CTRL_ALU(4)             ; hv_mask

    S_IMAD_I            R2, R1, 128, R0, CTRL_WAIT(3, 6)    ; idx = cta*128 + tid
    S_ISETP_U32_R       CMP_GE, P0, R2, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LOP3_R            R3, R2, R13, LOP3_AND, CTRL_ALU(6)  ; h = idx & hv_mask
    S_IMAD_WIDE_U32_I   R4,  R2, 4, R4,  CTRL_ALU(1)        ; &sa[idx]
    S_IMAD_WIDE_U32_I   R6,  R2, 4, R6,  CTRL_ALU(1)        ; &sb[idx]
    S_IMAD_WIDE_U32_I   R8,  R3, 4, R8,  CTRL_ALU(1)        ; &acoef[h]
%ifndef SASS_SM120
    S_IMAD_WIDE_U32_I   R10, R3, 4, R10, CTRL_ALU(1)        ; &dt_bias[h]
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)             ; ab_va
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)
    S_LOP3_I            R27, R13, 0xffffffff, LOP3_XOR, CTRL_ALU(1)  ; ~hv_mask
    S_IADD3_I           R26, R13, 1, RZ, CTRL_ALU(5)        ; Hv
    S_LOP3_R            R27, R2, R27, LOP3_AND, CTRL_ALU(1) ; t Hv
    S_LOP3_R            R23, R24, R25, LOP3_OR, CTRL_ALU(5)
    S_IADD3_R           R27, R27, R2, RZ, CTRL_ALU(1)       ; t 2Hv + h
    S_ISETP_U32_I       CMP_NE, P1, R23, 0, CTRL_ALU(5)     ; P1: interleaved source
    S_IMAD_WIDE_U32_I   R24, R27, 4, R24, CTRL_ALU(6)       ; &ab[t][h]
    S_IMAD_WIDE_U32_I   R28, R26, 4, R24, CTRL_ALU(6)       ; &ab[t][Hv + h]

    S_LDG_E             R16, R4,  0, CTRL_WR(0, 1), PRED_NP1 ; alpha
    S_LDG_E             R16, R24, 0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R17, R6,  0, CTRL_WR(0, 1), PRED_NP1 ; beta
    S_LDG_E             R17, R28, 0, CTRL_WR(0, 1), PRED_P1
%else
    S_IMAD_WIDE_U32_I   R10, R3, 4, R10, CTRL_ALU(6)        ; &dt_bias[h]

    S_LDG_E             R16, R4,  0, CTRL_WR(0, 1)          ; alpha
    S_LDG_E             R17, R6,  0, CTRL_WR(0, 1)          ; beta
%endif
    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)          ; A
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)          ; dt_bias

    ; Exact Kahan softplus + beta_sig (matching k_delta128_fast!)
    S_FADD_R            R16, R16, R19, CTRL_WAIT(1, 1)      ; x = alpha + dt_bias
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(4)
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(2)           ; |x|
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(1, 6)   ; exp(-beta) (bar 1, >=6c after FMAX_ABS!)
    S_FMUL_I            R20, R20, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)   ; u = exp(-|x|) (bar 2)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R21, R20, F32_ONE, CTRL_WAIT(4, 5)  ; 1 + u
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(1, 1)   ; beta_sig (bar 1)
    S_FADD_I            R22, R21, 0xbf800000, CTRL_ALU(4)   ; (1+u) - 1
    S_MUFU              MUFU_RCP, R23, R21, CTRL_WR(2, 1)   ; 1/(1+u) (bar 2)
    S_FSUB_R            R22, R20, R22, CTRL_ALU(4)          ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, R20, R21, CTRL_WR(3, 1)   ; log2(1+u) (bar 3)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(4, 1)      ; lo / (1+u)
    S_FMAX_R            R16, R16, RZ, CTRL_ALU(6)           ; max(x, 0) (>=6c before FADD!)
    S_FFMA_I            R20, R20, F32_LN2, R22, CTRL_WAIT(8, 6) ; ln(1+u)
    S_FADD_R            R16, R16, R20, CTRL_ALU(4)          ; softplus(x)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(4)          ; A * softplus(x)
    S_FMUL_I            R16, R16, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)   ; g = exp(...) (bar 2)

    S_STG_E             R6, 0, R17, CTRL_WAIT(2, 1)         ; store beta_sig (wait bar 1)
    S_STG_E             R4, 0, R16, CTRL_WAIT(4, 6)         ; store g (wait bar 2)
    FINISH

; ============================================================================
; 8. k_delta128_prefill
;    4 v_cols/warp x 4 warps/CTA (= 16 v_cols/CTA), ZERO MUFUs in T-loop,
;    4-way batched SHFL.BFLY (5 barriers/dot instead of 20!), 128-bit coalesced
;    v[0..3] LDG.E.128 & out[0..3] STG.E.128, register-resident S[0..3][0..3]!
;    Requires k_delta_gates_precompute run beforehand (sa=g, sb=beta_sig).
;    grid = (valuewidth / 16, 1, 1), block = 128, regs = 64, shmem = 0x400
;    c0[0x160] u64 sq_va           ([T, keywidth] f32)
;    c0[0x168] u64 sk_va           ([T, keywidth] f32)
;    c0[0x170] u64 sv_va           ([T, v_stride] f32)
;    c0[0x178] u64 g_va            ([T, Hv] f32, precomputed in sa)
;    c0[0x180] u64 beta_va         ([T, Hv] f32, precomputed in sb)
;    c0[0x188] u64 state_va        ([Hv, 128, 128] f32)
;    c0[0x190] u64 out_va          ([T, valuewidth] f32)
;    c0[0x198] u32 Hk
;    c0[0x19c] u32 Hv
;    c0[0x1a0] u32 v_stride        (multiple of 4)
;    c0[0x1a4] u32 T               (batch)
; ============================================================================
; Process successive tokens in alternate register banks. The read barrier
; protects the input pointers while each warp works on the previous token.
%macro DELTA_READ 3
    S_LDG_E_128        %1, R6, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
    S_LDG_E_128        (%1+4), R4, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
    S_LDG_E            (%1+16), R10, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
    S_LDG_E            (%1+17), R12, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
    S_LDG_E_128        (%1+8), R8, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
%if %2 == 8
    S_LDG_E_128        (%1+12), R8, 16, CTRL_WR_RD_WAIT(1, 5, 0, 1), %3
%endif
%endmacro

; Per-column warp dot product of four contiguous elements per lane.
%macro DELTA_DOT 2
    %assign _k 0
    %rep 4
        %assign _c 0
        %rep %2
            %if _k == 0
                S_FMUL_R (104+_c), %1, (32+4*_c), CTRL_ALU(1)
            %else
                S_FFMA_R (104+_c), (%1+_k), (32+4*_c+_k), (104+_c), CTRL_ALU(1)
            %endif
            %assign _c _c+1
        %endrep
        %assign _k _k+1
    %endrep
    S_NOP CTRL_ALU(4)
    %assign _mask 16
    %rep 5
        %assign _c 0
        %rep %2
            S_SHFL_BFLY (112+_c), (104+_c), _mask, CTRL_WR((_c / 4)*3, 1)
            %assign _c _c+1
        %endrep
        %assign _c 0
        %rep %2
            S_FADD_R (104+_c), (104+_c), (112+_c), CTRL_WAIT(((_c & 3) == 0) << ((_c / 4)*3), 1)
            %assign _c _c+1
        %endrep
        S_NOP CTRL_ALU(4)
        %assign _mask _mask >> 1
    %endrep
%endmacro

%macro DELTA_STEP 3
    ; %1 active bank, %2 next bank, %3 columns per warp.
    S_ISETP_U32_I      CMP_GT, P4, R3, 1, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I  R4, R18, 512, R4, CTRL_WAIT(34, 1)
    S_IMAD_WIDE_U32_I  R6, R18, 512, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I  R8, R20, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I  R10, R19, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I  R12, R19, 4, R12, CTRL_ALU(6)
    DELTA_READ %2, %3, PRED_P4
    DELTA_DOT %1, %3
    %assign _c 0
    %rep %3
        S_FMUL_R (104+_c), (104+_c), (%1+16), CTRL_ALU(1)
        %assign _c _c+1
    %endrep
    %assign _c 0
    %rep %3
        S_FSUB_R (104+_c), (%1+8+_c), (104+_c), CTRL_ALU(1)
        %assign _c _c+1
    %endrep
    %assign _c 0
    %rep %3
        S_FMUL_R (104+_c), (104+_c), (%1+17), CTRL_ALU(1)
        %assign _c _c+1
    %endrep
    %assign _i 0
    %rep (4*%3)
        S_FMUL_R (32+_i), (32+_i), (%1+16), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep (4*%3)
        S_FFMA_R (32+_i), (%1+(_i & 3)), (104+_i/4), (32+_i), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    DELTA_DOT (%1+4), %3
    %assign _c 0
    %rep %3
        S_FMUL_I (104+_c), (104+_c), F32_INV_SQRT128, CTRL_ALU(1)
        %assign _c _c+1
    %endrep
    S_NOP CTRL_ALU(4)
    S_STG_E_128 R16, 0, R104, CTRL_RD(0, 1), PRED_P5
%if %3 == 8
    S_STG_E_128 R16, 16, R108, CTRL_RD(0, 1), PRED_P5
%endif
    S_IADD3_I R3, R3, -1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R19, 512, R16, CTRL_WAIT(1, 6)
%endmacro

%macro DELTA_PREFILL 2
KERNEL %1
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sk_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; sv_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; g_va (sa)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; beta_va (sb)
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_C0            R18, 0x198, CTRL_ALU(1)             ; Hk
    S_MOV_C0            R19, 0x19c, CTRL_ALU(1)             ; Hv
    S_MOV_C0            R20, 0x1a0, CTRL_ALU(1)             ; v_stride
    S_MOV_C0            R3,  0x1a4, CTRL_ALU(4)             ; T

    S_SHF_R_U32_I       R22, R0, 5, CTRL_WAIT(3, 1)         ; warp (0..3)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)  ; lane (0..31)
    S_IMAD_I            R1,  R1, 4, R22, CTRL_ALU(6)        ; warp_global = cta*4 + warp
    S_SHL_I             R1,  R1, (%2 / 4 + 1), CTRL_ALU(6)             ; v_base = warp_global * 4
    S_SHF_R_U32_I       R2,  R1, 7, CTRL_ALU(6)             ; h = v_base >> 7

    ; kh = h & (Hk - 1); k_elem = kh*128 + lane*4
    S_IADD3_I           R23, R18, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R23, R2, R23, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R21, R0, 2, CTRL_ALU(6)             ; lane * 4
    S_IMAD_I            R23, R23, 128, R21, CTRL_ALU(6)     ; kh*128 + lane*4

    S_IMAD_WIDE_U32_I   R4,  R23, 4, R4,  CTRL_ALU(1)       ; q_ptr (16B aligned)
    S_IMAD_WIDE_U32_I   R6,  R23, 4, R6,  CTRL_ALU(1)       ; k_ptr (16B aligned)
    S_IMAD_WIDE_U32_I   R8,  R1,  4, R8,  CTRL_ALU(1)       ; v_ptr (16B aligned!)
    S_IMAD_WIDE_U32_I   R10, R2,  4, R10, CTRL_ALU(1)       ; g_ptr
    S_IMAD_WIDE_U32_I   R12, R2,  4, R12, CTRL_ALU(1)       ; beta_ptr
    S_IMAD_WIDE_U32_I   R16, R1,  4, R16, CTRL_ALU(1)       ; out_ptr (16B aligned!)
    S_IMAD_I            R23, R1, 128, R21, CTRL_ALU(6)      ; v_base*128 + lane*4
    S_IMAD_WIDE_U32_I   R14, R23, 4, R14, CTRL_ALU(6)       ; state_ptr (16B aligned)

    %assign _c 0
    %rep %2
        S_LDG_E_128 (32+4*_c), R14, (512*_c), CTRL_WR(2+(_c / 4), 1)
        %assign _c _c+1
    %endrep
    S_ISETP_U32_I CMP_EQ, P5, R0, 0, CTRL_ALU(6)
    DELTA_READ 64, %2, PRED_PT
    S_NOP CTRL_WAIT(12, 1)
.loop:
    DELTA_STEP 64, 84, %2
    S_BRA .done, PRED_NP4, CTRL_ALU(5)
    DELTA_STEP 84, 64, %2
    S_BRA .loop, PRED_P4, CTRL_ALU(5)
.done:
    %assign _c 0
    %rep %2
        S_STG_E_128 R14, (512*_c), (32+4*_c), CTRL_ALU(4)
        %assign _c _c+1
    %endrep
    FINISH
%endmacro
DELTA_PREFILL k_delta128_prefill, 8

; ============================================================================
; 9a. k_moe_bucket_p1_cnt
;     Parallel 64-CTA VOTE.ANY + POPC Expert Histogram (1 warp per expert!).
;     grid = (ceil(experts / 4), 1, 1), block = 128, regs = 32, shmem = 1024
;     c0[0x160] u64 s_ids_va
;     c0[0x168] u64 s_exp_cnt_va
;     c0[0x170] u32 total_slots
;     c0[0x174] u32 experts
; ============================================================================
KERNEL k_moe_bucket_p1_cnt
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; s_ids_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; s_exp_cnt_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; total_slots
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)              ; experts
    S_MOV_I             R18, 1,    CTRL_ALU(4)

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(3, 1) ; lane (0..31)
    S_SHF_R_U32_I       R3, R0, 5,  CTRL_ALU(6)               ; warp (0..3)
    S_IMAD_I            R10, R1, 4, R3, CTRL_ALU(6)           ; e = cta*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R10, R9, CTRL_YLD(13)     ; warp-uniform!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(1)            ; s_ids_ptr = s_ids_va + lane*4
    S_IMAD_WIDE_U32_I   R6, R10, 4, R6, CTRL_ALU(1)           ; &s_exp_cnt[e]
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_ALU(1)        ; P5 = (lane == 0)
    S_MOV_I             R11, 0, CTRL_ALU(1)                   ; cnt = 0
    S_MOV_I             R12, 0, CTRL_ALU(6)                   ; base = 0

.b1_lp:
    S_IADD3_R           R13, R12, R2, RZ, CTRL_ALU(6)         ; s = base + lane
    S_ISETP_U32_R       CMP_LT, P0, R13, R8, CTRL_YLD(13)     ; P0 = (s < total_slots)
    S_LDG_E             R14, R4, 0, CTRL_WR_RD_WAIT(0, 1, 0, 4), PRED_P0
    S_IADD3_I           R12, R12, 32, RZ, CTRL_ALU(1)         ; base += 32
    S_IMAD_WIDE_U32_I   R4, R18, 128, R4, CTRL_WAIT(2, 1)     ; s_ids_ptr += 128B (wait rd bar 1)
    S_MOV_I             R14, 0xffffffff, CTRL_ALU(6), PRED_NP0
    S_NOP               CTRL_WAIT(1, 1)                       ; wait bar 0 (id)
    S_ISETP_U32_R       CMP_EQ, P1, R14, R10, CTRL_YLD(13)    ; P1 = (id == e)
    S_VOTE_ANY          R15, P2, P1, CTRL_YLD(13)             ; R15=ballot(P1), P2=any(P1)
    S_BRA               .b1_next, PRED_NP2, CTRL_ALU(5)       ; WARP-UNIFORM skip (~88%!)
    S_POPC              R16, R15, CTRL_WR(2, 4)               ; pop = popc(mask) (bar 2)
    S_IADD3_R           R11, R11, R16, RZ, CTRL_WAIT(4, 4)    ; cnt += pop
.b1_next:
    S_ISETP_U32_R       CMP_LT, P4, R12, R8, CTRL_YLD(13)     ; warp-uniform!
    S_BRA               .b1_lp, PRED_P4, CTRL_ALU(5)

    S_STG_E             R6, 0, R11, CTRL_ALU(6), PRED_P5
    FINISH

; ============================================================================
; 9b. k_moe_bucket_p2_scan
;     Ping-pong Kogge-Stone Exclusive Prefix Sum over <=256 Experts (~2 us!).
;     grid = (1, 1, 1), block = 256, regs = 32, shmem = 2048
;     c0[0x160] u64 s_exp_cnt_va
;     c0[0x168] u64 s_exp_off_va
;     c0[0x170] u32 experts (<= 256)
; ============================================================================
KERNEL k_moe_bucket_p2_scan
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)                ; s_exp_cnt_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                ; s_exp_off_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(4)                ; experts

    S_SHL_I             R12, R0, 2, CTRL_WAIT(1, 6)           ; tid * 4 (smem_off)
    S_ISETP_U32_R       CMP_LT, P0, R0, R8, CTRL_YLD(13)      ; P0 = (tid < experts) (PERSISTENT!)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(6)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 4), PRED_P0
    S_MOV_I             R10, 0, CTRL_ALU(6), PRED_NP0
    S_NOP               CTRL_WAIT(1, 1)
    S_MOV_R             R11, R10, CTRL_ALU(1)                 ; save orig_cnt
    S_STS               R12, 0, R10, CTRL_ALU(6)
    S_MOV_I             R13, 0,     CTRL_ALU(1)               ; src_base
    S_MOV_I             R14, 0x400, CTRL_ALU(6)               ; dst_base
    S_BAR_SYNC          CTRL_ALU(6)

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
        S_BAR_SYNC      CTRL_WAIT(WB120(8), 6)          ; SM120: STS read R17/R19 (3.7)
        %assign _d (_d << 1)
    %endrep

    S_ISUB_R            R17, R17, R11, CTRL_ALU(6)            ; exclusive off = inc - orig_cnt
    S_STG_E             R6, 0, R17, CTRL_ALU(6), PRED_P0
    S_EXIT              PRED_NP0, CTRL_ALU(4)
    ; Expert e starts at job e + floor(off / 64). Adjacent endpoints
    ; partition the table even for empty experts and partially filled tiles.
    S_SHF_R_U32_I       R18, R17, 6, CTRL_ALU(1)
    S_IADD3_R           R19, R17, R11, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R19, 6, CTRL_ALU(1)
    S_IADD3_R           R21, R18, R0, RZ, CTRL_ALU(6)
    S_ISUB_R            R19, R19, R18, CTRL_ALU(1)
    S_MOV_C0            R22, 0x168, CTRL_ALU(1)
    S_MOV_C0            R23, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R21, 16, R22, CTRL_ALU(1)
    S_MOV_R             R24, R0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_R             R26, R11, CTRL_ALU(1)
    S_MOV_R             R27, R17, CTRL_ALU(6)
.jobs:
    S_STG_E_128         R22, 2048, R24, CTRL_RD(2, 1)
    S_IADD3_I           R19, R19, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R19, 0xffffffff, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_IADD3_I           R25, R25, 64, RZ, CTRL_WAIT(4, 1)
    S_MOV_I             R28, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R28, 16, R22, CTRL_ALU(6)
    S_BRA               .jobs, PRED_PT, CTRL_ALU(5)
    FINISH

; ============================================================================
; 9c. k_moe_bucket_p3_scatter
;     Parallel 64-CTA Atomic-Free Deterministic VOTE.ANY + POPC Scatter!
;     grid = (ceil(experts / 4), 1, 1), block = 128, regs = 48, shmem = 1024
;     c0[0x160] u64 s_ids_va
;     c0[0x168] u64 s_prob_va
;     c0[0x170] u64 s_exp_cnt_va
;     c0[0x178] u64 s_exp_off_va
;     c0[0x180] u64 s_sorted_tok_va
;     c0[0x188] u64 s_sorted_slot_va
;     c0[0x190] u64 s_sorted_prob_va
;     c0[0x198] u32 total_slots
;     c0[0x19c] u32 experts
;     c0[0x1a0] u32 topk
;     c0[0x1a4] u32 magic_topk
; ============================================================================
KERNEL k_moe_bucket_p3_scatter
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)               ; s_ids_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)               ; s_prob_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x170, CTRL_ALU(1)               ; s_exp_cnt_va
    S_MOV_C0            R33, 0x174, CTRL_ALU(1)
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)               ; s_exp_off_va
    S_MOV_C0            R37, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)               ; s_sorted_tok_va
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)               ; s_sorted_slot_va
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)               ; s_sorted_prob_va
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8,  0x198, CTRL_ALU(1)               ; total_slots
    S_MOV_C0            R9,  0x19c, CTRL_ALU(1)               ; experts
    S_MOV_C0            R11, 0x1a0, CTRL_ALU(1)               ; topk
    S_MOV_C0            R12, 0x1a4, CTRL_ALU(1)               ; magic_topk
    S_MOV_I             R18, 1,     CTRL_ALU(4)

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(3, 1) ; lane (0..31)
    S_SHF_R_U32_I       R3, R0, 5,  CTRL_ALU(6)               ; warp (0..3)
    S_IMAD_I            R10, R1, 4, R3, CTRL_ALU(6)           ; e = cta*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R10, R9, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R32, R10, 4, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R10, 4, R36, CTRL_ALU(6)
    S_LDG_E             R23, R32, 0, CTRL_WR(0, 1)            ; cnt = s_exp_cnt[e]
    S_LDG_E             R22, R36, 0, CTRL_WR(0, 4)            ; out_pos = s_exp_off[e]
    S_NOP               CTRL_WAIT(1, 1)
    S_ISETP_U32_I       CMP_EQ, P0, R23, 0, CTRL_YLD(13)      ; warp-uniform early exit!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Precompute lane_mask_lt = (1 << lane) - 1, P6 = (topk == 1), s_ids_ptr += lane*4
    S_SHF_L_U32_R       R24, R18, R2, RZ, CTRL_ALU(6)         ; 1 << lane (low 32 bits of SHF.L.U32!)
    S_IADD3_I           R24, R24, -1, RZ, CTRL_ALU(1)         ; (1 << lane) - 1
    S_ISETP_U32_I       CMP_EQ, P6, R11, 1, CTRL_ALU(1)       ; P6 = (topk == 1) (PERSISTENT!)
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(1)            ; s_ids_ptr
    S_MOV_I             R19, 0, CTRL_ALU(6)                   ; base = 0

.b3_lp:
    S_IADD3_R           R13, R19, R2, RZ, CTRL_ALU(6)         ; s = base + lane
    S_ISETP_U32_R       CMP_LT, P0, R13, R8, CTRL_YLD(13)     ; P0 = (s < total_slots)
    S_LDG_E             R23, R4, 0, CTRL_WR_RD_WAIT(0, 1, 0, 4), PRED_P0
    S_IADD3_I           R19, R19, 32, RZ, CTRL_ALU(1)         ; base += 32
    S_IMAD_WIDE_U32_I   R4, R18, 128, R4, CTRL_WAIT(2, 1)     ; s_ids_ptr += 128B
    S_MOV_I             R23, 0xffffffff, CTRL_ALU(6), PRED_NP0
    S_NOP               CTRL_WAIT(1, 1)                       ; wait bar 0 (id)
    S_ISETP_U32_R       CMP_EQ, P1, R23, R10, CTRL_YLD(13)    ; P1 = (id == e)
    S_VOTE_ANY          R26, P2, P1, CTRL_YLD(13)             ; R26=mask, P2=any(P1)
    S_BRA               .b3_next, PRED_NP2, CTRL_ALU(5)       ; WARP-UNIFORM skip (~88%!)

    S_LOP3_R            R27, R26, R24, LOP3_AND, CTRL_ALU(6)  ; mask & lane_mask_lt
    S_POPC              R28, R26, CTRL_WR(2, 2)               ; tot  = popc(mask)
    S_POPC              R29, R27, CTRL_WR_WAIT(2, 4, 4)               ; rank = popc(mask & lt)
    S_IMAD_WIDE_U32_R   R30, R13, R12, RZ, CTRL_ALU(6)        ; R31 = s // topk (topk>=2)
    S_SEL_R             R31, R13, R31, P6, CTRL_ALU(1)        ; tok = (topk==1) ? s : R31
    S_IMAD_WIDE_U32_I   R32, R13, 4, R6, CTRL_ALU(6), PRED_P1 ; &s_prob[s]
    S_LDG_E             R34, R32, 0, CTRL_WR(3, 4), PRED_P1   ; prob = s_prob[s] (bar 3)

    S_IADD3_R           R25, R22, R29, RZ, CTRL_WAIT(4, 1)    ; dst = out_pos + rank (wait bar 2)
    S_IADD3_R           R22, R22, R28, RZ, CTRL_ALU(6)        ; out_pos += tot
    S_IMAD_WIDE_U32_I   R36, R25, 4, R14, CTRL_ALU(1), PRED_P1 ; &s_sorted_tok[dst]
    S_IMAD_WIDE_U32_I   R38, R25, 4, R16, CTRL_ALU(1), PRED_P1 ; &s_sorted_slot[dst]
    S_IMAD_WIDE_U32_I   R40, R25, 4, R20, CTRL_ALU(6), PRED_P1 ; &s_sorted_prob[dst]
    S_NOP               CTRL_WAIT(8, 1)                       ; wait bar 3 (prob)
    S_STG_E             R36, 0, R31, CTRL_RD(4, 1), PRED_P1   ; store tok
    S_STG_E             R38, 0, R13, CTRL_RD(4, 1), PRED_P1   ; store slot
    S_STG_E             R40, 0, R34, CTRL_RD(4, 4), PRED_P1   ; store prob
    S_NOP               CTRL_WAIT(16, 1)                      ; wait STG rd bar 4

.b3_next:
    S_ISETP_U32_R       CMP_LT, P4, R19, R8, CTRL_YLD(13)     ; warp-uniform!
    S_BRA               .b3_lp, PRED_P4, CTRL_ALU(5)
    FINISH

; ============================================================================
; 10. k_attn_gate_256_prefill
;     4-Query-Per-Warp Shared-KV FlashAttention + Fused Interleaved Sigmoid Gate!
;     4 warps/CTA (= 16 queries/CTA), ZERO SMEM merge, ZERO BAR.SYNC,
;     4x KV cache reuse per load, 4-way batched SHFL.BFLY (5 barriers/4 queries),
;     128-bit coalesced LDG.E.128 / STG.E.128 across all Q, K, V, Gate, Out!
;     grid = (nhead, ceil(B / 16), 1), block = 128, regs = 128, shmem = 1024
;     c0[0x160] u64 sq_va           ([B, nhead * 256] f32)
;     c0[0x168] u64 k_cache_va      ([max_seq, nkv * 256] f32)
;     c0[0x170] u64 v_cache_va      ([max_seq, nkv * 256] f32)
;     c0[0x178] u64 sqkv_va         ([B, nhead * 512] interleaved Q+gate f32)
;     c0[0x180] u64 out_va          ([B, nhead * 256] f32)
;     c0[0x188] u64 state_va        ([+4] = u32 start_pos)
;     c0[0x190] u32 nhead
;     c0[0x194] u32 nkv
;     c0[0x198] u32 gqa_shift
;     c0[0x19c] f32 scale           (1.0 / sqrt(256))
;     c0[0x1a0] u32 B               (batch)
; ============================================================================
%macro ATTN256_PF_STORE_Q 3
    ; %1 = q_idx (0..3), %2 = O_base reg (64/72/80/88), %3 = l_reg (100..103)
    S_IADD3_I           R20, R1, %1, RZ, CTRL_WAIT(32, 6)     ; b_cur = b0 + q_idx (wait prev STG bar 5)
    S_ISETP_U32_R       CMP_GE, P0, R20, R3, CTRL_YLD(13)     ; warp-uniform!
    S_BRA               .apf_done, PRED_P0, CTRL_ALU(5)

    S_MUFU              MUFU_RCP, R21, %3, CTRL_WR(0, 1)      ; inv_l (bar 0)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)               ; sqkv_va
    S_MOV_C0            R25, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x180, CTRL_ALU(1)               ; out_va
    S_MOV_C0            R27, 0x184, CTRL_ALU(1)
    S_IMAD_R            R22, R20, R117, R2, CTRL_ALU(1)       ; qh_idx = b_cur*nhead + q_h
    S_SHL_I             R23, R0, 2, CTRL_ALU(6)               ; lane * 4 (>=6c before IMAD!)
    S_IMAD_I            R20, R22, 256, R23, CTRL_ALU(1)       ; out elem
    S_IMAD_I            R22, R22, 512, R23, CTRL_ALU(6)       ; gate base elem
    S_IADD3_I           R22, R22, 256, RZ, CTRL_ALU(6)        ; + 256 (interleaved gate!)
    S_IMAD_WIDE_U32_I   R24, R22, 4, R24, CTRL_ALU(1)         ; gate_ptr
    S_IMAD_WIDE_U32_I   R26, R20, 4, R26, CTRL_ALU(6)         ; out_ptr

    S_LDG_E_128         R16, R24, 0,   CTRL_WR(1, 1)          ; gate[0..3] (bar 1)
    S_LDG_E_128         R28, R24, 512, CTRL_WR(2, 4)          ; gate[4..7] (bar 2)

    ; Wave 1: gate[0..3] -> sigmoid * inv_l * O[0..3]
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R18, R18, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(3, 2)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR_WAIT(3, 8, 2)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR_WAIT(3, 8, 2)
    S_MUFU              MUFU_EX2, R19, R19, CTRL_WR_WAIT(3, 8, 4)

    ; Overlap Wave 2 mul -log2e + EX2 while Wave 1 EX2 finishes!
    S_FMUL_I            R28, R28, F32_NEG_LOG2E, CTRL_WAIT(4, 1)
    S_FMUL_I            R29, R29, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R30, R30, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R31, R31, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(4, 2)
    S_MUFU              MUFU_EX2, R29, R29, CTRL_WR_WAIT(4, 16, 2)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR_WAIT(4, 16, 2)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR_WAIT(4, 16, 4)

    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R18, R18, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R19, R19, F32_ONE, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(3, 2)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR_WAIT(3, 8, 2)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR_WAIT(3, 8, 2)
    S_MUFU              MUFU_RCP, R19, R19, CTRL_WR_WAIT(3, 8, 4)

    S_FADD_I            R28, R28, F32_ONE, CTRL_WAIT(16, 1)
    S_FADD_I            R29, R29, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R30, R30, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_ONE, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R28, R28, CTRL_WR(4, 2)
    S_MUFU              MUFU_RCP, R29, R29, CTRL_WR_WAIT(4, 16, 2)
    S_MUFU              MUFU_RCP, R30, R30, CTRL_WR_WAIT(4, 16, 2)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR_WAIT(4, 16, 4)

    ; Wait bar 0 (inv_l) + bar 3 (sig[0..3]) = mask 9
    S_FMUL_R            R16, R16, R21, CTRL_WAIT(9, 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R21, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R21, CTRL_ALU(1)
    S_FMUL_R            %2+0, %2+0, R16, CTRL_ALU(1)
    S_FMUL_R            %2+1, %2+1, R17, CTRL_ALU(1)
    S_FMUL_R            %2+2, %2+2, R18, CTRL_ALU(1)
    S_FMUL_R            %2+3, %2+3, R19, CTRL_ALU(6)
    S_STG_E_128         R26, 0, %2+0, CTRL_RD(5, 1)

    ; Wait bar 4 (sig[4..7]) = mask 16
    S_FMUL_R            R28, R28, R21, CTRL_WAIT(16, 1)
    S_FMUL_R            R29, R29, R21, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R21, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R21, CTRL_ALU(1)
    S_FMUL_R            %2+4, %2+4, R28, CTRL_ALU(1)
    S_FMUL_R            %2+5, %2+5, R29, CTRL_ALU(1)
    S_FMUL_R            %2+6, %2+6, R30, CTRL_ALU(1)
    S_FMUL_R            %2+7, %2+7, R31, CTRL_ALU(6)
    S_STG_E_128         R26, 512, %2+4, CTRL_RD(5, 4)
%endmacro

%macro ATTN_GATE_PREFILL 2
KERNEL %1
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)         ; q_h
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(2, 1)         ; b_tile (16 queries/CTA)
    S_MOV_C0            R4,  0x188, CTRL_ALU(1)               ; state_va
    S_MOV_C0            R5,  0x18c, CTRL_ALU(1)
    S_MOV_C0            R117, 0x190, CTRL_ALU(1)              ; nhead (preserved!)
    S_MOV_C0            R10, 0x194, CTRL_ALU(1)               ; nkv
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)               ; scale
    S_MOV_C0            R3,  0x1a0, CTRL_ALU(1)               ; B
    S_MOV_I             R15, 1, CTRL_ALU(1)
    S_MOV_I             R116, F32_NEG_BIG, CTRL_ALU(1)

    ; Zero all 32 O accumulators R64..R95 + init m0..3, l0..3
    %assign _oi 64
    %rep 32
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R96,  F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R97,  F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R98,  F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R99,  F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R100, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R101, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R102, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R103, F32_ZERO, CTRL_ALU(4)

    S_LDG_E             R12, R4, 4, CTRL_WR_RD_WAIT(3, 5, 0, 4) ; start_pos (bar 3, rd=bar 5)

    S_SHF_R_U32_I       R16, R0, 5, CTRL_WAIT(7, 1)           ; warp (0..3)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)    ; lane (0..31)
    S_IMAD_I            R1,  R1, 4, R16, CTRL_ALU(6)          ; cta_y*4 + warp
    S_SHL_I             R1,  R1, 2, CTRL_ALU(6)               ; b0 = (cta_y*4 + warp) * 4
    S_ISETP_U32_R       CMP_GE, P0, R1, R3, CTRL_YLD(13)      ; warp-uniform exit!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Load Q0..Q3 (clamped to B-1 for partial tail warps) into R32..R63 on bar 4!
    S_MOV_C0            R4, 0x160, CTRL_WAIT(32, 1)           ; sq_va (wait rd bar 5)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_IADD3_I           R17, R3, -1, RZ, CTRL_ALU(1)          ; B - 1
    S_SHL_I             R18, R0, 2, CTRL_ALU(1)               ; lane * 4
    S_SHL_I             R19, R117, 10, CTRL_ALU(6)            ; q_tok_bytes = nhead * 256 * 4

    ; q0 ptr = sq_va + ((b0 * nhead + q_h) * 256 + lane*4) * 4
    S_IMAD_R            R20, R1, R117, R2, CTRL_ALU(6)
    S_IMAD_I            R20, R20, 256, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R20, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R32, R4, 0,   CTRL_WR_RD_WAIT(4, 5, 0, 1)
    S_LDG_E_128         R36, R4, 512, CTRL_WR_RD_WAIT(4, 5, 0, 4)

    ; q1..q3: advance R4 by q_tok_bytes ONLY if b0+i < B (clamps to last valid token!)
    S_IADD3_I           R21, R1, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R3, CTRL_YLD(13)
    S_IMAD_WIDE_U32_R   R4, R15, R19, R4, CTRL_WAIT(32, 6), PRED_P0
    S_LDG_E_128         R40, R4, 0,   CTRL_WR_RD_WAIT(4, 5, 0, 1)
    S_LDG_E_128         R44, R4, 512, CTRL_WR_RD_WAIT(4, 5, 0, 4)

    S_IADD3_I           R21, R1, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R3, CTRL_YLD(13)
    S_IMAD_WIDE_U32_R   R4, R15, R19, R4, CTRL_WAIT(32, 6), PRED_P0
    S_LDG_E_128         R48, R4, 0,   CTRL_WR_RD_WAIT(4, 5, 0, 1)
    S_LDG_E_128         R52, R4, 512, CTRL_WR_RD_WAIT(4, 5, 0, 4)

    S_IADD3_I           R21, R1, 3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R21, R3, CTRL_YLD(13)
    S_IMAD_WIDE_U32_R   R4, R15, R19, R4, CTRL_WAIT(32, 6), PRED_P0
    S_LDG_E_128         R56, R4, 0,   CTRL_WR_RD_WAIT(4, 5, 0, 1)
    S_LDG_E_128         R60, R4, 512, CTRL_WR_RD_WAIT(4, 5, 0, 4)

    ; Compute kv_head = q_h >> gqa_shift
    S_MOV_C0            R20, 0x198, CTRL_ALU(6)               ; gqa_shift
    S_MOV_R             R22, R2, CTRL_ALU(1)                  ; kh = q_h
.apf_sh:
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_BRA               .apf_sh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R22, R22, 1, CTRL_ALU(1)
    S_IADD3_I           R20, R20, -1, RZ, CTRL_ALU(6)
    S_BRA               .apf_sh, PRED_PT, CTRL_ALU(5)
.apf_sh_done:

    ; Compute q_max0..3 = start_pos + b0 + 0..3 and t_end = start_pos + min(b0+3, B-1)
    S_IADD3_R           R12, R12, R1, RZ, CTRL_WAIT(8, 6)     ; q_max0 = start_pos + b0 (wait bar 3)
    S_IADD3_I           R13, R12, 1, RZ, CTRL_ALU(1)          ; q_max1
    S_IADD3_I           R14, R12, 2, RZ, CTRL_ALU(1)          ; q_max2
    S_IADD3_I           R118, R12, 3, RZ, CTRL_ALU(1)         ; q_max3
    S_IADD3_I           R23, R1, 3, RZ, CTRL_ALU(6)           ; b0 + 3
    S_ISETP_U32_R       CMP_GT, P0, R23, R17, CTRL_YLD(13)    ; (b0+3) > (B-1)
    S_SEL_R             R23, R17, R23, P0, CTRL_ALU(6)        ; min(b0+3, B-1)
    S_ISUB_R            R23, R23, R1, CTRL_ALU(6)             ; delta (0..3)
    S_IADD3_R           R9,  R12, R23, RZ, CTRL_ALU(1)        ; t_end = q_max0 + delta

    ; Setup k_ptr (R4:R5), v_ptr (R6:R7), kv_tok_bytes (R10 = nkv * 1024), t (R8 = 0)
    S_SHL_I             R10, R10, (8 + %2 / 2), CTRL_ALU(1)             ; nkv * 256 * 4
    S_MOV_C0            R4, 0x168, CTRL_WAIT(32, 1)           ; k_cache_va (wait Q rd bar 5)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)                ; v_cache_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_IMAD_I            R22, R22, 256, R18, CTRL_ALU(6)       ; kh*256 + lane*4
    S_IMAD_WIDE_U32_I   R4, R22, %2, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R22, %2, R6, CTRL_ALU(1)
    S_MOV_I             R8, 0, CTRL_ALU(6)                    ; t = 0
    S_NOP               CTRL_WAIT(16, 1)                      ; wait Q0..Q3 load (bar 4)

.apf_lp:
    ; Load K[t] (bar 1) and V[t] (bar 2) ONCE for all 4 queries!
    KV_LOAD4            R16, R4, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %2
    KV_LOAD4            R20, R4, 512, CTRL_WR_RD_WAIT(1, 0, 0, 1), %2
    KV_LOAD4            R24, R6, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %2
    KV_LOAD4            R28, R6, 512, CTRL_WR_RD_WAIT(2, 0, 0, 4), %2

    S_IMAD_WIDE_U32_R   R4, R15, R10, R4, CTRL_WAIT(1, 1)     ; k_ptr += kv_tok_bytes (wait rd bar 0)
    S_IMAD_WIDE_U32_R   R6, R15, R10, R6, CTRL_ALU(1)         ; v_ptr += kv_tok_bytes
    S_ISETP_U32_R       CMP_LE, P2, R8, R12, CTRL_ALU(1)      ; P2 = (t <= q_max0) (warp-uniform!)

%if %2 == 2
    KV_EXPAND4 R16, 2
    KV_EXPAND4 R20, 0
    KV_EXPAND4 R24, 4
    KV_EXPAND4 R28, 0
%endif
    ; 4-way interleaved s0..s3 = dot(Q0..Q3, K[t]) (wait bar 1 = mask 2, ZERO pipeline bubbles!)
    S_FMUL_R            R104, R32, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R105, R40, R16, CTRL_ALU(1)
    S_FMUL_R            R106, R48, R16, CTRL_ALU(1)
    S_FMUL_R            R107, R56, R16, CTRL_ALU(1)
    %assign _k 1
    %rep 7
        S_FFMA_R        R104, (32+_k), (16+_k), R104, CTRL_ALU(1)
        S_FFMA_R        R105, (40+_k), (16+_k), R105, CTRL_ALU(1)
        S_FFMA_R        R106, (48+_k), (16+_k), R106, CTRL_ALU(1)
        %if _k == 7
            S_FFMA_R    R107, (56+_k), (16+_k), R107, CTRL_ALU(6)
        %else
            S_FFMA_R    R107, (56+_k), (16+_k), R107, CTRL_ALU(1)
        %endif
        %assign _k (_k + 1)
    %endrep

    ; 5-step 4-way BATCHED SHFL.BFLY for s0..s3 (5 barriers instead of 20!)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R108, R104, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R109, R105, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R110, R106, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R111, R107, _d, CTRL_WR(3, 4)
        S_FADD_R        R104, R104, R108, CTRL_WAIT(8, 1)
        S_FADD_R        R105, R105, R109, CTRL_ALU(1)
        S_FADD_R        R106, R106, R110, CTRL_ALU(1)
        S_FADD_R        R107, R107, R111, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    ; Scale s0..s3 *= scale
    S_FMUL_R            R104, R104, R11, CTRL_ALU(1)
    S_FMUL_R            R105, R105, R11, CTRL_ALU(1)
    S_FMUL_R            R106, R106, R11, CTRL_ALU(1)
    S_FMUL_R            R107, R107, R11, CTRL_ALU(4)

    ; Fast-path skip causal mask when t <= q_max0 (warp-uniform, ~99% of iterations!)
    S_BRA               .apf_no_mask, PRED_P2, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P3, R8, R12, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R8, R13, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P5, R8, R14, CTRL_YLD(13)
    S_FSEL_R            R104, R116, R104, P3, CTRL_ALU(1)
    S_FSEL_R            R105, R116, R105, P4, CTRL_ALU(1)
    S_FSEL_R            R106, R116, R106, P5, CTRL_ALU(6)

.apf_no_mask:
    ; 4-query pipelined online softmax update!
    S_FMAX_R            R112, R96, R104, CTRL_ALU(1)
    S_FMAX_R            R113, R97, R105, CTRL_ALU(1)
    S_FMAX_R            R114, R98, R106, CTRL_ALU(1)
    S_FMAX_R            R115, R99, R107, CTRL_ALU(6)          ; FMNMX->FADD >= 5c!

    S_FSUB_R            R108, R96, R112, CTRL_ALU(1)          ; m0 - nm0
    S_FSUB_R            R109, R97, R113, CTRL_ALU(1)
    S_FSUB_R            R110, R98, R114, CTRL_ALU(1)
    S_FSUB_R            R111, R99, R115, CTRL_ALU(1)
    S_FSUB_R            R104, R104, R112, CTRL_ALU(1)         ; s0 - nm0
    S_FSUB_R            R105, R105, R113, CTRL_ALU(1)
    S_FSUB_R            R106, R106, R114, CTRL_ALU(1)
    S_FSUB_R            R107, R107, R115, CTRL_ALU(1)

    S_FMUL_I            R108, R108, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R109, R109, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R110, R110, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R111, R111, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R104, R104, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R105, R105, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R106, R106, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R107, R107, F32_LOG2E, CTRL_ALU(4)

    S_MOV_R             R96, R112, CTRL_ALU(1)                ; m = nm
    S_MOV_R             R97, R113, CTRL_ALU(1)
    S_MOV_R             R98, R114, CTRL_ALU(1)
    S_MOV_R             R99, R115, CTRL_ALU(1)

    S_MUFU              MUFU_EX2, R108, R108, CTRL_WR(3, 2)   ; alpha0..3 (bar 3)
    S_MUFU              MUFU_EX2, R109, R109, CTRL_WR_WAIT(3, 8, 2)
    S_MUFU              MUFU_EX2, R110, R110, CTRL_WR_WAIT(3, 8, 2)
    S_MUFU              MUFU_EX2, R111, R111, CTRL_WR_WAIT(3, 8, 1)
    S_MUFU              MUFU_EX2, R104, R104, CTRL_WR(4, 2)   ; p0..3 (bar 4)
    S_MUFU              MUFU_EX2, R105, R105, CTRL_WR_WAIT(4, 16, 2)
    S_MUFU              MUFU_EX2, R106, R106, CTRL_WR_WAIT(4, 16, 2)
    S_MUFU              MUFU_EX2, R107, R107, CTRL_WR_WAIT(4, 16, 4)

    ; Wait bar 2 (V[t]) + bar 3 (alpha) + bar 4 (p) = mask 28!
    S_FFMA_R            R100, R100, R108, R104, CTRL_WAIT(28, 1)
    S_FFMA_R            R101, R101, R109, R105, CTRL_ALU(1)
    S_FFMA_R            R102, R102, R110, R106, CTRL_ALU(1)
    S_FFMA_R            R103, R103, R111, R107, CTRL_ALU(1)

    ; 32-way interleaved O = O * alpha + V[t] * p (ZERO pipeline bubbles!)
    %assign _k 0
    %rep 8
        S_FMUL_R        (64+_k), (64+_k), R108, CTRL_ALU(1)
        S_FMUL_R        (72+_k), (72+_k), R109, CTRL_ALU(1)
        S_FMUL_R        (80+_k), (80+_k), R110, CTRL_ALU(1)
        S_FMUL_R        (88+_k), (88+_k), R111, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep
    %assign _k 0
    %rep 8
        S_FFMA_R        (64+_k), (24+_k), R104, (64+_k), CTRL_ALU(1)
        S_FFMA_R        (72+_k), (24+_k), R105, (72+_k), CTRL_ALU(1)
        S_FFMA_R        (80+_k), (24+_k), R106, (80+_k), CTRL_ALU(1)
        S_FFMA_R        (88+_k), (24+_k), R107, (88+_k), CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep

    S_IADD3_I           R8, R8, 1, RZ, CTRL_ALU(6)            ; t++
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_YLD(13)      ; t <= t_end (warp-uniform!)
    S_BRA               .apf_lp, PRED_P1, CTRL_ALU(5)

    ; Epilogue: normalize by inv_l, multiply by sigmoid(gate), 128-bit coalesced store!
    ATTN256_PF_STORE_Q  0, 64, R100
    ATTN256_PF_STORE_Q  1, 72, R101
    ATTN256_PF_STORE_Q  2, 80, R102
    ATTN256_PF_STORE_Q  3, 88, R103

.apf_done:
    S_NOP               CTRL_WAIT(32, 1)                      ; wait final STG rd bar 5
    FINISH
%endmacro
ATTN_GATE_PREFILL k_attn_gate_256_prefill, 4
ATTN_GATE_PREFILL k_attn_gate_256_prefill_half, 2

; Convert a GGUF Q8_0 matrix to byte and scale planes within each row.
KERNEL k_q8_planar
    S_S2R              R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R              R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R              R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0           R4, 0x160, CTRL_ALU(1)
    S_MOV_C0           R5, 0x164, CTRL_ALU(1)
    S_MOV_C0           R6, 0x168, CTRL_ALU(1)
    S_MOV_C0           R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0           R8, 0x170, CTRL_ALU(1)
    S_MOV_C0           R9, 0x174, CTRL_ALU(6)
    S_IMAD_I           R10, R1, 256, R0, CTRL_WAIT(7, 6)
    S_SHF_R_U32_I      R11, R10, 5, CTRL_ALU(1)
    S_LOP3_I           R12, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I      CMP_EQ, P0, R12, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R  R4, R2, R9, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R  R6, R2, R9, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I  R6, R11, 34, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I  R14, R12, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I  R16, R10, 1, R4, CTRL_ALU(1)
    S_IMAD_I           R13, R11, 2, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I  R18, R13, 1, R4, CTRL_ALU(6)
    S_LDG_E_U8         R20, R14, 2, CTRL_WR(0, 1)
    S_LDG_E_U16        R21, R6, 0, CTRL_WR(1, 4), PRED_P0
    S_STG_E_U8         R16, 0, R20, CTRL_WAIT(1, 1)
    S_STG_E_U16        R18, 0, R21, CTRL_WAIT(2, 6), PRED_P0
    FINISH

; ============================================================================
; P3. k_gemm_q5k_hmma_sm86
;     Ampere SM86 Tensor Core HMMA.16816.F32.F16 GEMM for Native GGUF Q5_K!
;     Reuses EMIT_PF_Q4K_UNPACK_HDR + EMIT_PF_Q5K_DEQUANT_16_STORE (16B aligned).
;     grid = (M / 64, ceil(B / 64), 1), block = 128, regs = 128, shmem = 0x4000, smem_cfg = 17
; ============================================================================
%assign PF_Q5K_PACKED 0
%ifdef SASS_SM120
%ifdef PP_Q5K
    %assign PF_Q5K_PACKED 1
%endif
%endif

; At superblock boundaries qh is 32 bytes before this lane's qs.
; Fetch it with the header and keep R120:R123 live for all four pairs.
%macro EMIT_PF_Q5K_PREFETCH 0-1 PRED_PT
    S_LDG_E_128         R52, R106, 0, CTRL_WR(1, 1), %1
    S_LDG_E_128         R120, R108, -32, CTRL_WR(1, 1), %1
%endmacro

; Advance the chunk before unpacking the high half, so the loop
; predicates can be computed while the packed X stores are pending.
%macro EMIT_PF_Q5K_HIGH_STAGE 0
    S_LOP3_I            R12, R110, 3, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(1)
    EMIT_PF_Q5K_DEQUANT_16_STORE 1, 0, 0x2000, 1
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R12, 3, CTRL_ALU(1)
%endmacro

KERNEL k_gemm_q5k_hmma_sm86
    EMIT_PF_GEMM_64x64_SETUP

%if !PF_Q5K_PACKED
    S_ISETP_U32_I       CMP_NE, P6, R14, 0, CTRL_ALU(1)     ; P6 = (half != 0) (PERSISTENT!)
%endif
    S_SHL_I             R20, R14, 4, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 48, RZ, CTRL_ALU(6)       ; 48 + half * 16
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_qs_ptr
    S_SHF_R_U32_I       R111, R15, 6, CTRL_ALU(1)           ; n_chunks = K / 64
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; k_chunk = 0
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)       ; +1024h2
    S_MOV_I             R115, 0xe400e400, CTRL_ALU(1)       ; -1024h2
%if PF_Q5K_PACKED
    S_MOV_I             R116, 0x54545454, CTRL_ALU(1)
%else
    S_MOV_I             R116, 0x54005400, CTRL_ALU(1)       ; +64h2
%endif
    S_MOV_I             R117, 0xd400d400, CTRL_ALU(1)       ; -64h2
    S_MOV_I             R118, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R119, F32_MAGIC_B1, CTRL_ALU(6)

    ; --- Prologue: super-block 0 hdr + chunk 0 qs + X_lo -> Stage 0 ---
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

.q5g_lp:
    ; Phase A: Compute Stage 0 (16 HMMAs), prefetch X_hi -> Stage 1 (0x2000)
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
    S_BRA               .q5g_no_pf, PRED_NP4, CTRL_ALU(5)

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

.q5g_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB 0x2000
    S_BRA               .q5g_ep, PRED_NP4, CTRL_ALU(5)

    S_BRA               .q5g_same_sb, PRED_NP5, CTRL_ALU(5)
    EMIT_PF_Q4K_UNPACK_HDR 2
%if !PF_Q5K_PACKED
    S_LDG_E_128         R52, R106, 16, CTRL_WR(1, 1), PRED_NP6
    S_LDG_E_128         R52, R106, 32, CTRL_WR(1, 1), PRED_P6
%endif
.q5g_same_sb:
    EMIT_PF_Q5K_DEQUANT_16_STORE 0, 3, 0, PF_Q5K_PACKED
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .q5g_lp, PRED_PT, CTRL_ALU(5)

.q5g_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE q5g

; ============================================================================
; P4. k_gemm_q6k_hmma_sm86
;     Ampere SM86 Tensor Core HMMA.16816.F32.F16 GEMM for Native GGUF Q6_K!
;     2B-aligned LDG.E.U16 (zero alignment restriction for 210B Q6_K blocks!).
;     grid = (M / 64, ceil(B / 64), 1), block = 128, regs = 128, shmem = 0x4000, smem_cfg = 17
; ============================================================================
%ifdef SASS_SM120
%ifdef PP_Q6K
%define PF_Q6K_SCALED_ADDR
%endif
%endif

%macro EMIT_PF_Q6K_LOAD 0
%ifdef PF_Q6K_SCALED_ADDR
    ; Q6_K step bits 2 and 0 select the 64B half and 32B stripe of ql.
    S_LOP3_I            R26, R110, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R20, R110, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R110, 7, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R23, R113, 1, CTRL_ALU(1)
    S_LOP3_I            R21, R110, 4, LOP3_AND, CTRL_ALU(2)
    S_IMAD_I            R24, R20, 2, R113, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R26, 0, CTRL_ALU(1)
    S_IMAD_I            R25, R22, 2, R113, CTRL_ALU(2)
    S_IADD3_I           R23, R21, 16, R23, CTRL_ALU(2)      ; qh in units of 8B
    S_IADD3_R           R24, R21, R24, RZ, CTRL_ALU(1)      ; ql in units of 16B
    S_IADD3_I           R25, R25, 192, RZ, CTRL_ALU(2)      ; signed scale in bytes
    S_IMAD_WIDE_U32_I   R120, R23, 8, R106, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R108, R24, 16, R106, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R122, R25, 1, R106, CTRL_ALU(4)
%else
    ; Compute ql/qh/sc pointers for R110 (k_step) in current superblock R106:107
    S_LOP3_I            R20, R110, 7, LOP3_AND, CTRL_ALU(6) ; step_in_sb (0..7)
    S_SHF_R_U32_I       R21, R20, 2, CTRL_ALU(1)            ; n_half (0..1)
    S_LOP3_I            R22, R20, 1, LOP3_AND, CTRL_ALU(6)  ; q_sub & 1
    S_SHL_I             R23, R21, 6, CTRL_ALU(1)            ; n_half * 64
    S_SHL_I             R24, R22, 5, CTRL_ALU(1)            ; (q_sub & 1) * 32
    S_SHL_I             R25, R113, 4, CTRL_ALU(6)           ; half * 16
    S_IADD3_R           R23, R23, R24, R25, CTRL_ALU(6)     ; ql_off
    S_IMAD_WIDE_U32_I   R108, R23, 1, R106, CTRL_ALU(1)     ; ql_ptr
    S_SHL_I             R24, R21, 5, CTRL_ALU(6)            ; n_half * 32
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)
    S_IADD3_I           R24, R24, 128, RZ, CTRL_ALU(6)      ; qh_off
    S_IMAD_WIDE_U32_I   R120, R24, 1, R106, CTRL_ALU(1)     ; qh_ptr
    S_SHL_I             R24, R20, 1, CTRL_ALU(6)            ; step_in_sb * 2
    S_IADD3_R           R24, R24, R113, RZ, CTRL_ALU(6)
    S_IADD3_I           R24, R24, 192, RZ, CTRL_ALU(6)      ; sc_off
    S_IMAD_WIDE_U32_I   R122, R24, 1, R106, CTRL_ALU(6)     ; sc_ptr
%endif

    S_LDG_E_U16         R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_U16         R49, R108, 2,  CTRL_WR(0, 1)
    S_LDG_E_U16         R50, R108, 4,  CTRL_WR(0, 1)
    S_LDG_E_U16         R51, R108, 6,  CTRL_WR(0, 1)
    S_LDG_E_U16         R52, R108, 8,  CTRL_WR(0, 1)
    S_LDG_E_U16         R53, R108, 10, CTRL_WR(0, 1)
    S_LDG_E_U16         R54, R108, 12, CTRL_WR(0, 1)
    S_LDG_E_U16         R55, R108, 14, CTRL_WR(0, 1)
%ifdef PF_Q6K_SCALED_ADDR
    ; Each group of four BK32 steps shares its high bits. R56:R63
    ; survive both HMMA and dequant; each split starts at step zero.
    %assign %%i 0
    %rep 8
        S_LDG_E_U16     R56+%%i, R120, 2*%%i, CTRL_WR(0, 1), PRED_P2
        %assign %%i %%i+1
    %endrep
%else
    S_LDG_E_U16         R56, R120, 0,  CTRL_WR(0, 1)
    S_LDG_E_U16         R57, R120, 2,  CTRL_WR(0, 1)
    S_LDG_E_U16         R58, R120, 4,  CTRL_WR(0, 1)
    S_LDG_E_U16         R59, R120, 6,  CTRL_WR(0, 1)
    S_LDG_E_U16         R60, R120, 8,  CTRL_WR(0, 1)
    S_LDG_E_U16         R61, R120, 10, CTRL_WR(0, 1)
    S_LDG_E_U16         R62, R120, 12, CTRL_WR(0, 1)
    S_LDG_E_U16         R63, R120, 14, CTRL_WR(0, 1)
%endif
    S_LDG_E_S8          R116, R122, 0,  CTRL_WR(1, 1)
    S_LDG_E_U16         R117, R106, 208, CTRL_WR(1, 1)
%endmacro

%macro EMIT_PF_Q6K_DEQUANT_16_STORE 0
    ; Wait bar 0 (ql/qh) + bar 1 (sc/d) + bar 5 (prev STS) = mask 35
    S_LOP3_I            R12, R110, 2, LOP3_AND, CTRL_WAIT(35, 1)
    S_LOP3_I            R13, R110, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R13, 0, CTRL_ALU(1)

    ; Pack 8x u16 -> 4x u32 (ql in R48..51, qh in R52..55)
    S_PRMT_I            R48, R48, 0x5410, R49, CTRL_ALU(1)
    S_PRMT_I            R49, R50, 0x5410, R51, CTRL_ALU(1)
    S_PRMT_I            R50, R52, 0x5410, R53, CTRL_ALU(1)
    S_PRMT_I            R51, R54, 0x5410, R55, CTRL_ALU(1)
    S_PRMT_I            R52, R56, 0x5410, R57, CTRL_ALU(1)
    S_PRMT_I            R53, R58, 0x5410, R59, CTRL_ALU(1)
    S_PRMT_I            R54, R60, 0x5410, R61, CTRL_ALU(1)
    S_PRMT_I            R55, R62, 0x5410, R63, CTRL_ALU(4)

    ; Align ql nibbles (>>4 if P2) and qh 2-bit pairs (>>4 if P2, >>2 if P3)
    S_SHF_R_U32_I       R48, R48, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R49, R49, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R50, R50, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R51, R51, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R52, R52, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R53, R53, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R54, R54, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R55, R55, 4, CTRL_ALU(4), PRED_P2

    S_SHF_R_U32_I       R52, R52, 2, CTRL_ALU(1), PRED_P3
    S_SHF_R_U32_I       R53, R53, 2, CTRL_ALU(1), PRED_P3
    S_SHF_R_U32_I       R54, R54, 2, CTRL_ALU(1), PRED_P3
    S_SHF_R_U32_I       R55, R55, 2, CTRL_ALU(4), PRED_P3

    ; Combine q6 = (ql & 0xf) | ((qh & 0x3) << 4)
    S_LOP3_I            R52, R52, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R53, R53, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R54, R54, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R55, R55, 0x03030303, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R52, R52, 4, CTRL_ALU(1)
    S_SHL_I             R53, R53, 4, CTRL_ALU(1)
    S_SHL_I             R54, R54, 4, CTRL_ALU(1)
    S_SHL_I             R55, R55, 4, CTRL_ALU(4)
    S_LOP3_3I           R48, R48, 0x0f0f0f0f, R52, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R49, 0x0f0f0f0f, R53, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R50, 0x0f0f0f0f, R54, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R51, 0x0f0f0f0f, R55, LOP3_AB_OR_C, CTRL_ALU(4)

    ; Compute d_sc_h2 in R14
    S_F16_TO_F32_H0     R15, R117, CTRL_ALU(1)
    S_I2F_S32           R14, R116, CTRL_ALU(6)
    S_FMUL_R            R14, R15, R14, CTRL_ALU(6)
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)

    ; Unpack 16 u8 q6 -> 8 FP16x2 -> (q6 - 32) * d_sc
%ifdef PF_Q6K_SCALED_ADDR
    ; Byte 5 is 0x64 from R114: form the FP16 bias in the permutation.
    S_PRMT_I            R0, R48, 0x5150, R114, CTRL_ALU(1)
    S_PRMT_I            R1, R48, 0x5352, R114, CTRL_ALU(1)
    S_PRMT_I            R2, R49, 0x5150, R114, CTRL_ALU(1)
    S_PRMT_I            R3, R49, 0x5352, R114, CTRL_ALU(1)
    S_PRMT_I            R4, R50, 0x5150, R114, CTRL_ALU(1)
    S_PRMT_I            R5, R50, 0x5352, R114, CTRL_ALU(1)
    S_PRMT_I            R6, R51, 0x5150, R114, CTRL_ALU(1)
    S_PRMT_I            R7, R51, 0x5352, R114, CTRL_ALU(4)

%else
    S_PRMT_I            R0, R48, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R1, R48, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R2, R49, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R3, R49, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R4, R50, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, R50, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R6, R51, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, R51, 0x4342, RZ, CTRL_ALU(4)

    S_LOP3_R            R0, R0, R114, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R1, R1, R114, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R2, R2, R114, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R3, R3, R114, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R4, R4, R114, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R5, R5, R114, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R6, R6, R114, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R7, R7, R114, LOP3_OR, CTRL_ALU(4)

%endif
    S_HADD2_R           R0, R0, R115, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R115, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R115, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R115, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R115, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R115, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R115, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R115, CTRL_ALU(4)

    S_HMUL2_R           R0, R0, R14, CTRL_ALU(1)
    S_HMUL2_R           R1, R1, R14, CTRL_ALU(1)
    S_HMUL2_R           R2, R2, R14, CTRL_ALU(1)
    S_HMUL2_R           R3, R3, R14, CTRL_ALU(1)
    S_HMUL2_R           R4, R4, R14, CTRL_ALU(1)
    S_HMUL2_R           R5, R5, R14, CTRL_ALU(1)
    S_HMUL2_R           R6, R6, R14, CTRL_ALU(1)
    S_HMUL2_R           R7, R7, R14, CTRL_ALU(6)

    S_STS_128           R100, 0, R0, CTRL_RD(5, 1)
    S_STS_128           R101, 0, R4, CTRL_RD(5, 2)
%endmacro

KERNEL k_gemm_q6k_hmma_sm86
    EMIT_PF_GEMM_64x64_SETUP

    S_MOV_R             R113, R14, CTRL_ALU(1)              ; half (PERSISTENT!)
    S_SHF_R_U32_I       R111, R15, 5, CTRL_ALU(1)           ; n_steps = K / 32
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; k_step = 0
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)       ; +1024.0h2
    S_MOV_I             R115, 0xe420e420, CTRL_ALU(6)       ; -1056.0h2

    ; --- Prologue: step 0 -> Stage 0 ---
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

.q6g_lp:
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .q6g_no_pf, PRED_NP4, CTRL_ALU(5)

    S_LOP3_I            R0, R110, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R106, R112, Q6K_BLOCK_BYTES, R106, CTRL_ALU(6), PRED_P5
    EMIT_PF_Q6K_LOAD
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.q6g_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .q6g_ep, PRED_NP4, CTRL_ALU(5)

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
    S_BRA               .q6g_lp, PRED_PT, CTRL_ALU(5)

.q6g_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE q6g

; ============================================================================
; P5. k_moe_grouped_iq4xs_hmma
;     Fused Grouped IQ4_XS Gate+Up+SwiGLU Tensor Core HMMA for Qwen4-35B-A3B!
;     Same 256-thread dual-CTA layout as k_moe_grouped_q4k_hmma; stores 64-byte
;     FP32 IQ4_NL LUT at SMEM 0x8000 (shmem = 0x8100, smem_cfg = 17).
; ============================================================================
%macro EMIT_PF_IQ4XS_DEQUANT_16_STORE 0
    ; Wait bar 0 (qs in R48..51) + bar 1 (hdr in R56..57) + bar 5 (prev STS) = mask 35
    S_LOP3_I            R12, R110, 7, LOP3_AND, CTRL_WAIT(35, 6) ; ib (0..7)
    ; ls_lo = (R57 >> (ib * 4)) & 0xf, ls_hi = (R56 >> (16 + ib * 2)) & 3
    ; Compute without variable shift using 3-bit predicated shifts on R12!
    S_LOP3_I            R13, R12, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R12, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R15, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R13, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R14, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R15, 0, CTRL_YLD(13)

    S_MOV_R             R16, R57, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R56, 16, CTRL_ALU(4)
    S_SHF_R_U32_I       R16, R16, 16, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R17, R17, 8,  CTRL_ALU(4), PRED_P2
    S_SHF_R_U32_I       R16, R16, 8,  CTRL_ALU(1), PRED_P3
    S_SHF_R_U32_I       R17, R17, 4,  CTRL_ALU(4), PRED_P3
    S_SHF_R_U32_I       R16, R16, 4,  CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       R17, R17, 2,  CTRL_ALU(4), PRED_P5

    S_LOP3_I            R16, R16, 0x0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 0x03, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(6) ; ls (0..63)
    ; Exact int->f32 without XU I2FP: (0x4b000000 | ls) - 8388640.0f = float(ls - 32)
    S_LOP3_I            R16, R16, 0x4b000000, LOP3_OR, CTRL_ALU(1)
    S_F16_TO_F32_H0     R15, R56, CTRL_ALU(6)               ; d
    S_FADD_I            R16, R16, 0xcb000020, CTRL_ALU(6)   ; float(ls - 32)
    S_FMUL_R            R15, R15, R16, CTRL_ALU(6)          ; dl = d * (ls - 32)

    ; Select low (half==0) or high (half==1, P2 reused!) nibbles of R48..R51
    S_ISETP_U32_I       CMP_NE, P2, R63, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R48, R48, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R49, R49, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R50, R50, 4, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R51, R51, 4, CTRL_ALU(4), PRED_P2

    ; Dequantize 16 nibbles (4 words R48..R51) via SMEM LUT at 0x8000 -> R0..R7 FP16x2
    %assign _w 0
    %rep 4
        %assign _src (48 + _w)
        %assign _dst (_w * 2)
        S_LOP3_I        R16, _src, 0x0f, LOP3_AND, CTRL_ALU(1)
        S_SHF_R_U32_I   R17, _src, 8, CTRL_ALU(1)
        S_SHF_R_U32_I   R18, _src, 16, CTRL_ALU(1)
        S_SHF_R_U32_I   R19, _src, 24, CTRL_ALU(4)
        S_LOP3_I        R17, R17, 0x0f, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I        R18, R18, 0x0f, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I        R19, R19, 0x0f, LOP3_AND, CTRL_ALU(4)
        S_SHL_I         R16, R16, 2, CTRL_ALU(1)
        S_SHL_I         R17, R17, 2, CTRL_ALU(1)
        S_SHL_I         R18, R18, 2, CTRL_ALU(1)
        S_SHL_I         R19, R19, 2, CTRL_ALU(4)
        S_LOP3_I        R16, R16, 0x5000, LOP3_OR, CTRL_ALU(1)
        S_LOP3_I        R17, R17, 0x5000, LOP3_OR, CTRL_ALU(1)
        S_LOP3_I        R18, R18, 0x5000, LOP3_OR, CTRL_ALU(1)
        S_LOP3_I        R19, R19, 0x5000, LOP3_OR, CTRL_ALU(6)
        S_LDS           R20, R16, 0, CTRL_WR(2, 1)
        S_LDS           R21, R17, 0, CTRL_WR(2, 1)
        S_LDS           R22, R18, 0, CTRL_WR(2, 1)
        S_LDS           R23, R19, 0, CTRL_WR(2, 4)
        S_FMUL_R        R20, R20, R15, CTRL_WAIT(4, 1)
        S_FMUL_R        R21, R21, R15, CTRL_ALU(1)
        S_FMUL_R        R22, R22, R15, CTRL_ALU(1)
        S_FMUL_R        R23, R23, R15, CTRL_ALU(6)
        S_F32_TO_F16_PACK _dst,       R21, R20, CTRL_ALU(1)
        S_F32_TO_F16_PACK (_dst + 1), R23, R22, CTRL_ALU(1)
        %assign _w (_w + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    S_STS_128           R100, 0, R0, CTRL_RD(5, 1)
    S_STS_128           R101, 0, R4, CTRL_RD(5, 2)
%endmacro

KERNEL k_moe_grouped_iq4xs_hmma
%ifdef SASS_SM120
    S_CCTL_IVALL                                        ; SM120: L1 invalidate before X loads (PORTING_SM120 3.6)
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm_idx
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; tile desc idx
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)

    ; Initialize 16-entry FP32 IQ4_NL LUT at SMEM 0x5000 (unused during K-loop, fits inside 0x8000!)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_WAIT_YLD(1, 13)
    S_MOV_I             R16, 0x5000, CTRL_ALU(1)
    S_MOV_I             R17, 0xc2fe0000, CTRL_ALU(4)        ; -127.0
    S_STS               R16, 0,  R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0xc2d00000, CTRL_WAIT(32, 4)   ; -104.0
    S_STS               R16, 4,  R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0xc2a60000, CTRL_WAIT(32, 4)   ; -83.0
    S_STS               R16, 8,  R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0xc2820000, CTRL_WAIT(32, 4)   ; -65.0
    S_STS               R16, 12, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0xc2440000, CTRL_WAIT(32, 4)   ; -49.0
    S_STS               R16, 16, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0xc20c0000, CTRL_WAIT(32, 4)   ; -35.0
    S_STS               R16, 20, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0xc1b00000, CTRL_WAIT(32, 4)   ; -22.0
    S_STS               R16, 24, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0xc1200000, CTRL_WAIT(32, 4)   ; -10.0
    S_STS               R16, 28, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0x3f800000, CTRL_WAIT(32, 4)   ; +1.0
    S_STS               R16, 32, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0x41500000, CTRL_WAIT(32, 4)   ; +13.0
    S_STS               R16, 36, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0x41c80000, CTRL_WAIT(32, 4)   ; +25.0
    S_STS               R16, 40, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0x42180000, CTRL_WAIT(32, 4)   ; +38.0
    S_STS               R16, 44, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0x42540000, CTRL_WAIT(32, 4)   ; +53.0
    S_STS               R16, 48, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0x428a0000, CTRL_WAIT(32, 4)   ; +69.0
    S_STS               R16, 52, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0x42b20000, CTRL_WAIT(32, 4)   ; +89.0
    S_STS               R16, 56, R17, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R17, 0x42e20000, CTRL_WAIT(32, 4)   ; +113.0
    S_STS               R16, 60, R17, CTRL_RD(5, 2), PRED_P0
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    S_LOP3_I            R18, R0, 128, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 127, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R18, R18, 7, CTRL_ALU(6)

    ; Load compact tile descriptor
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R2, 16, R6, CTRL_WAIT(4, 6)
    S_LDG_E_128         R116, R6, 2048, CTRL_WR(4, 4)
    S_MOV_R             R2,   R116, CTRL_WAIT(16, 1)
    S_MOV_R             R113, R117, CTRL_ALU(1)
    S_MOV_R             R120, R118, CTRL_ALU(1)
    S_MOV_R             R121, R119, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R113, R120, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R15,  0x198, CTRL_ALU(1)            ; M
    S_MOV_C0            R62,  0x19c, CTRL_ALU(1)            ; K
    S_MOV_C0            R16,  0x1a0, CTRL_ALU(1)            ; W_row_stride
    S_MOV_C0            R122, 0x168, CTRL_ALU(1)            ; W_gate_va
    S_MOV_C0            R123, 0x16c, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R18, 0, CTRL_YLD(13)
    S_MOV_C0            R122, 0x178, CTRL_ALU(1), PRED_P6   ; W_up_va for warps 0..3
    S_MOV_C0            R123, 0x17c, CTRL_ALU(1), PRED_P6
    S_MOV_I             R112, 1, CTRL_ALU(4)

    S_SHF_R_U32_I       R124, R0, 1, CTRL_WAIT(11, 1)       ; row_ld
    S_LOP3_I            R63, R0, 1, LOP3_AND, CTRL_ALU(1)   ; half
    S_SHF_R_U32_I       R111, R62, 5, CTRL_ALU(6)           ; n_steps = K / 32

    S_IMAD_I            R17, R1, 64, R124, CTRL_ALU(6)
    S_IMAD_R            R17, R2, R15, R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R122, R17, R16, R122, CTRL_ALU(6)   ; g_blk_base

    S_MOV_R             R13, R124, CTRL_ALU(1)
    S_MOV_R             R14, R63, CTRL_ALU(4)
    EMIT_PF_SMEM_SWIZZLE_OFFSETS
    S_IADD3_R           R96,  R96,  R18, RZ, CTRL_ALU(1)
    S_IADD3_R           R97,  R97,  R18, RZ, CTRL_ALU(1)
    S_IADD3_R           R100, R100, R18, RZ, CTRL_ALU(1)
    S_IADD3_R           R101, R101, R18, RZ, CTRL_ALU(1)
    S_IMAD_I            R125, R24, 32, R113, CTRL_ALU(6)
    S_ISUB_R            R125, R120, R125, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LE, P1, R125, 16, CTRL_YLD(13)

    %assign _acc_i 64
    %rep 32
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep

    S_MOV_R             R106, R122, CTRL_ALU(1)
    S_MOV_R             R107, R123, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R108, R112, 8, R122, CTRL_ALU(1)    ; g_qs_ptr = blk + 8
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; k_step = 0

    S_IADD3_R           R18, R113, R124, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R18, R120, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_NE, P0, RZ, 0, CTRL_YLD(13), PRED_NP6
    S_IADD3_R           R18, R121, R18, RZ, CTRL_ALU(6)
    S_MOV_C0            R4,  0x190, CTRL_ALU(1)
    S_MOV_C0            R5,  0x194, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R4,  R18, 4, R4, CTRL_ALU(6), PRED_P0
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_LDG_E             R19, R4, 0, CTRL_WR(4, 1), PRED_P0
    S_MOV_C0            R104, 0x170, CTRL_ALU(1)
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_SHL_I             R20,  R63, 4, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(16, 1)
    S_IMAD_R            R19,  R19, R62, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R104, R19, 4, R104, CTRL_ALU(6)

    ; --- Prologue: step 0 hdr + qs + X -> Stage 0 ---
    S_LDG_E_64          R56, R106, 0,  CTRL_WR(1, 1)
    S_LDG_E_64          R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_64          R50, R108, 8,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_IQ4XS_DEQUANT_16_STORE
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.iq4m_k_lp:
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .iq4m_no_pf, PRED_NP4, CTRL_ALU(5)

    S_LOP3_I            R0, R110, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R106, R112, 136, R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 24,  R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 16,  R108, CTRL_ALU(6), PRED_NP5

    S_LDG_E_64          R56, R106, 0,  CTRL_WR(1, 1), PRED_P5
    S_LDG_E_64          R48, R108, 0,  CTRL_WR(0, 1)
    S_LDG_E_64          R50, R108, 8,  CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.iq4m_no_pf:
    EXPERT_HMMA 0
    S_BRA               .iq4m_ep, PRED_NP4, CTRL_ALU(5)

    EMIT_PF_IQ4XS_DEQUANT_16_STORE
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
    S_BRA               .iq4m_k_lp, PRED_PT, CTRL_ALU(5)

.iq4m_ep:
    EMIT_PF_TRANSPOSE_TO_SMEM 1
    S_ISETP_U32_I       CMP_NE, P6, R18, 0, CTRL_WAIT_YLD(6, 13)
    S_EXIT              PRED_P6, CTRL_ALU(5)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)
    S_MOV_I             R44, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R45, F32_POS_80, CTRL_ALU(4)

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(6)

.iq4m_ep_lp:
    S_IADD3_R           R26, R113, R20, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R120, CTRL_YLD(13)
    S_BRA               .iq4m_ep_tile_end, PRED_NP0, CTRL_ALU(5)

    S_IADD3_R           R26, R121, R26, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)

    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)
    S_LDS_128           R36, R23, 0x4000, CTRL_WR(1, 4)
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
    S_FMUL_R            R40, R36, R40, CTRL_WAIT(59, 1)
    S_FMUL_R            R41, R37, R41, CTRL_ALU(1)
    S_FMUL_R            R42, R38, R42, CTRL_ALU(1)
    S_FMUL_R            R43, R39, R43, CTRL_ALU(4)
    S_FMUL_R            R32, R32, R40, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R41, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R42, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R43, CTRL_ALU(4)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)
    S_IADD3_I           R20, R20, 8, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 8, CTRL_YLD(13)
    S_BRA               .iq4m_ep_lp, PRED_P1, CTRL_ALU(5)
.iq4m_ep_tile_end:
    S_NOP               CTRL_WAIT(4, 1)
    FINISH

; ============================================================================
; P6. k_gemm_bf16_hmma_sm86
;     Ampere SM86 Tensor Core HMMA.16816.F32.F16 GEMM for BF16 Weights
;     (accelerates Qwen4 ple_key 8192x2048 & ple_value 2048x2048!).
;     grid = (M / 64, ceil(B / 64), 1), block = 128, regs = 128, shmem = 0x4000, smem_cfg = 17
; ============================================================================
%macro EMIT_PF_BF16_W_PACK_STORE 0
    S_NOP               CTRL_WAIT(33, 1)                    ; wait bar 0 (W) + bar 5 (prev STS)
    %assign _bi 0
    %rep 2
        %assign _bs (48 + _bi * 4)
        %assign _bd (_bi * 4)
        S_SHL_I             R16, (_bs + 0), 16, CTRL_ALU(1)
        S_LOP3_I            R17, (_bs + 0), 0xffff0000, LOP3_AND, CTRL_ALU(1)
        S_SHL_I             R18, (_bs + 1), 16, CTRL_ALU(1)
        S_LOP3_I            R19, (_bs + 1), 0xffff0000, LOP3_AND, CTRL_ALU(1)
        S_SHL_I             R20, (_bs + 2), 16, CTRL_ALU(1)
        S_LOP3_I            R21, (_bs + 2), 0xffff0000, LOP3_AND, CTRL_ALU(1)
        S_SHL_I             R22, (_bs + 3), 16, CTRL_ALU(1)
        S_LOP3_I            R23, (_bs + 3), 0xffff0000, LOP3_AND, CTRL_ALU(6)
        S_F32_TO_F16_PACK   (_bd + 0), R17, R16, CTRL_ALU(1)
        S_F32_TO_F16_PACK   (_bd + 1), R19, R18, CTRL_ALU(1)
        S_F32_TO_F16_PACK   (_bd + 2), R21, R20, CTRL_ALU(1)
        S_F32_TO_F16_PACK   (_bd + 3), R23, R22, CTRL_ALU(6)
        %assign _bi (_bi + 1)
    %endrep
    S_STS_128           R100, 0, R0, CTRL_RD(5, 1)
    S_STS_128           R101, 0, R4, CTRL_RD(5, 2)
%endmacro

KERNEL k_gemm_bf16_hmma_sm86
    EMIT_PF_GEMM_64x64_SETUP

    ; Advance g_blk_ptr by half * 16 * 2 = half * 32 bytes
    S_SHL_I             R20, R14, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R106, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R111, R15, 5, CTRL_ALU(1)           ; n_steps = K / 32
    S_MOV_I             R110, 0, CTRL_ALU(6)

    ; --- Prologue ---
    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_PF_BF16_W_PACK_STORE
    EMIT_PF_PACK_STORE_X16 16

    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.bf16g_lp:
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .bf16g_no_pf, PRED_NP4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R106, R112, 64, R106, CTRL_ALU(6)
    S_LDG_E_128         R48, R106, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R52, R106, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.bf16g_no_pf:
    EMIT_PF_HMMA_64x64_BK32_DB
    S_BRA               .bf16g_ep, PRED_NP4, CTRL_ALU(5)

    EMIT_PF_BF16_W_PACK_STORE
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
    S_BRA               .bf16g_lp, PRED_PT, CTRL_ALU(5)

.bf16g_ep:
    EMIT_PF_GEMM_64x64_EPILOGUE bf16g
