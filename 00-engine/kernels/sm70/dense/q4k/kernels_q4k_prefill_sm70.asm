; ============================================================================
; kernels_q4k_prefill_sm70.asm - Hand-Assembled NVIDIA Volta SM70 (GV100)
;                                Tensor Core HMMA.884.F32.F32 Prefill GEMMs
;                                for Native Q8_0, Q4_K, and Q6_K Weights!
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; Unified Volta Tensor Core GEMM Architecture (all 3 quant formats):
;   - Tile: BM = 64 (W rows M), BN = 64 (X tokens B), BK = 32
;   - CTA:  128 threads = 4 warps = 2x2 warp grid (each warp: 32x32 FP32 accs)
;   - SMEM: 16 KB (0x4000), 2 double-buffered stages of 8 KB (0x2000) each:
;       Stage s: +0x0000..+0x0FFF smem_W[64][32] f16 (XOR swizzled, 0 conflicts)
;                +0x1000..+0x1FFF smem_X[64][32] f16 (XOR swizzled, 0 conflicts)
;   - Regs: 128 (max_R = 124 -> 124 + 3 = 127 <= 128 Volta limit; 4 CTAs/SM!)
;   - Epilogue: Direct coalesced STG.E.64 (0 SMEM transpose, 0 extra BAR.SYNC!)
;               Supports B bounds check, optional ldY stride, optional add_res!
;   - cbuf0 ABI (identical across Q8_0, Q4_K, Q6_K!):
;       0x160 u64 Y_va           [B, ldY] f32 row-major
;       0x168 u64 W_va           [M, W_row_stride] Split-SoA Q8_0 / Q4_K / Q6_K
;       0x170 u64 X_va           [B, K] f16 row-major!
;       0x178 u64 state_va       ([+16] = u32 batch_B)
;       0x180 u32 M              (multiple of 64)
;       0x184 u32 K              (multiple of 256)
;       0x188 u32 W_row_stride   (Q8_0: K+K/16, Q4_K: (K/256)*160, Q6_K: (K/256)*210)
;       0x18c u32 add_res        (0=store, non-zero=Y += acc)
;       0x190 u32 ldY            (0 -> M, else row stride in floats)
;       0x194 u32 swizzle_xy     (0 -> ctaid.x=bm, ctaid.y=bn; 1 -> swapped)
; ============================================================================

global k_gemm_q8_0_hmma_sm70
global k_gemm_q4_k_hmma_sm86
global k_gemm_q6_k_hmma_sm86
global k_gemm_q4_k_hmma_64x128
global k_gemm_q6_k_hmma_64x128

; ============================================================================
; SHARED MACRO: EMIT_VOLTA_HMMA_64x64_BK32 stage_off
; Loads 32x32 FP16 tiles from Stage (stage_off) via 16x LDS.128 (2 halves of k=16)
; and executes 128x HMMA.884.F32.F32.STEP0..3 into R64..R95:
;   R64..R71 = X0 * W0^T, R72..R79 = X0 * W1^T
;   R80..R87 = X1 * W0^T, R88..R95 = X1 * W1^T
; Uses R0..R31 (fragments) and barriers 2 (LDS) & 3 (HMMA rd/wr).
; Preserves R32..R63 and R96..R125 completely!
; ============================================================================
%macro EMIT_VOLTA_HMMA_4STEP 5
    ; args: acc_base, ax, bw, first_ctrl, last_reuse_ctrl
    ; Executes STEP0..3 for one 16x16 accumulator subtile with ptxas SM70 .reuse & stall=2!
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro EMIT_VOLTA_HMMA_K8 4
    ; args: ks_base (0 or 2), wait_mask (4 or 8), end_bar_mode (0=rd_bar, 1=wr_bar), end_bar (2 or 3)
    ; Gray-code order: (64: ax0,bw0) -> (72: ax0,bw1) -> (88: ax1,bw1) -> (80: ax1,bw0)
    %assign _ki 0
    %rep 2
        %assign _ks (%1 + _ki)
        %assign _ax0 (0  + 2*_ks)
        %assign _ax1 (8  + 2*_ks)
        %assign _bw0 (16 + 2*_ks)
        %assign _bw1 (24 + 2*_ks)
        %if _ki == 0
            EMIT_VOLTA_HMMA_4STEP 64, _ax0, _bw0, CTRL_WAIT(%2, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %else
            EMIT_VOLTA_HMMA_4STEP 64, _ax0, _bw0, CTRL_ALU(2),      (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif
        EMIT_VOLTA_HMMA_4STEP 72, _ax0, _bw1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        EMIT_VOLTA_HMMA_4STEP 88, _ax1, _bw1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %if _ki == 1
            %if %3 == 0
                EMIT_VOLTA_HMMA_4STEP 80, _ax1, _bw0, CTRL_ALU(2), CTRL_RD(%4, 2)
            %else
                EMIT_VOLTA_HMMA_4STEP 80, _ax1, _bw0, CTRL_ALU(2), CTRL_WR(%4, 2)
            %endif
        %else
            EMIT_VOLTA_HMMA_4STEP 80, _ax1, _bw0, CTRL_ALU(2), CTRL_ALU(2)
        %endif
        %assign _ki _ki+1
    %endrep
%endmacro

%macro EMIT_VOLTA_HMMA_64x64_BK32 1
    ; 4-slice K8 double-buffered LDS.128 pipeline:
    ;   Even slices (k=0..7, 16..23) -> R0,R8,R16,R24  (bar 2, mask 4)
    ;   Odd  slices (k=8..15,24..31) -> R4,R12,R20,R28 (bar 3, mask 8)
    ; Slices 1, 2, 3 LDS.128 execute 100% overlapped with 32 HMMA.884 of previous slice!
    S_LDS_128 R0,  R96,  (%1 + 0x000), CTRL_WR(2, 1)          ; Slice 0: X0[k=0..7]
    S_LDS_128 R8,  R96,  (%1 + 0x400), CTRL_WR(2, 1)          ;          X1[k=0..7]
    S_LDS_128 R16, R98,  (%1 + 0x000), CTRL_WR(2, 1)          ;          W0[k=0..7]
    S_LDS_128 R24, R98,  (%1 + 0x400), CTRL_WR(2, 1)          ;          W1[k=0..7]

    S_LDS_128 R4,  R97,  (%1 + 0x000), CTRL_WR(3, 1)          ; Slice 1: X0[k=8..15]
    S_LDS_128 R12, R97,  (%1 + 0x400), CTRL_WR(3, 1)          ;          X1[k=8..15]
    S_LDS_128 R20, R99,  (%1 + 0x000), CTRL_WR(3, 1)          ;          W0[k=8..15]
    S_LDS_128 R28, R99,  (%1 + 0x400), CTRL_WR(3, 2)          ;          W1[k=8..15]

    EMIT_VOLTA_HMMA_K8 0, 4, 0, 2                             ; Compute Slice 0 -> rd_bar 2

    S_LDS_128 R0,  R121, (%1 + 0x000), CTRL_WR_WAIT(2, 4, 1)  ; Slice 2: X0[k=16..23]
    S_LDS_128 R8,  R121, (%1 + 0x400), CTRL_WR(2, 1)          ;          X1[k=16..23]
    S_LDS_128 R16, R123, (%1 + 0x000), CTRL_WR(2, 1)          ;          W0[k=16..23]
    S_LDS_128 R24, R123, (%1 + 0x400), CTRL_WR(2, 2)          ;          W1[k=16..23]

    EMIT_VOLTA_HMMA_K8 2, 8, 0, 3                             ; Compute Slice 1 -> rd_bar 3

    S_LDS_128 R4,  R122, (%1 + 0x000), CTRL_WR_WAIT(3, 8, 1)  ; Slice 3: X0[k=24..31]
    S_LDS_128 R12, R122, (%1 + 0x400), CTRL_WR(3, 1)          ;          X1[k=24..31]
    S_LDS_128 R20, R124, (%1 + 0x000), CTRL_WR(3, 1)          ;          W0[k=24..31]
    S_LDS_128 R28, R124, (%1 + 0x400), CTRL_WR(3, 2)          ;          W1[k=24..31]

    EMIT_VOLTA_HMMA_K8 0, 4, 0, 2                             ; Compute Slice 2 -> rd_bar 2
    EMIT_VOLTA_HMMA_K8 2, 8, 1, 3                             ; Compute Slice 3 -> wr_bar 3
    S_NOP     CTRL_WAIT(12, 1)                                ; Wait bar 2 + bar 3
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_VOLTA_LOAD_X16 & EMIT_VOLTA_STORE_X16
; Loads 16 row-major FP16 activations into R32..R39 (bar 4) and writes to
; smem_X at [R102 + stage_off] & [R103 + stage_off] via 2x STS.128 (rd_bar=5).
; ============================================================================
%macro EMIT_VOLTA_LOAD_X16 0
    S_LDG_E_128 R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128 R36, R104, 16, CTRL_WR(4, 2), PRED_P0
%endmacro

%macro EMIT_VOLTA_STORE_X16 2
    S_NOP       CTRL_WAIT((%1) | 32, 1)
    S_MOV_I     R32, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R33, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R34, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R35, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R36, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R37, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R38, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R39, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128   R102, %2, R32, CTRL_RD(5, 1)
    S_STS_128   R103, %2, R36, CTRL_RD(5, 2)
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_VOLTA_GEMM_64x64_SETUP
; ============================================================================
%macro EMIT_VOLTA_GEMM_64x64_SETUP 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)

    %assign _acc_i 64
    %rep 32
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep

    S_MOV_C0            R4,  0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; W_row_stride
    S_MOV_C0            R12, 0x194, CTRL_ALU(6)             ; swizzle_xy
    S_LDG_E             R6,  R4, 16, CTRL_WR(4, 1)          ; batch_B (bar 4)
    S_MOV_I             R112, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R12, 0, CTRL_YLD(13)

    S_MOV_R             R12, R1, CTRL_WAIT(15, 6)
    S_SEL_R             R1, R2, R12, P1, CTRL_ALU(1)        ; bm_idx
    S_SEL_R             R2, R12, R2, P1, CTRL_ALU(6)        ; bn_idx

    S_SHF_R_U32_I       R13, R0, 1, CTRL_ALU(1)             ; row_ld (0..63)
    S_LOP3_I            R14, R0, 1, LOP3_AND, CTRL_ALU(6)   ; half (0..1)

    S_IMAD_I            R17, R1, 64, R13, CTRL_ALU(1)       ; m_row
    S_IMAD_I            R18, R2, 64, R13, CTRL_ALU(6)       ; b_row

    S_ISETP_U32_R       CMP_LT, P0, R18, R6, CTRL_WAIT(16, 2)

    S_MOV_C0            R106, 0x168, CTRL_ALU(1)
    S_MOV_C0            R107, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R106, R17, R16, R106, CTRL_ALU(2)

    S_MOV_C0            R104, 0x170, CTRL_ALU(1)
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_SHL_I             R19,  R14, 4, CTRL_ALU(6)           ; half * 16
    S_IMAD_R            R19,  R18, R15, R19, CTRL_ALU(6)    ; b_row * K + half * 16
    S_IMAD_WIDE_U32_I   R104, R19, 2, R104, CTRL_ALU(2)

    ; XOR-swizzled SMEM store offsets (Stage 0)
    S_SHF_R_U32_I       R20, R13, 1, CTRL_ALU(1)
    S_SHL_I             R21, R14, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R21, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R100, R13, 64, R20, CTRL_ALU(6)
    S_LOP3_I            R101, R100, 16, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R102, R100, 0x1000, RZ, CTRL_ALU(6)
    S_IADD3_I           R103, R101, 0x1000, RZ, CTRL_ALU(6)

    ; Warp coords: warp_m = warp >> 1, warp_n = warp & 1
    S_SHF_R_U32_I       R22, R0, 5, CTRL_ALU(6)
    S_SHF_R_U32_I       R23, R22, 1, CTRL_ALU(1)            ; warp_m
    S_LOP3_I            R24, R22, 1, LOP3_AND, CTRL_ALU(6)  ; warp_n

    ; Volta HMMA.884 lane bitfields
    S_LOP3_I            R25, R3, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R3, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R3, 4, CTRL_ALU(4)
    S_LOP3_I            R26, R26, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(4)

    ; row_X (Ra) = (lane&3) + bit4*4 + bit2*8, row_W (Rb) = (lane&3) + bit4*4 + bit3*8
    S_IMAD_I            R29, R28, 4, R25, CTRL_ALU(1)
    S_IMAD_I            R30, R28, 4, R25, CTRL_ALU(4)
    S_IMAD_I            R29, R26, 8, R29, CTRL_ALU(1)
    S_IMAD_I            R30, R27, 8, R30, CTRL_ALU(4)

    ; smem_X LDS offsets (R96, R97, R121, R122)
    S_SHF_R_U32_I       R31, R29, 1, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I            R31, R29, 64, R31, CTRL_ALU(6)
    S_IMAD_I            R96, R24, 0x800, R31, CTRL_ALU(6)
    S_IADD3_I           R96, R96, 0x1000, RZ, CTRL_ALU(6)
    S_LOP3_I            R97,  R96, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R121, R96, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R122, R96, 48, LOP3_XOR, CTRL_ALU(2)

    ; smem_W LDS offsets (R98, R99, R123, R124)
    S_SHF_R_U32_I       R31, R30, 1, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I            R31, R30, 64, R31, CTRL_ALU(6)
    S_IMAD_I            R98, R23, 0x800, R31, CTRL_ALU(6)
    S_LOP3_I            R99,  R98, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R123, R98, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R124, R98, 48, LOP3_XOR, CTRL_ALU(2)
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_VOLTA_64x64_EPILOGUE label_prefix
; Direct coalesced STG.E.64 of 32x32 warp accumulators R64..R95 to Y[b, m]!
; ============================================================================
%macro EMIT_VOLTA_EP_ROW 4
    S_IADD3_I           R26, R22, %2, RZ, CTRL_ALU(6)       ; b_glob
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)
    S_BRA               .%1_skip, PRED_NP0, CTRL_ALU(5)

    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; b_glob * ldY
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_WAIT(32, 6)  ; wait prev STG rd_bar 5 before overwriting R28:R29!
    S_BRA               .%1_st, PRED_NP5, CTRL_ALU(5)

    S_LDG_E_64          R32, R28, 0,  CTRL_WR(0, 1)
    S_LDG_E_64          R34, R28, 16, CTRL_WR(0, 1)
    S_LDG_E_64          R36, R28, 64, CTRL_WR(1, 1)
    S_LDG_E_64          R38, R28, 80, CTRL_WR(1, 4)
    S_FADD_R            (%3+0), (%3+0), R32, CTRL_WAIT(1, 1)
    S_FADD_R            (%3+1), (%3+1), R33, CTRL_ALU(1)
    S_FADD_R            (%3+4), (%3+4), R34, CTRL_ALU(1)
    S_FADD_R            (%3+5), (%3+5), R35, CTRL_ALU(1)
    S_FADD_R            (%4+0), (%4+0), R36, CTRL_WAIT(2, 1)
    S_FADD_R            (%4+1), (%4+1), R37, CTRL_ALU(1)
    S_FADD_R            (%4+4), (%4+4), R38, CTRL_ALU(1)
    S_FADD_R            (%4+5), (%4+5), R39, CTRL_ALU(6)
.%1_st:
    S_STG_E_64          R28, 0,  (%3+0), CTRL_RD(5, 1)
    S_STG_E_64          R28, 16, (%3+4), CTRL_RD(5, 1)
    S_STG_E_64          R28, 64, (%4+0), CTRL_RD(5, 1)
    S_STG_E_64          R28, 80, (%4+4), CTRL_RD(5, 4)
.%1_skip:
%endmacro

%macro EMIT_VOLTA_64x64_EPILOGUE 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)
    S_MOV_C0            R24, 0x194, CTRL_ALU(6)
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 1)         ; batch_B (bar 4)

    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R24, 0, CTRL_YLD(13)
    S_SEL_R             R16, R23, R16, P4, CTRL_ALU(2)

    S_MOV_R             R25, R1, CTRL_WAIT(15, 6)
    S_SEL_R             R1, R2, R25, P1, CTRL_ALU(1)        ; bm_idx
    S_SEL_R             R2, R25, R2, P1, CTRL_ALU(6)        ; bn_idx

    S_SHF_R_U32_I       R4, R0, 6, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R0, 5, CTRL_ALU(4)
    S_LOP3_I            R4, R4, 1, LOP3_AND, CTRL_ALU(1)    ; warp_m
    S_LOP3_I            R5, R5, 1, LOP3_AND, CTRL_ALU(4)    ; warp_n

    S_LOP3_I            R6,  R3, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7,  R3, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R8,  R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R9,  R3, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R3, 4, CTRL_ALU(4)
    S_LOP3_I            R8,  R8,  1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R9,  1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_ALU(4)

    S_IMAD_I            R6, R10, 4, R6, CTRL_ALU(1)
    S_IMAD_I            R7, R9,  8, R7, CTRL_ALU(4)         ; col_D
    S_IMAD_I            R6, R8,  8, R6, CTRL_ALU(4)         ; row_D

    S_IMAD_I            R22, R2, 64, R6, CTRL_ALU(1)
    S_IMAD_I            R21, R1, 64, R7, CTRL_ALU(4)
    S_IMAD_I            R22, R5, 32, R22, CTRL_ALU(1)
    S_IMAD_I            R21, R4, 32, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_WAIT(16, 6)

    EMIT_VOLTA_EP_ROW %1_r0, 0,  64, 72
    EMIT_VOLTA_EP_ROW %1_r1, 2,  66, 74
    EMIT_VOLTA_EP_ROW %1_r2, 16, 80, 88
    EMIT_VOLTA_EP_ROW %1_r3, 18, 82, 90

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

; ============================================================================
; KERNEL A: k_gemm_q8_0_hmma_sm70 (Volta SM70 HMMA.884.F32.F32 Q8_0 GEMM!)
; ============================================================================
%macro EMIT_Q8_DEQUANT_16_STORE 2
    S_PRMT_I            R14, R52, 0x1010, RZ, CTRL_WAIT(%1, 1)
    S_LOP3_I            R48, R48, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R49, R49, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R50, R50, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R51, 0x80808080, LOP3_XOR, CTRL_ALU(4)
    %assign _p 0
    %rep 8
        S_PRMT_I        _p, (R48 + (_p >> 1)), (0x4140 + (_p & 1)*0x0202), R114, CTRL_ALU(1)
        %assign _p _p+1
    %endrep
    %assign _p 0
    %rep 8
        S_HADD2_R       _p, _p, R115, CTRL_ALU(1)
        %assign _p _p+1
    %endrep
    %assign _p 0
    %rep 8
        S_HMUL2_R       _p, _p, R14, CTRL_ALU(1)
        %assign _p _p+1
    %endrep
    S_NOP               CTRL_ALU(6)
    S_STS_128           R100, %2, R0, CTRL_RD(5, 2)
    S_STS_128           R101, %2, R4, CTRL_RD(5, 2)
%endmacro

align 256
k_gemm_q8_0_hmma_sm70:
    EMIT_VOLTA_GEMM_64x64_SETUP

    S_SHL_I             R20, R14, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; w_i8_ptr
    S_IMAD_WIDE_U32_I   R106, R15, 1, R106, CTRL_ALU(1)     ; w_sc_ptr
    S_SHF_R_U32_I       R111, R15, 5, CTRL_ALU(1)           ; K / 32
    S_MOV_I             R110, 0, CTRL_ALU(1)
    S_MOV_I             R114, 0x64646464, CTRL_ALU(1)
    S_MOV_I             R115, 0xe480e480, CTRL_ALU(6)       ; -1152.0h2

    S_LDG_E_128         R48, R108, 0, CTRL_WR(0, 1)
    S_LDG_E_U16         R52, R106, 0, CTRL_WR(1, 1)
    EMIT_VOLTA_LOAD_X16
    EMIT_Q8_DEQUANT_16_STORE 3, 0
    EMIT_VOLTA_STORE_X16 16, 0
    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R106, R112, 2,  R106, CTRL_ALU(2)
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.q8g_lp:
    S_LDG_E_128         R48, R108, 0, CTRL_WR(0, 1)
    S_LDG_E_U16         R52, R106, 0, CTRL_WR(1, 1)
    EMIT_VOLTA_LOAD_X16
    EMIT_VOLTA_HMMA_64x64_BK32 0
    EMIT_Q8_DEQUANT_16_STORE 3, 0x2000
    EMIT_VOLTA_STORE_X16 16, 0x2000
    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R106, R112, 2,  R106, CTRL_ALU(1)
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)

    S_BRA               .q8g_last_mma, PRED_NP4, CTRL_ALU(5)
    S_LDG_E_128         R48, R108, 0, CTRL_WR(0, 1)
    S_LDG_E_U16         R52, R106, 0, CTRL_WR(1, 1)
    EMIT_VOLTA_LOAD_X16
.q8g_last_mma:
    EMIT_VOLTA_HMMA_64x64_BK32 0x2000
    S_BRA               .q8g_ep, PRED_NP4, CTRL_ALU(5)
    EMIT_Q8_DEQUANT_16_STORE 3, 0
    EMIT_VOLTA_STORE_X16 16, 0
    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R108, R112, 32, R108, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R106, R112, 2,  R106, CTRL_ALU(1)
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .q8g_lp, PRED_PT, CTRL_ALU(5)

.q8g_ep:
    EMIT_VOLTA_64x64_EPILOGUE q8g

; ============================================================================
; KERNEL B: k_gemm_q4_k_hmma_sm86 (Volta SM70 HMMA.884.F32.F32 Q4_K GEMM!)
; ============================================================================
%macro EMIT_SM70_Q4K_UNPACK_HDR 1
    %assign _j 0
    %rep 4
        %if _j == 0
            S_SHF_R_U32_I (R41+2*_j), (R57+2*_j), 8, CTRL_WAIT(%1, 1)
        %else
            S_SHF_R_U32_I (R41+2*_j), (R57+2*_j), 8, CTRL_ALU(1)
        %endif
        S_LOP3_3I (R40+2*_j), (R57+2*_j), 0x003f003f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 4
        S_LOP3_3I (R41+2*_j), (R41+2*_j), 0x003f003f, R114, LOP3_AB_OR_C, CTRL_ALU(1)
        S_HADD2_R (R40+2*_j), (R40+2*_j), R115, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 4
        S_HADD2_R (R41+2*_j), (R41+2*_j), R115, CTRL_ALU(1)
        S_HMUL2_R (R40+2*_j), (R40+2*_j), R56, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 4
        %if _j == 3
            S_HMUL2_R (R41+2*_j), (R41+2*_j), R56, CTRL_ALU(6)
        %else
            S_HMUL2_R (R41+2*_j), (R41+2*_j), R56, CTRL_ALU(1)
        %endif
        %assign _j _j+1
    %endrep
%endmacro

%macro EMIT_SM70_Q4K_DEQ_STORE 4
    S_PRMT_I R14, (R40 + 2*%4 + %1), 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I R15, (R40 + 2*%4 + %1), 0x3232, RZ, CTRL_ALU(1)
    %assign _i 0
    %rep 8
        %if _i == 0
            S_PRMT_I _i, (R48 + (_i >> 1)), (0x4140 + (_i & 1)*0x0202), RZ, CTRL_WAIT(%2, 1)
        %else
            S_PRMT_I _i, (R48 + (_i >> 1)), (0x4140 + (_i & 1)*0x0202), RZ, CTRL_ALU(1)
        %endif
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_LOP3_3I _i, _i, (0x000f000f << (4*%1)), (R114+2*%1), LOP3_AB_OR_C, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HADD2_R _i, _i, (R115+2*%1), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HFMA2_NEGC_R _i, R14, _i, R15, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP       CTRL_ALU(6)
    S_STS_128   R100, %3, R0, CTRL_RD(5, 2)
    S_STS_128   R101, %3, R4, CTRL_RD(5, 2)
%endmacro

align 256
k_gemm_q4_k_hmma_sm86:
k_gemm_q4_k_hmma_64x128:
    EMIT_VOLTA_GEMM_64x64_SETUP

    S_SHL_I             R20, R14, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_qs_ptr
    S_SHF_R_U32_I       R19, R15, 1, CTRL_ALU(6)            ; K / 2
    S_IMAD_WIDE_U32_I   R106, R19, 1, R106, CTRL_ALU(6)     ; g_hdr_ptr
    S_SHF_R_U32_I       R111, R15, 6, CTRL_ALU(1)           ; n_chunks = K / 64
    S_MOV_I             R110, 0, CTRL_ALU(1)
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)
    S_MOV_I             R115, 0xe400e400, CTRL_ALU(1)
    S_MOV_I             R116, 0x54005400, CTRL_ALU(1)
    S_MOV_I             R117, 0xd400d400, CTRL_ALU(6)

    S_LDG_E_128         R56, R106, 0,  CTRL_WR(1, 1)
    S_LDG_E_128         R60, R106, 16, CTRL_WR(1, 1)
    S_LDG_E_128         R48, R108, 0,  CTRL_WR(0, 1)
    EMIT_VOLTA_LOAD_X16
    EMIT_SM70_Q4K_UNPACK_HDR 2
    EMIT_SM70_Q4K_DEQ_STORE 0, 1, 0, 0
    EMIT_VOLTA_STORE_X16 16, 0
    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)

.q4g_lp:
    %assign _chunk 0
    %rep 4
        EMIT_VOLTA_LOAD_X16
        EMIT_VOLTA_HMMA_64x64_BK32 0
        EMIT_SM70_Q4K_DEQ_STORE 1, 0, 0x2000, _chunk
        EMIT_VOLTA_STORE_X16 16, 0x2000
        S_IMAD_WIDE_U32_I R104, R112, 64, R104, CTRL_WAIT(32, 6)
        S_BAR_SYNC        CTRL_ALU(6)
    %if _chunk == 3
        S_IADD3_I         R110, R110, 4, RZ, CTRL_ALU(6)
        S_ISETP_U32_R     CMP_LT, P4, R110, R111, CTRL_YLD(13)
        S_BRA             .q4g_last_mma, PRED_NP4, CTRL_ALU(5)
        S_IMAD_WIDE_U32_I R106, R112, 32, R106, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R108, R112, 32, R108, CTRL_ALU(6)
        S_LDG_E_128       R56, R106, 0,  CTRL_WR(1, 1)
        S_LDG_E_128       R60, R106, 16, CTRL_WR(1, 1)
        S_LDG_E_128       R48, R108, 0,  CTRL_WR(0, 1)
    %else
        S_IMAD_WIDE_U32_I R108, R112, 32, R108, CTRL_ALU(6)
        S_LDG_E_128       R48, R108, 0,  CTRL_WR(0, 1)
    %endif
        EMIT_VOLTA_LOAD_X16
    %if _chunk == 3
.q4g_last_mma:
    %endif
        EMIT_VOLTA_HMMA_64x64_BK32 0x2000
    %if _chunk == 3
        S_BRA             .q4g_ep, PRED_NP4, CTRL_ALU(5)
        EMIT_SM70_Q4K_UNPACK_HDR 2
    %endif
        EMIT_SM70_Q4K_DEQ_STORE 0, 1, 0, ((_chunk+1)&3)
        EMIT_VOLTA_STORE_X16 16, 0
        S_IMAD_WIDE_U32_I R104, R112, 64, R104, CTRL_WAIT(32, 6)
        S_BAR_SYNC        CTRL_ALU(6)
        %assign _chunk _chunk+1
    %endrep
    S_BRA               .q4g_lp, PRED_PT, CTRL_ALU(5)

.q4g_ep:
    EMIT_VOLTA_64x64_EPILOGUE q4g

; ============================================================================
; KERNEL C: k_gemm_q6_k_hmma_sm86 (Volta SM70 HMMA.884.F32.F32 Q6_K GEMM!)
; ============================================================================
%macro EMIT_SM70_Q6K_SCALES 1
%if %1
    S_F16_TO_F32_H0     R113, R118, CTRL_WAIT(32, 1)
%else
    S_NOP               CTRL_WAIT(32, 1)
    S_F16_TO_F32_H0     R113, R118, CTRL_ALU(1), PRED_P5
%endif
    S_IADD3_I           R60, R60, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R61, R61, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R62, R62, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R63, R63, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(5)
    S_FADD_I            R60, R60, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R61, R61, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R62, R62, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R63, R63, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(6)
    S_FMUL_R            R60, R60, R113, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R113, CTRL_ALU(1)
    S_FMUL_R            R62, R62, R113, CTRL_ALU(1)
    S_FMUL_R            R63, R63, R113, CTRL_ALU(6)
    S_F2F_F16_F32       R60, R60, CTRL_WR(0, 1)
    S_F2F_F16_F32       R61, R61, CTRL_WR(1, 1)
    S_F2F_F16_F32       R62, R62, CTRL_WR(2, 1)
    S_F2F_F16_F32       R63, R63, CTRL_WR(3, 4)
    S_PRMT_I            R60, R60, 0x1010, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R61, R61, 0x1010, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R62, R62, 0x1010, RZ, CTRL_WAIT(4, 1)
    S_PRMT_I            R63, R63, 0x1010, RZ, CTRL_WAIT(8, 4)
%endmacro

%macro EMIT_SM70_Q6K_DEQ_STORE 4
    %assign _i 0
    %rep 4
    %if %1 < 2
        S_LOP3_I      (R8+_i), (R56+_i), (0x03030303 << (2*%1)), LOP3_AND, CTRL_ALU(1)
    %else
        S_SHF_R_U32_I (R8+_i), (%2+_i), 4, CTRL_ALU(1)
    %endif
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(4)
    %assign _i 0
    %rep 4
    %if %1 < 2
        S_SHL_I       (R8+_i), (R8+_i), (4-2*%1), CTRL_ALU(1)
    %elif %1 == 2
        S_LOP3_I      (R12+_i), (R56+_i), 0x30303030, LOP3_AND, CTRL_ALU(1)
    %else
        S_SHF_R_U32_I (R12+_i), (R56+_i), 2, CTRL_ALU(1)
    %endif
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(4)
    %if %1 == 3
        %assign _i 0
        %rep 4
            S_LOP3_I (R12+_i), (R12+_i), 0x30303030, LOP3_AND, CTRL_ALU(1)
            %assign _i _i+1
        %endrep
        S_NOP CTRL_ALU(4)
    %endif
    %assign _i 0
    %rep 4
    %if %1 < 2
        S_LOP3_3I (R12+_i), (%2+_i), 0x0f0f0f0f, (R8+_i), LOP3_AB_OR_C, CTRL_ALU(1)
    %else
        S_LOP3_3I (R12+_i), (R8+_i), 0x0f0f0f0f, (R12+_i), LOP3_AB_OR_C, CTRL_ALU(1)
    %endif
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(4)
    %assign _i 0
    %rep 8
        S_PRMT_I _i, (R12+(_i >> 1)), (0x4140 + (_i & 1)*0x0202), RZ, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_LOP3_R _i, _i, R119, LOP3_OR, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HADD2_R _i, _i, R120, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMUL2_R _i, _i, %3, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP       CTRL_ALU(6)
    S_STS_128   R100, %4, R0, CTRL_RD(5, 2)
    S_STS_128   R101, %4, R4, CTRL_RD(5, 2)
%endmacro

%macro EMIT_SM70_Q6K_SWAP 0
    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

align 256
k_gemm_q6_k_hmma_sm86:
k_gemm_q6_k_hmma_64x128:
    EMIT_VOLTA_GEMM_64x64_SETUP

    S_SHL_I             R20, R14, 4, CTRL_ALU(6)
    S_IADD3_I           R21, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_ql_ptr
    S_IMAD_WIDE_U32_I   R114, R21, 1, R106, CTRL_ALU(1)     ; g_qh_ptr
    S_SHF_R_U32_I       R19, R15, 8, CTRL_ALU(6)            ; n_sb = K / 256
    S_IMAD_WIDE_U32_I   R116, R19, 192, R106, CTRL_ALU(6)   ; g_sc_ptr
    S_IMAD_WIDE_U32_I   R106, R19, 208, R106, CTRL_ALU(1)   ; g_d_ptr
    S_IMAD_WIDE_U32_I   R116, R14, 1, R116, CTRL_ALU(6)
    S_SHF_R_U32_I       R111, R15, 7, CTRL_ALU(1)           ; n_halves = K / 128
    S_MOV_I             R110, 0, CTRL_ALU(1)
    S_MOV_I             R119, 0x64006400, CTRL_ALU(1)
    S_MOV_I             R120, 0xe420e420, CTRL_ALU(6)

    S_LDG_E_128         R48, R108, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R56, R114, 0, CTRL_WR(1, 1)
    S_LDG_E_S8          R60, R116, 0, CTRL_WR(5, 1)
    S_LDG_E_S8          R61, R116, 2, CTRL_WR(5, 1)
    S_LDG_E_S8          R62, R116, 4, CTRL_WR(5, 1)
    S_LDG_E_S8          R63, R116, 6, CTRL_WR(5, 1)
    S_LDG_E_U16         R118, R106, 0, CTRL_WR(5, 1)
    EMIT_VOLTA_LOAD_X16

    S_NOP               CTRL_WAIT(3, 1)
    EMIT_SM70_Q6K_SCALES 1
    EMIT_SM70_Q6K_DEQ_STORE 0, 48, R60, 0
    EMIT_VOLTA_STORE_X16 16, 0
    EMIT_SM70_Q6K_SWAP

.q6g_lp:
    S_LDG_E_128         R52, R108, 32, CTRL_WR(0, 1)
    EMIT_VOLTA_LOAD_X16
    EMIT_VOLTA_HMMA_64x64_BK32 0
    S_NOP               CTRL_WAIT(1, 1)
    EMIT_SM70_Q6K_DEQ_STORE 1, 52, R61, 0x2000
    EMIT_VOLTA_STORE_X16 16, 0x2000
    EMIT_SM70_Q6K_SWAP

    EMIT_VOLTA_LOAD_X16
    EMIT_VOLTA_HMMA_64x64_BK32 0x2000
    EMIT_SM70_Q6K_DEQ_STORE 2, 48, R62, 0
    EMIT_VOLTA_STORE_X16 16, 0
    EMIT_SM70_Q6K_SWAP

    EMIT_VOLTA_LOAD_X16
    EMIT_VOLTA_HMMA_64x64_BK32 0
    EMIT_SM70_Q6K_DEQ_STORE 3, 52, R63, 0x2000
    EMIT_VOLTA_STORE_X16 16, 0x2000
    EMIT_SM70_Q6K_SWAP

    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13)
    S_BRA               .q6g_no_pf, PRED_NP4, CTRL_ALU(5)

    S_LOP3_I            R0, R110, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)

    S_IMAD_WIDE_U32_I   R106, R112, 2,   R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 128, R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R114, R112, 160, R114, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 64,  R108, CTRL_ALU(1), PRED_NP5
    S_IMAD_WIDE_U32_I   R114, R112, 32,  R114, CTRL_ALU(1), PRED_NP5
    S_IMAD_WIDE_U32_I   R116, R112, 8,   R116, CTRL_ALU(6)

    S_LDG_E_128         R48, R108, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R56, R114, 0, CTRL_WR(1, 1)
    S_LDG_E_S8          R60, R116, 0, CTRL_WR(5, 1)
    S_LDG_E_S8          R61, R116, 2, CTRL_WR(5, 1)
    S_LDG_E_S8          R62, R116, 4, CTRL_WR(5, 1)
    S_LDG_E_S8          R63, R116, 6, CTRL_WR(5, 1)
    S_LDG_E_U16         R118, R106, 0, CTRL_WR(5, 1), PRED_P5
    EMIT_VOLTA_LOAD_X16

.q6g_no_pf:
    EMIT_VOLTA_HMMA_64x64_BK32 0x2000
    S_BRA               .q6g_ep, PRED_NP4, CTRL_ALU(5)

    S_NOP               CTRL_WAIT(3, 1)
    EMIT_SM70_Q6K_SCALES 0
    EMIT_SM70_Q6K_DEQ_STORE 0, 48, R60, 0
    EMIT_VOLTA_STORE_X16 16, 0
    EMIT_SM70_Q6K_SWAP
    S_BRA               .q6g_lp, PRED_PT, CTRL_ALU(5)

.q6g_ep:
    EMIT_VOLTA_64x64_EPILOGUE q6g
