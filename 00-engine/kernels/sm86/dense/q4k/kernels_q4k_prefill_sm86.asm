%ifdef KERNELS_Q4K_EMBEDDED
%assign KQ_FRAG 1
%else
%assign KQ_FRAG 0
%endif
%assign KQ_SPLIT 0
; SM120 can read HMMA A/B/C operands after later instructions issue, so a
; decoupled write (LDG, LDSM, S2R) to an operand register must wait on the
; HMMA's read scoreboard (NVIDIA SM100 register table, Mesa NAK
; latencies/sm100/reg_war.csv: hmma -> decoupled = "1 & sb"; SM80 needs 1 cycle).
; On SM120 every HMMA here sets read barrier 3 and those writers wait on it.
; Barrier 3 is otherwise only the k1 LDSM write barrier, which the k1 HMMAs
; already wait on. SM86 bytes are unchanged.
%ifdef SASS_SM120
%define KQ_MMA_RD 3
%define KQ_MMA_WT 8
%else
%define KQ_MMA_RD 7
%define KQ_MMA_WT 0
%endif
%define CTRL_MMA(wt, st) SASS_CTRL(st, 1, 7, KQ_MMA_RD, wt)
; ============================================================================
; kernels_q4k_prefill_sm86.asm - Hand-Assembled Ampere SM86 (GA102) Tensor Core
;                                HMMA.16816.F32.F16 Prefill GEMMs for Native
;                                GGML Q4_K and Q6_K Weights
;
; Included directly into kernels_q4k_sm86.asm before sass_q4k_kernels_end.
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM86 machine code.
;
; Architecture (both k_gemm_q4_k_hmma_sm86 and k_gemm_q6_k_hmma_sm86):
;   - Tile: BM = 64, BN = 64, BK = 32
;   - CTA:  128 threads = 4 warps = 2x2 warp grid (each warp: 32x32 = 32 FP32 accs)
;   - SMEM: 16 KB (0x4000) 2-stage double-buffered FP16 tiles -> 4 CTAs/SM @ 64KB
;           Stage 0: 0x0000..0x0FFF smem_A[64,32] f16, 0x1000..0x1FFF smem_B[64,32] f16
;           Stage 1: 0x2000..0x2FFF smem_A[64,32] f16, 0x3000..0x3FFF smem_B[64,32] f16
;           XOR swizzle: c_swiz = c ^ ((r >> 1) & 3) -> 0 bank conflicts on STS.128 & LDSM!
;           Epilogue reuses 0x0000..0x3FFF as smem_ep[64,64] f32 with XOR swizzle
;           m_swiz = m ^ (((b >> 1) & 3) * 8) -> 0 bank conflicts on STS & LDS!
;   - Regs: 128 (4 CTAs/SM -> 16 warps/SM = 4 warps/subpartition -> full TC saturation!)
;   - cbuf0 ABI:
;       0x160 u64 Y_va           [B, M] f32 (row-major)
;       0x168 u64 W_va           [M, W_row_stride] Q4_K or Q6_K
;       0x170 u64 X_va           [B, K] f32 (row-major)
;       0x178 u64 state_va       ([+16] = u32 batch_B)
;       0x180 u32 M              (multiple of 64)
;       0x184 u32 K              (multiple of 256)
;       0x188 u32 W_row_stride   ((K/256)*144 for Q4_K, (K/256)*210 for Q6_K)
;       0x18c u32 add_res        (0=store, non-zero=add to Y)
; ============================================================================

; ============================================================================
; SHARED MACRO: EMIT_HMMA_64x64_BK32_DB
; Double-buffered LDSM (R0..R15 for k0, R16..R31 for k1) + 16x HMMA.16816.F32
; into R64..R95. Reads SMEM offsets from R96..R99. Uses barriers 2 and 3.
; ============================================================================
%ifdef KERNELS_Q4K_EMBEDDED
%define KQ_X_BYTES 2
%else
%define KQ_X_BYTES 4
%endif

%macro KQ_LOAD_WEIGHT 4
%if KQ_WIDE
    S_LDG_E_64 %1, %2, %3, CTRL_WR(%4, 1)
%else
    S_LDG_E_128 %1, %2, %3, CTRL_WR(%4, 1)
%endif
%endmacro

%macro KQ_LOAD_X 0
%if !KQ_FRAG
    S_LDG_E_128 R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128 R36, R104, 16, CTRL_WR(4, 2), PRED_P0
    S_LDG_E_128 R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128 R44, R104, 48, CTRL_WR(4, 2), PRED_P0
%endif
%endmacro

%macro KQ_PREFETCH_B 0
%if KQ_FRAG
    ; Issue both K16 fragments while the cooperative loaders expand A.
    S_LDG_E_128 R32, R104, 0, CTRL_WR_WAIT(4, KQ_MMA_WT, 1)
    S_LDG_E_128 R36, R124, 0, CTRL_WR(4,1)
    S_LDG_E_128 R24, R104, 512, CTRL_WR(4,1)
    S_LDG_E_128 R28, R124, 512, CTRL_WR(4,1)
%endif
%endmacro
%macro EMIT_HMMA_64x64_BK32_DB 1
    ; Issue k0 (bar 2) and k1 (bar 3) LDSMs back-to-back
    S_LDSM_16_M88_4     R0,  R96, (%1 + 0x000), CTRL_WR_WAIT(2, KQ_MMA_WT, 1)      ; A0_k0
    S_LDSM_16_M88_4     R4,  R96, (%1 + 0x400), CTRL_WR(2, 1)      ; A1_k0
%if !KQ_FRAG
    S_LDSM_16_M88_4     R8,  R98, (%1 + 0x000), CTRL_WR(2, 1)      ; B01_k0
%endif
%if !KQ_FRAG
    S_LDSM_16_M88_4     R12, R98, (%1 + 0x400), CTRL_WR(2, 1)      ; B23_k0
%endif

    S_LDSM_16_M88_4     R16, R97, (%1 + 0x000), CTRL_WR(3, 1)      ; A0_k1
    S_LDSM_16_M88_4     R20, R97, (%1 + 0x400), CTRL_WR(3, 1)      ; A1_k1
%if !KQ_FRAG
    S_LDSM_16_M88_4     R24, R99, (%1 + 0x000), CTRL_WR(3, 1)      ; B01_k1
%endif
%if !KQ_FRAG
    S_LDSM_16_M88_4     R28, R99, (%1 + 0x400), CTRL_WR(3, 2)      ; B23_k1
%endif

    ; Wait bar 2 (mask=4): 8 independent k0 HMMAs (8 * 4 = 32c spacing before k1!)
%if KQ_FRAG
    S_HMMA_16816_F32    R64, R0,  R32,  R64, CTRL_MMA(20, 4)
    S_HMMA_16816_F32    R68, R0,  R34, R68, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R72, R0,  R36, R72, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R76, R0,  R38, R76, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R80, R4,  R32,  R80, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R84, R4,  R34, R84, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R88, R4,  R36, R88, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R92, R4,  R38, R92, CTRL_MMA(0, 4)

%else
    S_HMMA_16816_F32    R64, R0,  R8,  R64, CTRL_MMA(4, 4)
    S_HMMA_16816_F32    R68, R0,  R10, R68, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R72, R0,  R12, R72, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R76, R0,  R14, R76, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R80, R4,  R8,  R80, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R84, R4,  R10, R84, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R88, R4,  R12, R88, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R92, R4,  R14, R92, CTRL_MMA(0, 4)

%endif
    ; Wait bar 3 (mask=8): 8 independent k1 HMMAs
    S_HMMA_16816_F32    R64, R16, R24, R64, CTRL_MMA(8, 4)
    S_HMMA_16816_F32    R68, R16, R26, R68, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R72, R16, R28, R72, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R76, R16, R30, R76, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R80, R20, R24, R80, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R84, R20, R26, R84, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R88, R20, R28, R88, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R92, R20, R30, R92, CTRL_MMA(0, 4)
%if KQ_FRAG
    S_IMAD_WIDE_U32_I R104, R112, 1024, R104, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R124, R112, 1024, R124, CTRL_ALU(6)
%endif
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_HMMA_64x64_BK32_SB
; Single-buffer LDSM (R0..R15 only; keeps R16..R31 free for Q6_K U16 prefetches!)
; Uses barrier 2 only.
; ============================================================================
%macro EMIT_HMMA_64x64_BK32_SB 1
    ; k0 LDSM (bar 2) -> 8 HMMAs
    S_LDSM_16_M88_4     R0,  R96, (%1 + 0x000), CTRL_WR_WAIT(2, KQ_MMA_WT, 1)
    S_LDSM_16_M88_4     R4,  R96, (%1 + 0x400), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R98, (%1 + 0x000), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R98, (%1 + 0x400), CTRL_WR(2, 2)

    S_HMMA_16816_F32    R64, R0, R8,  R64, CTRL_MMA(4, 4)
    S_HMMA_16816_F32    R68, R0, R10, R68, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R72, R0, R12, R72, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R76, R0, R14, R76, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R80, R4, R8,  R80, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R84, R4, R10, R84, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R88, R4, R12, R88, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R92, R4, R14, R92, CTRL_MMA(0, 6)

    ; k1 LDSM (bar 2, safe: HMMA sources latched before LDSM writes back!) -> 8 HMMAs
    S_LDSM_16_M88_4     R0,  R97, (%1 + 0x000), CTRL_WR_WAIT(2, KQ_MMA_WT, 1)
    S_LDSM_16_M88_4     R8,  R99, (%1 + 0x000), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R97, (%1 + 0x400), CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R99, (%1 + 0x400), CTRL_WR(2, 2)

    S_HMMA_16816_F32    R64, R0, R8,  R64, CTRL_MMA(4, 4)
    S_HMMA_16816_F32    R68, R0, R10, R68, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R72, R0, R12, R72, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R76, R0, R14, R76, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R80, R4, R8,  R80, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R84, R4, R10, R84, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R88, R4, R12, R88, CTRL_MMA(0, 4)
    S_HMMA_16816_F32    R92, R4, R14, R92, CTRL_MMA(0, 6)
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_PACK_STORE_X16
; Packs 16 FP32 activations in R32..R47 (or zeros if !P0) -> 8 FP16x2 in R0..R7
; and writes to Write Stage smem_B at [R102] and [R103] via 2x STS.128!
; Waits barrier (%1 | 32) unconditionally so both X load (%1) and prior smem_A
; STS.128 (rd_bar=5) finish before overwriting R0..R7! Sets rd_bar=5 on STS.128.
; ============================================================================

%macro EMIT_PACK_STORE_X16 2
%if !KQ_FRAG
    S_NOP               CTRL_WAIT((%1) | 32, 1)
    S_F32_TO_F16_PACK   R0, R33, R32, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R1, R35, R34, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R2, R37, R36, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R3, R39, R38, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R4, R41, R40, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R5, R43, R42, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R6, R45, R44, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R7, R47, R46, CTRL_ALU(1), PRED_P0
    S_MOV_I             R0, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R1, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R2, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R3, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R4, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R5, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R6, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R7, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R102, %2, R0, CTRL_RD(5, 1)
    S_STS_128           R103, %2, R4, CTRL_RD(5, 2)
%endif
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_GEMM_64x64_COMMON_SETUP
; Initializes R64..R95 = 0, reads tid/ctaid_x/ctaid_y/lane, computes:
;   P0 = (b_row < batch_B)
;   R96..R99  = s_ldsm_a_k0, a_k1, b_k0, b_k1
;   R100..R103 = s_st_a0, a1, b0, b1 (Stage 0)
;   R104:R105 = g_x_ptr = X_va + (b_row * K + half * 16) * 4
;   R106:R107 = g_blk_ptr = W_va + m_row * W_row_stride
;   R112 = 1
; Outputs temporary: R14 = half (0..1), R15 = K (u32), R16 = W_row_stride
; ============================================================================
%macro EMIT_GEMM_64x64_COMMON_SETUP 0
%ifdef SASS_SM120
    ; On SM120 the QMD's INVALIDATE_SHADER_DATA_CACHE is not complete when a
    ; chained kernel's first CTAs issue loads. X lives in a buffer that earlier
    ; GEMMs of the layer read with other contents, so the first X loads can hit
    ; their L1 lines. Invalidate L1 here before any load.
    S_CCTL_IVALL
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = 0..127
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm_idx
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; bn_idx
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)        ; lane = 0..31

    ; Zero all 32 FP32 accumulators R64..R95 while S2R completes!
    %assign _acc_i 64
    %rep 32
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep

    ; Load state_va -> batch_B (bar 4), K (R15), W_row_stride (R16)
    S_MOV_C0            R4,  0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; W_row_stride
    S_MOV_C0            R12, 0x194, CTRL_ALU(6)             ; optional swizzle_xy (1 -> ctaid.x=bn, ctaid.y=bm)
    S_LDG_E             R6,  R4, 16, CTRL_WR(4, 1)          ; batch_B (bar 4)
    S_MOV_I             R112, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R12, 0, CTRL_YLD(13)

    ; Wait bar 0..3 (mask=15): optional CTA swizzle + cooperative row_ld/half
    S_MOV_R             R12, R1, CTRL_WAIT(15, 6)
    S_SEL_R             R1, R2, R12, P1, CTRL_ALU(1)        ; bm_idx
    S_SEL_R             R2, R12, R2, P1, CTRL_ALU(6)        ; bn_idx
%if KQ_WIDE
    ; Each group of four warps owns 64 token rows and shares the weight tile.
    S_SHF_R_U32_I       R121, R0, 7, CTRL_ALU(6)
    S_SHL_I             R122, R121, 14, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 127, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P6, R121, 0, CTRL_YLD(13)
    S_SHL_I             R2, R2, KQ_WIDE, CTRL_ALU(6)
    S_IADD3_R           R2, R2, R121, RZ, CTRL_ALU(6)
%endif
    S_SHF_R_U32_I       R13, R0, 1, CTRL_ALU(1)             ; row_ld (0..63)
    S_LOP3_I            R14, R0, 1, LOP3_AND, CTRL_ALU(6)   ; half   (0..1)

    ; Global row coords: m_row = bm_idx*64 + row_ld, b_row = bn_idx*64 + row_ld
    S_IMAD_I            R17, R1, 64, R13, CTRL_ALU(1)       ; m_row
    S_IMAD_I            R18, R2, 64, R13, CTRL_ALU(6)       ; b_row

    ; Wait bar 4 (mask=16, batch_B in R6): P0 = (b_row < batch_B) (PERSISTENT!)
    S_ISETP_U32_R       CMP_LT, P0, R18, R6, CTRL_WAIT(16, 2)

    ; g_blk_ptr (R106:R107) = W_va + m_row * W_row_stride
    S_MOV_C0            R106, 0x168, CTRL_ALU(1)
    S_MOV_C0            R107, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R106, R17, R16, R106, CTRL_ALU(2)

    ; g_x_ptr (R104:R105) = X_va + (b_row * K + half * 16) * 4
    S_MOV_C0            R104, 0x170, CTRL_ALU(1)
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_SHL_I             R19,  R14, 4, CTRL_ALU(6)           ; half * 16
    S_IMAD_R            R19,  R18, R15, R19, CTRL_ALU(6)    ; b_row * K + half * 16
    S_IMAD_WIDE_U32_I   R104, R19, KQ_X_BYTES, R104, CTRL_ALU(2)

    ; XOR-swizzled SMEM store offsets (Stage 0):
    ;   sw_r = (row_ld >> 1) & 3
    ;   c0 = (half * 2) ^ sw_r
    ;   s_st_a0 (R100) = row_ld * 64 + c0 * 16
    ;   s_st_a1 (R101) = R100 ^ 16
    ;   s_st_b0 (R102) = R100 + 0x1000, s_st_b1 (R103) = R101 + 0x1000
    S_SHF_R_U32_I       R20, R13, 1, CTRL_ALU(1)
    S_SHL_I             R21, R14, 1, CTRL_ALU(6)            ; half * 2
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)  ; sw_r
    S_LOP3_R            R20, R21, R20, LOP3_XOR, CTRL_ALU(6); c0_swiz
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)            ; c0_swiz * 16
    S_IMAD_I            R100, R13, 64, R20, CTRL_ALU(6)     ; s_st_a0
    S_LOP3_I            R101, R100, 16, LOP3_XOR, CTRL_ALU(1) ; s_st_a1
    S_IADD3_I           R102, R100, 0x1000, RZ, CTRL_ALU(6) ; s_st_b0
    S_IADD3_I           R103, R101, 0x1000, RZ, CTRL_ALU(6) ; s_st_b1

%if KQ_WIDE
    S_SEL_R             R100, R101, R100, P6, CTRL_ALU(6) ; each group produces eight adjacent weights
    S_IADD3_R           R102, R102, R122, RZ, CTRL_ALU(6)
    S_IADD3_R           R103, R103, R122, RZ, CTRL_ALU(6)
%endif
    ; Warp coords (2x2 grid): warp = tid >> 5, warp_m = warp >> 1, warp_n = warp & 1
    S_SHF_R_U32_I       R22, R0, 5, CTRL_ALU(6)             ; warp (0..3)
    S_SHF_R_U32_I       R23, R22, 1, CTRL_ALU(1)            ; warp_m (0..1)
    S_LOP3_I            R24, R22, 1, LOP3_AND, CTRL_ALU(6)  ; warp_n (0..1)

    ; LDSM A offsets (Stage 0):
    ;   r_a = lane & 15, h_a = lane >> 4, c_swiz = h_a ^ ((r_a >> 1) & 3)
    ;   R96 = warp_m * 0x800 + r_a * 64 + c_swiz * 16; R97 = R96 ^ 0x20
    S_LOP3_I            R25, R3, 15, LOP3_AND, CTRL_ALU(1)  ; r_a
    S_SHF_R_U32_I       R26, R3, 4, CTRL_ALU(6)             ; h_a
    S_SHF_R_U32_I       R27, R25, 1, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R27, R26, R27, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R27, R25, 64, R27, CTRL_ALU(6)
    S_IMAD_I            R96, R23, 0x800, R27, CTRL_ALU(6)   ; s_ldsm_a_k0
    S_LOP3_I            R97, R96, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_a_k1

    ; LDSM B offsets (Stage 0):
    ;   r_b = (lane & 7) + (lane >> 4) * 8, h_b = (lane >> 3) & 1
    ;   R98 = 0x1000 + warp_n * 0x800 + r_b * 64 + (h_b ^ ((r_b >> 1) & 3)) * 16
    ;   R99 = R98 ^ 0x20
    S_LOP3_I            R25, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R25, R26, 8, R25, CTRL_ALU(1)       ; r_b (R26 = lane>>4!)
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(6)  ; h_b
    S_SHF_R_U32_I       R27, R25, 1, CTRL_ALU(6)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R27, R28, R27, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R27, R27, 4, CTRL_ALU(6)
    S_IMAD_I            R27, R25, 64, R27, CTRL_ALU(6)
    S_IMAD_I            R98, R24, 0x800, R27, CTRL_ALU(6)
    S_IADD3_I           R98, R98, 0x1000, RZ, CTRL_ALU(6)   ; s_ldsm_b_k0
%if KQ_WIDE
    S_IADD3_R           R98, R98, R122, RZ, CTRL_ALU(6)
%endif
    S_LOP3_I            R99, R98, 0x20, LOP3_XOR, CTRL_ALU(2) ; s_ldsm_b_k1
%if KQ_FRAG
    S_MOV_C0 R104, 0x170, CTRL_ALU(1)
    S_MOV_C0 R105, 0x174, CTRL_ALU(1)
    S_SHL_I R18, R24, 1, CTRL_ALU(6)
    S_IMAD_I R18, R2, 4, R18, CTRL_ALU(6)
    S_IMAD_R R18, R18, R15, RZ, CTRL_ALU(6)
    S_IMAD_I R18, R18, 32, RZ, CTRL_ALU(1)
    S_SHL_I R19, R3, 4, CTRL_ALU(6)
    S_IADD3_R R18, R18, R19, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R104, R18, 1, R104, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R124, R15, 32, R104, CTRL_ALU(6)
%endif
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_GEMM_64x64_EPILOGUE
; Bank-conflict-free 16KB XOR-swizzled SMEM transpose (R64..R95 -> smem_ep[64,64])
; followed by 100% coalesced global write Y[b, m] (+ optional add_res!).
; Parameter %1 = unique label prefix!
; ============================================================================
; SM120 stores read their address and data registers when the memory pipe
; serves them, not at issue, and BAR.SYNC does not wait for that. The epilogue
; reuses R12..R15 for Y_va/state_va right after the barrier, so on SM120 the
; STS set read scoreboard 4 and the barrier waits on it.
%ifdef SASS_SM120
%define EP_STS_CTRL(st) CTRL_RD(4, st)
%define EP_STS_WAIT 16
%else
%define EP_STS_CTRL(st) CTRL_ALU(st)
%define EP_STS_WAIT 0
%endif
%macro EMIT_GEMM_64x64_EP_TRANSPOSE 0
    S_NOP               SASS_CTRL(12, 0, 7, 7, KQ_MMA_WT)   ; ensure final HMMAs >= 24c done
    S_BAR_SYNC          CTRL_ALU(6)                         ; all warps done reading SMEM!

    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)

    ; warp = tid>>5, warp_m = warp>>1, warp_n = warp&1, g = lane>>2, t = lane&3
%if KQ_WIDE
    S_LOP3_I            R0, R0, 127, LOP3_AND, CTRL_WAIT(1, 6)
%endif
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)          ; warp (wait bar 0+3)
    S_SHF_R_U32_I       R5, R4, 1, CTRL_ALU(1)              ; warp_m
    S_LOP3_I            R6, R4, 1, LOP3_AND, CTRL_ALU(1)    ; warp_n
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t (0..3)

    S_IMAD_I            R9,  R5, 32, R7, CTRL_ALU(1)        ; m0 = warp_m*32 + g
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)             ; t * 2
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)             ; sw = t * 8 (0,8,16,24)
    S_IMAD_I            R10, R6, 32, R10, CTRL_ALU(1)       ; b0 = warp_n*32 + t*2
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6) ; m0_swiz = m0 ^ sw
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)             ; m0_swiz * 4
    S_IMAD_I            R12, R10, 256, R9, CTRL_ALU(6)      ; ep0 = b0*256 + m0_swiz*4
%if KQ_WIDE
    S_IADD3_R           R12, R12, R122, RZ, CTRL_ALU(6)
%endif
    S_LOP3_I            R13, R12, 32, LOP3_XOR, CTRL_ALU(1) ; ep1 (m0+8)
    S_LOP3_I            R14, R12, 64, LOP3_XOR, CTRL_ALU(1) ; ep2 (m0+16)
    S_LOP3_I            R15, R12, 96, LOP3_XOR, CTRL_ALU(6) ; ep3 (m0+24)

    ; 32 back-to-back bank-conflict-free STS to smem_ep[0x0000..0x3FFF]!
    S_STS               R12, 0,    R64, EP_STS_CTRL(1)
    S_STS               R12, 256,  R65, EP_STS_CTRL(1)
    S_STS               R13, 0,    R66, EP_STS_CTRL(1)
    S_STS               R13, 256,  R67, EP_STS_CTRL(1)
    S_STS               R12, 2048, R68, EP_STS_CTRL(1)
    S_STS               R12, 2304, R69, EP_STS_CTRL(1)
    S_STS               R13, 2048, R70, EP_STS_CTRL(1)
    S_STS               R13, 2304, R71, EP_STS_CTRL(1)
    S_STS               R12, 4096, R72, EP_STS_CTRL(1)
    S_STS               R12, 4352, R73, EP_STS_CTRL(1)
    S_STS               R13, 4096, R74, EP_STS_CTRL(1)
    S_STS               R13, 4352, R75, EP_STS_CTRL(1)
    S_STS               R12, 6144, R76, EP_STS_CTRL(1)
    S_STS               R12, 6400, R77, EP_STS_CTRL(1)
    S_STS               R13, 6144, R78, EP_STS_CTRL(1)
    S_STS               R13, 6400, R79, EP_STS_CTRL(1)

    S_STS               R14, 0,    R80, EP_STS_CTRL(1)
    S_STS               R14, 256,  R81, EP_STS_CTRL(1)
    S_STS               R15, 0,    R82, EP_STS_CTRL(1)
    S_STS               R15, 256,  R83, EP_STS_CTRL(1)
    S_STS               R14, 2048, R84, EP_STS_CTRL(1)
    S_STS               R14, 2304, R85, EP_STS_CTRL(1)
    S_STS               R15, 2048, R86, EP_STS_CTRL(1)
    S_STS               R15, 2304, R87, EP_STS_CTRL(1)
    S_STS               R14, 4096, R88, EP_STS_CTRL(1)
    S_STS               R14, 4352, R89, EP_STS_CTRL(1)
    S_STS               R15, 4096, R90, EP_STS_CTRL(1)
    S_STS               R15, 4352, R91, EP_STS_CTRL(1)
    S_STS               R14, 6144, R92, EP_STS_CTRL(1)
    S_STS               R14, 6400, R93, EP_STS_CTRL(1)
    S_STS               R15, 6144, R94, EP_STS_CTRL(1)
    S_STS               R15, 6400, R95, EP_STS_CTRL(6)
    S_BAR_SYNC          CTRL_WAIT(EP_STS_WAIT, 6)          ; SM120: STS read R12..R15 before they are reused
%endmacro

%macro EMIT_GEMM_64x64_EPILOGUE 1
    EMIT_GEMM_64x64_EP_TRANSPOSE

    ; Load Y_va, state_va -> batch_B, M (or optional ldY at 0x190), add_res
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; add_res
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)             ; optional ldY (0 -> M)
    S_MOV_C0            R24, 0x194, CTRL_ALU(6)             ; optional swizzle_xy
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 1)         ; batch_B (bar 4)

    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(1)     ; P5 = (add_res != 0)
    S_ISETP_U32_I       CMP_NE, P1, R24, 0, CTRL_YLD(13)    ; P1 = swizzle_xy
    S_SEL_R             R16, R23, R16, P4, CTRL_ALU(2)      ; R16 = ldY ? ldY : M

    ; 128-bit vectorized epilogue: 16 threads/row x 4 floats (STG.E.128), 8 rows/iter x 8 iters!
    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)  ; m4_idx (0..15)
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; b_loc  (0..7)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc = m4_idx * 4 (0,4,..,60)
    ; Wait bar 1+2 (mask=6): optional CTA swizzle, then m_glob = bm*64 + m_loc, b_base = bn*64
    S_MOV_R             R23, R1, CTRL_WAIT(6, 6)
    S_SEL_R             R1, R2, R23, P1, CTRL_ALU(1)
    S_SEL_R             R2, R23, R2, P1, CTRL_ALU(6)
%if KQ_WIDE
    S_SHL_I             R2, R2, KQ_WIDE, CTRL_ALU(6)
    S_IADD3_R           R2, R2, R121, RZ, CTRL_ALU(6)
%endif
    S_IMAD_I            R21, R1, 64, R19, CTRL_ALU(6)       ; m_glob (4-float aligned!)
    S_SHL_I             R22, R2, 6, CTRL_ALU(6)             ; b_base
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(6)       ; &Y[0, m_glob] (16B aligned!)
    S_MOV_I             R25, 0, CTRL_WAIT(16, 4)            ; iter = 0..7 (wait bar 4 = B!)

.%1_ep_lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)      ; b_glob = b_base + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)  ; b_glob < batch_B
    S_BRA               .%1_ep_done, PRED_NP0, CTRL_ALU(5)

    ; s_off = b_loc * 256 + (m_loc ^ (((b_loc >> 1) & 3) * 8)) * 4 (16B aligned, 0 bank conflicts!)
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)            ; sw (0,8,16,24)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6); m_swiz
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)            ; m_swiz * 4
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)     ; s_off

%if KQ_WIDE
    S_IADD3_R           R23, R23, R122, RZ, CTRL_ALU(6)
%endif
    ; Wait prev STG.128 rd_bar 2 (mask=4) before overwriting R32..35 / R28:R29!
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; b_glob * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[b_glob, m_glob]
    S_BRA               .%1_ep_store, PRED_NP5, CTRL_ALU(5)

    S_LDG_E_128         R36, R28, 0, CTRL_WR(1, 4)
    S_FADD_R            R32, R32, R36, CTRL_WAIT(3, 1)      ; wait bar 0+1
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
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

%ifdef SASS_SM120
; ============================================================================
; SHARED MACRO: EMIT_GEMM_64x64_EPILOGUE_SK (SM120 split-K, KQ_SPLIT kernels)
; Split ctaid.z of S = c0[0x19c] + 1 = 2 computes this tile over its half of K.
; Each CTA writes its 64x64 fp32 partial to tile slot (tile * S + split) of
; P = c0[0x1a0] (16 KB per slot, rows of 256 B, tile = bm * 8 + bn), then
; counts itself on the tile's u32 at c0[0x1a8] once every partial store is
; visible at gpu scope. The last CTA to arrive adds the two partials in split
; order (+ Y when add_res) into Y. Every split and row offset is a constant,
; so the reduce runs off one address. The counter wraps back to 0.
; ============================================================================
%macro EMIT_GEMM_64x64_EPILOGUE_SK 1
    EMIT_GEMM_64x64_EP_TRANSPOSE

    S_S2R               R24, SR_CTAID_Z, CTRL_WR(5, 1)      ; split (bar 5)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; add_res
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)             ; optional ldY (0 -> M)
    S_MOV_C0            R25, 0x194, CTRL_ALU(1)             ; optional swizzle_xy
    S_MOV_C0            R26, 0x1a0, CTRL_ALU(1)             ; P_va
    S_MOV_C0            R27, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x19c, CTRL_ALU(6)             ; splits - 1
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 1)         ; batch_B (bar 4)

    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(1)     ; P5 = (add_res != 0)
    S_ISETP_U32_I       CMP_NE, P1, R25, 0, CTRL_YLD(13)    ; P1 = swizzle_xy
    S_SEL_R             R16, R23, R16, P4, CTRL_ALU(2)      ; R16 = ldY ? ldY : M

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(1)  ; m4_idx (0..15)
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; b_loc  (0..7)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc = m4_idx * 4
    ; Wait bar 1+2 (mask=6): optional CTA swizzle
    S_MOV_R             R23, R1, CTRL_WAIT(6, 6)
    S_SEL_R             R1, R2, R23, P1, CTRL_ALU(1)        ; bm_idx
    S_SEL_R             R2, R23, R2, P1, CTRL_ALU(6)        ; bn_idx
    S_IMAD_I            R21, R1, 64, R19, CTRL_ALU(1)       ; m_glob
    S_SHL_I             R22, R2, 6, CTRL_ALU(1)             ; b_base
    S_IMAD_I            R39, R1, 8, R2, CTRL_ALU(6)         ; tile = bm_idx * 8 + bn_idx
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(1)       ; &Y[0, m_glob]
    S_IMAD_R            R40, R39, R38, R39, CTRL_ALU(1)     ; tile * S
    S_IMAD_I            R30, R20, 64, R19, CTRL_ALU(6)      ; b_loc * 64 + m_loc (floats)
    S_IADD3_R           R41, R40, R24, RZ, CTRL_WAIT(32, 6) ; tile * S + split (wait bar 5)
    S_IMAD_I            R40, R40, 4096, R30, CTRL_ALU(1)    ; slot (tile * S) + thread offset
    S_IMAD_I            R41, R41, 4096, R30, CTRL_ALU(6)    ; slot (tile * S + split) + thread offset
    S_IMAD_WIDE_U32_I   R46, R40, 4, R26, CTRL_ALU(1)       ; &P[split 0] (reduce)
    S_IMAD_WIDE_U32_I   R44, R41, 4, R26, CTRL_ALU(1)       ; &P[split]

    ; s_off of row b_loc; rows b_loc + 8i sit at + 2048 i (the swizzle repeats every 8 rows)
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)            ; sw (0,8,16,24)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6); m_swiz
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)            ; m_swiz * 4
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)     ; s_off
%assign _sk_i 0
%rep 8
    S_LDS_128           (R64 + 4*_sk_i), R23, (2048*_sk_i), CTRL_WR(0, 1)
%assign _sk_i _sk_i + 1
%endrep
    S_STG_E_128         R44, 0, R64, CTRL_RD_WAIT(2, 1, 1)  ; wait bar 0 (LDS)
%assign _sk_i 1
%rep 7
    S_STG_E_128         R44, (2048*_sk_i), (R64 + 4*_sk_i), CTRL_RD(2, 1)
%assign _sk_i _sk_i + 1
%endrep

    ; Count this CTA once every thread's partial stores are visible at gpu
    ; scope, broadcast the old count through shared memory (word 0; every LDS
    ; of the tile has returned before the first barrier).
    S_MOV_C0            R36, 0x1a8, CTRL_ALU(1)             ; tile counters
    S_MOV_C0            R37, 0x1ac, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)      ; thread 0 counts
    S_IMAD_WIDE_U32_I   R36, R39, 4, R36, CTRL_ALU(6)
    S_MEMBAR_ALL_GPU    CTRL_WAIT(4, 6)                     ; last STG has read its registers
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ATOMG_E_INC_STRONG_GPU R42, R36, R38, CTRL_WR(0, 2), PRED_P0
    S_STS               RZ, 0, R42, CTRL_RD_WAIT(3, 1, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(8, 6)                     ; STS has read R42
    S_LDS               R42, RZ, 0, CTRL_WR(0, 2)
    S_ISETP_U32_R       CMP_NE, P1, R42, R38, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P1, CTRL_ALU(5)

    ; Last CTA: rows b_loc + 8k (k = 0..3) per batch with every load in flight,
    ; partials from L2 into R64 + 16k (split 0) and R68 + 16k (split 1), Y into
    ; R48 + 4k; then rows + 32. Row k > 0 is guarded by P1..P3 (rows left > 8k).
    S_SHL_I             R24, R16, 5, CTRL_ALU(6)            ; 8 rows of Y = 8 * ldY * 4 bytes
%assign _sk_b 0
%rep 2
    S_IADD3_I           R26, R20, (32*_sk_b), R22, CTRL_ALU(6)  ; b_0
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_WAIT(16, 1)  ; b_0 < batch_B (wait bar 4)
    S_ISUB_R            R23, R18, R26, CTRL_ALU(5)          ; rows left from b_0
    S_ISETP_U32_I       CMP_GE, P1, R23, 9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P2, R23, 17, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P3, R23, 25, CTRL_YLD(13)
    S_BRA               .%1_sk_done, PRED_NP0, CTRL_ALU(5)
    ; Wait the previous batch's STGs (rd bar 2) before their registers are rewritten.
    S_IMAD_R            R27, R26, R16, RZ, CTRL_WAIT(4, 6)  ; b_0 * ldY
    S_IMAD_WIDE_U32_I   R4,  R27, 4, R12, CTRL_ALU(1)       ; &Y[b_0, m_glob]
%assign _sk_k 0
%rep 4
%if _sk_k == 1
    S_IMAD_WIDE_U32_I   R6,  R24, 1, R4,  CTRL_ALU(1)       ; &Y[b_1]
%elif _sk_k == 2
    S_IMAD_WIDE_U32_I   R8,  R24, 1, R6,  CTRL_ALU(1)       ; &Y[b_2]
%elif _sk_k == 3
    S_IMAD_WIDE_U32_I   R10, R24, 1, R8,  CTRL_ALU(1)       ; &Y[b_3]
%endif
    S_LDG_E_128_STRONG_GPU (R64 + 16*_sk_k), R46, (8192*_sk_b + 2048*_sk_k), CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU (R68 + 16*_sk_k), R46, (8192*_sk_b + 2048*_sk_k + 16384), CTRL_WR(1, 1)
%assign _sk_k _sk_k + 1
%endrep
    S_LDG_E_128         R48, R4,  0, CTRL_WR(1, 1)
    S_LDG_E_128         R52, R6,  0, CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128         R56, R8,  0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128         R60, R10, 0, CTRL_WR(1, 2), PRED_P3
    ; p0 + p1, then + Y, per element in that order.
%assign _sk_k 0
%rep 4
%if _sk_k == 0
    S_FADD_R            R64, R64, R68, CTRL_WAIT(2, 1)      ; wait bar 1 (loads)
%else
    S_FADD_R            (R64 + 16*_sk_k), (R64 + 16*_sk_k), (R68 + 16*_sk_k), CTRL_ALU(1)
%endif
    S_FADD_R            (R65 + 16*_sk_k), (R65 + 16*_sk_k), (R69 + 16*_sk_k), CTRL_ALU(1)
    S_FADD_R            (R66 + 16*_sk_k), (R66 + 16*_sk_k), (R70 + 16*_sk_k), CTRL_ALU(1)
    S_FADD_R            (R67 + 16*_sk_k), (R67 + 16*_sk_k), (R71 + 16*_sk_k), CTRL_ALU(1)
%assign _sk_k _sk_k + 1
%endrep
%assign _sk_k 0
%rep 4
    S_FADD_R            (R64 + 16*_sk_k), (R64 + 16*_sk_k), (R48 + 4*_sk_k), CTRL_ALU(1), PRED_P5
    S_FADD_R            (R65 + 16*_sk_k), (R65 + 16*_sk_k), (R49 + 4*_sk_k), CTRL_ALU(1), PRED_P5
    S_FADD_R            (R66 + 16*_sk_k), (R66 + 16*_sk_k), (R50 + 4*_sk_k), CTRL_ALU(1), PRED_P5
    S_FADD_R            (R67 + 16*_sk_k), (R67 + 16*_sk_k), (R51 + 4*_sk_k), CTRL_ALU(1), PRED_P5
%assign _sk_k _sk_k + 1
%endrep
    S_NOP               CTRL_ALU(4)
    S_STG_E_128         R4,  0, R64,  CTRL_RD(2, 1)
    S_STG_E_128         R6,  0, R80,  CTRL_RD(2, 1), PRED_P1
    S_STG_E_128         R8,  0, R96,  CTRL_RD(2, 1), PRED_P2
    S_STG_E_128         R10, 0, R112, CTRL_RD(2, 2), PRED_P3
%assign _sk_b _sk_b + 1
%endrep
.%1_sk_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro
%endif

; ============================================================================
; Q4_K HELPER MACROS (Unpack 16B header & Dequantize 16 nibbles -> 2x STS.128)
; ============================================================================

; EMIT_Q4K_UNPACK_HDR: R52..R55 ({dm, W1, W2, W3}) -> R56..R61 (d, dmin, sc03, sc47, m03, m47)
; Parameter %1 = wait mask before reading R52..R55!
%macro EMIT_Q4K_UNPACK_HDR 1
%ifdef KERNELS_Q4K_EMBEDDED
    ; Header groups contain the two half deltas followed by sc0,sc1,min0,min1.
    %assign _j 0
    %rep 4
        S_SHF_R_U32_I (R41+2*_j), (R57+2*_j), 8, CTRL_WAIT(%1,1)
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
        S_HMUL2_R (R41+2*_j), (R41+2*_j), R56, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
%else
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
%endif
%endmacro

; EMIT_Q4K_DEQUANT_16_STORE:
; Dequantizes 16 4-bit weights from R48..R51 (either low nibbles %1==0 or high nibbles %1==1)
; for chunk c = k_chunk & 3 (in R110) using R56..R61 and preloaded FP16x2 magic-float
; constants (R114=+1024h2, R115=-1024h2, R116=+64h2, R117=-64h2, R118=B0, R119=B1),
; directly into 8 FP16x2 regs (R0..R7) via zero-I2FP HADD2 + HFMA2,
; and writes to Write Stage smem_A at [R100] and [R101] via 2x STS.128 (rd_bar=5)!
; Parameter %1: 0 = low nibbles (sub = 2*c), 1 = high nibbles (sub = 2*c + 1)
; Parameter %2: wait mask before reading R48..R51
%macro EMIT_Q4K_DEQUANT_16_STORE 4
    KQ_PREFETCH_B
%ifdef KERNELS_Q4K_EMBEDDED
    S_PRMT_I R14, (R40 + 2*%4 + %1), 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I R15, (R40 + 2*%4 + %1), 0x3232, RZ, CTRL_ALU(1)
%else
    ; The unrolled super-block fixes the scale/minimum byte at assembly time.
%if (%4 & 1)
    S_SHF_R_U32_I       R14, (R58 + (%4 >> 1)), 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R15, (R60 + (%4 >> 1)), 16, CTRL_ALU(6)
%else
    S_MOV_R             R14, (R58 + (%4 >> 1)), CTRL_ALU(1)
    S_MOV_R             R15, (R60 + (%4 >> 1)), CTRL_ALU(6)
%endif
%if %1 == 0
    ; Zero-I2FP Magic-Float for byte 0 (bits 5:0) of sc_w / m_w:
    S_LOP3_3I           R14, R14, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0x00ff, R118, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B0, CTRL_ALU(4)
%else
    ; Zero-I2FP Magic-Float for byte 1 (bits 13:8) of sc_w / m_w:
    S_LOP3_3I           R14, R14, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R15, 0xff00, R119, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R14, R14, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R15, R15, F32_NEG_MAGIC_B1, CTRL_ALU(4)
%endif
    S_FMUL_R            R14, R56, R14, CTRL_ALU(1)          ; d1 = d * sc
    S_FMUL_R            R15, R57, R15, CTRL_ALU(4)          ; m1 = dmin * m
    S_F32_TO_F16_PACK   R14, R14, R14, CTRL_ALU(1)          ; d1_h2 = {d1, d1}
    S_F32_TO_F16_PACK   R15, R15, R15, CTRL_ALU(1)          ; m1_h2 = {m1, m1}

%endif
    %assign _qs 48
%ifdef KERNELS_Q4K_EMBEDDED
%if KQ_WIDE
    %assign _qs (48 + 2*%4)
%endif
%endif
    %assign _pairs (8 >> KQ_WIDE)
    %assign _step (1 << KQ_WIDE)
    %assign _i 0
    %rep _pairs
        S_PRMT_I _i, (_qs+(_i >> 1)), (0x4140 + (_i & 1)*0x0202), RZ, CTRL_WAIT(%2, _step)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep _pairs
        S_LOP3_3I _i, _i, (0x000f000f << (4*%1)), (R114+2*%1), LOP3_AB_OR_C, CTRL_ALU(_step)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep _pairs
        S_HADD2_R _i, _i, (R115+2*%1), CTRL_ALU(_step)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep _pairs
        S_HFMA2_NEGC_R _i, R14, _i, R15, CTRL_ALU(_step)
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(4)
    S_STS_128 R100, %3, R0, CTRL_RD(5, 2)
%if !KQ_WIDE
    S_STS_128 R101, %3, R4, CTRL_RD(5, 2)
%endif
%endmacro

; ============================================================================
; KERNEL 10: k_gemm_q4_k_hmma_sm86 (AMPERE SM86 HMMA.16816.F32.F16 Q4_K GEMM!)
; Computes Y[B, M] = W_q4k[M, K] @ X_f32[B, K]^T (+ optional add_res!)
;   grid = (M / 64, ceil(B / 64), 1), block = 128, regs = 128, shmem = 0x4000
; ============================================================================
%macro Q4K_HEADER 0
%ifdef KERNELS_Q4K_EMBEDDED
    S_LDG_E_128 R56, R106, 0, CTRL_WR(1,1)
    S_LDG_E_128 R60, R106, 16, CTRL_WR(1,1)
%else
    S_LDG_E_128 R52, R106, 0, CTRL_WR(1,1)
%endif
%endmacro

%macro Q4K_LOAD_QUANTS 0
%if KQ_WIDE && KQ_X_BYTES == 2
    ; Carry every 64-column nibble slice in one bank across the super-block.
    %assign _v 0
    %rep 4
        S_LDG_E_64 (R48+2*_v), R108, (32*_v), CTRL_WR(0,1)
        %assign _v _v+1
    %endrep
%else
    KQ_LOAD_WEIGHT R48, R108, 0, 0
%endif
%endmacro

%macro EMIT_Q4K_PREFILL 0
    EMIT_GEMM_64x64_COMMON_SETUP

    ; Setup Q4_K pointers + preload FP16x2 & FP32 Magic-Float constants:
    ;   g_qs_ptr (R108:R109) = g_blk_ptr + 16 + half * 16
    ;   n_chunks (R111) = K >> 6 (K / 64; 4 chunks per 256-weight super-block!)
    ;   k_chunk  (R110) = 0
    ;   R114 = 0x64006400 (+1024h2), R115 = 0xe400e400 (-1024h2)
    ;   R116 = 0x54005400 (+64h2),   R117 = 0xd400d400 (-64h2)
    ;   R118 = F32_MAGIC_B0,         R119 = F32_MAGIC_B1
    S_SHL_I             R20, R14, 4, CTRL_ALU(6)            ; half * 16
%if KQ_WIDE
    S_IMAD_I            R20, R121, 8, R20, CTRL_ALU(6)
%endif
%ifdef KERNELS_Q4K_EMBEDDED
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R15, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R106, R19, 1, R106, CTRL_ALU(6)
%else
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(6)       ; 16 + half * 16
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_qs_ptr
%endif
    S_SHF_R_U32_I       R111, R15, 6, CTRL_ALU(1)           ; n_chunks = K / 64
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; k_chunk = 0
    S_MOV_I             R114, 0x64006400, CTRL_ALU(1)
    S_MOV_I             R115, 0xe400e400, CTRL_ALU(1)
    S_MOV_I             R116, 0x54005400, CTRL_ALU(1)
    S_MOV_I             R117, 0xd400d400, CTRL_ALU(1)
    S_MOV_I             R118, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R119, F32_MAGIC_B1, CTRL_ALU(6)
%if KQ_SPLIT
    ; Split ctaid.z takes super-blocks [z * n, (z + 1) * n), n = c0[0x198]:
    ; headers +32, quants +128 and X fragments +8192 bytes per super-block.
    S_S2R               R20, SR_CTAID_Z, CTRL_WR(0, 1)
    S_MOV_C0            R21, 0x198, CTRL_ALU(6)
    S_IMAD_R            R20, R20, R21, RZ, CTRL_WAIT(1, 6)  ; first super-block (wait bar 0)
    S_SHL_I             R111, R21, 2, CTRL_ALU(1)           ; n_chunks = 4 * n
    S_IMAD_WIDE_U32_I   R106, R20, 32, R106, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R108, R20, 128, R108, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R104, R20, 8192, R104, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R124, R20, 8192, R124, CTRL_ALU(6)
%endif

    ; --- PROLOGUE: Load super-block 0 header + chunk 0 qs + X_lo[0..15] -> Stage 0 ---
    Q4K_HEADER
    Q4K_LOAD_QUANTS
    KQ_LOAD_X

    EMIT_Q4K_UNPACK_HDR 2                                   ; wait bar 1 (hdr)
    EMIT_Q4K_DEQUANT_16_STORE 0, 1, 0, 0                          ; wait bar 0 (qs), low nibbles -> Stage 0 A
    EMIT_PACK_STORE_X16 16, 0                                  ; wait bar 4 (X), pack -> Stage 0 B

    ; Wait bar 5 (STS rd_bar) + advance X_ptr += 128, flip write stage -> Stage 1, BAR.SYNC!
%if KQ_FRAG
    S_NOP CTRL_WAIT(32,1)
%else
    S_IMAD_WIDE_U32_I   R104, R112, (32 * KQ_X_BYTES), R104, CTRL_WAIT(32, 1)
%endif
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; MAIN 2-STAGE SOFTWARE-PIPELINED Q4_K CHUNK LOOP (64 K-cols / iter = 32 HMMAs!)
    ; ========================================================================
.q4g_lp:
    ; One 256-weight super-block, with fixed shared-memory stages and scale selectors.
    %assign _chunk 0
    %rep 4
        KQ_LOAD_X
        EMIT_HMMA_64x64_BK32_DB 0
        EMIT_Q4K_DEQUANT_16_STORE 1, 0, 0x2000, _chunk
        EMIT_PACK_STORE_X16 16, 0x2000
%if KQ_FRAG
    S_NOP CTRL_WAIT(32,1)
%else
        S_IMAD_WIDE_U32_I R104, R112, (32 * KQ_X_BYTES), R104, CTRL_WAIT(32, 6)
%endif
        S_BAR_SYNC        CTRL_ALU(6)
    %if _chunk == 3
        S_IADD3_I         R110, R110, 4, RZ, CTRL_ALU(6)
        S_ISETP_U32_R     CMP_LT, P4, R110, R111, CTRL_YLD(13)
        S_BRA             .q4g_last_mma, PRED_NP4, CTRL_ALU(5)
%ifdef KERNELS_Q4K_EMBEDDED
        S_IMAD_WIDE_U32_I R106, R112, 32, R106, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R108, R112, (32+96*KQ_WIDE), R108, CTRL_ALU(6)
%else
        S_IMAD_WIDE_U32_I R106, R112, Q4K_BLOCK_BYTES, R106, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R108, R112, 48, R108, CTRL_ALU(6)
%endif
    Q4K_HEADER
        Q4K_LOAD_QUANTS
    %elif !KQ_WIDE || KQ_X_BYTES != 2
        S_IMAD_WIDE_U32_I R108, R112, 32, R108, CTRL_ALU(6)
        KQ_LOAD_WEIGHT R48, R108, 0, 0
    %endif
        KQ_LOAD_X
    %if _chunk == 3
.q4g_last_mma:
    %endif
        EMIT_HMMA_64x64_BK32_DB 0x2000
    %if _chunk == 3
        S_BRA .q4g_epilogue, PRED_NP4, CTRL_ALU(5)

        EMIT_Q4K_UNPACK_HDR 2
    %endif
        EMIT_Q4K_DEQUANT_16_STORE 0, 1, 0, ((_chunk+1)&3)
        EMIT_PACK_STORE_X16 16, 0
%if KQ_FRAG
    S_NOP CTRL_WAIT(32,1)
%else
        S_IMAD_WIDE_U32_I R104, R112, (32 * KQ_X_BYTES), R104, CTRL_WAIT(32, 6)
%endif
        S_BAR_SYNC        CTRL_ALU(6)
        %assign _chunk _chunk+1
    %endrep
    S_BRA .q4g_lp, PRED_PT, CTRL_ALU(5)

.q4g_epilogue:
%if KQ_SPLIT
    EMIT_GEMM_64x64_EPILOGUE_SK q4g
%else
    EMIT_GEMM_64x64_EPILOGUE q4g
%endif
%endmacro

%assign KQ_WIDE 0
align 256
k_gemm_q4_k_hmma_sm86:
    EMIT_Q4K_PREFILL

%assign KQ_WIDE 1
align 256
global k_gemm_q4_k_hmma_64x128
k_gemm_q4_k_hmma_64x128:
    EMIT_Q4K_PREFILL

%if KQ_FRAG
%ifdef SASS_SM120
%assign KQ_WIDE 0
%assign KQ_SPLIT 1
align 256
k_gemm_q4_k_hmma_sk:
    EMIT_Q4K_PREFILL
%assign KQ_SPLIT 0
%endif
%endif

%undef KQ_WIDE

; ============================================================================
; Q6_K HELPER MACROS (Alignment-Safe 64-bit Vector Load/Unpack + FP16x2 Dequant)
; ============================================================================
; Because sizeof(block_q6_K) = 210 (% 8 == 2), ql_0/ql_1/qh_0 are always 2-byte
; aligned and differ from g_blk_ptr by multiples of 16 bytes, sharing the exact
; same remainder rem = (ptr & 7) in {0, 2, 4, 6}:
;   P1 = ((ptr & 4) != 0), P2 = ((ptr & 2) != 0)
;   p8 = ptr & ~7 -> 3x LDG.E.64 loads 24 bytes covering [ptr .. ptr+15] with
;   ZERO out-of-bounds reads (row 0 blk 0 has rem=0; max offset 176+23=199 < 210)!

; EMIT_Q6K_LD24_U64: Issues 3x LDG.E.64 from [p8(%1) + %2 + {0,8,16}] -> %3..(%3+5) on bar %4
%macro EMIT_Q6K_LD24_U64 4
    S_LDG_E_64          (%3 + 0), %1, (%2 + 0),  CTRL_WR(%4, 1)
    S_LDG_E_64          (%3 + 2), %1, (%2 + 8),  CTRL_WR(%4, 1)
    S_LDG_E_64          (%3 + 4), %1, (%2 + 16), CTRL_WR(%4, 1)
%endmacro

; EMIT_Q6K_UNPACK_U64: Extracts 4 aligned u32s in %1..(%1+3) from 6 u32s in %2..(%2+5)
; using P1=(rem&4) and P2=(rem&2), after waiting mask %3. Uses R15 as scratch.
%macro EMIT_Q6K_UNPACK_U64 3
    S_SEL_R             (%1 + 0), (%2 + 1), (%2 + 0), P1, CTRL_WAIT(%3, 1)
    S_SEL_R             (%1 + 1), (%2 + 2), (%2 + 1), P1, CTRL_ALU(1)
    S_SEL_R             (%1 + 2), (%2 + 3), (%2 + 2), P1, CTRL_ALU(1)
    S_SEL_R             (%1 + 3), (%2 + 4), (%2 + 3), P1, CTRL_ALU(1)
    S_SEL_R             R15,      (%2 + 5), (%2 + 4), P1, CTRL_ALU(2)
    S_SHF_R_U32_2R      (%1 + 0), (%1 + 0), 16, (%1 + 1), CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_2R      (%1 + 1), (%1 + 1), 16, (%1 + 2), CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_2R      (%1 + 2), (%1 + 2), 16, (%1 + 3), CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_2R      (%1 + 3), (%1 + 3), 16, R15,      CTRL_ALU(4), PRED_P2
%endmacro

; EMIT_Q6K_DEQUANT_16_STORE:
; Dequantizes 16 Q6_K weights for q_part (%1 = 0, 1, 2, or 3):
;   %2 = base reg of 4 packed ql u32s (R48 for q_part 0/2, R52 for q_part 1/3)
;   %3 = FP16x2 packed scale reg (R60={d*sc0,d*sc0}, R61=sc2, R62=sc4, R63=sc6)
;   qh is always in R56..R59; R119 = +1024h2 (0x64006400), R120 = -1056h2 (0xe420e420)
; Writes 8 FP16x2 regs (R0..R7) to Write Stage smem_A [R100] & [R101] (rd_bar=5)!
; Zero I2F_S32, zero F2FP, 4-way interleaved HADD2 + HMUL2!
; Uses scratch R0..R15 only (preserves R16..R31 and R32..R47!).
%macro EMIT_Q6K_DEQUANT_16_STORE 4
    KQ_PREFETCH_B
    %assign _words (4 >> KQ_WIDE)
    %assign _step (1 << KQ_WIDE)
    %assign _i 0
    %rep _words
    %if %1 < 2
        S_LOP3_I      (R8+_i), (R56+_i), (0x03030303 << (2*%1)), LOP3_AND, CTRL_ALU(1)
    %else
        S_SHF_R_U32_I (R8+_i), (%2+_i), 4, CTRL_ALU(1)
    %endif
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(4)
    %assign _i 0
    %rep _words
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
        %rep _words
            S_LOP3_I (R12+_i), (R12+_i), 0x30303030, LOP3_AND, CTRL_ALU(1)
            %assign _i _i+1
        %endrep
        S_NOP CTRL_ALU(4)
    %endif
    %assign _i 0
    %rep _words
    %if %1 < 2
        S_LOP3_3I (R12+_i), (%2+_i), 0x0f0f0f0f, (R8+_i), LOP3_AB_OR_C, CTRL_ALU(1)
    %else
        S_LOP3_3I (R12+_i), (R8+_i), 0x0f0f0f0f, (R12+_i), LOP3_AB_OR_C, CTRL_ALU(1)
    %endif
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(4)
    %assign _pairs (8 >> KQ_WIDE)
    %assign _step (1 << KQ_WIDE)
    %assign _i 0
    %rep _pairs
        S_PRMT_I _i, (R12+(_i >> 1)), (0x4140 + (_i & 1)*0x0202), RZ, CTRL_ALU(_step)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep _pairs
        S_LOP3_R _i, _i, R119, LOP3_OR, CTRL_ALU(_step)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep _pairs
        S_HADD2_R _i, _i, R120, CTRL_ALU(_step)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep _pairs
        S_HMUL2_R _i, _i, %3, CTRL_ALU(_step)
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(4)
    S_STS_128 R100, %4, R0, CTRL_RD(5, 2)
%if !KQ_WIDE
    S_STS_128 R101, %4, R4, CTRL_RD(5, 2)
%endif
%endmacro

; EMIT_Q6K_STAGE_SWAP: wait STS rd_bar 5, advance X_ptr += 128, flip all 8 SMEM stages, BAR.SYNC!
%macro EMIT_Q6K_STAGE_SWAP 0
%if KQ_FRAG
    S_NOP CTRL_WAIT(32,1)
%else
    S_IMAD_WIDE_U32_I   R104, R112, (32 * KQ_X_BYTES), R104, CTRL_WAIT(32, 1)
%endif
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; ============================================================================
; KERNEL 11: k_gemm_q6_k_hmma_sm86 (AMPERE SM86 HMMA.16816.F32.F16 Q6_K GEMM!)
; Computes Y[B, M] = W_q6k[M, K] @ X_f32[B, K]^T (+ optional add_res!)
;   grid = (M / 64, ceil(B / 64), 1), block = 128, regs = 128, shmem = 0x4000
;   100% alignment-safe on 210-byte Q6_K super-blocks (U16/S8 weight loads only!)
; ============================================================================
%ifdef KERNELS_Q4K_EMBEDDED
%define Q6_DELTA_OFFSET 0
%else
%define Q6_DELTA_OFFSET 208
%endif
%macro EMIT_Q6K_PREFILL 0
    EMIT_GEMM_64x64_COMMON_SETUP

    ; Setup Q6_K pointers for half = R14 (0..1):
    ;   g_ql_ptr (R108:R109) = g_blk_ptr + half * 16
    ;   g_qh_ptr (R114:R115) = g_blk_ptr + 128 + half * 16
    ;   g_sc_ptr (R116:R117) = g_blk_ptr + 192 + half
    ;   n_halves (R111) = K >> 7 (K / 128; 2 halves per 256-weight super-block!)
    ;   h_iter   (R110) = 0
    S_SHL_I             R20, R14, 4, CTRL_ALU(6)            ; half * 16
%if KQ_WIDE
    S_IMAD_I            R20, R121, 8, R20, CTRL_ALU(6)
%endif
    S_IADD3_I           R21, R20, 128, RZ, CTRL_ALU(1)      ; 128 + half * 16
    S_IADD3_I           R22, R14, 192, RZ, CTRL_ALU(6)      ; 192 + half
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_ql_ptr
    S_IMAD_WIDE_U32_I   R114, R21, 1, R106, CTRL_ALU(1)     ; g_qh_ptr
%ifdef KERNELS_Q4K_EMBEDDED
    S_SHF_R_U32_I       R19, R15, 8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R116, R19, 192, R106, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R106, R19, 208, R106, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R116, R14, 1, R116, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_I   R116, R22, 1, R106, CTRL_ALU(1)     ; g_sc_ptr
%endif
    S_SHF_R_U32_I       R111, R15, 7, CTRL_ALU(1)           ; n_halves = K / 128
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; h_iter = 0
    S_MOV_I             R119, 0x64006400, CTRL_ALU(1)       ; +1024h2
    S_MOV_I             R120, 0xe420e420, CTRL_ALU(6)       ; -1056h2 (fuses -32!)
%if KQ_SPLIT
    ; Split ctaid.z takes super-blocks [z * n, (z + 1) * n), n = c0[0x198]:
    ; d +2, ql and qh +192, scales +16, X fragments +8192 bytes per super-block.
    S_S2R               R20, SR_CTAID_Z, CTRL_WR(0, 1)
    S_MOV_C0            R21, 0x198, CTRL_ALU(6)
    S_IMAD_R            R20, R20, R21, RZ, CTRL_WAIT(1, 6)  ; first super-block (wait bar 0)
    S_SHL_I             R111, R21, 1, CTRL_ALU(1)           ; n_halves = 2 * n
    S_IMAD_WIDE_U32_I   R106, R20, 2, R106, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R108, R20, 192, R108, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R114, R20, 192, R114, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R116, R20, 16, R116, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R104, R20, 8192, R104, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R124, R20, 8192, R124, CTRL_ALU(6)
%endif

%ifndef KERNELS_Q4K_EMBEDDED
    ; Compute 8-byte-aligned base pointers (R28:R29 = ql&~7, R30:R31 = qh&~7) & P1/P2!
    S_LOP3_I            R28, R108, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R29, R109, CTRL_ALU(1)
    S_LOP3_I            R30, R114, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R31, R115, CTRL_ALU(1)
    S_LOP3_I            R0,  R108, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1,  R108, 2, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_ALU(1)      ; P1 = (rem & 4) != 0
    S_ISETP_U32_I       CMP_NE, P2, R1, 0, CTRL_YLD(13)     ; P2 = (rem & 2) != 0
%endif

    ; --- PROLOGUE: Load half 0 (ql_0, qh_0 via 64-bit vector loads, sc0/2/4/6, d) + X[0..15] ---
%ifdef KERNELS_Q4K_EMBEDDED
    KQ_LOAD_WEIGHT R48, R108, 0, 0
%else
    EMIT_Q6K_LD24_U64   R28, 0, R16, 0                      ; ql_0 -> R16..R21 (bar 0)
%endif
%ifdef KERNELS_Q4K_EMBEDDED
    KQ_LOAD_WEIGHT R56, R114, 0, 1
%else
    EMIT_Q6K_LD24_U64   R30, 0, R22, 1                      ; qh_0 -> R22..R27 (bar 1)
%endif
    S_LDG_E_S8          R60, R116, 0, CTRL_WR(5, 1)         ; sc0 (bar 5)
    S_LDG_E_S8          R61, R116, 2, CTRL_WR(5, 1)         ; sc2
    S_LDG_E_S8          R62, R116, 4, CTRL_WR(5, 1)         ; sc4
    S_LDG_E_S8          R63, R116, 6, CTRL_WR(5, 1)         ; sc6
    S_LDG_E_U16         R118, R106, Q6_DELTA_OFFSET, CTRL_WR(5, 1)      ; d_f16 (bar 5)
    KQ_LOAD_X

    ; Unpack aligned ql_0 -> R48..R51 (wait bar 0), qh_0 -> R56..R59 (wait bar 1)
%ifdef KERNELS_Q4K_EMBEDDED
    S_NOP CTRL_WAIT(1, 1)
%else
    EMIT_Q6K_UNPACK_U64 R48, R16, 1
%endif
%ifdef KERNELS_Q4K_EMBEDDED
    S_NOP CTRL_WAIT(2, 1)
%else
    EMIT_Q6K_UNPACK_U64 R56, R22, 2
%endif
    ; Convert d & sc0..sc6 (wait bar 5 = mask 32, zero-I2FP Magic-Float -> packed FP16x2!)
    S_F16_TO_F32_H0     R113, R118, CTRL_WAIT(32, 1)        ; d_f32
    S_IADD3_I           R60, R60, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R61, R61, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R62, R62, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R63, R63, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(4)
    S_FADD_I            R60, R60, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R61, R61, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R62, R62, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R63, R63, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(4)
    S_FMUL_R            R60, R60, R113, CTRL_ALU(1)         ; d * sc0
    S_FMUL_R            R61, R61, R113, CTRL_ALU(1)         ; d * sc2
    S_FMUL_R            R62, R62, R113, CTRL_ALU(1)         ; d * sc4
    S_FMUL_R            R63, R63, R113, CTRL_ALU(4)         ; d * sc6
    S_F32_TO_F16_PACK   R60, R60, R60, CTRL_ALU(1)          ; {d*sc0, d*sc0}
    S_F32_TO_F16_PACK   R61, R61, R61, CTRL_ALU(1)          ; {d*sc2, d*sc2}
    S_F32_TO_F16_PACK   R62, R62, R62, CTRL_ALU(1)          ; {d*sc4, d*sc4}
    S_F32_TO_F16_PACK   R63, R63, R63, CTRL_ALU(4)          ; {d*sc6, d*sc6}

    EMIT_Q6K_DEQUANT_16_STORE 0, 48, R60, 0                    ; q_part=0 -> Stage 0 A
    EMIT_PACK_STORE_X16 16, 0                                  ; wait bar 4 (X) -> Stage 0 B

    ; Wait STS rd_bar 5, advance X_ptr += 128, flip write stage -> Stage 1, BAR.SYNC!
%if KQ_FRAG
    S_NOP CTRL_WAIT(32,1)
%else
    S_IMAD_WIDE_U32_I   R104, R112, (32 * KQ_X_BYTES), R104, CTRL_WAIT(32, 1)
%endif
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; MAIN 2-STAGE SOFTWARE-PIPELINED Q6_K HALF LOOP (128 K-cols/iter = 64 HMMAs!)
    ; ========================================================================
.q6g_lp:
    ; --- PHASE 0: Compute q_part=0 (16 HMMAs) while prefetching ql_1 & X[+32..+63] ---
    ; (R28:R29 still holds ql_0 & ~7 -> +32 is already 8-byte aligned!)
%ifdef KERNELS_Q4K_EMBEDDED
    KQ_LOAD_WEIGHT R52, R108, 32, 0
%else
    EMIT_Q6K_LD24_U64   R28, 32, R16, 0                     ; ql_1 -> R16..R21 (bar 0)
%endif
    KQ_LOAD_X

%if KQ_FRAG
    EMIT_HMMA_64x64_BK32_DB 0
%else
    EMIT_HMMA_64x64_BK32_SB 0
%endif

%ifdef KERNELS_Q4K_EMBEDDED
    S_NOP CTRL_WAIT(1, 1)
%else
    EMIT_Q6K_UNPACK_U64 R52, R16, 1                         ; wait bar 0 -> R52..R55 = ql_1
%endif
    EMIT_Q6K_DEQUANT_16_STORE 1, 52, R61, 0x2000                    ; q_part=1 -> Write A
    EMIT_PACK_STORE_X16 16, 0x2000                                  ; wait bar 4 -> Write B
    EMIT_Q6K_STAGE_SWAP

    ; --- PHASE 1: Compute q_part=1 (16 HMMAs) while prefetching X[+64..+95] ---
    ; (ZERO weight loads: ql_0 & qh_0 already in R48..51, R56..59!)
    KQ_LOAD_X

%if KQ_FRAG
    EMIT_HMMA_64x64_BK32_DB 0x2000
%else
    EMIT_HMMA_64x64_BK32_SB 0x2000
%endif

    EMIT_Q6K_DEQUANT_16_STORE 2, 48, R62, 0                    ; q_part=2 -> Write A
    EMIT_PACK_STORE_X16 16, 0                                  ; wait bar 4 -> Write B
    EMIT_Q6K_STAGE_SWAP

    ; --- PHASE 2: Compute q_part=2 (16 HMMAs) while prefetching X[+96..+127] ---
    ; (ZERO weight loads: ql_1 & qh_0 already in R52..55, R56..59!)
    KQ_LOAD_X

%if KQ_FRAG
    EMIT_HMMA_64x64_BK32_DB 0
%else
    EMIT_HMMA_64x64_BK32_SB 0
%endif

    EMIT_Q6K_DEQUANT_16_STORE 3, 52, R63, 0x2000                    ; q_part=3 -> Write A
    EMIT_PACK_STORE_X16 16, 0x2000                                  ; wait bar 4 -> Write B
    EMIT_Q6K_STAGE_SWAP

    ; --- PHASE 3: Compute q_part=3 (16 HMMAs) while prefetching NEXT half! ---
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)      ; h_iter++
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13); P4 = (h_iter < n_halves)
    S_BRA               .q6g_no_pf, PRED_NP4, CTRL_ALU(5)

    ; P5 = ((h_iter & 1) == 0): crossed into next 256-weight super-block!
    S_LOP3_I            R0, R110, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)

    ; Advance pointers:
    ;   new sb (P5): blk += 210, ql += 146 (210-64), qh += 178 (210-32), sc += 202 (210-8)
    ;   half 1 (!P5): ql += 64, qh += 32, sc += 8
%ifdef KERNELS_Q4K_EMBEDDED
    S_IMAD_WIDE_U32_I   R106, R112, 2, R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 128, R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R114, R112, 160, R114, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 64, R108, CTRL_ALU(1), PRED_NP5
    S_IMAD_WIDE_U32_I   R114, R112, 32, R114, CTRL_ALU(1), PRED_NP5
    S_IMAD_WIDE_U32_I   R116, R112, 8, R116, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_I   R106, R112, Q6K_BLOCK_BYTES, R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, (Q6K_BLOCK_BYTES-64), R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R114, R112, (Q6K_BLOCK_BYTES-32), R114, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R116, R112, (Q6K_BLOCK_BYTES-8), R116, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 64,  R108, CTRL_ALU(1), PRED_NP5
    S_IMAD_WIDE_U32_I   R114, R112, 32,  R114, CTRL_ALU(1), PRED_NP5
    S_IMAD_WIDE_U32_I   R116, R112, 8,   R116, CTRL_ALU(6), PRED_NP5
%endif

%ifndef KERNELS_Q4K_EMBEDDED
    ; Recompute 8-byte-aligned base pointers (R28:R29, R30:R31) and P1/P2 for next half!
    S_LOP3_I            R28, R108, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R29, R109, CTRL_ALU(1)
    S_LOP3_I            R30, R114, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R31, R115, CTRL_ALU(1)
    S_LOP3_I            R0,  R108, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1,  R108, 2, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R1, 0, CTRL_YLD(13)
%endif

    ; Prefetch next half via 64-bit vector loads into R16..21 (ql_0, bar 0),
    ; R22..27 (qh_0, bar 1), R60..63 & R118 (sc & d, bar 5), and R32..47 (X, bar 4)!
%ifdef KERNELS_Q4K_EMBEDDED
    KQ_LOAD_WEIGHT R48, R108, 0, 0
%else
    EMIT_Q6K_LD24_U64   R28, 0, R16, 0
%endif
%ifdef KERNELS_Q4K_EMBEDDED
    KQ_LOAD_WEIGHT R56, R114, 0, 1
%else
    EMIT_Q6K_LD24_U64   R30, 0, R22, 1
%endif
    S_LDG_E_S8          R60, R116, 0, CTRL_WR(5, 1)
    S_LDG_E_S8          R61, R116, 2, CTRL_WR(5, 1)
    S_LDG_E_S8          R62, R116, 4, CTRL_WR(5, 1)
    S_LDG_E_S8          R63, R116, 6, CTRL_WR(5, 1)
    S_LDG_E_U16         R118, R106, Q6_DELTA_OFFSET, CTRL_WR(5, 1), PRED_P5
    KQ_LOAD_X

.q6g_no_pf:
%if KQ_FRAG
    EMIT_HMMA_64x64_BK32_DB 0x2000
%else
    EMIT_HMMA_64x64_BK32_SB 0x2000
%endif

    S_BRA               .q6g_epilogue, PRED_NP4, CTRL_ALU(5)

%ifdef KERNELS_Q4K_EMBEDDED
    S_NOP CTRL_WAIT(1, 1)
%else
    EMIT_Q6K_UNPACK_U64 R48, R16, 1                         ; wait bar 0 -> R48..51 = ql_0
%endif
%ifdef KERNELS_Q4K_EMBEDDED
    S_NOP CTRL_WAIT(2, 1)
%else
    EMIT_Q6K_UNPACK_U64 R56, R22, 2                         ; wait bar 1 -> R56..59 = qh_0
%endif
    ; Wait bar 5 (mask=32): convert optional new d (PRED_P5) and new sc0..sc6 -> FP16x2!
    S_NOP               CTRL_WAIT(32, 1)
    S_F16_TO_F32_H0     R113, R118, CTRL_ALU(1), PRED_P5
    S_IADD3_I           R60, R60, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R61, R61, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R62, R62, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R63, R63, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(4)
    S_FADD_I            R60, R60, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R61, R61, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R62, R62, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R63, R63, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(4)
    S_FMUL_R            R60, R60, R113, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R113, CTRL_ALU(1)
    S_FMUL_R            R62, R62, R113, CTRL_ALU(1)
    S_FMUL_R            R63, R63, R113, CTRL_ALU(4)
    S_F32_TO_F16_PACK   R60, R60, R60, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R61, R61, R61, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R62, R62, R62, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R63, R63, R63, CTRL_ALU(4)

    EMIT_Q6K_DEQUANT_16_STORE 0, 48, R60, 0                    ; q_part=0 -> Write A
    EMIT_PACK_STORE_X16 16, 0                                  ; wait bar 4 -> Write B
    EMIT_Q6K_STAGE_SWAP
    S_BRA               .q6g_lp, PRED_PT, CTRL_ALU(5)

.q6g_epilogue:
%if KQ_SPLIT
    EMIT_GEMM_64x64_EPILOGUE_SK q6g
%else
    EMIT_GEMM_64x64_EPILOGUE q6g
%endif
%endmacro

%assign KQ_WIDE 0
align 256
k_gemm_q6_k_hmma_sm86:
    EMIT_Q6K_PREFILL

%assign KQ_WIDE 1
align 256
global k_gemm_q6_k_hmma_64x128
k_gemm_q6_k_hmma_64x128:
    EMIT_Q6K_PREFILL

%if KQ_FRAG
%ifdef SASS_SM120
%assign KQ_WIDE 0
%assign KQ_SPLIT 1
align 256
k_gemm_q6_k_hmma_sk:
    EMIT_Q6K_PREFILL
%assign KQ_SPLIT 0
%endif
%endif

%undef KQ_WIDE
