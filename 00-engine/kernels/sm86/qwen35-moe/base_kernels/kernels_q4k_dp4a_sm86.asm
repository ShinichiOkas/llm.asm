; ============================================================================
; kernels_q4k_dp4a_sm86.asm - Low-Power High-Bandwidth INT8 dp4a (IDP.4A.S8.S8)
;                             Decode GEMV Kernels for Native GGML Q4_K / Q6_K
;
; Included into kernels_sm86.asm right after q4k/kernels_q4k_sm86.asm.
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM86 machine code.
;
; Q8_1 decode activation layout (reuses GMOD_VA_PX_Q8 & GMOD_VA_PX_SC, 0 extra VRAM):
;   xq_va  [K]    s8 : per-32-element quantized activations (1 byte/elem -> fits L1!)
;   xds_va [K/32] {f32 d_x, f32 s_x8} : 8 bytes per 32-element block, where
;                      d_x  = max(|x|) / 127.0f
;                      s_x8 = (sum_{i=0..31} x[i]) * 0.125f  (exact FP32 sum / 8!)
;
; Kernels exported:
;   1. k_quant_q8_1_vec          - Vectorized FP32 -> Q8_1 quantizer (1 warp / 32 el)
;   2. k_rmsnorm_q8_1            - Fused RMSNorm + Q8_1 quantizer (0 extra QMDs!)
;   3. k_matvec_q4_k_q8_1        - 1-warp/row 2-stage ping-pong dp4a Q4_K GEMV
;   4. k_matvec_q4_k_q8_1_4w     - 4-warp/row 2-stage ping-pong dp4a Q4_K GEMV
;   5. k_matvec_swiglu_q4_k_q8_1 - Fused Gate+Up+SwiGLU 2-stage ping-pong dp4a Q4_K
;   6. k_matvec_q6_k_q8_1        - 1-warp/row 2-stage ping-pong dp4a Q6_K GEMV
;   7. k_matvec_q6_k_q8_1_4w     - 4-warp/row 2-stage ping-pong dp4a Q6_K GEMV
; ============================================================================

%define F32_EIGHTH          0x3e000000  ; 0.125f
%define LOP3_NOTA_AND_B     0x0c        ; (~A) & B

global k_quant_q8_1_vec
global k_rmsnorm_q8_1
global k_matvec_q4_k_q8_1
global k_matvec_q4_k_q8_1_4w
global k_matvec_swiglu_q4_k_q8_1
global k_matvec_q6_k_q8_1
global k_matvec_q6_k_q8_1_4w

; ============================================================================
; KERNEL 1: k_quant_q8_1_vec
; Quantizes x_va[0..K-1] f32 -> xq_va[K] s8 + xds_va[K/32] {f32 d, f32 s_x8}
;   grid = (K/256, 1, 1), block = 256, regs = 32, shmem = 0x400
;   c0[0x160] u64 xq_va, 0x168 u64 xds_va, 0x170 u64 x_va, 0x178 u32 K
; ============================================================================
align 256
k_quant_q8_1_vec:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID, CTRL_WR(2, 4)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; xq_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; xds_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; x_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)             ; K

    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)   ; idx
    S_ISETP_U32_R       CMP_GE, P0, R11, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P1, R2, 0, CTRL_WAIT(4, 1)  ; P1 = (lane == 0)
    S_IMAD_WIDE_U32_I   R8, R11, 4, R8, CTRL_ALU(6)         ; &x[idx]
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 1)           ; v = x[idx]
    S_IMAD_WIDE_U32_I   R4, R11, 1, R4, CTRL_ALU(1)         ; &xq[idx]
    S_SHF_R_U32_I       R15, R11, 5, CTRL_ALU(6)            ; blk = idx >> 5
    S_IMAD_WIDE_U32_I   R6, R15, 8, R6, CTRL_ALU(4)         ; &xds[blk]

    ; Compute warp amax (R16) & warp sum (R17) across 32 lanes
    S_FMAX_ABS_R        R16, RZ, R14, CTRL_WAIT(1, 1)
    S_MOV_R             R17, R14, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R18, R16, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R19, R17, _d, CTRL_WR(1, 4)
        S_FMAX_R        R16, R16, R18, CTRL_WAIT(1, 1)
        S_FADD_R        R17, R17, R19, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    ; d_x (R12) = amax / 127, s_x8 (R13) = sum * 0.125f, inv_d (R20) = (amax>0) ? 127/amax : 0
    S_FMUL_I            R12, R16, F32_INV_127, CTRL_ALU(1)
    S_FMUL_I            R13, R17, F32_EIGHTH,  CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R20, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(4)
    S_STG_E_64          R6, 0, R12, CTRL_ALU(1), PRED_P1    ; store {d_x, s_x8}
    S_FMUL_I            R20, R20, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R            R20, R20, RZ, P2, CTRL_ALU(6)

    S_FMUL_R            R14, R14, R20, CTRL_ALU(6)
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    S_STG_E_U8          R4, 0, R14, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 2: k_rmsnorm_q8_1 (1024-Thread Fast Fused Decode RMSNorm + Q8_1!)
;   Pass 1: 128-bit vectorized LDG.E.128 (4096 floats/iter -> 2 iters for dim=5120!)
;   Pass 2: 32 warps = 32 Q8_1 blocks/iter (5 iters for dim=5120 instead of 20!)
;   Writes BOTH out_xb_va[dim] f32 AND (xq_va[dim] s8, xds_va[dim/32] {d, s_x8})
;   grid = (1, 1, 1), block = 1024, regs = 40, shmem = 0x400
;   c0[0x160] u64 out_xb_va, 0x168 u64 in_x_va, 0x170 u64 norm_w_va,
;   0x178 u32 dim (multiple of 256), 0x17c f32 rms_eps, 0x180 f32 inv_dim,
;   0x188 u64 xq_va, 0x190 u64 xds_va
; ============================================================================
align 256
k_rmsnorm_q8_1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = 0..1023
    S_S2R               R1, SR_LANEID, CTRL_WR(1, 4)        ; lane = 0..31
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)             ; out_xb_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)             ; in_x_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; dim
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)             ; rms_eps
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; inv_dim
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R29, 0x194, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P5, R1, 0, CTRL_WAIT_YLD(2, 13) ; lane == 0

    ; Pass 1: 128-bit vectorized sum_sq (4 floats/thread, step +4096 floats!)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R19, R0, 2, CTRL_WAIT(1, 6)         ; off = tid * 4
.rnq8_ss_lp:
    S_ISETP_U32_R       CMP_LT, P1, R19, R8, CTRL_YLD(13)
    S_BRA               .rnq8_ss_done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R19, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R32, R20, 0, CTRL_WR(0, 4)
    S_IADD3_I           R19, R19, 4096, RZ, CTRL_ALU(4)
    S_FFMA_R            R18, R32, R32, R18, CTRL_WAIT(1, 6)
    S_FFMA_R            R18, R33, R33, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R34, R34, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R35, R35, R18, CTRL_ALU(6)
    S_BRA               .rnq8_ss_lp, PRED_PT, CTRL_ALU(5)

.rnq8_ss_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R22, R18, _d, CTRL_WR(0, 4)
        S_FADD_R        R18, R18, R22, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_SHF_R_U32_I       R23, R0, 5, CTRL_ALU(6)             ; warp = 0..31
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_STS               R23, 0, R18, CTRL_ALU(6), PRED_P5
    S_BAR_SYNC          CTRL_ALU(6)

    ; Warp 0 reduces all 32 warp sums in parallel via 1 LDS + 5 SHFL_BFLY!
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .rnq8_skip_t0, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R23, R1, 2, CTRL_ALU(6)
    S_LDS               R18, R23, 0, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R22, R18, _d, CTRL_WR(0, 4)
        S_FADD_R        R18, R18, R22, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FFMA_R            R18, R18, R10, R9, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R18, R18, CTRL_WR(1, 4)
    S_STS               RZ, 0, R18, CTRL_WAIT(2, 6), PRED_P5
.rnq8_skip_t0:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R18, RZ, 0, CTRL_WR(0, 4)           ; rrms
    S_MOV_R             R19, R0, CTRL_WAIT(1, 6)            ; off = tid (0..1023)

    ; Pass 2: 32 warps normalize & quantize 1024 floats/iter -> xq & xds!
.rnq8_q_lp:
    S_ISETP_U32_R       CMP_LT, P1, R19, R8, CTRL_YLD(13)
    S_BRA               .rnq8_done, PRED_NP1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R20, R19, 4, R4, CTRL_WAIT(32, 1)   ; wait prev STG rd_bar 5
    S_IMAD_WIDE_U32_I   R22, R19, 4, R6, CTRL_ALU(6)
    S_LDG_E             R14, R20, 0, CTRL_WR(0, 1)          ; x[off]
    S_LDG_E             R15, R22, 0, CTRL_WR(1, 1)          ; w[off]
    S_IMAD_WIDE_U32_I   R30, R19, 4, R2, CTRL_ALU(1)        ; &out_xb[off]
    S_IMAD_WIDE_U32_I   R32, R19, 1, R26, CTRL_ALU(1)       ; &xq[off]
    S_SHF_R_U32_I       R24, R19, 5, CTRL_ALU(6)            ; blk = off >> 5
    S_IMAD_WIDE_U32_I   R34, R24, 8, R28, CTRL_ALU(4)       ; &xds[blk]

    S_FMUL_R            R14, R14, R18, CTRL_WAIT(1, 6)
    S_FMUL_R            R14, R14, R15, CTRL_WAIT(2, 6)      ; v = x * rrms * w
    S_STG_E             R30, 0, R14, CTRL_ALU(1)            ; write FP32 out_xb[off]

    S_FMAX_ABS_R        R16, RZ, R14, CTRL_ALU(1)
    S_MOV_R             R17, R14, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R24, R16, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R25, R17, _d, CTRL_WR(1, 4)
        S_FMAX_R        R16, R16, R24, CTRL_WAIT(1, 1)
        S_FADD_R        R17, R17, R25, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FMUL_I            R12, R16, F32_INV_127, CTRL_ALU(1)
    S_FMUL_I            R13, R17, F32_EIGHTH,  CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R25, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(4)
    S_STG_E_64          R34, 0, R12, CTRL_RD(5, 1), PRED_P5 ; store {d_x, s_x8}
    S_FMUL_I            R25, R25, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R            R25, R25, RZ, P2, CTRL_ALU(6)

    S_FMUL_R            R14, R14, R25, CTRL_ALU(6)
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    S_STG_E_U8          R32, 0, R14, CTRL_RD(5, 2)

    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(6)
    S_BRA               .rnq8_q_lp, PRED_PT, CTRL_ALU(5)

.rnq8_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; SHARED MACRO: EMIT_Q4K_DP4A_COMPUTE hdr_base_reg, qs_reg, w_wait_mask, acc_reg
; Ultra-compact 34-instruction INT8 dp4a Q4_K super-block dot (2.5x lower ALU power!)
; Inputs:
;   R4 = F32_MAGIC_B0, R5 = F32_MAGIC_B1, P4 = (lane>=16), P5 = ((lane&8)!=0)
;   R30 = x_lo (4x s8), R31 = x_hi (4x s8) [bar 3 = mask 8]
;   R32..R35 = {d_lo, s_lo, d_hi, s_hi}    [bar 4 = mask 16]
; Clobbers: R36..R43, (%1+1), (%1+2)
; ============================================================================
%macro EMIT_Q4K_DP4A_COMPUTE 4
    S_SHF_R_U32_I       R37, %2, 4, CTRL_WAIT(%3, 1)
    S_LOP3_I            R36, %2, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R38, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R39, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R40, (%1 + 3), 4, CTRL_ALU(2), PRED_P4
    S_LOP3_I            R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)

    ; Wait bar 3 (mask=8, x_lo/x_hi in R30/R31): 2x 1-cycle dp4a interleaved with header unpack!
    S_IDP4A_S8          R36, R36, R30, RZ, CTRL_WAIT(8, 1)
    S_LOP3_I            R38, R38, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R39, R39, 0x30303030, LOP3_AND, CTRL_ALU(3), PRED_P4
    S_IDP4A_S8          R37, R37, R31, RZ, CTRL_ALU(1)

    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R38, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_LOP3_3I           (%1 + 2), R40,      0x0f0f0f0f, R39, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_I2F_S32           R36, R36, CTRL_ALU(1)
    S_F16_TO_F32_H0     R38, (%1 + 0), CTRL_ALU(1)          ; d
    S_F16_TO_F32_H1     R39, (%1 + 0), CTRL_ALU(1)          ; dmin
    S_I2F_S32           R37, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R40, (%1 + 1), 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R41, (%1 + 2), 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R42, (%1 + 1), 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R43, (%1 + 2), 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R40, R40, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; sc0
    S_FADD_I            R41, R41, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; m0
    S_FADD_I            R42, R42, F32_NEG_MAGIC_B1, CTRL_ALU(1) ; sc1
    S_FADD_I            R43, R43, F32_NEG_MAGIC_B1, CTRL_ALU(2) ; m1

    ; Wait bar 4 (mask=16, xds in R32..R35):
    S_FMUL_R            R36, R36, R32, CTRL_WAIT(16, 1)     ; dot_lo * d_lo
    S_FMUL_R            R37, R37, R34, CTRL_ALU(1)          ; dot_hi * d_hi
    S_FMUL_R            R41, R41, R33, CTRL_ALU(1)          ; m0 * s_lo
    S_FMUL_R            R43, R43, R35, CTRL_ALU(3)          ; m1 * s_hi
    S_FMUL_R            R36, R36, R40, CTRL_ALU(1)          ; sc0 * dot_lo * d_lo
    S_FADD_R            R41, R41, R43, CTRL_ALU(4)          ; m0*s_lo + m1*s_hi
    S_FFMA_R            R36, R37, R42, R36, CTRL_ALU(6)     ; + sc1 * dot_hi * d_hi
    S_FFMA_R            %4,  R38, R36, %4,  CTRL_ALU(4)     ; acc += d * (...)
    S_FFMA_NEGA_R       %4,  R39, R41, %4,  CTRL_ALU(3)     ; acc -= dmin * (...)
%endmacro

%macro EMIT_Q4K_DP4A_ADVANCE 2
    S_IMAD_WIDE_U32_I   R6,  R21, (Q4K_BLOCK_BYTES * %2), R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, (Q4K_BLOCK_BYTES * %2), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R21, (256 * %2),             R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, (64  * %2),             R12, CTRL_ALU(1)
%if %2 == 1
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, %1, 0, CTRL_YLD(13)
%else
    S_IADD3_I           %1, %1, 4, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_R       CMP_LT, P1, %1, R22, CTRL_YLD(13)
%endif
%endmacro

%macro EMIT_Q4K_DP4A_LOOP 3
    ; Prologue: load Block 0 W -> R16..19, R20 (bar 1), X -> R30..31 (bar 3), Xds -> R32..35 (bar 4)
    S_LDG_E_128         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q4K_DP4A_ADVANCE %1, %2

.%3_lp:
    S_LDG_E_128         R24, R6,  0,  CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R28, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 2), PRED_P1
    EMIT_Q4K_DP4A_COMPUTE 16, 20, 2, R29
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q4K_DP4A_ADVANCE %1, %2

    S_LDG_E_128         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1
    EMIT_Q4K_DP4A_COMPUTE 24, 28, 4, R29
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q4K_DP4A_ADVANCE %1, %2
    S_BRA               .%3_lp, PRED_PT, CTRL_ALU(5)
.%3_done:
%endmacro

; ============================================================================
; KERNEL 3: k_matvec_q4_k_q8_1 (1-Warp/Row, 2-Stage Ping-Pong dp4a Q4_K GEMV)
;   grid = ((M+3)/4, 1, 1), block = 128, regs = 48, shmem = 0x400
;   c0[0x160] y_va, 0x168 w_va, 0x170 xq_va, 0x178 M, 0x17c K,
;   0x180 row_stride, 0x184 add_res, 0x188 xds_va
; ============================================================================
align 256
k_matvec_q4_k_q8_1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)          ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)         ; blk_ptr
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)         ; qs_ptr

    ; xq_ptr = xq_va + c*64 + sub*4; xds_ptr = xds_va + c*16
    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)             ; c (0..3)
    S_LOP3_I            R14, R0, 7, LOP3_AND, CTRL_ALU(6)   ; sub (0..7)
    S_SHL_I             R14, R14, 2, CTRL_ALU(6)            ; sub * 4
    S_IMAD_I            R14, R5, 64, R14, CTRL_ALU(6)       ; c*64 + sub*4
    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R5, 16, R12, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    EMIT_Q4K_DP4A_LOOP  R3, 1, q4d1

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6,  0x160, CTRL_ALU(1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q4d1_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q4d1_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 4: k_matvec_q4_k_q8_1_4w (4-Warp/Row, 2-Stage Ping-Pong dp4a Q4_K GEMV)
;   grid = (M, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q4_k_q8_1_4w:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R23, R0, 5, CTRL_WAIT(3, 2)         ; warp_id (0..3)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R22, R3, 8, CTRL_ALU(6)             ; n_blks
    S_ISETP_U32_R       CMP_GE, P0, R23, R22, CTRL_YLD(13)
    S_BRA               .q4d4_reduce, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R23, Q4K_BLOCK_BYTES, R6, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)             ; c
    S_LOP3_I            R14, R0, 7, LOP3_AND, CTRL_ALU(6)   ; sub
    S_SHL_I             R14, R14, 2, CTRL_ALU(6)
    S_IMAD_I            R14, R5, 64, R14, CTRL_ALU(6)
    S_IMAD_I            R14, R23, 256, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)
    S_IMAD_I            R15, R23, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R5, 16, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R15, 1, R12, CTRL_ALU(2)

    S_MOV_R             R3, R23, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    EMIT_Q4K_DP4A_LOOP  R3, 4, q4d4

.q4d4_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R23, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_ALU(1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(4)
    S_FADD_R            R29, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q4d4_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q4d4_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 5: k_matvec_swiglu_q4_k_q8_1
; Fused Gate + Up + SwiGLU with INT8 dp4a + 2-Stage Ping-Pong Prefetch (regs=48!)
;   grid = ((M+3)/4, 1, 1), block = 128, regs = 48, shmem = 0x400
;   c0[0x160] out_va, 0x168 w_gate_va, 0x170 xq_va, 0x178 M, 0x17c K,
;   0x180 row_stride, 0x184 0, 0x188 w_up_va, 0x190 xds_va
; Register map (max R44 <= 45 -> 40 warps/SM @ regs=48!):
;   R6:R7 gate_blk, R10:R11 gate_qs, R14:R15 up_blk, R22:R23 up_qs
;   R8:R9 xq_ptr, R12:R13 xds_ptr, R21 = const 1, R29 = acc_g, R44 = acc_u
;   R16..R19, R20 = Gate W (bar 1); R24..R27, R28 = Up W (bar 2)
;   R30..R31 = X (bar 3); R32..R35 = Xds (bar 4); R36..R43 = scratch
; ============================================================================
align 256
k_matvec_swiglu_q4_k_q8_1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; w_up_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x194, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)          ; acc_g
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(4)          ; acc_u

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_WIDE_U32_R   R6,  R1, R4, R6,  CTRL_ALU(1)       ; gate_blk
    S_IMAD_WIDE_U32_R   R14, R1, R4, R14, CTRL_ALU(6)       ; up_blk
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6,  CTRL_ALU(1)        ; gate_qs
    S_IMAD_WIDE_U32_I   R22, R5, 1, R14, CTRL_ALU(2)        ; up_qs

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)             ; c
    S_LOP3_I            R16, R0, 7, LOP3_AND, CTRL_ALU(6)   ; sub
    S_SHL_I             R16, R16, 2, CTRL_ALU(6)
    S_IMAD_I            R16, R5, 64, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R16, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R5, 16, R12, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    ; Prologue: load Block 0 (Gate -> bar 1, Up -> bar 2, X -> bar 3, Xds -> bar 4)
    S_LDG_E_128         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R24, R14, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R28, R22, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R21, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R21, Q4K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R21, Q4K_BLOCK_BYTES, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R21, 256,             R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 64,              R12, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

.q4sw8_lp:
    ; Compute Gate[k], then immediately prefetch Gate[k+1] while Up[k] computes!
    EMIT_Q4K_DP4A_COMPUTE 16, 20, 2, R29
    S_LDG_E_128         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1

    EMIT_Q4K_DP4A_COMPUTE 24, 28, 4, R44
    S_BRA               .q4sw8_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R24, R14, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R28, R22, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R21, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R21, Q4K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R21, Q4K_BLOCK_BYTES, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R21, 256,             R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 64,              R12, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q4sw8_lp, PRED_PT, CTRL_ALU(5)

.q4sw8_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R44, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R44, R44, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R44, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; SHARED MACROS: EMIT_Q6K_DP4A_* (2-Stage Ping-Pong INT8 dp4a Q6_K GEMV!)
; Lane mapping: h = lane>>4 (0..1), g = (lane>>3)&1 (0..1), q = lane&7 (0..7)
;   P4 = (g != 0)
;   Half A W (bar 1): R16..17 (ql), R18..19 (qh), R20..21 (sc_lo, sc_hi), R24 (d)
;   Half B W (bar 2): R30..31 (ql), R32..33 (qh), R34..35 (sc_lo, sc_hi), R36 (d)
;   X (bar 3): R25..26 (xq_lo, xq_hi); Xds (bar 4): R27, R37 (dx_lo, dx_hi)
;   Scratch: R38..R43; Persistent: R0..R15, R22:R23 (xds_ptr), R28=1, R29=acc, R44..45
; ============================================================================
%macro EMIT_Q6K_DP4A_LD_A 1
    Q6K_LDG_W_U16       R16, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    Q6K_LDG_W_U16       R17, R10, 2,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    Q6K_LDG_W_U16       R18, R12, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    Q6K_LDG_W_U16       R19, R12, 2,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    Q6K_LDG_W_S8        R20, R14, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    Q6K_LDG_W_S8        R21, R14, 4,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    Q6K_LDG_W_U16       R24, R6,  208, CTRL_WR_RD_WAIT(1, 0, 0, 2), %1
%endmacro

; Load hooks: a kernel may point these at other load forms around its
; EMIT_Q6K_DP4A_LOOP (qwen35-moe SM120 does, for L2 cache policies).
%ifndef Q6K_LDG_W_U16
%define Q6K_LDG_W_U16 S_LDG_E_U16
%define Q6K_LDG_W_S8 S_LDG_E_S8
%define Q6K_LDG_X S_LDG_E
%endif

%macro EMIT_Q6K_DP4A_LD_B 1
    Q6K_LDG_W_U16       R30, R10, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    Q6K_LDG_W_U16       R31, R10, 2,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    Q6K_LDG_W_U16       R32, R12, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    Q6K_LDG_W_U16       R33, R12, 2,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    Q6K_LDG_W_S8        R34, R14, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    Q6K_LDG_W_S8        R35, R14, 4,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    Q6K_LDG_W_U16       R36, R6,  208, CTRL_WR_RD_WAIT(2, 0, 0, 2), %1
%endmacro

%macro EMIT_Q6K_DP4A_LD_X 0
    Q6K_LDG_X           R25, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    Q6K_LDG_X           R26, R8,  64, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    Q6K_LDG_X           R27, R22, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 1)
    Q6K_LDG_X           R37, R22, 16, CTRL_WR_RD_WAIT(4, 0, 0, 2)
%endmacro

%macro EMIT_Q6K_DP4A_ADVANCE 2
    S_IMAD_WIDE_U32_I   R6,  R28, (Q6K_BLOCK_BYTES * %2), R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, (Q6K_BLOCK_BYTES * %2), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R28, (Q6K_BLOCK_BYTES * %2), R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, (Q6K_BLOCK_BYTES * %2), R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, (256 * %2),             R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R28, (64  * %2),             R22, CTRL_ALU(1)
%if %2 == 1
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, %1, 0, CTRL_YLD(13)
%else
    S_IADD3_I           %1, %1, 4, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_R       CMP_LT, P1, %1, R45, CTRL_YLD(13)
%endif
%endmacro

; EMIT_Q6K_DP4A_COMPUTE ql_lo, ql_hi, qh_lo, qh_hi, sc_lo, sc_hi, d_reg, w_wait_mask
%macro EMIT_Q6K_DP4A_COMPUTE 8
    ; Wait W (%8): pack ql (R38) & qh (R39), shift qh>>2 if g==1 (P4), convert sc & d!
    S_PRMT_I            R38, %1, 0x5410, %2, CTRL_WAIT(%8, 1) ; ql4
    S_PRMT_I            R39, %3, 0x5410, %4, CTRL_ALU(1)      ; qh4
    S_I2F_S32           R42, %5, CTRL_ALU(1)                  ; float(sc_lo) (XU)
    S_I2F_S32           R43, %6, CTRL_ALU(1)                  ; float(sc_hi) (XU)
    S_F16_TO_F32_H0     %7,  %7, CTRL_ALU(2)                  ; d_f32
    S_SHF_R_U32_I       R39, R39, 2, CTRL_ALU(6), PRED_P4     ; align qh for g=0/1

    ; Assemble 4x u6 low-nibble (R40) & high-nibble (R41):
    S_LOP3_I            R40, R39, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R41, R38, 4, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 0x30303030, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R40, R40, 4, CTRL_ALU(6)
    S_LOP3_3I           R40, R38, 0x0f0f0f0f, R40, LOP3_AB_OR_C, CTRL_ALU(1) ; q6_lo (0..63)
    S_LOP3_3I           R41, R41, 0x0f0f0f0f, R39, LOP3_AB_OR_C, CTRL_ALU(6) ; q6_hi (0..63)

    ; Exact 4-byte SIMD (q6 - 32) -> signed int8 (-32..+31) in 3 ops each!
    S_LOP3_I            R38, R40, 0x20202020, LOP3_NOTA_AND_B, CTRL_ALU(1)
    S_LOP3_I            R39, R41, 0x20202020, LOP3_NOTA_AND_B, CTRL_ALU(6)
    S_IMAD_I            R38, R38, 7, RZ, CTRL_ALU(1)
    S_IMAD_I            R39, R39, 7, RZ, CTRL_ALU(6)
    S_LOP3_3I           R40, R40, 0x1f1f1f1f, R38, LOP3_AB_OR_C, CTRL_ALU(1) ; q6_lo - 32 (s8)
    S_LOP3_3I           R41, R41, 0x1f1f1f1f, R39, LOP3_AB_OR_C, CTRL_ALU(6) ; q6_hi - 32 (s8)

    ; Wait X bar 3 (mask=8, R25/R26): 2x 1-cycle dp4a!
    S_IDP4A_S8          R40, R40, R25, RZ, CTRL_WAIT(8, 1)
    S_IDP4A_S8          R41, R41, R26, RZ, CTRL_ALU(6)
    S_I2F_S32           R40, R40, CTRL_ALU(1)
    S_I2F_S32           R41, R41, CTRL_ALU(6)

    ; Wait Xds bar 4 (mask=16, R27=dx_lo, R37=dx_hi):
    S_FMUL_R            R42, R42, R27, CTRL_WAIT(16, 1)     ; sc_lo * dx_lo
    S_FMUL_R            R43, R43, R37, CTRL_ALU(6)          ; sc_hi * dx_hi
    S_FMUL_R            R40, R40, R42, CTRL_ALU(6)          ; dot_lo * sc_lo * dx_lo
    S_FFMA_R            R40, R41, R43, R40, CTRL_ALU(6)     ; + dot_hi * sc_hi * dx_hi
    S_FFMA_R            R29, %7,  R40, R29, CTRL_ALU(3)     ; acc += d * (...)
%endmacro

%macro EMIT_Q6K_DP4A_LOOP 3
    EMIT_Q6K_DP4A_LD_A  PRED_PT
    EMIT_Q6K_DP4A_LD_X
    EMIT_Q6K_DP4A_ADVANCE %1, %2

.%3_lp:
    EMIT_Q6K_DP4A_LD_B  PRED_P1
    EMIT_Q6K_DP4A_COMPUTE R16, R17, R18, R19, R20, R21, R24, 2
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    EMIT_Q6K_DP4A_LD_X
    EMIT_Q6K_DP4A_ADVANCE %1, %2

    EMIT_Q6K_DP4A_LD_A  PRED_P1
    EMIT_Q6K_DP4A_COMPUTE R30, R31, R32, R33, R34, R35, R36, 4
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    EMIT_Q6K_DP4A_LD_X
    EMIT_Q6K_DP4A_ADVANCE %1, %2
    S_BRA               .%3_lp, PRED_PT, CTRL_ALU(5)
.%3_done:
%endmacro

; ============================================================================
; KERNEL 6: k_matvec_q6_k_q8_1 (1-Warp/Row, 2-Stage Ping-Pong dp4a Q6_K GEMV)
;   grid = ((M+3)/4, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q6_k_q8_1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R23, 0x18c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)         ; blk_ptr

    ; h = lane>>4 (R16), g = (lane>>3)&1 (R17), q = lane&7 (R18), sub16 = q>>2 (R19)
    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R18, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(6)            ; sub16 (0..1)
    S_ISETP_U32_I       CMP_NE, P4, R17, 0, CTRL_ALU(2)     ; P4 = (g != 0)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)            ; q * 4

    ; ql_ptr = blk + h*64 + g*32 + q*4
    S_IMAD_I            R20, R16, 64, R18, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 32, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(1)
    ; qh_ptr = blk + 128 + h*32 + q*4
    S_IMAD_I            R20, R16, 32, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(1)
    ; sc_ptr = blk + 192 + h*8 + g*2 + sub16
    S_IMAD_I            R20, R16, 8, R19, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 2, R20, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(1)
    ; xq_ptr = xq_va + h*128 + g*32 + q*4; xds_ptr = xds_va + (h*4 + g)*8
    S_IMAD_I            R20, R16, 128, R18, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 32,  R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1,   R8,  CTRL_ALU(1)
    S_IMAD_I            R20, R16, 4,   R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R20, 8,   R22, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)              ; n_blks

    EMIT_Q6K_DP4A_LOOP  R3, 1, q6d1

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1) ; SM120: LD_B rd bar 0 on R6/R14 (3.8)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q6d1_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q6d1_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 7: k_matvec_q6_k_q8_1_4w (4-Warp/Row, 2-Stage Ping-Pong dp4a Q6_K GEMV)
;   grid = (M, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q6_k_q8_1_4w:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R23, 0x18c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R44, R0, 5, CTRL_WAIT(3, 2)         ; warp_id (0..3)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R45, R3, 8, CTRL_ALU(6)             ; n_blks
    S_ISETP_U32_R       CMP_GE, P0, R44, R45, CTRL_YLD(13)
    S_BRA               .q6d4_reduce, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R44, Q6K_BLOCK_BYTES, R6, CTRL_ALU(6)

    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R18, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R17, 0, CTRL_ALU(2)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)

    S_IMAD_I            R20, R16, 64, R18, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 32, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(1)

    S_IMAD_I            R20, R16, 32, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(1)

    S_IMAD_I            R20, R16, 8, R19, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 2, R20, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(1)

    S_IMAD_I            R20, R16, 128, R18, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 32,  R20, CTRL_ALU(6)
    S_IMAD_I            R20, R44, 256, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1,   R8,  CTRL_ALU(1)

    S_IMAD_I            R20, R16, 4,   R17, CTRL_ALU(6)
    S_IMAD_I            R20, R44, 8,   R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R20, 8,   R22, CTRL_ALU(2)

    S_MOV_R             R3, R44, CTRL_ALU(6)

    EMIT_Q6K_DP4A_LOOP  R3, 4, q6d4

.q6d4_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R44, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R44, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_ALU(1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(4)
    S_FADD_R            R29, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q6d4_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q6d4_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
