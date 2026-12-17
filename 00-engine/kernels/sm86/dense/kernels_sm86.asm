; ============================================================================
; kernels_sm86.asm - All 7 Hand-Assembled NVIDIA Ampere SM86 (GA102) SASS
;                    Inference Kernels for Qwen3 (.asmbin v2 Q8_0 FP16-scale)
;
; Assembled 100% by pure NASM using sass_sm86.inc.
; Zero nvcc. Zero ptxas. Zero CUDA Toolkit. Zero libc.
;
; Hardware scoreboard discipline (verified on RTX 3090 GA102):
;   - Every concurrent variable-latency op (S2R, LDG, LDS, MUFU, SHFL) gets its
;     own dedicated write barrier (bar 0..5); never share a barrier across two
;     S2R instructions or across different pipes (e.g. LDS vs LDG).
;   - Fixed-latency ALU/SHF/IMAD producers use stall >= 4..6 before dependent
;     consumers.
;
; Kernels exported (each 256-byte aligned in .rodata):
;   1. k_embed_dequant       (grid=dim/256, block=256, regs=24, shmem=1024)
;   2. k_rmsnorm             (grid=1,       block=256, regs=40, shmem=1024)
;   3. k_matvec_q8_0         (grid=M/4,     block=128, regs=40, shmem=1024)
;   4. k_matvec_q8_0_4w      (grid=M,       block=128, regs=40, shmem=1024)
;   5. k_matvec_swiglu_q8_0  (grid=FF/4,    block=128, regs=48, shmem=1024)
;   6. k_qk_norm_rope_kv     (grid=24,      block=32,  regs=40, shmem=1024)
;   7. k_gqa_attention       (grid=16,      block=512, regs=48, shmem=9216)
;   8. k_argmax_p1           (grid=64,      block=256, regs=32, shmem=1024)
;   9. k_argmax_p2           (grid=1,       block=32,  regs=24, shmem=1024)
; ============================================================================

bits 64
default rel

%include "sass_sm86.inc"
%include "q4k/sass_q4k_ext.inc"

; FP32 hex constants
%define F32_ZERO        0x00000000
%define F32_ONE         0x3f800000
%define F32_NEG_ONE     0xbf800000
%define F32_LOG2E       0x3fb8aa3b  ; +1.44269504f
%define F32_NEG_LOG2E   0xbfb8aa3b  ; -1.44269504f
%define F32_NEG_80      0xc2a00000  ; -80.0f (safe lower clamp for MUFU.EX2)
%define F32_POS_80      0x42a00000  ; +80.0f (safe upper clamp for MUFU.EX2)
%define F32_NEG_BIG     0xf1800000  ; -1.267e30f (safe -inf init for max)

section .rodata

global sass_kernels_start
global sass_kernels_end
global k_embed_dequant
global k_rmsnorm
global k_matvec_q8_0
global k_rmsnorm_matvec_q8_0
global k_matvec_q8_0_4w
global k_rmsnorm_matvec_swiglu_q8_0
global k_fused_qk_rope_gqa
global k_argmax_p1
global k_argmax_p2
global k_swiglu_vec

; Pad current position up to next 256-byte boundary with valid SM86 NOP instructions
%macro S_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

align 256
sass_kernels_start:

; ============================================================================
; KERNEL 1: k_embed_dequant
; Dequantizes row state[0] (token_id) of Q8_0 FP16-scale embed matrix -> buf_x
;   c0[0x160] u64 emb_va
;   c0[0x168] u64 out_x_va
;   c0[0x170] u64 state_va  ([+0] = token_id)
;   c0[0x178] u32 dim
;   c0[0x17c] u32 row_stride (dim + dim/16)
; ============================================================================
align 256
k_embed_dequant:
    ; R0 = tid.x (bar 0), R1 = ctaid.x (bar 1)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)      ; emb_va lo
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)      ; emb_va hi
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)      ; out_x_va lo
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)      ; out_x_va hi
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)      ; state_va lo
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)      ; state_va hi
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)      ; dim
    S_MOV_C0            R9, 0x17c, CTRL_ALU(4)      ; row_stride

    ; Load token_id = [state_va + 0] -> R10 (bar 2)
    S_LDG_E             R10, R6, 0, CTRL_WR(2, 4)
    ; Wait bar 0+1 (mask=3): idx = ctaid.x * 256 + tid.x -> R11
    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Wait bar 2 (mask=4, token_id): row_ptr (R2,R3) = emb_va + token_id * row_stride
    S_IMAD_WIDE_U32_R   R2, R10, R9, R2, CTRL_WAIT(4, 6)
    ; w_ptr (R12,R13) = row_ptr + idx * 1
    S_IMAD_WIDE_U32_I   R12, R11, 1, R2, CTRL_ALU(6)
    ; s_ptr (R14,R15) = row_ptr + dim + (idx >> 5) * 2
    S_SHF_R_U32_I       R10, R11, 5, CTRL_ALU(6)    ; blk = idx >> 5
    S_IMAD_I            R10, R10, 2, R8, CTRL_ALU(6); dim + blk * 2
    S_IMAD_WIDE_U32_I   R14, R10, 1, R2, CTRL_ALU(6)

    ; Load int8 weight -> R10 (bar 0), fp16 scale -> R1 (bar 1)
    S_LDG_E_S8          R10, R12, 0, CTRL_WR(0, 4)
    S_LDG_E_U16         R1,  R14, 0, CTRL_WR(1, 4)
    ; Compute out_ptr (R4,R5) = out_x_va + idx * 4 while loads are in flight
    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, CTRL_ALU(6)

    ; Wait bar 0+1 (mask=3): convert w_s8 -> f32 (R10), s_f16 -> f32 (R1), multiply, store
    S_I2F_S32           R10, R10, CTRL_WAIT(3, 4)
    S_F16_TO_F32_H0     R1,  R1,  CTRL_ALU(6)
    S_FMUL_R            R10, R10, R1, CTRL_ALU(6)
    S_STG_E             R4, 0, R10, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 2: k_rmsnorm (Vectorized LDG.E.128 / STG.E.128; 0-reload fast path for dim<=1024!)
; out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]
;   c0[0x160] u64 out_va
;   c0[0x168] u64 in_va
;   c0[0x170] u64 w_va
;   c0[0x178] u32 dim  (multiple of 4)
;   c0[0x17c] f32 eps
;   c0[0x180] f32 inv_dim (1.0f / dim)
; ============================================================================
align 256
k_rmsnorm:
    ; R0 = tid.x (0..255, bar 0)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)      ; out_va lo
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)      ; out_va hi
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)      ; in_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)      ; in_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)      ; w_va lo
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)      ; w_va hi
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)     ; dim
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)     ; eps
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)     ; inv_dim
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(4)  ; ss = 0.0f

    ; Wait bar 0 (mask=1): lane = tid & 31, warp = tid >> 5, i0 = tid * 4
    S_LOP3_I            R1, R0, 31, LOP3_AND, CTRL_WAIT(1, 2)
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(2)
    S_SHL_I             R3, R0, 2, CTRL_ALU(6)      ; i = tid * 4
    S_ISETP_U32_I       CMP_EQ, P3, R10, 1024, CTRL_YLD(13) ; fast 1-pass path when dim <= 1024!
    S_BRA               .rms_gen_ss, PRED_NP3, CTRL_ALU(5)

    ; Fast path (dim <= 1024, e.g. Qwen3-0.6B dim=1024): load x0..3 AND w0..3 ONCE in registers!
    S_IMAD_WIDE_U32_I   R14, R3, 4, R6, CTRL_ALU(2) ; &in[tid*4]
    S_IMAD_WIDE_U32_I   R24, R3, 4, R8, CTRL_ALU(2) ; &w[tid*4]
    S_IMAD_WIDE_U32_I   R26, R3, 4, R4, CTRL_ALU(6) ; &out[tid*4]
    S_LDG_E_128         R16, R14, 0, CTRL_WR(1, 2)  ; R16..R19 = x0..x3 (bar 1)
    S_LDG_E_128         R20, R24, 0, CTRL_WR(2, 4)  ; R20..R23 = w0..w3 (bar 2)
    S_FMUL_R            R13, R16, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R15, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(1)
    S_FFMA_R            R15, R19, R19, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R15, CTRL_ALU(6)
    S_BRA               .rms_reduce, PRED_PT, CTRL_ALU(5)

.rms_gen_ss:
    S_ISETP_U32_R       CMP_GE, P0, R3, R10, CTRL_YLD(13)
    S_BRA               .rms_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R14, R3, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R14, 0, CTRL_WR(1, 4)
    S_IADD3_I           R3, R3, 1024, RZ, CTRL_ALU(2)
    S_FFMA_R            R13, R16, R16, R13, CTRL_WAIT(2, 4)
    S_FFMA_R            R13, R17, R17, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R19, R19, R13, CTRL_ALU(6)
    S_BRA               .rms_gen_ss, PRED_PT, CTRL_ALU(5)

.rms_reduce:
    ; Warp reduction of R13 (ss) via SHFL.BFLY 16, 8, 4, 2, 1 (bar 1)
    S_SHFL_BFLY         R15, R13, 16, CTRL_WR(1, 4)
    S_FADD_R            R13, R13, R15, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R15, R13, 8, CTRL_WR(1, 4)
    S_FADD_R            R13, R13, R15, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R15, R13, 4, CTRL_WR(1, 4)
    S_FADD_R            R13, R13, R15, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R15, R13, 2, CTRL_WR(1, 4)
    S_FADD_R            R13, R13, R15, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R15, R13, 1, CTRL_WR(1, 4)
    S_FADD_R            R13, R13, R15, CTRL_WAIT(2, 6)

    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_YLD(13)
    S_SHL_I             R28, R2, 2, CTRL_ALU(6)
    S_STS               R28, 0, R13, CTRL_RD(RB120(3), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)

    ; Warp 0 reduces 8 warp partials via 1 LDS + 3 SHFL.BFLY -> inv_rms -> smem[0]!
    S_ISETP_U32_I       CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_BRA               .rms_after_inv, PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R28, R1, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R28, R28, 2, CTRL_ALU(6)
    S_LDS               R13, R28, 0, CTRL_WR(0, 4)
    S_SHFL_BFLY         R15, R13, 4, CTRL_WR_WAIT(1, 1, 4)
    S_FADD_R            R13, R13, R15, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R15, R13, 2, CTRL_WR(1, 4)
    S_FADD_R            R13, R13, R15, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R15, R13, 1, CTRL_WR(1, 4)
    S_FADD_R            R13, R13, R15, CTRL_WAIT(2, 6)
    S_FFMA_R            R13, R13, R12, R11, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R13, R13, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_STS               RZ, 0, R13, CTRL_RD_WAIT(RB120(3), 1, 4), PRED_P1

.rms_after_inv:
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)
    S_LDS               R13, RZ, 0, CTRL_WR(0, 4)   ; inv_rms (bar 0)
    S_BRA               .rms_gen_wr, PRED_NP3, CTRL_ALU(5)

    ; Fast path store: x0..3 (R16..19) and w0..3 (R20..23, bar 2) ALREADY in registers!
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(5, 1) ; wait bar 0 (1) + bar 2 (4) = 5!
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R20, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)
    S_STG_E_128         R26, 0, R16, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.rms_gen_wr:
    S_SHL_I             R3, R0, 2, CTRL_WAIT(1 | WB120(4), 6)
.rms_wr_lp:
    S_ISETP_U32_R       CMP_GE, P0, R3, R10, CTRL_YLD(13)
    S_BRA               .rms_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R14, R3, 4, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R24, R3, 4, R8, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R26, R3, 4, R4, CTRL_WAIT(8, 6)        ; last trip's STG read R26, R16..R19
    S_LDG_E_128         R16, R14, 0, CTRL_WR(1, 2)
    S_LDG_E_128         R20, R24, 0, CTRL_WR(2, 4)
    S_IADD3_I           R3, R3, 1024, RZ, CTRL_ALU(2)
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(6, 1)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R20, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)
    S_STG_E_128         R26, 0, R16, CTRL_RD(3, 6)
    S_BRA               .rms_wr_lp, PRED_PT, CTRL_ALU(5)

.rms_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 3: k_matvec_q8_0 (LDG.E.64 256-col/iter, Dual-Accum, 1 Warp/Row)
;   4 warps per block (128 threads), 1 warp computes 1 output row.
;   Each lane loads 8 consecutive int8s (LDG.E.64, all in 1 Q8_0 block!),
;   1 fp16 scale (lane >> 2), and 8 f32 activations (2x LDG.E.128) per iter!
;   c0[0x160] u64 y_va
;   c0[0x168] u64 w_va
;   c0[0x170] u64 x_va
;   c0[0x178] u32 M
;   c0[0x17c] u32 K (multiple of 256)
;   c0[0x180] u32 row_stride (K + K/16)
;   c0[0x184] u32 add_res (0=store, 1=add to y[row])
; ============================================================================
align 256
k_matvec_q8_0:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)      ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)      ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)      ; row_stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)      ; w_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)      ; w_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)      ; x_va lo
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)      ; x_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)         ; const 1
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)  ; acc = 0.0f

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 6)  ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(4) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)  ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; row_base (R6,R7) = w_va + row * row_stride
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    ; s_ptr (R10,R11) = row_base + K + (lane >> 2) * 2 (8 Q8_0 blocks per 256 cols!)
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(6)      ; blk_in_8 = lane >> 2 (0..7)
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)  ; K + blk * 2
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(6)
    ; q_ptr (R6,R7) = row_base + lane * 8
    S_IMAD_WIDE_U32_I   R6, R0, 8, R6, CTRL_ALU(4)
    ; x_ptr (R8,R9) = x_va + lane * 32
    S_IMAD_WIDE_U32_I   R8, R0, 32, R8, CTRL_ALU(4)
    ; n_iters = K >> 8 (K / 256) -> R3
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)

.mv_lp:
    ; Issue all 4 loads with SEPARATE write barriers (1, 2, 3, 4) and rd_bar=0!
    S_LDG_E_64          R12, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1) ; R12..13 = 8x int8 (bar 1)
    S_LDG_E_U16         R14, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1) ; R14 = fp16 scale (bar 2)
    S_LDG_E_128         R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; R16..19 = x[0..3] (bar 3)
    S_LDG_E_128         R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 4) ; R20..23 = x[4..7] (bar 4)

    ; Wait bar 0 (LSU latched ptrs), advance pointers & loop counter while loads fly!
    S_IMAD_WIDE_U32_I   R6,  R28, 256,  R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 16,   R10, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1,    RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_ALU(2)

    ; Wait bar 1 (mask=2, R12..13 ready): unpack low 4 int8s (w0..3)
    S_PRMT_I            R24, R12, 0x8880, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R25, R12, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R12, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R12, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R14, R14,             CTRL_WAIT(4, 2) ; wait bar 2 (scale)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    ; Wait bar 3 (mask=8, x0..3 ready): dual-accum dotA/dotB on first 4 elems!
    S_FMUL_R            R30, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    ; Unpack high 4 int8s (w4..7 from R13) right between FMUL and FFMA to hide latency!
    S_PRMT_I            R24, R13, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R13, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R13, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R13, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    ; Wait bar 4 (mask=16, x4..7 ready): accumulate second 4 elems into dotA/dotB!
    S_FFMA_R            R30, R24, R20, R30, CTRL_WAIT(16, 1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R29, R30, R14, R29, CTRL_ALU(4)
    S_BRA               .mv_lp, PRED_P1, CTRL_ALU(5)

    ; Warp reduction of R29 (acc)
    S_SHFL_BFLY         R20, R29, 16, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 8, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 4, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 2, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 1, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .mv_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.mv_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; SHARED MACRO: EMIT_FUSED_RMSNORM_1024
; Runs inside a 128-thread (4-warp) block for K=1024 before matvec!
; Reads raw x[0..1023] from c0[0x170] and norm_w[0..1023] from c0[0x190],
; computes RMSNorm with eps=c0[0x198], inv_dim=c0[0x19c], and stores the
; normalized 1024 floats into shared memory [0x0000..0x0fff] via STS.128!
; On exit: R0 = lane (0..31), R1 = ctaid.x, R5 = warp (0..3), smem[0..4095] ready!
; ============================================================================
%macro EMIT_FUSED_RMSNORM_1024 1
    ; R0 = tid.x (0..127, bar 0), R1 = ctaid.x (bar 1)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)     ; raw x_va lo
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)     ; raw x_va hi
    S_MOV_C0            R8,  0x190, CTRL_ALU(1)     ; norm_w_va lo
    S_MOV_C0            R9,  0x194, CTRL_ALU(1)     ; norm_w_va hi
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)     ; eps
    S_MOV_C0            R11, 0x19c, CTRL_ALU(4)     ; inv_dim (1/1024)

    ; Wait bar 0+1 (mask=3): R14 = tid * 32 (byte offset in x, norm_w, and smem!)
    S_SHL_I             R14, R0, 5, CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R5,  R0, 5, CTRL_ALU(2)     ; warp (0..3)
    S_LOP3_I            R15, R0, 31, LOP3_AND, CTRL_ALU(4) ; lane (0..31)

    ; Compute &x[tid*8] (R6,R7) and &norm_w[tid*8] (R8,R9), issue 4x LDG.E.128!
    S_IMAD_WIDE_U32_I   R6, R14, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R14, 1, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R6, 0,  CTRL_WR(1, 1)  ; x0..3 (bar 1)
    S_LDG_E_128         R20, R6, 16, CTRL_WR(2, 1)  ; x4..7 (bar 2)
    S_LDG_E_128         R24, R8, 0,  CTRL_WR(3, 1)  ; nw0..3 (bar 3)
    S_LDG_E_128         R28, R8, 16, CTRL_WR(4, 4)  ; nw4..7 (bar 4)

    ; Wait bar 1+2 (mask=6, x0..7 ready): ss = sum(x[0..7]^2) in R12
    S_FMUL_R            R12, R16, R16, CTRL_WAIT(6, 1)
    S_FMUL_R            R13, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R12, R18, R18, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R19, R19, R13, CTRL_ALU(4)
    S_FFMA_R            R12, R20, R20, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R21, R21, R13, CTRL_ALU(4)
    S_FFMA_R            R12, R22, R22, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R23, R23, R13, CTRL_ALU(4)
    S_FADD_R            R12, R12, R13, CTRL_ALU(6)

    ; Warp reduce R12 across 32 lanes (bar 1 free!)
    S_SHFL_BFLY         R13, R12, 16, CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R13, R12, 8,  CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R13, R12, 4,  CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R13, R12, 2,  CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R13, R12, 1,  CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)

    ; Lane 0 writes warp partial to smem[0x1000 + warp*4]
    S_ISETP_U32_I       CMP_EQ, P0, R15, 0, CTRL_YLD(13)
    S_SHL_I             R13, R5, 2, CTRL_ALU(6)
    S_STS               R13, 0x1000, R12, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    ; Warp 0 (uniform branch) sums 4 warp partials -> inv_rms -> smem[0x1010]
    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_YLD(13)
    S_BRA               %1, PRED_P0, CTRL_ALU(5)
    S_LDS               R12, RZ, 0x1000, CTRL_WR(0, 1)
    S_LDS               R13, RZ, 0x1004, CTRL_WR(1, 1)
    S_LDS               R6,  RZ, 0x1008, CTRL_WR(2, 1)
    S_LDS               R7,  RZ, 0x100c, CTRL_WR(5, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(39, 1) ; wait bars 0,1,2,5 (1|2|4|32 = 39)
    S_FADD_R            R6,  R6,  R7,  CTRL_ALU(4)
    S_FADD_R            R12, R12, R6,  CTRL_ALU(6)
    S_FFMA_R            R12, R12, R11, R10, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R12, R12, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_STS               RZ, 0x1010, R12, CTRL_RD_WAIT(RB120(5), 1, 4), PRED_P1
%1:
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    ; All 128 threads load inv_rms (bar 0), wait nw0..7 (bar 3+4 = mask 24 -> total 25), write xb to smem!
    S_LDS               R12, RZ, 0x1010, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R12, CTRL_WAIT(25, 1)
    S_FMUL_R            R17, R17, R12, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R12, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R12, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R12, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R12, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R12, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R12, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R31, CTRL_ALU(6)
    S_STS_128           R14, 0,  R16, CTRL_RD(RB120(5), 1)
    S_STS_128           R14, 16, R20, CTRL_RD(RB120(5), 4)
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)
    S_MOV_R             R0, R15, CTRL_ALU(4)        ; R0 = lane (0..31)
%endmacro

; ============================================================================
; KERNEL 3b: k_rmsnorm_matvec_q8_0 (Fused RMSNorm + QKV MatVec, ZERO xb VRAM!)
;   Eliminates 28 in_norm kernel launches! Reads normalized xb from smem via LDS.128!
;   grid = M/4 (1024), block = 128, regs = 40, shmem = 0x1200 (4608B)
; ============================================================================
align 256
k_rmsnorm_matvec_q8_0:
    EMIT_FUSED_RMSNORM_1024 .rmv_after_rms

    ; Now R0 = lane (0..31), R1 = ctaid.x, R5 = warp (0..3), smem[0..4095] = xb[0..1023]!
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)      ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)      ; K (1024)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)      ; row_stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)      ; w_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)      ; w_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)  ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6) ; row_base
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(6) ; s_ptr
    S_IMAD_WIDE_U32_I   R6, R0, 8, R6, CTRL_ALU(2)  ; q_ptr
    S_SHL_I             R8, R0, 5, CTRL_ALU(2)      ; smem x_off = lane * 32
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)      ; n_iters = K / 256 (4)

.rmv_lp:
    S_LDG_E_64          R12, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1) ; wg (bar 1)
    S_LDG_E_U16         R14, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1) ; sg (bar 2)
    S_LDS_128           R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; xb[0..3] from smem! (bar 3)
    S_LDS_128           R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 4) ; xb[4..7] from smem! (bar 4)

    S_IMAD_WIDE_U32_I   R6,  R28, 256,  R6,  CTRL_WAIT(1, 1)
    S_IADD3_I           R8,  R8,  1024, RZ,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 16,   R10, CTRL_ALU(1)
    S_IADD3_I           R3,  R3,  -1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_ALU(2)

    S_PRMT_I            R24, R12, 0x8880, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R25, R12, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R12, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R12, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R14, R14,             CTRL_WAIT(4, 2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FMUL_R            R30, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    S_PRMT_I            R24, R13, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R13, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R13, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R13, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FFMA_R            R30, R24, R20, R30, CTRL_WAIT(16, 1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R29, R30, R14, R29, CTRL_ALU(4)
    S_BRA               .rmv_lp, PRED_P1, CTRL_ALU(5)

    S_SHFL_BFLY         R20, R29, 16, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 8,  CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 4,  CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 2,  CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 1,  CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 4: k_matvec_q8_0_4w (4 Warps/Row = 1 Block/Row, LDG.E.64, 100% Occupancy!)
;   Designed for small-M, large-K projections (O-proj 1024x2048, Down 1024x3072):
;   grid = M (1024 blocks -> 4096 warps -> 50 warps/SM = 100% GA102 saturation!)
;   block = 128 (4 warps cooperate on 1 output row, K stride = 1024 cols/iter)
;   Same cbuf0 layout as k_matvec_q8_0! Requires K multiple of 1024.
; ============================================================================
align 256
k_matvec_q8_0_4w:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4) ; row = ctaid.x
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)        ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)        ; row_stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)        ; w_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)        ; w_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)        ; x_va lo
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)        ; x_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)    ; acc = 0.0f

    S_SHF_R_U32_I       R32, R0, 5, CTRL_WAIT(3, 2)   ; R32 = warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; R0 = lane (0..31)

    ; row_base (R6,R7) = w_va + row * row_stride
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    ; s_off = K + warp*16 + (lane >> 2)*2
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)
    S_IMAD_I            R5, R32, 16, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(4)   ; s_ptr
    ; q_off = warp*256 + lane*8
    S_SHL_I             R5, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R5, R32, 256, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(4)    ; q_ptr
    ; x_off = warp*1024 + lane*32 = q_off * 4!
    S_IMAD_WIDE_U32_I   R8, R5, 4, R8, CTRL_ALU(4)    ; x_ptr
    ; n_iters = K >> 10 (K / 1024) -> R3
    S_SHF_R_U32_I       R3, R3, 10, CTRL_ALU(6)

.mv4_lp:
    S_LDG_E_64          R12, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R14, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 4)

    S_IMAD_WIDE_U32_I   R6,  R28, 1024, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R8,  R28, 4096, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 64,   R10, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1,    RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_ALU(2)

    S_PRMT_I            R24, R12, 0x8880, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R25, R12, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R12, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R12, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R14, R14,             CTRL_WAIT(4, 2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FMUL_R            R30, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    S_PRMT_I            R24, R13, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R13, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R13, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R13, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FFMA_R            R30, R24, R20, R30, CTRL_WAIT(16, 1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R29, R30, R14, R29, CTRL_ALU(4)
    S_BRA               .mv4_lp, PRED_P1, CTRL_ALU(5)

    ; Warp reduction of R29 (acc)
    S_SHFL_BFLY         R20, R29, 16, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 8, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 4, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 2, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 1, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)

    ; Lane 0 of each warp writes smem[warp * 4], 1 BAR.SYNC, warp 0 lane 0 sums 4 partials!
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R32, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(4)
    S_FADD_R            R29, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .mv4_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.mv4_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 5: k_rmsnorm_matvec_swiglu_q8_0 (TRIPLE-FUSED: Post-RMSNorm + Gate+Up + SwiGLU!)
;   Eliminates 28 post_norm + 28 k_swiglu = 56 kernel launches! Reads xb from smem!
;   grid = hidden_dim / 4 (768), block = 128, regs = 48, shmem = 0x1200 (4608B)
;   c0[0x160] u64 gate_out_va
;   c0[0x168] u64 w_gate_va
;   c0[0x170] u64 raw_x_va
;   c0[0x178] u32 M (hidden_dim)
;   c0[0x17c] u32 K (1024)
;   c0[0x180] u32 row_stride
;   c0[0x188] u64 w_up_va
;   c0[0x190] u64 post_norm_va
;   c0[0x198] f32 eps
;   c0[0x19c] f32 inv_dim
; ============================================================================
align 256
%macro SWIGLU_MATVEC 1
%if %1
    EMIT_FUSED_RMSNORM_1024 .rmvs_after_rms
%else
    S_S2R R0, SR_TID_X, CTRL_WR(0,4)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1,4)
    S_SHF_R_U32_I R5, R0, 5, CTRL_WAIT(3,6)
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)
%endif

    ; R0 = lane (0..31), R1 = ctaid.x, R5 = warp (0..3), smem[0..4095] = xb[0..1023]!
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)     ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)     ; K (1024)
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)     ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)     ; w_gate_va lo
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)     ; w_gate_va hi
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)     ; w_up_va lo
    S_MOV_C0            R33, 0x18c, CTRL_ALU(1)     ; w_up_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)  ; acc_g
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(4)  ; acc_u

    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)  ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6,  R1, R4, R6,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_R   R32, R1, R4, R32, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6,  CTRL_ALU(2) ; sg_ptr
    S_IMAD_WIDE_U32_I   R34, R5, 1, R32, CTRL_ALU(4) ; su_ptr
    S_IMAD_WIDE_U32_I   R6,  R0, 8, R6,  CTRL_ALU(2) ; qg_ptr
    S_IMAD_WIDE_U32_I   R32, R0, 8, R32, CTRL_ALU(2) ; qu_ptr
%if %1
    S_SHL_I             R8,  R0, 5, CTRL_ALU(2)      ; smem x_off = lane * 32
%else
    S_MOV_C0 R8, 0x170, CTRL_ALU(1)
    S_MOV_C0 R9, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R8, R0, 32, R8, CTRL_ALU(6)
%endif
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)       ; n_iters = K / 256 (4)

.mvs_lp:
    S_LDG_E_64          R12, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1) ; wg (bar 1)
    S_LDG_E_U16         R14, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1) ; sg (bar 2)
%if %1
    S_LDS_128           R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; xb[0..3] from smem! (bar 3)
    S_LDS_128           R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 1) ; xb[4..7] from smem! (bar 4)
%else
    S_LDG_E_128           R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; xb[0..3] from smem! (bar 3)
    S_LDG_E_128           R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 1) ; xb[4..7] from smem! (bar 4)
%endif
    S_LDG_E_64          R36, R32, 0,  CTRL_WR_RD_WAIT(5, 0, 0, 4) ; wu (bar 5)

    S_IMAD_WIDE_U32_I   R6,  R28, 256,  R6,  CTRL_WAIT(1, 1)
%if %1
    S_IADD3_I           R8,  R8,  1024, RZ,  CTRL_ALU(1)
%else
    S_IMAD_WIDE_U32_I R8,R28,1024,R8,CTRL_ALU(1)
%endif
    S_IMAD_WIDE_U32_I   R10, R28, 16,   R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R28, 256,  R32, CTRL_ALU(1)
    S_LDG_E_U16         R38, R34, 0,    CTRL_WR(0, 4)             ; su (bar 0!)
    S_IADD3_I           R3,  R3, -1,    RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_ALU(2)

    ; --- Gate dot8 (bars 1, 2, 3, 4) ---
    S_PRMT_I            R24, R12, 0x8880, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R25, R12, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R12, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R12, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R14, R14,             CTRL_WAIT(4, 2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FMUL_R            R30, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    S_PRMT_I            R24, R13, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R13, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R13, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R13, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FFMA_R            R30, R24, R20, R30, CTRL_WAIT(16, 1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R29, R30, R14, R29, CTRL_ALU(1)

    ; --- Up dot8 (reuses x0..x7 in R16..R23! waits bar 5=wu & bar 0=su) ---
    S_PRMT_I            R24, R36, 0x8880, RZ, CTRL_WAIT(32, 1)
    S_PRMT_I            R25, R36, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R36, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R36, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R38, R38,             CTRL_WAIT(1, 1) ; wait bar 0 (su ready!)
    S_IMAD_WIDE_U32_I   R34, R28, 16, R34,    CTRL_ALU(1)     ; safe to advance su_ptr now!
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FMUL_R            R30, R24, R16, CTRL_ALU(1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    S_PRMT_I            R24, R37, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R37, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R37, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R37, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FFMA_R            R30, R24, R20, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R39, R30, R38, R39, CTRL_ALU(4)
    S_BRA               .mvs_lp, PRED_P1, CTRL_ALU(5)

    ; Interleaved warp reduction of acc_g (R29) and acc_u (R39)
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

    ; Lane 0: compute silu(acc_g) * acc_u and write gate_out[row]!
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
    S_FMUL_R            R29, R29, R39, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro
k_rmsnorm_matvec_swiglu_q8_0:
    SWIGLU_MATVEC 1
global k_matvec_swiglu_q8_0
k_matvec_swiglu_q8_0:
    SWIGLU_MATVEC 0


; ============================================================================
; KERNEL 6: k_fused_qk_rope_gqa (MEGA-FUSED QK-Norm + Split-Half RoPE + KV Store
;           + 16-Warp Flash-Decoding Attention in ONE Kernel! 5 QMDs/layer!)
;   16 blocks (1 per Q-head) x 512 threads (16 warps), regs=48, shmem=0x2800 (10KB)
;   - Warp 0: Q-RMSNorm + Split-Half RoPE + att_scale -> smem_q (0x2080)
;   - Warp 1 (in parallel!): K-RMSNorm + Split-Half RoPE -> smem_k_cur (0x2280),
;     loads V -> smem_v_cur (0x2480), and if primary Q-head writes K/V to cache[pos]!
;   - BAR.SYNC: all 16 warps load q from smem_q (LDS.128).
;   - Warp 0 seeds (m, l=1.0, o=v_cur) directly from t=pos in smem (zero race, zero EX2!).
;   - All 16 warps process past timesteps t = warp, warp+16, ... < pos from KV cache,
;     then 1 BAR.SYNC + Warp-0 exact softmax merge -> STG.E.128 att_out!
;   c0[0x160] u64 att_out_va
;   c0[0x168] u64 q_va
;   c0[0x170] u64 k_va
;   c0[0x178] u64 v_va
;   c0[0x180] u64 q_norm_va
;   c0[0x188] u64 k_norm_va
;   c0[0x190] u64 k_cache_l_va
;   c0[0x198] u64 v_cache_l_va
;   c0[0x1a0] u64 cos_table_va
;   c0[0x1a8] u64 sin_table_va
;   c0[0x1b0] u64 state_va      ([+4] = pos)
;   c0[0x1b8] u32 kv_head_stride_bytes (max_seq * 512)
;   c0[0x1bc] u32 gqa_recip (ceil(65536 / group_size))
;   c0[0x1c0] f32 att_scale     (1/sqrt(128))
;   c0[0x1c4] f32 eps           (1e-6)
;   c0[0x1c8] f32 inv_head_dim  (1/128)
; ============================================================================
align 256
%ifdef SASS_SM120
%define ATT_UNROLL4 1
%else
%define ATT_UNROLL4 0
%endif
%macro EXPAND_HALF4 3
    S_F16_TO_F32_H0 %1,%2,CTRL_WAIT(%3,1)
    S_F16_TO_F32_H1 (%1+1),%2,CTRL_ALU(1)
    S_F16_TO_F32_H0 (%1+2),(%2+1),CTRL_ALU(1)
    S_F16_TO_F32_H1 (%1+3),(%2+1),CTRL_ALU(6)
%endmacro
%assign MODEL_BIAS 0
%rep 2
%assign CACHE_HALF 0
%rep 2
%if MODEL_BIAS
%if CACHE_HALF
global k_fused_qk_rope_gqa_bias_f16
k_fused_qk_rope_gqa_bias_f16:
%else
global k_fused_qk_rope_gqa_bias
k_fused_qk_rope_gqa_bias:
%endif
%else
%if CACHE_HALF
global k_fused_qk_rope_gqa_f16
k_fused_qk_rope_gqa_f16:
%else
k_fused_qk_rope_gqa:
%endif
%endif
    ; R0 = tid.x (0..511, bar 0), R1 = h = ctaid.x (0..15, bar 1)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R10, 0x1b0, CTRL_ALU(1)     ; state_va lo
    S_MOV_C0            R11, 0x1b4, CTRL_ALU(1)     ; state_va hi
    S_MOV_C0            R35, 0x1b8, CTRL_ALU(1)     ; kv_head_stride_bytes
    S_MOV_C0            R3,  0x1bc, CTRL_ALU(4)     ; gqa_recip

    ; Load pos = [state_va + 4] -> R38 (bar 2)
    S_LDG_E             R38, R10, 4, CTRL_WR_RD_WAIT(2, RB120(3), 0, 4)
%if CACHE_HALF && ATT_UNROLL4
    ; state[+12] = splits - 1 and state[+28] = chunk (past timesteps per
    ; split) for this token (gpu_forward sets the grid to heads * splits),
    ; loaded with pos (bar 2).
    S_LDG_E             R89, R10, 12, CTRL_WR_RD_WAIT(2, RB120(3), 0, 1)
    S_LDG_E             R86, R10, 28, CTRL_WR_RD_WAIT(2, RB120(3), 0, 1)
    S_MOV_C0            R94, 0x204, CTRL_ALU(1)     ; ceil(65536 / heads)
    S_MOV_C0            R95, 0x20c, CTRL_ALU(1)     ; heads
    S_MOV_C0            R92, 0x200, CTRL_ALU(4)     ; most splits - 1
%endif

    ; Wait bar 0+1 (mask=3): R36 = lane (0..31), R37 = warp (0..15)
    S_LOP3_I            R36, R0, 31, LOP3_AND, CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R37, R0, 5, CTRL_ALU(4)
%if CACHE_HALF && ATT_UNROLL4
    ; Split KV: ctaid = s * heads + h; slot = h * (most splits) + s.
    S_IMAD_R            R90, R1, R94, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R90, R90, 16, CTRL_ALU(6)   ; s
    S_IMAD_R            R91, R90, R95, RZ, CTRL_ALU(6)
    S_ISUB_R            R1, R1, R91, CTRL_ALU(6)    ; h
    S_IMAD_R            R93, R1, R92, R1, CTRL_ALU(1)
    S_MOV_R             R92, R90, CTRL_ALU(5)       ; s
    S_IADD3_R           R93, R93, R92, RZ, CTRL_ALU(1) ; slot
%endif

    ; floor(h / group) using ceil(65536 / group) for h < 256.
    S_IMAD_R R3,R1,R3,RZ,CTRL_ALU(6)
    S_SHF_R_U32_I R3,R3,16,CTRL_ALU(6)
    S_MOV_C0 R16,0x1cc,CTRL_ALU(6)
    S_IMAD_R R16,R3,R16,RZ,CTRL_ALU(6)
%if CACHE_HALF && ATT_UNROLL4
    S_IMAD_I            R16, R92, 65536, R16, CTRL_ALU(6) ; only split 0 stores K/V cur
%endif
    S_ISETP_U32_R CMP_EQ,P4,R1,R16,CTRL_YLD(13)

    ; Warps 2..15 skip QK-norm/RoPE straight to .fqk_bar (warp-uniform!)
    S_ISETP_U32_I       CMP_GE, P1, R37, 2, CTRL_YLD(13)
    S_BRA               .fqk_bar, PRED_P1, CTRL_ALU(5)

    ; --- Warps 0 & 1 ONLY: parallel Q-norm+RoPE (warp 0) and K-norm+RoPE+KV (warp 1)! ---
    S_ISETP_U32_I       CMP_EQ, P0, R37, 0, CTRL_YLD(13) ; P0 = 1 for Warp 0 (Q), 0 for Warp 1 (K)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)     ; q_va lo
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)     ; q_va hi
    S_MOV_C0            R6,  0x180, CTRL_ALU(1)     ; q_norm_va lo
    S_MOV_C0            R7,  0x184, CTRL_ALU(1)     ; q_norm_va hi
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)     ; k_va lo
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)     ; k_va hi
    S_MOV_C0            R10, 0x188, CTRL_WAIT(WB120(8), 1) ; k_norm_va lo (SM120: pos LDG read R10)
    S_MOV_C0            R11, 0x18c, CTRL_ALU(4)     ; k_norm_va hi

    ; Select local_h (h for warp 0, kv_h for warp 1), vec_va, norm_va
    S_SEL_R             R15, R1, R3,  P0, CTRL_ALU(1) ; local_h
    S_SEL_R             R4,  R4, R8,  P0, CTRL_ALU(1)
    S_SEL_R             R5,  R5, R9,  P0, CTRL_ALU(1)
    S_SEL_R             R6,  R6, R10, P0, CTRL_ALU(1)
    S_SEL_R             R7,  R7, R11, P0, CTRL_ALU(4)

    S_SHL_I             R14, R36, 3, CTRL_ALU(6)        ; lane * 8
    S_IMAD_I            R12, R15, 512, R14, CTRL_ALU(6) ; local_h*512 + lane*8
    S_IMAD_WIDE_U32_I   R4, R12, 1, R4, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R6, R14, 1, R6, CTRL_ALU(6)

    S_LDG_E_64          R16, R4, 0,   CTRL_WR(0, 1) ; a0, a1 (bar 0)
    S_LDG_E_64          R18, R4, 256, CTRL_WR(1, 1) ; b0, b1 (bar 1)
    S_LDG_E_64          R20, R6, 0,   CTRL_WR(3, 1) ; nw_a0, nw_a1 (bar 3)
    S_LDG_E_64          R22, R6, 256, CTRL_WR(4, 4) ; nw_b0, nw_b1 (bar 4)
%ifdef SASS_SM120
    ; Warp 1 loads V_cur here, beside K, instead of after K-norm and RoPE
    ; (bar 1, already waited before the norm). .fqk_w1_kv moves it to R20..R23.
    S_MOV_C0            R48, 0x178, CTRL_ALU(1)     ; v_va lo
    S_MOV_C0            R49, 0x17c, CTRL_ALU(4)     ; v_va hi
    S_IMAD_WIDE_U32_I   R48, R12, 1, R48, CTRL_ALU(6) ; R12 = kv_h*512 + lane*8
    S_LDG_E_64          R50, R48, 0,   CTRL_WR(1, 1), PRED_NP0
    S_LDG_E_64          R52, R48, 256, CTRL_WR(1, 4), PRED_NP0
%endif

%if MODEL_BIAS
    S_MOV_C0 R40,0x1d8,CTRL_ALU(1)
    S_MOV_C0 R41,0x1dc,CTRL_ALU(1)
    S_MOV_C0 R40,0x1e0,CTRL_ALU(1),PRED_NP0
    S_MOV_C0 R41,0x1e4,CTRL_ALU(6),PRED_NP0
    S_IMAD_WIDE_U32_I R40,R12,1,R40,CTRL_ALU(6)
    S_LDG_E_64 R42,R40,0,CTRL_WR_WAIT(0,3,1)
    S_LDG_E_64 R44,R40,256,CTRL_WR(1,4)
    S_FADD_R R16,R16,R42,CTRL_WAIT(3,1)
    S_FADD_R R17,R17,R43,CTRL_ALU(1)
    S_FADD_R R18,R18,R44,CTRL_ALU(1)
    S_FADD_R R19,R19,R45,CTRL_ALU(6)
%endif
    ; Wait bar 2 (mask=4, pos in R38): compute cos/sin addresses and issue LDG.E.64 (bars 2, 5)
%ifdef SASS_SM120
    ; S_MOV_C0 waits on scoreboard 5 here, which the sin LDG below holds until
    ; its data returns: load has_qk_norm, eps and 1/head_dim before it.
    S_MOV_C0            R33, 0x1d0, CTRL_ALU(1)     ; has_qk_norm
    S_MOV_C0            R32, 0x1c4, CTRL_ALU(1)     ; eps
    S_MOV_C0            R39, 0x1c8, CTRL_ALU(1)     ; inv_head_dim
%endif
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)     ; cos_table_va lo
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(1)     ; cos_table_va hi
    S_MOV_C0            R10, 0x1a8, CTRL_ALU(1)     ; sin_table_va lo
    S_MOV_C0            R11, 0x1ac, CTRL_ALU(4)     ; sin_table_va hi
    S_IMAD_I            R15, R38, 256, R14, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R8,  R15, 1, R8,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R10, R15, 1, R10, CTRL_ALU(6)
    S_LDG_E_64          R24, R8,  0, CTRL_WR_RD_WAIT(2, RB120(3), 0, 1) ; cos0, cos1 (bar 2)
    S_LDG_E_64          R26, R10, 0, CTRL_WR(5, 4)  ; sin0, sin1 (bar 5)

%ifndef SASS_SM120
    S_MOV_C0 R33,0x1d0,CTRL_ALU(6)
%endif
    S_ISETP_U32_I CMP_EQ,P1,R33,0,CTRL_WAIT_YLD(27,13)
    S_BRA .skip_qk_norm,PRED_P1,CTRL_ALU(5)

    ; Wait bar 0+1 (mask=3): ss = a0^2 + a1^2 + b0^2 + b1^2 -> 5x SHFL.BFLY -> inv_rms
    S_FMUL_R            R33, R16, R16, CTRL_WAIT(3, 1)
    S_FMUL_R            R34, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R33, R18, R18, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R19, R19, R34, CTRL_ALU(4)
    S_FADD_R            R33, R33, R34, CTRL_ALU(6)

    S_SHFL_BFLY         R34, R33, 16, CTRL_WR(0, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R34, R33, 8,  CTRL_WR(0, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R34, R33, 4,  CTRL_WR(0, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R34, R33, 2,  CTRL_WR(0, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R34, R33, 1,  CTRL_WR(0, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(1, 4)

%ifdef SASS_SM120
    S_FFMA_R            R33, R33, R39, R32, CTRL_ALU(6)
%else
    S_MOV_C0            R8, 0x1c4, CTRL_ALU(1)      ; eps
    S_MOV_C0            R9, 0x1c8, CTRL_ALU(4)      ; inv_head_dim
    S_FFMA_R            R33, R33, R9, R8, CTRL_ALU(6)
%endif
    S_MUFU              MUFU_RSQ, R33, R33, CTRL_WR(0, 4)

    ; Wait bar 0+3+4 (mask=25): normalize a0,a1,b0,b1
    S_FMUL_R            R20, R20, R33, CTRL_WAIT(25, 1)
    S_FMUL_R            R21, R21, R33, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R33, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R33, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R20, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(4)

.skip_qk_norm:
    ; Wait bar 2+5 (mask=36): Split-half NeoX RoPE -> R28,R29 (lo) & R30,R31 (hi)
    S_FMUL_R            R28, R16, R24, CTRL_WAIT(36, 1)
    S_FMUL_R            R33, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R29, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R34, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R30, R18, R24, CTRL_ALU(1)
    S_FMUL_R            R31, R19, R25, CTRL_ALU(4)
    S_FSUB_R            R28, R28, R33, CTRL_ALU(1)
    S_FSUB_R            R29, R29, R34, CTRL_ALU(1)
    S_FFMA_R            R30, R16, R26, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R17, R27, R31, CTRL_ALU(6)

    ; Branch warp-uniformly: Warp 0 writes scaled Q -> smem_q (0x2080); Warp 1 handles K+V!
    S_BRA               .fqk_w1_kv, PRED_NP0, CTRL_ALU(5)

    ; Warp 0: scale Q by att_scale and store to smem_q[0x2080 + lane*8] & [+256]
    S_MOV_C0            R34, 0x1c0, CTRL_ALU(6)     ; att_scale
    S_FMUL_R            R28, R28, R34, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R34, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R34, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R34, CTRL_ALU(6)
    S_STS               R14, 0x2080, R28, CTRL_RD(RB120(4), 1)
    S_STS               R14, 0x2084, R29, CTRL_RD(RB120(4), 1)
    S_STS               R14, 0x2180, R30, CTRL_RD(RB120(4), 1)
    S_STS               R14, 0x2184, R31, CTRL_RD(RB120(4), 4)
    S_BRA               .fqk_bar, PRED_PT, CTRL_ALU(5)

.fqk_w1_kv:
    ; Warp 1: store K_cur -> smem_k_cur (0x2280), load V -> smem_v_cur (0x2480)
    S_STS               R14, 0x2280, R28, CTRL_RD(RB120(4), 1)
    S_STS               R14, 0x2284, R29, CTRL_RD(RB120(4), 1)
    S_STS               R14, 0x2380, R30, CTRL_RD(RB120(4), 1)
    S_STS               R14, 0x2384, R31, CTRL_RD(RB120(4), 1)

%ifdef SASS_SM120
    S_MOV_R             R20, R50, CTRL_ALU(1)
    S_MOV_R             R21, R51, CTRL_ALU(1)
    S_MOV_R             R22, R52, CTRL_ALU(1)
    S_MOV_R             R23, R53, CTRL_ALU(4)
%else
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)     ; v_va lo
    S_MOV_C0            R11, 0x17c, CTRL_ALU(4)     ; v_va hi
    S_IMAD_WIDE_U32_I   R10, R12, 1, R10, CTRL_ALU(6) ; R12 = kv_h*512 + lane*8
    S_LDG_E_64          R20, R10, 0,   CTRL_WR(0, 1)
    S_LDG_E_64          R22, R10, 256, CTRL_WR(1, 4)
%endif

%if MODEL_BIAS
    S_MOV_C0 R40,0x1e8,CTRL_ALU(1)
    S_MOV_C0 R41,0x1ec,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R40,R12,1,R40,CTRL_ALU(6)
    S_LDG_E_64 R42,R40,0,CTRL_WR(2,1)
    S_LDG_E_64 R44,R40,256,CTRL_WR(3,4)
    S_FADD_R R20,R20,R42,CTRL_WAIT(15,1)
    S_FADD_R R21,R21,R43,CTRL_ALU(1)
    S_FADD_R R22,R22,R44,CTRL_ALU(1)
    S_FADD_R R23,R23,R45,CTRL_ALU(6)
%endif
    ; Wait bar 0+1 (mask=3): store V_cur -> smem_v_cur (0x2480)
    S_STS               R14, 0x2480, R20, CTRL_RD_WAIT(RB120(4), 3, 1)
    S_STS               R14, 0x2484, R21, CTRL_RD(RB120(4), 1)
    S_STS               R14, 0x2580, R22, CTRL_RD(RB120(4), 1)
    S_STS               R14, 0x2584, R23, CTRL_RD(RB120(4), 2)

    ; Primary Q head (P4 == 1) also persists K_cur & V_cur to global KV cache[pos]!
    S_BRA               .fqk_bar, PRED_NP4, CTRL_ALU(5)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)      ; k_cache_l_va lo
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)      ; k_cache_l_va hi
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)      ; v_cache_l_va lo
    S_MOV_C0            R9, 0x19c, CTRL_ALU(4)      ; v_cache_l_va hi
    S_IMAD_I            R24, R38, 512, R14, CTRL_ALU(6)
%if CACHE_HALF
    S_SHF_R_U32_I R24,R24,1,CTRL_ALU(6)
%endif
    S_IMAD_R            R24, R3,  R35, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R24, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8,  R24, 1, R8, CTRL_ALU(6)
%if CACHE_HALF
    S_F32_TO_F16_PACK R28,R29,R28,CTRL_WAIT(WB120(16),1)
    S_F32_TO_F16_PACK R30,R31,R30,CTRL_ALU(1)
    S_F32_TO_F16_PACK R20,R21,R20,CTRL_ALU(1)
    S_F32_TO_F16_PACK R22,R23,R22,CTRL_ALU(6)
    S_STG_E R6,0,R28,CTRL_RD(RB120(4),1)
    S_STG_E R6,128,R30,CTRL_RD(RB120(4),1)
    S_STG_E R8,0,R20,CTRL_RD(RB120(4),1)
    S_STG_E R8,128,R22,CTRL_RD(RB120(4),4)
%else
    S_STG_E_64          R6, 0,   R28, CTRL_RD(RB120(4), 1)
    S_STG_E_64          R6, 256, R30, CTRL_RD(RB120(4), 1)
    S_STG_E_64          R8, 0,   R20, CTRL_RD(RB120(4), 1)
    S_STG_E_64          R8, 256, R22, CTRL_RD(RB120(4), 4)

%endif
.fqk_bar:
    ; Synchronize all 16 warps: smem_q, smem_k_cur, smem_v_cur ready & pos (bar 2) ready!
    S_BAR_SYNC          CTRL_WAIT(4 | WB120(16), 6)

    ; === PHASE 2: 16-Warp Flash-Decoding Attention (t = 0 .. pos) ===
    ; Load scaled q0..q3 from smem_q via LDS.128!
    S_SHL_I             R33, R36, 4, CTRL_ALU(6)    ; lane * 16
    S_LDS_128           R12, R33, 0x2080, CTRL_WR(3, 4) ; R12..R15 = scaled q0..q3 (bar 3)

    ; R2 = h*512 + lane*16 (att_out byte offset), setup past KV cache pointers for t = warp
    S_IMAD_I            R2, R1, 512, R33, CTRL_ALU(2)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)      ; k_cache_l_va lo
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)      ; k_cache_l_va hi
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)      ; v_cache_l_va lo
    S_MOV_C0            R9, 0x19c, CTRL_ALU(4)      ; v_cache_l_va hi
%if CACHE_HALF && ATT_UNROLL4
    ; Split KV: split s takes the past timesteps [s * chunk, (s + 1) * chunk)
    ; of t < pos, chunk = R86 from gpu_forward. If pos <= chunk, split 0 takes
    ; them all, writes att_out itself and the other splits exit. Otherwise
    ; R95 = splits - 1 and the splits merge through .att_split. (Computing
    ; chunk here with a predicated MOV ladder on splits - 1 gave run-to-run
    ; different tokens on SM120 that moved with code layout, even at 1 split.)
    S_ISETP_U32_R       CMP_LE, P5, R38, R86, CTRL_ALU(1) ; split 0 takes all
    S_IMAD_R            R90, R92, R86, RZ, CTRL_ALU(5) ; start = s * chunk
    S_SEL_R             R95, RZ, R89, P5, CTRL_ALU(1) ; splits - 1 if they merge, else 0
    S_SEL_R             R89, R92, RZ, P5, CTRL_ALU(1)
    S_IADD3_R           R91, R90, R86, RZ, CTRL_ALU(1) ; end = start + chunk
    S_LOP3_R            R88, R37, R92, LOP3_OR, CTRL_ALU(4) ; 0: warp 0 of split 0 seeds t = pos
    S_ISETP_U32_I       CMP_NE, P6, R89, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R91, R38, CTRL_ALU(1)
    S_IADD3_R           R29, R90, R37, RZ, CTRL_YLD(13) ; t = start + warp
    S_EXIT              PRED_P6, CTRL_ALU(4)
    S_SEL_R             R38, R91, R38, P5, CTRL_ALU(1) ; loop end = min(pos, end)
    S_IMAD_I            R16, R29, 512, R33, CTRL_ALU(6)
%else
    S_IMAD_I            R16, R37, 512, R33, CTRL_ALU(6)
%endif
%if CACHE_HALF
    S_SHF_R_U32_I R16,R16,1,CTRL_ALU(6)
%endif
    S_IMAD_R            R16, R3,  R35, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R16, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R16, 1, R8, CTRL_ALU(2)

    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)  ; o0
    S_MOV_I             R25, F32_ZERO, CTRL_ALU(1)  ; o1
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(1)  ; o2
    S_MOV_I             R27, F32_ZERO, CTRL_ALU(1)  ; o3
    S_MOV_I             R28, 1, CTRL_ALU(1)         ; const 1 for 64-bit += 8192
%if !(CACHE_HALF && ATT_UNROLL4)
    S_MOV_R             R29, R37, CTRL_ALU(1)       ; t = warp (0..15)
%endif
    S_MOV_I             R30, F32_NEG_BIG, CTRL_ALU(1) ; m_prev
    S_MOV_I             R31, F32_ZERO, CTRL_ALU(1)  ; l_prev
    S_MOV_I             R32, F32_NEG_80, CTRL_ALU(4); -80.0f

    ; Warp 0 seeds (m_prev=score_pos, l_prev=1.0, o=v_cur) directly from smem_k_cur/smem_v_cur!
    ; (Zero global race on KV cache[pos], zero MUFU.EX2 needed for t=pos!)
%if CACHE_HALF && ATT_UNROLL4
    S_ISETP_U32_I       CMP_NE, P0, R88, 0, CTRL_WAIT_YLD(8, 13) ; warp | s; also waits bar 3
%else
    S_ISETP_U32_I       CMP_NE, P0, R37, 0, CTRL_WAIT_YLD(8, 13) ; also waits bar 3 (q0..3)!
%endif
    S_BRA               .att_t4_lp, PRED_P0, CTRL_ALU(5)

    S_LDS_128           R16, R33, 0x2280, CTRL_WR(1, 1) ; k_cur[0..3] (bar 1)
    S_LDS_128           R24, R33, 0x2480, CTRL_WR(2, 4) ; o0..o3 = v_cur[0..3] (bar 2)
    S_FMUL_R            R30, R12, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R34, R13, R17, CTRL_ALU(4)
    S_FFMA_R            R30, R14, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R34, R15, R19, R34, CTRL_ALU(4)
    S_FADD_R            R30, R30, R34, CTRL_ALU(6)
    S_SHFL_BFLY         R34, R30, 16, CTRL_WR(3, 4)
    S_FADD_R            R30, R30, R34, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R34, R30, 8,  CTRL_WR(3, 4)
    S_FADD_R            R30, R30, R34, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R34, R30, 4,  CTRL_WR(3, 4)
    S_FADD_R            R30, R30, R34, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R34, R30, 2,  CTRL_WR(3, 4)
    S_FADD_R            R30, R30, R34, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R34, R30, 1,  CTRL_WR(3, 4)
    S_FADD_R            R30, R30, R34, CTRL_WAIT(12, 4) ; waits bar 3 + bar 2 (o0..3 ready!)
    S_MOV_I             R31, F32_ONE, CTRL_ALU(4)       ; l_prev = 1.0f!

    ; SM120, FP16 cache: four past timesteps t, t+16, t+32, t+48 per warp and
    ; iteration while t+48 < pos (the split's end when KV is split; splits start
    ; on multiples of 64), so each warp keeps 1 KiB of K/V loads in flight
    ; instead of 256 B. The loop below finishes the remaining timesteps.
.att_t4_lp:
%if CACHE_HALF && ATT_UNROLL4
    S_IADD3_I           R10, R29, 48, RZ, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P3, R10, R38, CTRL_YLD(13)
    S_BRA               .att_t_lp, PRED_P3, CTRL_ALU(5)
    S_LDG_E_64          R40, R6, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1) ; k[t+0]
    S_LDG_E_64          R42, R6, 4096, CTRL_WR_RD_WAIT(1, 0, 0, 1) ; k[t+16]
    S_LDG_E_64          R44, R6, 8192, CTRL_WR_RD_WAIT(1, 0, 0, 1) ; k[t+32]
    S_LDG_E_64          R46, R6, 12288, CTRL_WR_RD_WAIT(1, 0, 0, 1) ; k[t+48]
    S_LDG_E_64          R48, R8, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1) ; v[t+0]
    S_LDG_E_64          R50, R8, 4096, CTRL_WR_RD_WAIT(2, 0, 0, 1) ; v[t+16]
    S_LDG_E_64          R52, R8, 8192, CTRL_WR_RD_WAIT(2, 0, 0, 1) ; v[t+32]
    S_LDG_E_64          R54, R8, 12288, CTRL_WR_RD_WAIT(2, 0, 0, 1) ; v[t+48]
    S_IMAD_WIDE_U32_I   R6, R28, 16384, R6, CTRL_WAIT(1, 2)
    S_IMAD_WIDE_U32_I   R8, R28, 16384, R8, CTRL_ALU(2)
    S_IADD3_I           R29, R29, 64, RZ, CTRL_ALU(2)
    EXPAND_HALF4 R56,R40,2
    EXPAND_HALF4 R60,R42,0
    EXPAND_HALF4 R64,R44,0
    EXPAND_HALF4 R68,R46,0
    S_FMUL_R            R84, R12, R56, CTRL_ALU(1)
    S_FMUL_R            R85, R12, R60, CTRL_ALU(1)
    S_FMUL_R            R86, R12, R64, CTRL_ALU(1)
    S_FMUL_R            R87, R12, R68, CTRL_ALU(1)
    S_FMUL_R            R88, R13, R57, CTRL_ALU(1)
    S_FMUL_R            R89, R13, R61, CTRL_ALU(1)
    S_FMUL_R            R90, R13, R65, CTRL_ALU(1)
    S_FMUL_R            R91, R13, R69, CTRL_ALU(1)
    S_FFMA_R            R84, R14, R58, R84, CTRL_ALU(1)
    S_FFMA_R            R85, R14, R62, R85, CTRL_ALU(1)
    S_FFMA_R            R86, R14, R66, R86, CTRL_ALU(1)
    S_FFMA_R            R87, R14, R70, R87, CTRL_ALU(1)
    S_FFMA_R            R88, R15, R59, R88, CTRL_ALU(1)
    S_FFMA_R            R89, R15, R63, R89, CTRL_ALU(1)
    S_FFMA_R            R90, R15, R67, R90, CTRL_ALU(1)
    S_FFMA_R            R91, R15, R71, R91, CTRL_ALU(1)
    S_FADD_R            R84, R84, R88, CTRL_ALU(1)
    S_FADD_R            R85, R85, R89, CTRL_ALU(1)
    S_FADD_R            R86, R86, R90, CTRL_ALU(1)
    S_FADD_R            R87, R87, R91, CTRL_ALU(3)
    S_SHFL_BFLY         R88, R84, 16, CTRL_WR(3, 1)
    S_SHFL_BFLY         R89, R85, 16, CTRL_WR(4, 1)
    S_SHFL_BFLY         R90, R86, 16, CTRL_WR(5, 1)
    S_SHFL_BFLY         R91, R87, 16, CTRL_WR(1, 1)
    S_FADD_R            R84, R84, R88, CTRL_WAIT(8, 1)
    S_FADD_R            R85, R85, R89, CTRL_WAIT(16, 1)
    S_FADD_R            R86, R86, R90, CTRL_WAIT(32, 1)
    S_FADD_R            R87, R87, R91, CTRL_WAIT(2, 3)
    S_SHFL_BFLY         R88, R84, 8, CTRL_WR(3, 1)
    S_SHFL_BFLY         R89, R85, 8, CTRL_WR(4, 1)
    S_SHFL_BFLY         R90, R86, 8, CTRL_WR(5, 1)
    S_SHFL_BFLY         R91, R87, 8, CTRL_WR(1, 1)
    S_FADD_R            R84, R84, R88, CTRL_WAIT(8, 1)
    S_FADD_R            R85, R85, R89, CTRL_WAIT(16, 1)
    S_FADD_R            R86, R86, R90, CTRL_WAIT(32, 1)
    S_FADD_R            R87, R87, R91, CTRL_WAIT(2, 3)
    S_SHFL_BFLY         R88, R84, 4, CTRL_WR(3, 1)
    S_SHFL_BFLY         R89, R85, 4, CTRL_WR(4, 1)
    S_SHFL_BFLY         R90, R86, 4, CTRL_WR(5, 1)
    S_SHFL_BFLY         R91, R87, 4, CTRL_WR(1, 1)
    S_FADD_R            R84, R84, R88, CTRL_WAIT(8, 1)
    S_FADD_R            R85, R85, R89, CTRL_WAIT(16, 1)
    S_FADD_R            R86, R86, R90, CTRL_WAIT(32, 1)
    S_FADD_R            R87, R87, R91, CTRL_WAIT(2, 3)
    S_SHFL_BFLY         R88, R84, 2, CTRL_WR(3, 1)
    S_SHFL_BFLY         R89, R85, 2, CTRL_WR(4, 1)
    S_SHFL_BFLY         R90, R86, 2, CTRL_WR(5, 1)
    S_SHFL_BFLY         R91, R87, 2, CTRL_WR(1, 1)
    S_FADD_R            R84, R84, R88, CTRL_WAIT(8, 1)
    S_FADD_R            R85, R85, R89, CTRL_WAIT(16, 1)
    S_FADD_R            R86, R86, R90, CTRL_WAIT(32, 1)
    S_FADD_R            R87, R87, R91, CTRL_WAIT(2, 3)
    S_SHFL_BFLY         R88, R84, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R89, R85, 1, CTRL_WR(4, 1)
    S_SHFL_BFLY         R90, R86, 1, CTRL_WR(5, 1)
    S_SHFL_BFLY         R91, R87, 1, CTRL_WR(1, 1)
    S_FADD_R            R84, R84, R88, CTRL_WAIT(8, 1)
    S_FADD_R            R85, R85, R89, CTRL_WAIT(16, 1)
    S_FADD_R            R86, R86, R90, CTRL_WAIT(32, 1)
    S_FADD_R            R87, R87, R91, CTRL_WAIT(2, 5)
    S_FMAX_R            R88, R84, R85, CTRL_ALU(1)
    S_FMAX_R            R89, R86, R87, CTRL_ALU(5)
    S_FMAX_R            R88, R88, R89, CTRL_ALU(5)
    S_FMAX_R            R34, R30, R88, CTRL_ALU(5)  ; m_new
    S_FSUB_R            R35, R30, R34, CTRL_ALU(1)
    S_FSUB_R            R84, R84, R34, CTRL_ALU(1)
    S_FSUB_R            R85, R85, R34, CTRL_ALU(1)
    S_FSUB_R            R86, R86, R34, CTRL_ALU(1)
    S_FSUB_R            R87, R87, R34, CTRL_ALU(1)
    S_FMAX_R            R35, R35, R32, CTRL_ALU(1)
    S_FMAX_R            R84, R84, R32, CTRL_ALU(1)
    S_FMAX_R            R85, R85, R32, CTRL_ALU(1)
    S_FMAX_R            R86, R86, R32, CTRL_ALU(1)
    S_FMAX_R            R87, R87, R32, CTRL_ALU(1)
    S_MOV_R             R30, R34, CTRL_ALU(1)
    S_FMUL_I            R35, R35, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R84, R84, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R85, R85, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R86, R86, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R87, R87, F32_LOG2E, CTRL_ALU(2)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(0, 2)
    S_MUFU              MUFU_EX2, R84, R84, CTRL_WR(1, 2)
    S_MUFU              MUFU_EX2, R85, R85, CTRL_WR(3, 2)
    S_MUFU              MUFU_EX2, R86, R86, CTRL_WR(4, 2)
    S_MUFU              MUFU_EX2, R87, R87, CTRL_WR(5, 2)
    EXPAND_HALF4 R16,R48,4
    EXPAND_HALF4 R20,R50,0
    EXPAND_HALF4 R76,R52,0
    EXPAND_HALF4 R80,R54,0
    S_FFMA_R            R31, R31, R35, R84, CTRL_WAIT(59, 1)
    S_FMUL_R            R24, R24, R35, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R35, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R35, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R35, CTRL_ALU(1)
    S_FFMA_R            R24, R84, R16, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R84, R17, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R84, R18, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R84, R19, R27, CTRL_ALU(1)
    S_FADD_R            R31, R31, R85, CTRL_ALU(1)
    S_FFMA_R            R24, R85, R20, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R85, R21, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R85, R22, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R85, R23, R27, CTRL_ALU(1)
    S_FADD_R            R31, R31, R86, CTRL_ALU(1)
    S_FFMA_R            R24, R86, R76, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R86, R77, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R86, R78, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R86, R79, R27, CTRL_ALU(1)
    S_FADD_R            R31, R31, R87, CTRL_ALU(1)
    S_FFMA_R            R24, R87, R80, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R87, R81, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R87, R82, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R87, R83, R27, CTRL_ALU(1)
    S_BRA               .att_t4_lp, PRED_PT, CTRL_ALU(5)
%endif

    ; Main strided loop over strictly PAST timesteps t = warp, warp+16, ... < pos!
.att_t_lp:
    S_ISETP_U32_R       CMP_GE, P3, R29, R38, CTRL_YLD(13) ; warp-uniform: t >= pos?
    S_BRA               .att_loop_done, PRED_P3, CTRL_ALU(5)

%if CACHE_HALF
    S_LDG_E_64 R40,R6,0,CTRL_WR_RD_WAIT(1,0,0,2)
    S_LDG_E_64 R42,R8,0,CTRL_WR_RD_WAIT(2,0,0,4)
    S_IMAD_WIDE_U32_I R6,R28,4096,R6,CTRL_WAIT(1,2)
    S_IMAD_WIDE_U32_I R8,R28,4096,R8,CTRL_ALU(2)
    EXPAND_HALF4 R16,R40,2
    EXPAND_HALF4 R20,R42,4
%else
    S_LDG_E_128         R16, R6, 0, CTRL_WR_RD_WAIT(1, 0, 0, 2) ; k0..k3 (bar 1)
    S_LDG_E_128         R20, R8, 0, CTRL_WR_RD_WAIT(2, 0, 0, 4) ; v0..v3 (bar 2)
    S_IMAD_WIDE_U32_I   R6, R28, 8192, R6, CTRL_WAIT(1, 2)
    S_IMAD_WIDE_U32_I   R8, R28, 8192, R8, CTRL_ALU(2)
%endif
    S_IADD3_I           R29, R29, 16, RZ, CTRL_ALU(2)

    S_FMUL_R            R33, R12, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R34, R13, R17, CTRL_ALU(4)
    S_FFMA_R            R33, R14, R18, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R15, R19, R34, CTRL_ALU(4)
    S_FADD_R            R33, R33, R34, CTRL_ALU(6)

    S_SHFL_BFLY         R34, R33, 16, CTRL_WR(3, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R34, R33, 8,  CTRL_WR(3, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R34, R33, 4,  CTRL_WR(3, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R34, R33, 2,  CTRL_WR(3, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R34, R33, 1,  CTRL_WR(3, 4)
    S_FADD_R            R33, R33, R34, CTRL_WAIT(8, 6)

    S_FMAX_R            R34, R30, R33, CTRL_ALU(6)
    S_FSUB_R            R35, R30, R34, CTRL_ALU(1)
    S_FSUB_R            R10, R33, R34, CTRL_ALU(6)
    S_FMAX_R            R35, R35, R32, CTRL_ALU(1)
    S_FMAX_R            R10, R10, R32, CTRL_ALU(6)
    S_FMUL_I            R35, R35, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R10, R10, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(4, 2)
    S_MUFU              MUFU_EX2, R10, R10, CTRL_WR(5, 4)
    S_MOV_R             R30, R34, CTRL_ALU(2)

    S_FFMA_R            R31, R31, R35, R10, CTRL_WAIT(48, 1)
    S_FMUL_R            R24, R24, R35, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R35, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R35, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R35, CTRL_ALU(4)
    S_FFMA_R            R24, R10, R20, R24, CTRL_WAIT(4, 1)
    S_FFMA_R            R25, R10, R21, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R10, R22, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R10, R23, R27, CTRL_ALU(4)
    S_BRA               .att_t_lp, PRED_PT, CTRL_ALU(5)

.att_loop_done:
    S_SHL_I             R10, R36, 2, CTRL_ALU(6)
    S_IMAD_I            R10, R37, 512, R10, CTRL_ALU(6)
    S_STS               R10, 0,   R24, CTRL_RD(RB120(4), 1)
    S_STS               R10, 128, R25, CTRL_RD(RB120(4), 1)
    S_STS               R10, 256, R26, CTRL_RD(RB120(4), 1)
    S_STS               R10, 384, R27, CTRL_RD(RB120(4), 2)

    S_ISETP_U32_I       CMP_EQ, P0, R36, 0, CTRL_YLD(13)
    S_SHL_I             R11, R37, 2, CTRL_ALU(6)
    S_STS               R11, 0x2000, R30, CTRL_RD(RB120(4), 2), PRED_P0
    S_STS               R11, 0x2040, R31, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

    S_ISETP_U32_I       CMP_NE, P0, R37, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LOP3_I            R11, R36, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R11, R11, 2, CTRL_ALU(6)
%if CACHE_HALF
    S_LDS               R44, R11, 0x2000, CTRL_WR(0,1)
    S_LDS               R45, R11, 0x2040, CTRL_WR(2,1)
    S_MOV_R             R30, R44, CTRL_WAIT(1,6)
%else
    S_LDS               R30, R11, 0x2000, CTRL_WR(0, 4)
%endif
    S_SHFL_BFLY         R34, R30, 8, CTRL_WR_WAIT(1, 1, 4)
    S_FMAX_R            R30, R30, R34, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R34, R30, 4, CTRL_WR(1, 4)
    S_FMAX_R            R30, R30, R34, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R34, R30, 2, CTRL_WR(1, 4)
    S_FMAX_R            R30, R30, R34, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R34, R30, 1, CTRL_WR(1, 4)
    S_FMAX_R            R30, R30, R34, CTRL_WAIT(2, 6)

    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R25, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R27, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R31, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_WAIT(WB120(4), 1) ; SM120: f16 LDS R45 read R11
    S_SHL_I             R10, R36, 2, CTRL_ALU(6)

%if CACHE_HALF
    ; Compute all 16 partition weights together. Each lane retains one
    ; weight and normalizer, broadcast in the original accumulation order.
    S_FSUB_R R44, R44, R30, CTRL_ALU(6)
    S_FMAX_R R44, R44, R32, CTRL_ALU(6)
    S_FMUL_I R44, R44, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R44, R44, CTRL_WR(0,4)
    S_NOP CTRL_WAIT(5,1)
    %assign _part 0
    %rep 16
        S_SHFL_IDX R35, R44, _part, CTRL_WR(0,1)
        S_SHFL_IDX R34, R45, _part, CTRL_WR(1,1)
        S_LDS R16, R10, _part*512, CTRL_WR(2,1)
        S_LDS R17, R10, _part*512+128, CTRL_WR(3,1)
        S_LDS R18, R10, _part*512+256, CTRL_WR(4,1)
        S_LDS R19, R10, _part*512+384, CTRL_WR(5,1)
        S_FFMA_R R31, R34, R35, R31, CTRL_WAIT(3,1)
        S_FFMA_R R24, R16, R35, R24, CTRL_WAIT(4,1)
        S_FFMA_R R25, R17, R35, R25, CTRL_WAIT(8,1)
        S_FFMA_R R26, R18, R35, R26, CTRL_WAIT(16,1)
        S_FFMA_R R27, R19, R35, R27, CTRL_WAIT(32,6)
        %assign _part _part+1
    %endrep
%else
.att_mrg_lp:
    S_LDS               R33, R11, 0x2000, CTRL_WR(0, 1)
    S_LDS               R34, R11, 0x2040, CTRL_WR(1, 1)
    S_LDS               R16, R10, 0,      CTRL_WR(2, 1)
    S_LDS               R17, R10, 128,    CTRL_WR(3, 1)
    S_LDS               R18, R10, 256,    CTRL_WR(4, 1)
    S_LDS               R19, R10, 384,    CTRL_WR(5, 4)

    S_FSUB_R            R35, R33, R30, CTRL_WAIT(1, 6)
    S_FMAX_R            R35, R35, R32, CTRL_ALU(6)
    S_FMUL_I            R35, R35, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(0, 4)

    S_FFMA_R            R31, R34, R35, R31, CTRL_WAIT(63, 1)
    S_FFMA_R            R24, R16, R35, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R17, R35, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R18, R35, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R19, R35, R27, CTRL_ALU(1)
    S_IADD3_I           R11, R11, 4,   RZ, CTRL_ALU(1)
    S_IADD3_I           R10, R10, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R29, 16, CTRL_YLD(13)
    S_BRA               .att_mrg_lp, PRED_P0, CTRL_ALU(5)

%endif
%if CACHE_HALF && ATT_UNROLL4
    S_ISETP_U32_I       CMP_EQ, P1, R95, 0, CTRL_YLD(13)
    S_BRA               .att_out, PRED_P1, CTRL_ALU(5)
    ; .att_split: store this CTA's unnormalized o (512 B per slot at c0[0x210])
    ; and (m, l) (8 B per slot at c0[0x218]), fence, and count the head's
    ; arrivals on its u32 at c0[0x220] (ATOMG.INC with limit splits - 1 wraps it
    ; back to 0). The last CTA reloads every split from L2 and merges them in
    ; split order, so the result does not depend on which CTA comes last.
    S_MOV_C0            R72, 0x210, CTRL_ALU(1)
    S_MOV_C0            R73, 0x214, CTRL_ALU(1)
    S_MOV_C0            R74, 0x218, CTRL_ALU(1)
    S_MOV_C0            R75, 0x21c, CTRL_ALU(1)
    S_MOV_C0            R76, 0x220, CTRL_ALU(1)
    S_MOV_C0            R77, 0x224, CTRL_ALU(1)
    S_MOV_R             R84, R95, CTRL_ALU(1)       ; splits - 1
    S_SHL_I             R78, R36, 4, CTRL_ALU(1)    ; lane * 16
    S_SHL_I             R79, R93, 9, CTRL_ALU(1)    ; slot * 512
    S_ISUB_R            R87, R93, R92, CTRL_ALU(5)  ; slot of split 0
    S_IADD3_R           R79, R79, R78, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R36, 0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R80, R79, 1, R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R82, R93, 8, R74, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R76, R1, 4, R76, CTRL_ALU(5)
    S_STG_E_128         R80, 0, R24, CTRL_RD(RB120(4), 1)
    S_STG_E_64          R82, 0, R30, CTRL_RD(RB120(4), 1), PRED_P0 ; m, l
    S_MEMBAR_ALL_GPU    CTRL_WAIT(WB120(16), 6)
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(6)
    S_ATOMG_E_INC_STRONG_GPU R85, R76, R84, CTRL_WR(0, 2), PRED_P0
    S_SHFL_IDX          R86, R85, 0, CTRL_WR_WAIT(1, 1, 2)
    S_ISETP_U32_R       CMP_NE, P1, R86, R84, CTRL_WAIT_YLD(2, 13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    ; Last CTA: lane j loads (m, l) of split j & (splits - 1), every lane the
    ; o of splits 0..7 that exist (splits is 2, 4 or 8).
    S_LOP3_R            R88, R36, R84, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R79, R87, 9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P2, R84, 3, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P3, R84, 7, CTRL_ALU(3)
    S_IADD3_R           R88, R88, R87, RZ, CTRL_ALU(1)
    S_IADD3_R           R79, R79, R78, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R82, R88, 8, R74, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R80, R79, 1, R72, CTRL_ALU(5)
    S_LDG_E_64_STRONG_GPU R86, R82, 0, CTRL_WR(0, 1) ; R86 = m_j, R87 = l_j
    S_LDG_E_128_STRONG_GPU R40, R80, 0, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU R44, R80, 512, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU R48, R80, 1024, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128_STRONG_GPU R52, R80, 1536, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128_STRONG_GPU R56, R80, 2048, CTRL_WR(1, 1), PRED_P3
    S_LDG_E_128_STRONG_GPU R60, R80, 2560, CTRL_WR(1, 1), PRED_P3
    S_LDG_E_128_STRONG_GPU R64, R80, 3072, CTRL_WR(1, 1), PRED_P3
    S_LDG_E_128_STRONG_GPU R68, R80, 3584, CTRL_WR(1, 4), PRED_P3
    ; m = max_j m_j over all 32 lanes, w_j = exp(max(m_j - m, -80)).
    S_SHFL_BFLY         R79, R86, 16, CTRL_WR_WAIT(2, 1, 2)
    S_FMAX_R            R85, R86, R79, CTRL_WAIT(4, 6)
%assign _d 8
%rep 4
    S_SHFL_BFLY         R79, R85, _d, CTRL_WR(2, 2)
    S_FMAX_R            R85, R85, R79, CTRL_WAIT(4, 6)
%assign _d (_d >> 1)
%endrep
    S_FSUB_R            R86, R86, R85, CTRL_ALU(6)
    S_FMAX_R            R86, R86, R32, CTRL_ALU(6)
    S_FMUL_I            R86, R86, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R86, R86, CTRL_WR(0, 2)
    ; l = sum_j w_j l_j, o = sum_j w_j o_j in split order.
%assign _j 0
%rep 8
%if _j < 2
%define _ATT_P PRED_PT
%elif _j < 4
%define _ATT_P PRED_P2
%else
%define _ATT_P PRED_P3
%endif
%if _j == 0
    S_SHFL_IDX          R79, R86, 0, CTRL_WR_WAIT(2, 1, 1)
%else
    S_SHFL_IDX          R79, R86, _j, CTRL_WR(2, 1)
%endif
    S_SHFL_IDX          R85, R87, _j, CTRL_WR(3, 1)
%if _j == 0
    S_FMUL_R            R31, R85, R79, CTRL_WAIT(12, 1)
    S_FMUL_R            R24, R40, R79, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R41, R79, CTRL_ALU(1)
    S_FMUL_R            R26, R42, R79, CTRL_ALU(1)
    S_FMUL_R            R27, R43, R79, CTRL_ALU(2)
%else
    S_FFMA_R            R31, R85, R79, R31, CTRL_WAIT(12, 1), _ATT_P
    S_FFMA_R            R24, (R40 + 4 * _j), R79, R24, CTRL_ALU(1), _ATT_P
    S_FFMA_R            R25, (R41 + 4 * _j), R79, R25, CTRL_ALU(1), _ATT_P
    S_FFMA_R            R26, (R42 + 4 * _j), R79, R26, CTRL_ALU(1), _ATT_P
    S_FFMA_R            R27, (R43 + 4 * _j), R79, R27, CTRL_ALU(2), _ATT_P
%endif
%assign _j _j + 1
%endrep
%endif
.att_out:
    S_MUFU              MUFU_RCP, R35, R31, CTRL_WR(0, 4)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R4, R2, 1, R4, CTRL_ALU(4)
    S_FMUL_R            R24, R24, R35, CTRL_WAIT(1, 1)
    S_FMUL_R            R25, R25, R35, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R35, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R35, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R24, CTRL_ALU(6)
%if CACHE_HALF && ATT_UNROLL4
    ; c0[0x1d4] != 0: the O projection is K-quant. Quantize this head's 128
    ; outputs to Q8_1 here (c0[0x1f0] xq_va, c0[0x1f8] xds_va) with the same
    ; layout and rounding as k_quant_q8_1_vec, which the graph then omits.
    ; Each 32-value block spans eight lanes.
    S_MOV_C0            R40, 0x1d4, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R40, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_C0            R44, 0x1f0, CTRL_ALU(1)
    S_MOV_C0            R45, 0x1f4, CTRL_ALU(1)
    S_MOV_C0            R46, 0x1f8, CTRL_ALU(1)
    S_MOV_C0            R47, 0x1fc, CTRL_ALU(1)
    S_SHF_R_U32_I       R41, R2, 2, CTRL_ALU(5)         ; idx = h*128 + lane*4
    ; pair offset: (idx & ~0x3c) + ((idx >> 3) & 4) + 2 * (idx & 0x1c)
    S_LOP3_I            R42, R41, 0xffffffc3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R41, 3, CTRL_ALU(1)
    S_LOP3_I            R49, R41, 0x1c, LOP3_AND, CTRL_ALU(5)
    S_LOP3_I            R43, R43, 4, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R42, R49, 2, R42, CTRL_ALU(5)
    S_IADD3_R           R42, R42, R43, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R41, 5, CTRL_ALU(1)        ; block = idx >> 5
    S_LOP3_I            R48, R36, 7, LOP3_AND, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R44, R42, 1, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R43, 8, R46, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R48, 0, CTRL_ALU(1)  ; first lane of the block
    ; Block sum in k_quant_q8_1_vec's butterfly order: value i pairs with i^16,
    ; i^8, i^4 (lanes ^4, ^2, ^1), then i^2 and i^1 (within the lane).
    S_SHFL_BFLY         R60, R24, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R61, R25, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R62, R26, 4, CTRL_WR(3, 1)
    S_SHFL_BFLY         R63, R27, 4, CTRL_WR(4, 1)
    S_FADD_R            R56, R24, R60, CTRL_WAIT(1, 1)
    S_FADD_R            R57, R25, R61, CTRL_WAIT(2, 1)
    S_FADD_R            R58, R26, R62, CTRL_WAIT(8, 1)
    S_FADD_R            R59, R27, R63, CTRL_WAIT(16, 6)
    S_SHFL_BFLY         R60, R56, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R61, R57, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R62, R58, 2, CTRL_WR(3, 1)
    S_SHFL_BFLY         R63, R59, 2, CTRL_WR(4, 1)
    S_FADD_R            R56, R56, R60, CTRL_WAIT(1, 1)
    S_FADD_R            R57, R57, R61, CTRL_WAIT(2, 1)
    S_FADD_R            R58, R58, R62, CTRL_WAIT(8, 1)
    S_FADD_R            R59, R59, R63, CTRL_WAIT(16, 6)
    S_SHFL_BFLY         R60, R56, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R61, R57, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R62, R58, 1, CTRL_WR(3, 1)
    S_SHFL_BFLY         R63, R59, 1, CTRL_WR(4, 1)
    S_FADD_R            R56, R56, R60, CTRL_WAIT(1, 1)
    S_FADD_R            R57, R57, R61, CTRL_WAIT(2, 1)
    S_FADD_R            R58, R58, R62, CTRL_WAIT(8, 1)
    S_FADD_R            R59, R59, R63, CTRL_WAIT(16, 6)
    S_FADD_R            R54, R56, R58, CTRL_ALU(1)
    S_FADD_R            R55, R57, R59, CTRL_ALU(4)
    S_FADD_R            R54, R54, R55, CTRL_ALU(1)
    S_FMAX_ABS_R        R50, RZ, R24, CTRL_ALU(1)
    S_FMAX_ABS_R        R51, RZ, R25, CTRL_ALU(1)
    S_FMAX_ABS_R        R52, RZ, R26, CTRL_ALU(1)
    S_FMAX_ABS_R        R53, RZ, R27, CTRL_ALU(5)
    S_FMAX_R            R50, R50, R51, CTRL_ALU(1)
    S_FMAX_R            R52, R52, R53, CTRL_ALU(5)
    S_FMAX_R            R50, R50, R52, CTRL_ALU(6)
%assign _d 4
%rep 3
    S_SHFL_BFLY         R51, R50, _d, CTRL_WR(0, 2)
    S_FMAX_R            R50, R50, R51, CTRL_WAIT(1, 6)
%assign _d (_d >> 1)
%endrep
    S_FMUL_I            R40, R50, 0x3c010204, CTRL_ALU(6) ; d = amax / 127
    S_F32_TO_F16_PACK   R41, R54, R40, CTRL_ALU(6)
    S_F16_TO_F32_H0     R42, R41, CTRL_ALU(1)
    S_F16_TO_F32_H1     R43, R41, CTRL_ALU(6)
    S_FMUL_I            R43, R43, 0x3e000000, CTRL_ALU(6) ; s_x8 = sum / 8
    S_MUFU              MUFU_RCP, R51, R50, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R50, RZ, CTRL_ALU(4)
    S_STG_E_64          R46, 0, R42, CTRL_ALU(1), PRED_P1
    S_FMUL_I            R51, R51, 0x42fe0000, CTRL_WAIT(4, 6) ; 127 / amax
    S_FSEL_R            R51, R51, RZ, P2, CTRL_ALU(6)
    S_FMUL_R            R52, R24, R51, CTRL_ALU(1)
    S_FMUL_R            R53, R25, R51, CTRL_ALU(1)
    S_FMUL_R            R54, R26, R51, CTRL_ALU(1)
    S_FMUL_R            R55, R27, R51, CTRL_ALU(6)
    S_F2I_S32_RN        R52, R52, CTRL_WR(0, 1)
    S_F2I_S32_RN        R53, R53, CTRL_WR(1, 1)
    S_F2I_S32_RN        R54, R54, CTRL_WR(3, 1)
    S_F2I_S32_RN        R55, R55, CTRL_WR(4, 4)
    S_IMIN_S32_I        R52, R52, 127, CTRL_WAIT(1, 1)
    S_IMIN_S32_I        R53, R53, 127, CTRL_WAIT(2, 1)
    S_IMIN_S32_I        R54, R54, 127, CTRL_WAIT(8, 1)
    S_IMIN_S32_I        R55, R55, 127, CTRL_WAIT(16, 2)
    S_IMAX_S32_I        R52, R52, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R53, R53, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R54, R54, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R55, R55, -127, CTRL_ALU(5)
    S_STG_E_U8          R44, 0, R52, CTRL_ALU(1)
    S_STG_E_U8          R44, 1, R53, CTRL_ALU(1)
    S_STG_E_U8          R44, 2, R54, CTRL_ALU(1)
    S_STG_E_U8          R44, 3, R55, CTRL_ALU(1)
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%assign CACHE_HALF 1
%endrep
%assign MODEL_BIAS 1
%endrep


; (SwiGLU is now fused directly into k_matvec_swiglu_q8_0!)

; ============================================================================
; KERNEL 7: k_argmax_p1 (64-Block LDG.E.128 Parallel Argmax Stage 1)
;   grid=64, block=256 (each thread scans 4 contiguous logits per iter via LDG.E.128)
;   Writes 64 (val, idx) block winners to scratch_va[0..255] / scratch_va[256..511]
;   c0[0x160] u64 logits_va
;   c0[0x168] u64 scratch_va  (512B in VRAM: [0..255]=f32 vals, [256..511]=u32 idxs)
;   c0[0x170] u32 vocab_size  (multiple of 4)
; ============================================================================
align 256
k_argmax_p1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)      ; logits_va lo
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)      ; logits_va hi
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)      ; scratch_va lo
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)      ; scratch_va hi
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)      ; vocab_size
    S_MOV_I             R7, F32_NEG_BIG, CTRL_ALU(1); best_val
    S_MOV_I             R8, 0, CTRL_ALU(4)          ; best_idx

    ; Wait bar 0+1 (mask=3): idx = (ctaid.x * 256 + tid.x) * 4 -> R9
    S_IMAD_I            R9,  R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)     ; start elem index (multiple of 4)
    S_LOP3_I            R10, R0, 31, LOP3_AND, CTRL_ALU(2) ; lane
    S_SHF_R_U32_I       R11, R0, 5, CTRL_ALU(6)     ; warp (0..7)

.am1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R9, R6, CTRL_YLD(13)
    S_BRA               .am1_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R2, CTRL_ALU(6)
    S_LDG_E_128         R16, R12, 0, CTRL_WR(2, 4)  ; R16..R19 = logits[i..i+3] (bar 2)

    ; Compare 4 loaded floats with (best_val=R7, best_idx=R8)
    S_FSETP_R           CMP_GT, P1, R16, R7, CTRL_WAIT_YLD(4, 13)
    S_FSEL_R            R7, R16, R7, P1, CTRL_ALU(2)
    S_SEL_R             R8, R9,  R8, P1, CTRL_ALU(2)
    S_IADD3_I           R20, R9, 1, RZ, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R17, R7, CTRL_YLD(13)
    S_FSEL_R            R7, R17, R7, P1, CTRL_ALU(2)
    S_SEL_R             R8, R20, R8, P1, CTRL_ALU(2)
    S_IADD3_I           R20, R9, 2, RZ, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R18, R7, CTRL_YLD(13)
    S_FSEL_R            R7, R18, R7, P1, CTRL_ALU(2)
    S_SEL_R             R8, R20, R8, P1, CTRL_ALU(2)
    S_IADD3_I           R20, R9, 3, RZ, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R19, R7, CTRL_YLD(13)
    S_FSEL_R            R7, R19, R7, P1, CTRL_ALU(2)
    S_SEL_R             R8, R20, R8, P1, CTRL_ALU(2)
    ; Stride = 64 * 256 * 4 = 65536
    S_IADD3_I           R9, R9, 65536, RZ, CTRL_ALU(6)
    S_BRA               .am1_lp, PRED_PT, CTRL_ALU(5)

.am1_reduce:
    ; Warp-reduce (R7=val, R8=idx) across 32 lanes
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R7, _d, CTRL_WR(0, 4)
        S_SHFL_BFLY     R15, R8, _d, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(3, 13)
        S_FSEL_R        R7, R14, R7, P1, CTRL_ALU(4)
        S_SEL_R         R8, R15, R8, P1, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_YLD(13)
    S_SHL_I             R12, R11, 2, CTRL_ALU(6)
    S_STS               R12, 0,  R7, CTRL_RD(RB120(4), 2), PRED_P0
    S_STS               R12, 32, R8, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

    ; Warp 0 reduces 8 warps via 1 LDS + 3 SHFL.BFLY (zero loop!)
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LOP3_I            R12, R10, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_LDS               R7, R12, 0,  CTRL_WR(0, 4)
    S_LDS               R8, R12, 32, CTRL_WR(1, 4)
    S_SHFL_BFLY         R14, R7, 4, CTRL_WR_WAIT(2, 3, 4)
    S_SHFL_BFLY         R15, R8, 4, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(12, 13)
    S_FSEL_R            R7, R14, R7, P1, CTRL_ALU(4)
    S_SEL_R             R8, R15, R8, P1, CTRL_ALU(6)
    S_SHFL_BFLY         R14, R7, 2, CTRL_WR(2, 4)
    S_SHFL_BFLY         R15, R8, 2, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(12, 13)
    S_FSEL_R            R7, R14, R7, P1, CTRL_ALU(4)
    S_SEL_R             R8, R15, R8, P1, CTRL_ALU(6)
    S_SHFL_BFLY         R14, R7, 1, CTRL_WR(2, 4)
    S_SHFL_BFLY         R15, R8, 1, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(12, 13)
    S_FSEL_R            R7, R14, R7, P1, CTRL_ALU(4)
    S_SEL_R             R8, R15, R8, P1, CTRL_ALU(6)

    ; Lane 0 writes block winner to scratch_va[ctaid.x] and scratch_va[64 + ctaid.x]
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R4, R1, 4, R4, CTRL_ALU(6)
    S_STG_E             R4, 0,   R7, CTRL_ALU(2)
    S_STG_E             R4, 256, R8, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 8: k_argmax_p2 (1-Warp Stage 2 Final Reduction, ZERO BAR.SYNC!)
;   grid=1, block=32: lane l loads pairs l and l+32 from scratch_va, reduces
;   across 32 lanes via 5x SHFL.BFLY, lane 0 writes best_idx to [state_va + 8]
;   c0[0x160] u64 scratch_va
;   c0[0x168] u64 state_va
; ============================================================================
align 256
k_argmax_p2:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)      ; scratch_va lo
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)      ; scratch_va hi
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)      ; state_va lo
    S_MOV_C0            R5, 0x16c, CTRL_ALU(4)      ; state_va hi

    ; ptr = scratch_va + lane * 4 (wait bar 0)
    S_IMAD_WIDE_U32_I   R2, R0, 4, R2, CTRL_WAIT(1, 6)
    S_LDG_E             R7,  R2, 0,   CTRL_WR(0, 1) ; val[l]
    S_LDG_E             R8,  R2, 256, CTRL_WR(1, 1) ; idx[l]
    S_LDG_E             R14, R2, 128, CTRL_WR(2, 1) ; val[l+32]
    S_LDG_E             R15, R2, 384, CTRL_WR(3, 4) ; idx[l+32]

    ; Pick better of l and l+32
    S_FSETP_R           CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(15, 13)
    S_FSEL_R            R7, R14, R7, P1, CTRL_ALU(4)
    S_SEL_R             R8, R15, R8, P1, CTRL_ALU(6)

    ; 5x warp butterfly reduction -> all 32 lanes get winner!
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R7, _d, CTRL_WR(0, 4)
        S_SHFL_BFLY     R15, R8, _d, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(3, 13)
        S_FSEL_R        R7, R14, R7, P1, CTRL_ALU(4)
        S_SEL_R         R8, R15, R8, P1, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R4, 8, R8, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 9: k_swiglu_vec (Standalone FP32 SiLU(gate) * up -> gate, decode fallback)
;   grid = ((H+255)/256, 1, 1), block = 256, regs = 24, shmem = 0x400
;   c0[0x160] u64 gate_va (in/out)
;   c0[0x168] u64 up_va
;   c0[0x170] u32 H
; ============================================================================
align 256
k_swiglu_vec:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(4)
    S_IMAD_I            R7, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R7, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R2, R7, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R7, 4, R4, CTRL_ALU(6)
    S_LDG_E             R8, R2, 0, CTRL_WR(0, 1)            ; gate
    S_LDG_E             R9, R4, 0, CTRL_WR(1, 2)            ; up
    S_FMUL_I            R10, R8, F32_NEG_LOG2E, CTRL_WAIT(1, 4)
    S_MOV_I             R11, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R12, F32_POS_80, CTRL_ALU(4)
    S_FMAX_R            R10, R10, R11, CTRL_ALU(6)
    S_FMIN_R            R10, R10, R12, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R10, R10, CTRL_WR(2, 4)
    S_FADD_I            R10, R10, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R10, R10, CTRL_WR(2, 4)
    S_FMUL_R            R8, R8, R10, CTRL_WAIT(6, 6)        ; silu(gate) (wait bar 1+2)
    S_FMUL_R            R8, R8, R9, CTRL_ALU(6)
    S_STG_E             R2, 0, R8, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

%include "matvec_128.inc"
%include "kernels_prefill_sm86.asm"
%define KERNELS_Q4K_EMBEDDED 1
%include "q4k/kernels_q4k_sm86.asm"
%include "q4k/kernels_q4k_dp4a_sm86.asm"
%ifndef SASS_SM120
%include "q4k/kernels_kq_imma_sm86.inc"
%endif

align 256
%include "kernels_sample_sm86.inc"
sass_kernels_end:

; ----------------------------------------------------------------------------
; Prefill GEMM dispatch of this kernel pack: weight class -> batched GEMM that
; reads those weights as stored (no converted copy) with the Q8 activations
; (int8 + FP32 scale per 32) of the Q8_0 path. The engine looks entries up by
; class (pack_prefill_gemm_tab, pack_prefill_gemm_n) and knows nothing else
; about the kernels. Entry (PFE_SIZE = 72 bytes):
;   +0  dd class (0 Q8_0, 1 Q4_K, 2 Q6_K)   +4  dd flags (0)
;   +8  dq kernel                            +16 dd QMD dw17, dw18, dw20
;   +28 dd tile_m shift, tile_n shift        +36 dd block, regs, smem
;   +48 dq prep kernel or 0: run once over the Q8 activations before the GEMM
;       (grid B_pad, block 256, regs 64; c0[0x160] out, [0x168] q8, [0x170]
;       scales, [0x178] K/32, [0x180] state (batch_B at +16)); output XS (per
;       64-deep step s, token t < T = B rounded up to 128: 16 bytes
;       {sx_2s, sx_2s+1, sx_2s * sum q_2s, sx_2s+1 * sum q_2s+1} at (s T + t) 16)
;       passed to the GEMM at c0[0x198]
;   +56 dq stream-K fixup kernel or 0 (grid n_ctas, block 256, regs 56)
;   +64 dd stream-K CTAs per SM (0: never); the engine multiplies it by the
;       GPU's SM count (gpu_sm_count, from GR_GET_INFO at start-up; 80 if unknown),
;       at most 256 CTAs (the FX buffer), +68 dd 0
; ----------------------------------------------------------------------------
%define SM86_SK_PER_SM 2               ; 64x128 tiles: 2 CTAs per SM
global pack_prefill_gemm_tab, pack_prefill_gemm_n
section .data
align 8
pack_prefill_gemm_tab:
%ifndef SASS_SM120
    dd 1, 0
    dq k_gemm_kq4_imma_64x128
    dd 0x34447C00, 0x01000030, 0x00228001, 6, 7, 256, 128, 0x7C00
    dq k_q8_sums_batch, k_kq_fixup
    dd SM86_SK_PER_SM, 0
    dd 2, 0
    dq k_gemm_kq6_imma_64x128
    dd 0x34447C00, 0x01000030, 0x00228001, 6, 7, 256, 128, 0x7C00
    dq k_q8_sums_batch, k_kq_fixup
    dd SM86_SK_PER_SM, 0
%endif
pack_prefill_gemm_n: dd ($ - pack_prefill_gemm_tab) / 72
