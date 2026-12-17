; Byte address for FP16 pairs consumed by HMMA B operands. A group of 16
; tokens spans K*32 bytes. Inside it, 32 columns occupy 1024 bytes:
; lane=(token%8)*4+(column/2)%4, K-half selects 512, N-half selects 8.
; Arguments: destination pair, base pair, token, column, K, six scratch GPRs.
%macro HMMA_B_ADDRESS 6
    S_SHF_R_U32_I (%6+0), %3, 4, CTRL_ALU(6)
    S_LOP3_I (%6+1), %3, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%6+2), %3, 8, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%6+3), %4, 0xfffffff0, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%6+4), %4, 6, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%6+5), %4, 8, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R (%6+0), (%6+0), %5, RZ, CTRL_ALU(6)
    S_IMAD_I (%6+1), (%6+1), 64, (%6+2), CTRL_ALU(6)
    S_IMAD_I (%6+3), (%6+3), 32, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I (%6+5), (%6+5), 1, CTRL_ALU(6)
    S_IMAD_I (%6+0), (%6+0), 32, (%6+1), CTRL_ALU(6)
    S_IMAD_I (%6+3), (%6+4), 8, (%6+3), CTRL_ALU(6)
    S_IADD3_R (%6+0), (%6+0), (%6+3), (%6+5), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I %1, (%6+0), 1, %2, CTRL_ALU(6)
%endmacro

; ============================================================================
; kernels_prefill_sm86.asm - Hand-Assembled NVIDIA Ampere SM86 (GA102) SASS
;                            Tensor Core (IMMA.16832.S8.S8) Batched Prefill
;                            & Tiled Flash-Attention Kernels for Qwen3
;
; Included directly into kernels_sm86.asm before sass_kernels_end.
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM86 machine code.
;
; Kernels exported:
;   1. k_embed_batch            (grid=(dim/256, B),       block=256, regs=24, shmem=1024)
;   2. k_rmsnorm_quant_q8_batch (grid=(B_pad, 1),         block=256, regs=40, shmem=1024)
;   3. k_quant_q8_batch         (grid=(B_pad, 1),         block=256, regs=32, shmem=1024)
;   4. k_swiglu_quant_q8_batch  (grid=(B_pad, 1),         block=256, regs=32, shmem=1024)
;   5. k_gemm_imma_q8_0         (grid=(M/64, B_pad/64),   block=256, regs=64, shmem=18432)
;   6. k_qk_norm_rope_kv_batch  (grid=(nH+nKVH, B),       block=32,  regs=40, shmem=1024)
;   7. k_causal_gqa_batch       (grid=(nH/2, ceil(B/8)),  block=512, regs=48, shmem=16384)
;   8. k_copy_last_x            (grid=(dim/256, 1),       block=256, regs=24, shmem=1024)
; ============================================================================

%define F32_127         0x42fe0000  ; 127.0f
%define F32_INV_127     0x3c010204  ; 1.0f / 127.0f

global k_embed_batch
global k_rmsnorm_quant_q8_batch
global k_quant_q8_batch
global k_swiglu_quant_q8_batch
global k_gemm_imma_q8_0
global k_gemm_imma_64x128_q8_0
%ifdef SASS_SM120
global k_gemm_imma_64x128_sk_q8_0
%endif
global k_gemm_imma_16x16_sk4_q8_0
global k_qk_norm_rope_kv_batch
global k_causal_gqa_batch
global k_causal_gqa_hmma_batch
global k_copy_last_x
global k_embed_batch_q4_k
global k_embed_batch_q6_k
global k_rmsnorm_batch_outf16
global k_swiglu_batch_f32

; ============================================================================
; PREFILL KERNEL 1: k_embed_batch
; Dequantizes prompt_ids[0..B-1] rows of Q8_0 FP16-scale embed -> PX[B, dim]
;   c0[0x160] u64 emb_va
;   c0[0x168] u64 out_px_va
;   c0[0x170] u64 prompt_ids_va  (u32[0..B-1])
;   c0[0x178] u32 dim
;   c0[0x17c] u32 row_stride     (dim + dim/16)
; ============================================================================
align 256
k_embed_batch:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_S2R               R16, SR_CTAID_Y, CTRL_WR(2, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)      ; emb_va lo
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)      ; emb_va hi
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)      ; out_px_va lo
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)      ; out_px_va hi
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)      ; prompt_ids_va lo
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)      ; prompt_ids_va hi
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)      ; dim
    S_MOV_C0            R9, 0x17c, CTRL_ALU(4)      ; row_stride

    ; Wait bar 0+1 (mask=3): idx = ctaid.x * 256 + tid.x -> R11
    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Wait bar 2 (mask=4, b=R16): load tok_id = prompt_ids[b]
    S_IMAD_WIDE_U32_I   R6, R16, 4, R6, CTRL_WAIT(4, 6)
    S_LDG_E             R10, R6, 0, CTRL_WR(3, 4)

    ; Compute out_ptr (R4,R5) = out_px_va + (b * dim + idx) * 4 while tok_id loads
    S_IMAD_R            R17, R16, R8, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R17, 4, R4, CTRL_ALU(6)

    ; Wait bar 3 (mask=8, tok_id): row_ptr (R2,R3) = emb_va + tok_id * row_stride
    S_IMAD_WIDE_U32_R   R2, R10, R9, R2, CTRL_WAIT(8, 6)
    S_IMAD_WIDE_U32_I   R12, R11, 1, R2, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R11, 5, CTRL_ALU(6)    ; blk = idx >> 5
    S_IMAD_I            R10, R10, 2, R8, CTRL_ALU(6); dim + blk * 2
    S_IMAD_WIDE_U32_I   R14, R10, 1, R2, CTRL_ALU(6)

    S_LDG_E_S8          R10, R12, 0, CTRL_WR(0, 4)
    S_LDG_E_U16         R1,  R14, 0, CTRL_WR(1, 4)

    S_I2F_S32           R10, R10, CTRL_WAIT(3, 4)
    S_F16_TO_F32_H0     R1,  R1,  CTRL_ALU(6)
    S_FMUL_R            R10, R10, R1, CTRL_ALU(6)
    S_STG_E             R4, 0, R10, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 2: k_rmsnorm_quant_q8_batch
; Fused batched RMSNorm + dynamic per-32-block Q8_0 quantization (plus zero-pad
; for padding tokens b >= B so GEMM never needs B-bounds checks in K-loop!).
;   grid_x = B_pad (multiple of 64), block_x = 256, regs = 40, shmem = 1024
;   c0[0x160] u64 out_q8_va   [B_pad, dim] s8
;   c0[0x168] u64 out_sc_va   [B_pad, dim/32] f32
;   c0[0x170] u64 in_x_va     [B, dim] f32
;   c0[0x178] u64 norm_w_va   [dim] f32
;   c0[0x180] u64 state_va    ([+16] = batch_B)
;   c0[0x188] u32 dim         (multiple of 256)
;   c0[0x18c] f32 rms_eps
;   c0[0x190] f32 inv_dim
; ============================================================================
align 256
k_rmsnorm_quant_q8_batch:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)   ; b = 0..B_pad-1
    S_S2R               R2, SR_LANEID, CTRL_WR(2, 4)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; out_q8_va lo
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)          ; out_q8_va hi
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; out_sc_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)          ; out_sc_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; in_x_va lo
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)          ; in_x_va hi
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; norm_w_va lo
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; norm_w_va hi
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; state_va lo
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)         ; state_va hi
    S_MOV_C0            R14, 0x188, CTRL_ALU(4)         ; dim

    ; Load batch_B = [state_va + 16] -> R15 (bar 3)
    S_LDG_E             R15, R12, 16, CTRL_WR(3, 4)

    ; Wait bar 1 (b=R1): advance out_q8_va and out_sc_va to token b
    S_IMAD_WIDE_U32_R   R4, R1, R14, R4, CTRL_WAIT(2, 6); out_q8_row = out_q8 + b * dim
    S_SHF_R_U32_I       R16, R14, 5, CTRL_ALU(6)        ; n_blks = dim >> 5
    S_IMAD_R            R17, R1, R16, RZ, CTRL_ALU(6)   ; b * n_blks
    S_IMAD_WIDE_U32_I   R6, R17, 4, R6, CTRL_ALU(6)     ; out_sc_row = out_sc + b * n_blks * 4

    ; Wait bar 2 (lane=R2): P5 = (lane == 0)
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_WAIT_YLD(4, 13)

    ; Wait bar 3 (batch_B=R15): CTA-uniform check b >= B -> zero-pad path
    S_ISETP_U32_R       CMP_GE, P0, R1, R15, CTRL_WAIT_YLD(8, 13)
    S_BRA               .rq_pad_zero, PRED_P0, CTRL_ALU(5)

    ; --- Active token b < B ---
    ; Advance in_x_va to row b: in_x_row (R8,R9) = in_x_va + (b * dim) * 4
    S_IMAD_R            R17, R1, R14, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R17, 4, R8, CTRL_ALU(6)

    ; Pass 1: accumulate sum_sq (R18) over off = tid, tid+256, ... < dim
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_R             R19, R0, CTRL_WAIT(1, 6)        ; off = tid (wait bar 0)
%ifdef SASS_SM120
    ; SM120: four loads in flight per trip while off + 768 < dim. The FFMAs keep
    ; the one-element loop's order, so sum_sq is bit-identical.
    S_IADD3_I           R17, R19, 768, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_YLD(13)
    S_BRA               .rq_ss_tail, PRED_NP1, CTRL_ALU(5)
.rq_ss4_lp:
    S_IMAD_WIDE_U32_I   R20, R19, 4, R8, CTRL_ALU(6)
    S_LDG_E             R22, R20, 0, CTRL_WR(0, 1)
    S_LDG_E             R23, R20, 1024, CTRL_WR(0, 1)
    S_LDG_E             R24, R20, 2048, CTRL_WR(0, 1)
    S_LDG_E             R25, R20, 3072, CTRL_WR(0, 4)
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(6)
    S_IADD3_I           R17, R19, 768, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(4)
    S_FFMA_R            R18, R22, R22, R18, CTRL_WAIT(1, 6)
    S_FFMA_R            R18, R23, R23, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R24, R24, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R25, R25, R18, CTRL_YLD(13)
    S_BRA               .rq_ss4_lp, PRED_P1, CTRL_ALU(5)
.rq_ss_tail:
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_YLD(13)
    S_BRA               .rq_ss_done, PRED_NP1, CTRL_ALU(5)
%endif
.rq_ss_lp:
    S_IMAD_WIDE_U32_I   R20, R19, 4, R8, CTRL_ALU(6)
    S_LDG_E             R22, R20, 0, CTRL_WR(0, 4)
    S_IADD3_I           R19, R19, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_ALU(4)
    S_FFMA_R            R18, R22, R22, R18, CTRL_WAIT_YLD(1, 13)
    S_BRA               .rq_ss_lp, PRED_P1, CTRL_ALU(5)
%ifdef SASS_SM120
.rq_ss_done:
%endif

    ; Warp reduce sum_sq (R18)
    S_SHFL_BFLY         R22, R18, 16, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R18, 8, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R18, 4, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R18, 2, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R18, 1, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)

    ; Lane 0 of each warp writes smem[warp * 4]
    S_SHF_R_U32_I       R23, R0, 5, CTRL_ALU(6)         ; warp = tid >> 5 (0..7)
    S_SHL_I             R24, R23, 2, CTRL_ALU(6)        ; warp * 4
    S_STS               R24, 0, R18, CTRL_RD(RB120(2), 6), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    ; Warp 0 (100% warp-uniform! ZERO divergence before BAR.SYNC!) reduces 8 warp sums -> rrms -> smem[0]
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .rq_skip_t0, PRED_P1, CTRL_ALU(5)
    S_LDS               R18, RZ, 0x00, CTRL_WR(0, 1)
    S_LDS               R19, RZ, 0x04, CTRL_WR(0, 1)
    S_LDS               R20, RZ, 0x08, CTRL_WR(0, 1)
    S_LDS               R21, RZ, 0x0c, CTRL_WR(0, 1)
    S_LDS               R22, RZ, 0x10, CTRL_WR(0, 1)
    S_LDS               R23, RZ, 0x14, CTRL_WR(0, 1)
    S_LDS               R24, RZ, 0x18, CTRL_WR(0, 1)
    S_LDS               R25, RZ, 0x1c, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R19, CTRL_WAIT(1, 4)
    S_FADD_R            R20, R20, R21, CTRL_ALU(4)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R24, R24, R25, CTRL_ALU(6)
    S_FADD_R            R18, R18, R20, CTRL_ALU(4)
    S_FADD_R            R22, R22, R24, CTRL_ALU(6)
    S_FADD_R            R18, R18, R22, CTRL_ALU(6)
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)         ; inv_dim
    S_MOV_C0            R27, 0x18c, CTRL_ALU(6)         ; rms_eps
    S_FFMA_R            R18, R18, R26, R27, CTRL_ALU(6) ; mean_sq + eps
    S_MUFU              MUFU_RSQ, R18, R18, CTRL_WR(1, 4)
    S_STS               RZ, 0, R18, CTRL_RD_WAIT(RB120(2), 2, 6), PRED_P5
.rq_skip_t0:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_LDS               R18, RZ, 0, CTRL_WR(0, 4)       ; R18 = rrms
    ; Wait bar 0 before loop starts (stall into R19 setup)
    S_MOV_R             R19, R0, CTRL_WAIT(1, 6)        ; off = tid

    ; Pass 2: normalize + per-32-block Q8_0 quantize -> out_q8 + out_sc
%ifdef SASS_SM120
    ; SM120: four Q8_0 blocks per trip (eight loads in flight) while
    ; off + 768 < dim, each quantized exactly as in the one-block loop.
    S_IADD3_I           R17, R19, 768, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_YLD(13)
    S_BRA               .rq_q_tail, PRED_NP1, CTRL_ALU(5)
.rq_q4_lp:
    S_IMAD_WIDE_U32_I   R12, R19, 4, R8, CTRL_WAIT(32, 6) ; &in_x[b, off] (wait prev STG rd bar 5)
    S_IMAD_WIDE_U32_I   R32, R19, 4, R10, CTRL_ALU(6)   ; &norm_w[off]
    S_LDG_E             R20, R12, 0, CTRL_WR(0, 1)
    S_LDG_E             R21, R12, 1024, CTRL_WR(0, 1)
    S_LDG_E             R22, R12, 2048, CTRL_WR(0, 1)
    S_LDG_E             R23, R12, 3072, CTRL_WR(0, 1)
    S_LDG_E             R24, R32, 0, CTRL_WR(1, 1)
    S_LDG_E             R25, R32, 1024, CTRL_WR(1, 1)
    S_LDG_E             R26, R32, 2048, CTRL_WR(1, 1)
    S_LDG_E             R27, R32, 3072, CTRL_WR(1, 4)
    S_IMAD_WIDE_U32_I   R28, R19, 1, R4, CTRL_ALU(6)    ; &out_q8[b, off]
    S_SHF_R_U32_I       R30, R19, 5, CTRL_ALU(6)        ; blk = off >> 5
    S_IMAD_WIDE_U32_I   R30, R30, 4, R6, CTRL_ALU(6)    ; &out_sc[b, blk]
    S_FMUL_R            R20, R20, R18, CTRL_WAIT(3, 6)
    S_FMUL_R            R20, R20, R24, CTRL_ALU(6)      ; val
    S_FMAX_ABS_R        R34, RZ, R20, CTRL_ALU(6)
    S_SHFL_BFLY         R35, R34, 16, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 8, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 4, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 2, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 1, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)  ; amax
    S_FMUL_I            R24, R34, F32_INV_127, CTRL_ALU(4) ; scale (w consumed)
    S_MUFU              MUFU_RCP, R36, R34, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P2, R34, RZ, CTRL_YLD(13)
    S_STG_E             R30, 0, R24, CTRL_RD(5, 4), PRED_P5
    S_FSEL_R            R36, R36, RZ, P2, CTRL_WAIT(8, 6)
    S_FMUL_I            R36, R36, F32_127, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R36, CTRL_ALU(6)
    S_F2I_S32_RN        R20, R20, CTRL_WR(4, 4)
    S_IMIN_S32_I        R20, R20, 127, CTRL_WAIT(16, 6)
    S_IMAX_S32_I        R20, R20, -127, CTRL_ALU(6)
    S_STG_E_U8          R28, 0, R20, CTRL_RD(5, 4)
    S_FMUL_R            R21, R21, R18, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R25, CTRL_ALU(6)      ; val
    S_FMAX_ABS_R        R34, RZ, R21, CTRL_ALU(6)
    S_SHFL_BFLY         R35, R34, 16, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 8, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 4, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 2, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 1, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)  ; amax
    S_FMUL_I            R25, R34, F32_INV_127, CTRL_ALU(4) ; scale (w consumed)
    S_MUFU              MUFU_RCP, R36, R34, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P2, R34, RZ, CTRL_YLD(13)
    S_STG_E             R30, 32, R25, CTRL_RD(5, 4), PRED_P5
    S_FSEL_R            R36, R36, RZ, P2, CTRL_WAIT(8, 6)
    S_FMUL_I            R36, R36, F32_127, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R36, CTRL_ALU(6)
    S_F2I_S32_RN        R21, R21, CTRL_WR(4, 4)
    S_IMIN_S32_I        R21, R21, 127, CTRL_WAIT(16, 6)
    S_IMAX_S32_I        R21, R21, -127, CTRL_ALU(6)
    S_STG_E_U8          R28, 256, R21, CTRL_RD(5, 4)
    S_FMUL_R            R22, R22, R18, CTRL_ALU(6)
    S_FMUL_R            R22, R22, R26, CTRL_ALU(6)      ; val
    S_FMAX_ABS_R        R34, RZ, R22, CTRL_ALU(6)
    S_SHFL_BFLY         R35, R34, 16, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 8, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 4, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 2, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 1, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)  ; amax
    S_FMUL_I            R26, R34, F32_INV_127, CTRL_ALU(4) ; scale (w consumed)
    S_MUFU              MUFU_RCP, R36, R34, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P2, R34, RZ, CTRL_YLD(13)
    S_STG_E             R30, 64, R26, CTRL_RD(5, 4), PRED_P5
    S_FSEL_R            R36, R36, RZ, P2, CTRL_WAIT(8, 6)
    S_FMUL_I            R36, R36, F32_127, CTRL_ALU(6)
    S_FMUL_R            R22, R22, R36, CTRL_ALU(6)
    S_F2I_S32_RN        R22, R22, CTRL_WR(4, 4)
    S_IMIN_S32_I        R22, R22, 127, CTRL_WAIT(16, 6)
    S_IMAX_S32_I        R22, R22, -127, CTRL_ALU(6)
    S_STG_E_U8          R28, 512, R22, CTRL_RD(5, 4)
    S_FMUL_R            R23, R23, R18, CTRL_ALU(6)
    S_FMUL_R            R23, R23, R27, CTRL_ALU(6)      ; val
    S_FMAX_ABS_R        R34, RZ, R23, CTRL_ALU(6)
    S_SHFL_BFLY         R35, R34, 16, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 8, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 4, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 2, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R35, R34, 1, CTRL_WR(2, 4)
    S_FMAX_R            R34, R34, R35, CTRL_WAIT(4, 6)  ; amax
    S_FMUL_I            R27, R34, F32_INV_127, CTRL_ALU(4) ; scale (w consumed)
    S_MUFU              MUFU_RCP, R36, R34, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P2, R34, RZ, CTRL_YLD(13)
    S_STG_E             R30, 96, R27, CTRL_RD(5, 4), PRED_P5
    S_FSEL_R            R36, R36, RZ, P2, CTRL_WAIT(8, 6)
    S_FMUL_I            R36, R36, F32_127, CTRL_ALU(6)
    S_FMUL_R            R23, R23, R36, CTRL_ALU(6)
    S_F2I_S32_RN        R23, R23, CTRL_WR(4, 4)
    S_IMIN_S32_I        R23, R23, 127, CTRL_WAIT(16, 6)
    S_IMAX_S32_I        R23, R23, -127, CTRL_ALU(6)
    S_STG_E_U8          R28, 768, R23, CTRL_RD(5, 4)
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(6)
    S_IADD3_I           R17, R19, 768, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_YLD(13)
    S_BRA               .rq_q4_lp, PRED_P1, CTRL_ALU(5)
.rq_q_tail:
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_YLD(13)
    S_BRA               .rq_q_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endif
.rq_q_lp:
    S_IMAD_WIDE_U32_I   R20, R19, 4, R8, CTRL_WAIT(32, 6) ; &in_x[b, off] (wait prev STG.U8 rd bar 5)
    S_IMAD_WIDE_U32_I   R22, R19, 4, R10, CTRL_ALU(6)   ; &norm_w[off]
    S_LDG_E             R24, R20, 0, CTRL_WR(0, 4)      ; x
    S_LDG_E             R25, R22, 0, CTRL_WR(1, 4)      ; w

    ; Precompute store addresses while loads are in flight
    S_IMAD_WIDE_U32_I   R26, R19, 1, R4, CTRL_ALU(6)    ; &out_q8[b, off]
    S_SHF_R_U32_I       R28, R19, 5, CTRL_ALU(6)        ; blk = off >> 5
    S_IMAD_WIDE_U32_I   R28, R28, 4, R6, CTRL_ALU(6)    ; &out_sc[b, blk]

    ; val = x * rrms * w
    S_FMUL_R            R24, R24, R18, CTRL_WAIT(3, 6)
    S_FMUL_R            R24, R24, R25, CTRL_ALU(6)      ; R24 = val

    ; Warp max-abs over 32 lanes (one Q8_0 block!)
    S_FMAX_ABS_R        R25, RZ, R24, CTRL_ALU(6)       ; R25 = |val|
    S_SHFL_BFLY         R30, R25, 16, CTRL_WR(2, 4)
    S_FMAX_R            R25, R25, R30, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R30, R25, 8, CTRL_WR(2, 4)
    S_FMAX_R            R25, R25, R30, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R30, R25, 4, CTRL_WR(2, 4)
    S_FMAX_R            R25, R25, R30, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R30, R25, 2, CTRL_WR(2, 4)
    S_FMAX_R            R25, R25, R30, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R30, R25, 1, CTRL_WR(2, 4)
    S_FMAX_R            R25, R25, R30, CTRL_WAIT(4, 6)  ; R25 = amax

    ; scale = amax * (1/127.0f); inv_amax = (amax > 0) ? rcp(amax) : 0.0f
    S_FMUL_I            R30, R25, F32_INV_127, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R31, R25, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P2, R25, RZ, CTRL_YLD(13)
    S_STG_E             R28, 0, R30, CTRL_RD(5, 4), PRED_P5 ; lane 0 stores FP32 scale!
    S_FSEL_R            R31, R31, RZ, P2, CTRL_WAIT(8, 6) ; safe inv_amax (0 if amax==0)
    S_FMUL_I            R31, R31, F32_127, CTRL_ALU(6)    ; inv_scale = 127.0f / amax
    S_FMUL_R            R24, R24, R31, CTRL_ALU(6)        ; val * inv_scale
    S_F2I_S32_RN        R24, R24, CTRL_WR(4, 4)           ; round-to-nearest int32
    S_IMIN_S32_I        R24, R24, 127, CTRL_WAIT(16, 6)
    S_IMAX_S32_I        R24, R24, -127, CTRL_ALU(6)
    S_STG_E_U8          R26, 0, R24, CTRL_RD(5, 4)

    S_IADD3_I           R19, R19, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_YLD(13)
    S_BRA               .rq_q_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)

    ; --- Padding token b >= B: zero out_q8[b] and out_sc[b] ---
.rq_pad_zero:
    S_MOV_R             R19, R0, CTRL_WAIT(1, 6)
.rq_z_lp:
    S_IMAD_WIDE_U32_I   R26, R19, 1, R4, CTRL_WAIT(32, 6)
    S_STG_E_U8          R26, 0, RZ, CTRL_RD(5, 4)
    S_SHF_R_U32_I       R28, R19, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R28, 4, R6, CTRL_ALU(6)
    S_STG_E             R28, 0, RZ, CTRL_RD(5, 4), PRED_P5
    S_IADD3_I           R19, R19, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_YLD(13)
    S_BRA               .rq_z_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 3: k_quant_q8_batch
; Dynamic per-32-block Q8_0 quantization of in_va[B, K] -> out_q8 + out_sc
; (with zero-padding for b >= B). Used for PATT[B, 2048] before O-proj GEMM!
;   grid_x = B_pad, block_x = 256, regs = 32, shmem = 1024
;   c0[0x160] u64 out_q8_va   [B_pad, K] s8
;   c0[0x168] u64 out_sc_va   [B_pad, K/32] f32
;   c0[0x170] u64 in_va       [B, K] f32
;   c0[0x178] u64 state_va    ([+16] = batch_B)
;   c0[0x180] u32 K           (multiple of 256)
; ============================================================================
align 256
k_quant_q8_batch:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_S2R               R2, SR_LANEID, CTRL_WR(2, 4)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; out_q8_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; out_sc_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; in_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(4)         ; K

    S_LDG_E             R13, R10, 16, CTRL_WR(3, 4)     ; batch_B

    S_IMAD_WIDE_U32_R   R4, R1, R12, R4, CTRL_WAIT(2, 6)
    S_SHF_R_U32_I       R14, R12, 5, CTRL_ALU(6)
    S_IMAD_R            R15, R1, R14, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_WAIT_YLD(4, 13)
    S_ISETP_U32_R       CMP_GE, P0, R1, R13, CTRL_WAIT_YLD(8, 13)
    S_BRA               .qb_pad_zero, PRED_P0, CTRL_ALU(5)

    S_IMAD_R            R15, R1, R12, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)
    S_MOV_R             R16, R0, CTRL_WAIT(1, 6)
.qb_lp:
    S_IMAD_WIDE_U32_I   R18, R16, 4, R8, CTRL_WAIT(32, 6)
    S_LDG_E             R20, R18, 0, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R22, R16, 1, R4, CTRL_ALU(6)
    S_SHF_R_U32_I       R24, R16, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R24, 4, R6, CTRL_ALU(6)

    S_FMAX_ABS_R        R21, RZ, R20, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R26, R21, 16, CTRL_WR(1, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R26, R21, 8, CTRL_WR(1, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R26, R21, 4, CTRL_WR(1, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R26, R21, 2, CTRL_WR(1, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R26, R21, 1, CTRL_WR(1, 4)
    S_FMAX_R            R21, R21, R26, CTRL_WAIT(2, 6)

    S_FMUL_I            R26, R21, F32_INV_127, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R27, R21, CTRL_WR(2, 4)
    S_FSETP_R           CMP_GT, P2, R21, RZ, CTRL_YLD(13)
    S_STG_E             R24, 0, R26, CTRL_RD(5, 4), PRED_P5
    S_FSEL_R            R27, R27, RZ, P2, CTRL_WAIT(4, 6)
    S_FMUL_I            R27, R27, F32_127, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R27, CTRL_ALU(6)
    S_F2I_S32_RN        R20, R20, CTRL_WR(3, 4)
    S_IMIN_S32_I        R20, R20, 127, CTRL_WAIT(8, 6)
    S_IMAX_S32_I        R20, R20, -127, CTRL_ALU(6)
    S_STG_E_U8          R22, 0, R20, CTRL_RD(5, 4)

    S_IADD3_I           R16, R16, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R16, R12, CTRL_YLD(13)
    S_BRA               .qb_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.qb_pad_zero:
    S_MOV_R             R16, R0, CTRL_WAIT(1, 6)
.qb_z_lp:
    S_IMAD_WIDE_U32_I   R22, R16, 1, R4, CTRL_WAIT(32, 6)
    S_STG_E_U8          R22, 0, RZ, CTRL_RD(5, 4)
    S_SHF_R_U32_I       R24, R16, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R24, 4, R6, CTRL_ALU(6)
    S_STG_E             R24, 0, RZ, CTRL_RD(5, 4), PRED_P5
    S_IADD3_I           R16, R16, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R16, R12, CTRL_YLD(13)
    S_BRA               .qb_z_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 4: k_swiglu_quant_q8_batch
; Fused silu(gate) * up + dynamic per-32-block Q8_0 quantize (plus zero-pad
; for b >= B). Input PGU[B, 2*hidden_dim] has gate[0..H-1] and up[H..2H-1].
;   grid_x = B_pad, block_x = 256, regs = 32, shmem = 1024
;   c0[0x160] u64 out_q8_va   [B_pad, hidden_dim] s8
;   c0[0x168] u64 out_sc_va   [B_pad, hidden_dim/32] f32
;   c0[0x170] u64 in_gu_va    [B, 2*hidden_dim] f32
;   c0[0x178] u64 state_va    ([+16] = batch_B)
;   c0[0x180] u32 hidden_dim  (3072, multiple of 256)
; ============================================================================
align 256
k_swiglu_quant_q8_batch:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_S2R               R2, SR_LANEID, CTRL_WR(2, 4)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; out_q8_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; out_sc_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; in_gu_va (gate base)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(4)         ; H = hidden_dim

    S_LDG_E             R13, R10, 16, CTRL_WR(3, 4)     ; batch_B

    S_IMAD_WIDE_U32_R   R4, R1, R12, R4, CTRL_WAIT(2, 6)
    S_SHF_R_U32_I       R14, R12, 5, CTRL_ALU(6)
    S_IMAD_R            R15, R1, R14, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_WAIT_YLD(4, 13)
    S_ISETP_U32_R       CMP_GE, P0, R1, R13, CTRL_WAIT_YLD(8, 13)
    S_BRA               .sq_pad_zero, PRED_P0, CTRL_ALU(5)

    ; gate_row (R8,R9) = in_gu_va + (b * 2 * H) * 4; up_row (R10,R11) = gate_row + H * 4
    S_SHL_I             R14, R12, 1, CTRL_ALU(6)        ; 2*H
    S_IMAD_R            R15, R1, R14, RZ, CTRL_ALU(6)   ; b * 2*H
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)     ; gate_row
    S_IMAD_WIDE_U32_I   R10, R12, 4, R8, CTRL_ALU(6)    ; up_row
    S_MOV_R             R16, R0, CTRL_WAIT(1, 6)        ; off = tid
%ifdef SASS_SM120
    ; SM120: four Q8_0 blocks per trip (eight loads in flight) while
    ; off + 768 < H, each computed exactly as in the one-block loop.
    S_MOV_I             R14, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R15, F32_POS_80, CTRL_ALU(1)
    S_IADD3_I           R13, R16, 768, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R13, R12, CTRL_YLD(13)
    S_BRA               .sq_tail, PRED_NP1, CTRL_ALU(5)
.sq4_lp:
    S_IMAD_WIDE_U32_I   R18, R16, 4, R8, CTRL_WAIT(8, 6) ; &gate (wait prev STG rd bar 3)
    S_IMAD_WIDE_U32_I   R28, R16, 4, R10, CTRL_ALU(6)   ; &up
    S_LDG_E             R20, R18, 0, CTRL_WR(0, 1)
    S_LDG_E             R21, R18, 1024, CTRL_WR(0, 1)
    S_LDG_E             R22, R18, 2048, CTRL_WR(0, 1)
    S_LDG_E             R23, R18, 3072, CTRL_WR(0, 1)
    S_LDG_E             R24, R28, 0, CTRL_WR(1, 1)
    S_LDG_E             R25, R28, 1024, CTRL_WR(1, 1)
    S_LDG_E             R26, R28, 2048, CTRL_WR(1, 1)
    S_LDG_E             R27, R28, 3072, CTRL_WR(1, 4)
    ; Store addresses once every load has landed (their address reads are done)
    S_IMAD_WIDE_U32_I   R18, R16, 1, R4, CTRL_WAIT(3, 6) ; &out_q8[b, off]
    S_SHF_R_U32_I       R28, R16, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R28, 4, R6, CTRL_ALU(6)    ; &out_sc[b, off >> 5]
    S_FMUL_I            R30, R20, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R30, R30, R14, CTRL_ALU(6)
    S_FMIN_R            R30, R30, R15, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR(2, 4)
    S_FADD_I            R30, R30, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R30, R30, CTRL_WR(2, 4)
    S_FMUL_R            R20, R20, R30, CTRL_WAIT(4, 6)  ; silu(g)
    S_FMUL_R            R20, R20, R24, CTRL_ALU(6)     ; val = silu(g) * u
    S_FMAX_ABS_R        R30, RZ, R20, CTRL_ALU(6)
    S_SHFL_BFLY         R31, R30, 16, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 8, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 4, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 2, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 1, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)  ; amax
    S_FMUL_I            R24, R30, F32_INV_127, CTRL_ALU(4) ; scale (u consumed)
    S_MUFU              MUFU_RCP, R17, R30, CTRL_WR(4, 4)
    S_FSETP_R           CMP_GT, P2, R30, RZ, CTRL_YLD(13)
    S_STG_E             R28, 0, R24, CTRL_RD(3, 4), PRED_P5
    S_FSEL_R            R17, R17, RZ, P2, CTRL_WAIT(16, 6)
    S_FMUL_I            R17, R17, F32_127, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R17, CTRL_ALU(6)
    S_F2I_S32_RN        R20, R20, CTRL_WR(5, 4)
    S_IMIN_S32_I        R20, R20, 127, CTRL_WAIT(32, 6)
    S_IMAX_S32_I        R20, R20, -127, CTRL_ALU(6)
    S_STG_E_U8          R18, 0, R20, CTRL_RD(3, 4)
    S_FMUL_I            R30, R21, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R30, R30, R14, CTRL_ALU(6)
    S_FMIN_R            R30, R30, R15, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR(2, 4)
    S_FADD_I            R30, R30, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R30, R30, CTRL_WR(2, 4)
    S_FMUL_R            R21, R21, R30, CTRL_WAIT(4, 6)  ; silu(g)
    S_FMUL_R            R21, R21, R25, CTRL_ALU(6)     ; val = silu(g) * u
    S_FMAX_ABS_R        R30, RZ, R21, CTRL_ALU(6)
    S_SHFL_BFLY         R31, R30, 16, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 8, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 4, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 2, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 1, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)  ; amax
    S_FMUL_I            R25, R30, F32_INV_127, CTRL_ALU(4) ; scale (u consumed)
    S_MUFU              MUFU_RCP, R17, R30, CTRL_WR(4, 4)
    S_FSETP_R           CMP_GT, P2, R30, RZ, CTRL_YLD(13)
    S_STG_E             R28, 32, R25, CTRL_RD(3, 4), PRED_P5
    S_FSEL_R            R17, R17, RZ, P2, CTRL_WAIT(16, 6)
    S_FMUL_I            R17, R17, F32_127, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R17, CTRL_ALU(6)
    S_F2I_S32_RN        R21, R21, CTRL_WR(5, 4)
    S_IMIN_S32_I        R21, R21, 127, CTRL_WAIT(32, 6)
    S_IMAX_S32_I        R21, R21, -127, CTRL_ALU(6)
    S_STG_E_U8          R18, 256, R21, CTRL_RD(3, 4)
    S_FMUL_I            R30, R22, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R30, R30, R14, CTRL_ALU(6)
    S_FMIN_R            R30, R30, R15, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR(2, 4)
    S_FADD_I            R30, R30, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R30, R30, CTRL_WR(2, 4)
    S_FMUL_R            R22, R22, R30, CTRL_WAIT(4, 6)  ; silu(g)
    S_FMUL_R            R22, R22, R26, CTRL_ALU(6)     ; val = silu(g) * u
    S_FMAX_ABS_R        R30, RZ, R22, CTRL_ALU(6)
    S_SHFL_BFLY         R31, R30, 16, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 8, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 4, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 2, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 1, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)  ; amax
    S_FMUL_I            R26, R30, F32_INV_127, CTRL_ALU(4) ; scale (u consumed)
    S_MUFU              MUFU_RCP, R17, R30, CTRL_WR(4, 4)
    S_FSETP_R           CMP_GT, P2, R30, RZ, CTRL_YLD(13)
    S_STG_E             R28, 64, R26, CTRL_RD(3, 4), PRED_P5
    S_FSEL_R            R17, R17, RZ, P2, CTRL_WAIT(16, 6)
    S_FMUL_I            R17, R17, F32_127, CTRL_ALU(6)
    S_FMUL_R            R22, R22, R17, CTRL_ALU(6)
    S_F2I_S32_RN        R22, R22, CTRL_WR(5, 4)
    S_IMIN_S32_I        R22, R22, 127, CTRL_WAIT(32, 6)
    S_IMAX_S32_I        R22, R22, -127, CTRL_ALU(6)
    S_STG_E_U8          R18, 512, R22, CTRL_RD(3, 4)
    S_FMUL_I            R30, R23, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R30, R30, R14, CTRL_ALU(6)
    S_FMIN_R            R30, R30, R15, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR(2, 4)
    S_FADD_I            R30, R30, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R30, R30, CTRL_WR(2, 4)
    S_FMUL_R            R23, R23, R30, CTRL_WAIT(4, 6)  ; silu(g)
    S_FMUL_R            R23, R23, R27, CTRL_ALU(6)     ; val = silu(g) * u
    S_FMAX_ABS_R        R30, RZ, R23, CTRL_ALU(6)
    S_SHFL_BFLY         R31, R30, 16, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 8, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 4, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 2, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R31, R30, 1, CTRL_WR(3, 4)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(8, 6)  ; amax
    S_FMUL_I            R27, R30, F32_INV_127, CTRL_ALU(4) ; scale (u consumed)
    S_MUFU              MUFU_RCP, R17, R30, CTRL_WR(4, 4)
    S_FSETP_R           CMP_GT, P2, R30, RZ, CTRL_YLD(13)
    S_STG_E             R28, 96, R27, CTRL_RD(3, 4), PRED_P5
    S_FSEL_R            R17, R17, RZ, P2, CTRL_WAIT(16, 6)
    S_FMUL_I            R17, R17, F32_127, CTRL_ALU(6)
    S_FMUL_R            R23, R23, R17, CTRL_ALU(6)
    S_F2I_S32_RN        R23, R23, CTRL_WR(5, 4)
    S_IMIN_S32_I        R23, R23, 127, CTRL_WAIT(32, 6)
    S_IMAX_S32_I        R23, R23, -127, CTRL_ALU(6)
    S_STG_E_U8          R18, 768, R23, CTRL_RD(3, 4)
    S_IADD3_I           R16, R16, 1024, RZ, CTRL_ALU(6)
    S_IADD3_I           R13, R16, 768, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R13, R12, CTRL_YLD(13)
    S_BRA               .sq4_lp, PRED_P1, CTRL_ALU(5)
.sq_tail:
    S_ISETP_U32_R       CMP_LT, P1, R16, R12, CTRL_YLD(13)
    S_BRA               .sq_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endif
.sq_lp:
    S_IMAD_WIDE_U32_I   R18, R16, 4, R8, CTRL_WAIT(8, 6) ; wait prev STG rd bar 3
    S_IMAD_WIDE_U32_I   R20, R16, 4, R10, CTRL_ALU(6)
    S_LDG_E             R22, R18, 0, CTRL_WR(0, 4)      ; gate
    S_LDG_E             R23, R20, 0, CTRL_WR(1, 4)      ; up

    ; SiLU(g) * u = (g / (1 + exp2(clamp(-g * log2e, -80, 80)))) * u
    S_FMUL_I            R24, R22, F32_NEG_LOG2E, CTRL_WAIT(1, 6)
    S_MOV_I             R25, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R26, F32_POS_80, CTRL_ALU(4)
    S_FMAX_R            R24, R24, R25, CTRL_ALU(6)
    S_FMIN_R            R24, R24, R26, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R24, R24, CTRL_WR(2, 4)
    S_FADD_I            R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R24, R24, CTRL_WR(2, 4)
    S_FMUL_R            R22, R22, R24, CTRL_WAIT(6, 6)  ; silu(g) (wait bar 1+2!)
    S_FMUL_R            R22, R22, R23, CTRL_ALU(6)      ; R22 = val = silu(g) * u

    ; Store addresses (safe: LDG bar 0 & 1 finished!)
    S_IMAD_WIDE_U32_I   R18, R16, 1, R4, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R16, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R20, 4, R6, CTRL_ALU(6)

    ; Warp max-abs -> Q8_0
    S_FMAX_ABS_R        R23, RZ, R22, CTRL_ALU(6)
    S_SHFL_BFLY         R26, R23, 16, CTRL_WR(3, 4)
    S_FMAX_R            R23, R23, R26, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R26, R23, 8, CTRL_WR(3, 4)
    S_FMAX_R            R23, R23, R26, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R26, R23, 4, CTRL_WR(3, 4)
    S_FMAX_R            R23, R23, R26, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R26, R23, 2, CTRL_WR(3, 4)
    S_FMAX_R            R23, R23, R26, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R26, R23, 1, CTRL_WR(3, 4)
    S_FMAX_R            R23, R23, R26, CTRL_WAIT(8, 6)

    S_FMUL_I            R26, R23, F32_INV_127, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R27, R23, CTRL_WR(4, 4)
    S_FSETP_R           CMP_GT, P2, R23, RZ, CTRL_YLD(13)
    S_STG_E             R20, 0, R26, CTRL_RD(3, 4), PRED_P5
    S_FSEL_R            R27, R27, RZ, P2, CTRL_WAIT(16, 6)
    S_FMUL_I            R27, R27, F32_127, CTRL_ALU(6)
    S_FMUL_R            R22, R22, R27, CTRL_ALU(6)
    S_F2I_S32_RN        R22, R22, CTRL_WR(5, 4)
    S_IMIN_S32_I        R22, R22, 127, CTRL_WAIT(32, 6)
    S_IMAX_S32_I        R22, R22, -127, CTRL_ALU(6)
    S_STG_E_U8          R18, 0, R22, CTRL_RD(3, 4)

    S_IADD3_I           R16, R16, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R16, R12, CTRL_YLD(13)
    S_BRA               .sq_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.sq_pad_zero:
    S_MOV_R             R16, R0, CTRL_WAIT(1, 6)
.sq_z_lp:
    S_IMAD_WIDE_U32_I   R18, R16, 1, R4, CTRL_WAIT(8, 6)
    S_STG_E_U8          R18, 0, RZ, CTRL_RD(3, 4)
    S_SHF_R_U32_I       R20, R16, 5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R20, 4, R6, CTRL_ALU(6)
    S_STG_E             R20, 0, RZ, CTRL_RD(3, 4), PRED_P5
    S_IADD3_I           R16, R16, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R16, R12, CTRL_YLD(13)
    S_BRA               .sq_z_lp, PRED_P1, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 5: k_gemm_imma_q8_0 (AMPERE SM86 TENSOR CORE GEMM!)
; Computes Y[B, M] = W_q8_0[M, K] @ X_q8_0[B_pad, K]^T (+ optional residual!)
; using hand-assembled IMMA.16832.S8.S8 (282 TOPS on RTX 3090!) + LDSM.16.M88!
;
; Tile: BM = 64, BN = 64, BK = 32 (exact native Q8_0 block size!)
; CTA:  256 threads = 8 warps = 2x4 warp grid (each warp: 32x16 = 4 IMMAs/step)
; SMEM: 0x0000..0x07FF smem_A (64x32B XOR-swizzled: c ^= (r>>2)&1, 0 bank conflicts!)
;       0x0800..0x0FFF smem_B (64x32B XOR-swizzled: c ^= (r>>2)&1, 0 bank conflicts!)
;       0x1000..0x10FF smem_sw[64] f32
;       0x1100..0x11FF smem_sx[64] f32
;       Epilogue reuses 0x0000..0x43FF as smem_ep[64 tokens x 68 floats] (272B stride)
;
;   grid_x = M / 64, grid_y = B_pad / 64, block_x = 256, regs = 64, shmem = 0x4800
;   c0[0x160] u64 Y_va           [B, M] f32
;   c0[0x168] u64 W_va           [M, W_row_stride] Q8_0 FP16-scale
;   c0[0x170] u64 X_q8_va        [B_pad, K] s8
;   c0[0x178] u64 X_sc_va        [B_pad, K/32] f32
;   c0[0x180] u64 state_va       ([+16] = batch_B)
;   c0[0x188] u32 M              (multiple of 64)
;   c0[0x18c] u32 K              (multiple of 32)
;   c0[0x190] u32 W_row_stride   (K + K/16)
;   c0[0x194] u32 add_res        (0 or 1)
;
; Persistent K-loop registers (regs = 64, max used = R59):
;   R32..R47: 16 FP32 accumulators (4 IMMA tiles x 4 floats)
;   R48:R49:  g_load_ptr (64-bit global ptr for 16B chunk of A or B; += 32/step)
;   R50:R51:  g_sc_ptr   (64-bit global ptr for sw (+2/step) or sx (+4/step))
;   R52:      s_store_off     (swizzled SMEM store offset for STS.128)
;   R53:      s_sc_store_off  (SMEM store offset for sw or sx STS)
;   R54:      s_ldsm_a_off    (swizzled SMEM offset for LDSM.16.M88.4 A0; A1=+0x200)
;   R55:      s_ldsm_b_off    (swizzled SMEM offset for LDSM.16.M88.2 B0; B1=+0x100)
;   R56:      s_sw_read_off   (0x1000 + (warp_m*32 + groupID)*4)
;   R57:      s_sx_read_off   (0x1100 + (warp_n*16 + tid_in_grp*2)*4)
;   R58:      k_iter (0..n_k_blks-1)
;   R59:      n_k_blks (K >> 5)
; ============================================================================
align 256
k_gemm_imma_q8_0:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 4)   ; bm_idx = ctaid.y (L2 W reuse!)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(2, 4)   ; bn_idx = ctaid.x
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)    ; lane = 0..31

    ; Zero all 16 FP32 accumulators R32..R47 while S2R completes
    S_MOV_I             R32, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R33, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R34, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R35, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R40, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R41, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R42, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R43, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(1)

    ; Load constants: K (R4), W_row_stride (R5), n_k_blks (R59)
    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)          ; K
    S_MOV_C0            R5, 0x190, CTRL_ALU(4)          ; W_row_stride
    S_SHF_R_U32_I       R59, R4, 5, CTRL_ALU(4)         ; n_k_blks = K >> 5

    ; Wait bar 0+1+2+3 (mask=15): R0=tid, R1=ctaid_x, R2=ctaid_y, R3=lane
    ; Compute predicates for cooperative global -> SMEM load:
    ;   P0: tid >= 128 (B loader, warps 4..7)
    ;   P1: (tid & 127) < 64 (scale loader, warps 0,1,4,5)
    ;   P2: (tid < 64) (sw loader, warps 0,1)
    ;   P3: (tid >= 128) && (tid < 192) -> check (tid - 128) < 64 (unsigned!) (sx loader, warps 4,5)
    S_ISETP_U32_I       CMP_GE, P0, R0, 128, CTRL_WAIT(15, 4)
    S_LOP3_I            R6, R0, 127, LOP3_AND, CTRL_ALU(6)  ; t_half = tid & 127 (0..127)
    S_ISETP_U32_I       CMP_LT, P1, R6, 64, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P2, R0, 64, CTRL_ALU(4)
    S_IADD3_I           R7, R0, -128, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P3, R7, 64, CTRL_YLD(13)

    ; Cooperative load coords inside 64x32 tile:
    ;   row_ld = t_half >> 1 (0..63), chunk_ld = t_half & 1 (0..1 -> byte 0 or 16)
    S_SHF_R_U32_I       R8, R6, 1, CTRL_ALU(4)          ; row_ld = 0..63
    S_LOP3_I            R9, R6, 1, LOP3_AND, CTRL_ALU(6); chunk_ld = 0..1

    ; XOR-swizzled SMEM store offset R52:
    ;   c_swiz = chunk_ld ^ ((row_ld >> 2) & 1)
    ;   off = (P0 ? 0x0800 : 0x0000) + row_ld * 32 + c_swiz * 16
    S_SHF_R_U32_I       R10, R8, 2, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R10, R9, R10, LOP3_XOR, CTRL_ALU(6) ; c_swiz
    S_SHL_I             R10, R10, 4, CTRL_ALU(6)        ; c_swiz * 16
    S_IMAD_I            R52, R8, 32, R10, CTRL_ALU(6)   ; row_ld * 32 + c_swiz * 16
    S_IADD3_I           R52, R52, 0x800, RZ, CTRL_ALU(6), PRED_P0

    ; SMEM scale store offset R53: (P0 ? 0x1100 : 0x1000) + t_half * 4
    S_SHL_I             R53, R6, 2, CTRL_ALU(6)
    S_IADD3_I           R53, R53, 0x1000, RZ, CTRL_ALU(6)
    S_IADD3_I           R53, R53, 0x100, RZ, CTRL_ALU(6), PRED_P0

    ; Global load pointers g_load_ptr (R48:R49) and g_sc_ptr (R50:R51)
    ; Branch by P0 (100% warp-uniform: warps 0..3 -> A, warps 4..7 -> B)
    S_BRA               .gemm_init_B, PRED_P0, CTRL_ALU(5)

    ; Warps 0..3: A loader (W_va + (bm_idx*64 + row_ld)*W_row_stride + chunk_ld*16)
    S_MOV_C0            R48, 0x168, CTRL_ALU(1)         ; W_va lo
    S_MOV_C0            R49, 0x16c, CTRL_ALU(1)         ; W_va hi
    S_IMAD_I            R11, R1, 64, R8, CTRL_ALU(6)    ; m_row = bm_idx*64 + row_ld
    S_IMAD_WIDE_U32_R   R48, R11, R5, R48, CTRL_ALU(6)  ; W_va + m_row * W_row_stride
    S_IMAD_WIDE_U32_I   R48, R9, 16, R48, CTRL_ALU(6)   ; + chunk_ld * 16

    ; Warps 0..1: sw loader (W_va + (bm_idx*64 + t_half)*W_row_stride + K)
    S_MOV_C0            R50, 0x168, CTRL_ALU(1)
    S_MOV_C0            R51, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R12, R1, 64, R6, CTRL_ALU(6)    ; m_sc = bm_idx*64 + t_half
    S_IMAD_WIDE_U32_R   R50, R12, R5, R50, CTRL_ALU(6)  ; W_va + m_sc * W_row_stride
    S_IMAD_WIDE_U32_I   R50, R4, 1, R50, CTRL_ALU(6)    ; + K (FP16 scales start at +K!)
    S_BRA               .gemm_init_ldsm, PRED_PT, CTRL_ALU(5)

.gemm_init_B:
    ; Warps 4..7: B loader (X_q8_va + (bn_idx*64 + row_ld)*K + chunk_ld*16)
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)         ; X_q8_va lo
    S_MOV_C0            R49, 0x174, CTRL_ALU(1)         ; X_q8_va hi
    S_IMAD_I            R11, R2, 64, R8, CTRL_ALU(6)    ; b_row = bn_idx*64 + row_ld
    S_IMAD_WIDE_U32_R   R48, R11, R4, R48, CTRL_ALU(6)  ; X_q8_va + b_row * K
    S_IMAD_WIDE_U32_I   R48, R9, 16, R48, CTRL_ALU(6)   ; + chunk_ld * 16

    ; Warps 4..5: sx loader (X_sc_va + (bn_idx*64 + t_half) * n_k_blks * 4)
    S_MOV_C0            R50, 0x178, CTRL_ALU(1)         ; X_sc_va lo
    S_MOV_C0            R51, 0x17c, CTRL_ALU(1)         ; X_sc_va hi
    S_IMAD_I            R12, R2, 64, R6, CTRL_ALU(6)    ; b_sc = bn_idx*64 + t_half
    S_IMAD_R            R13, R12, R59, RZ, CTRL_ALU(6)  ; b_sc * n_k_blks
    S_IMAD_WIDE_U32_I   R50, R13, 4, R50, CTRL_ALU(6)   ; X_sc_va + b_sc * n_k_blks * 4

.gemm_init_ldsm:
    ; Warp coords (2x4 grid): warp = tid >> 5, warp_m = warp >> 2 (0..1), warp_n = warp & 3 (0..3)
    S_SHF_R_U32_I       R14, R0, 5, CTRL_ALU(6)         ; warp = 0..7
    S_SHF_R_U32_I       R15, R14, 2, CTRL_ALU(4)        ; warp_m = 0..1
    S_LOP3_I            R16, R14, 3, LOP3_AND, CTRL_ALU(6) ; warp_n = 0..3

    ; R54 = s_ldsm_a_off (for LDSM.16.M88.4 of A0; A1 is simply R54 + 0x200!):
    ;   r_a = lane & 15 (0..15), c_a = lane >> 4 (0..1)
    ;   c_swiz = c_a ^ ((r_a >> 2) & 1)
    ;   R54 = warp_m * 1024 + r_a * 32 + c_swiz * 16
    S_LOP3_I            R17, R3, 15, LOP3_AND, CTRL_ALU(4) ; r_a
    S_SHF_R_U32_I       R18, R3, 4, CTRL_ALU(6)            ; c_a
    S_SHF_R_U32_I       R19, R17, 2, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6) ; c_swiz
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)           ; c_swiz * 16
    S_IMAD_I            R19, R17, 32, R19, CTRL_ALU(6)     ; r_a*32 + c_swiz*16
    S_IMAD_I            R54, R15, 1024, R19, CTRL_ALU(6)   ; + warp_m * 1024

    ; R55 = s_ldsm_b_off (for LDSM.16.M88.2 of B0; B1 is simply R55 + 0x100!):
    ;   r_b = lane & 7 (0..7), c_b = (lane >> 3) & 1 (0..1)
    ;   c_swiz = c_b ^ ((r_b >> 2) & 1)
    ;   R55 = 0x0800 + warp_n * 512 + r_b * 32 + c_swiz * 16
    S_LOP3_I            R17, R3, 7, LOP3_AND, CTRL_ALU(4)  ; r_b
    S_SHF_R_U32_I       R18, R3, 3, CTRL_ALU(6)
    S_LOP3_I            R18, R18, 1, LOP3_AND, CTRL_ALU(6) ; c_b
    S_SHF_R_U32_I       R19, R17, 2, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 32, R19, CTRL_ALU(6)
    S_IMAD_I            R55, R16, 512, R19, CTRL_ALU(6)
    S_IADD3_I           R55, R55, 0x800, RZ, CTRL_ALU(6)

    ; R56 = s_sw_read_off = 0x1000 + (warp_m * 32 + (lane >> 2)) * 4
    ; R57 = s_sx_read_off = 0x1100 + (warp_n * 16 + (lane & 3) * 2) * 4
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(4)            ; groupID = lane >> 2 (0..7)
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)  ; tid_in_grp = lane & 3 (0..3)
    S_IMAD_I            R56, R15, 32, R17, CTRL_ALU(6)
    S_SHL_I             R56, R56, 2, CTRL_ALU(6)
    S_IADD3_I           R56, R56, 0x1000, RZ, CTRL_ALU(4)

    S_SHL_I             R18, R18, 1, CTRL_ALU(6)           ; tid_in_grp * 2
    S_IMAD_I            R57, R16, 16, R18, CTRL_ALU(6)
    S_SHL_I             R57, R57, 2, CTRL_ALU(6)
    S_IADD3_I           R57, R57, 0x1100, RZ, CTRL_ALU(4)

    S_MOV_I             R65, 1, CTRL_ALU(1)                ; const 1 for IMAD_WIDE ptr step
    S_MOV_I             R58, 0, CTRL_ALU(4)                ; k_iter = 0

    ; ========================================================================
    ; PROLOGUE: Load k = 0 into SMEM Stage 0 (0x0000..0x11FF), flip store ptrs
    ;           to Stage 1 (0x2000..0x31FF), single BAR.SYNC!
    ; ========================================================================
    S_LDG_E_128         R60, R48, 0, CTRL_WR(0, 1)         ; 16B A/B for k=0
    S_LDG_E_U16         R64, R50, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E             R64, R50, 0, CTRL_WR(1, 4), PRED_P3

    S_STS_128           R52, 0, R60, CTRL_RD_WAIT(5, 1, 2)
    S_F16_TO_F32_H0     R64, R64, CTRL_WAIT(2, 6), PRED_P2
    S_STS               R53, 0, R64, CTRL_RD_WAIT(5, 2, 2), PRED_P1

    ; Wait bar 0+1+5 (mask=35): advance global ptrs & flip store stage -> Stage 1 (0x2000)
    S_IMAD_WIDE_U32_I   R48, R65, 32, R48, CTRL_WAIT(35, 1)
    S_IMAD_WIDE_U32_I   R50, R65, 2,  R50, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R50, R65, 4,  R50, CTRL_ALU(1), PRED_P3
    S_LOP3_I            R52, R52, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R53, R53, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; MAIN 2-STAGE SOFTWARE-PIPELINED K-LOOP (BK = 32, 4x IMMA.16832.S8.S8!)
    ; Prefetches k+1 from GDDR6X into R60..R64 (bars 0,1) while LDSM + 4x IMMA
    ; + 48x FP32 scale-accumulate execute on current SMEM stage (bars 2..5)!
    ; Only 1 BAR.SYNC per K-step; 100% GDDR6X latency overlapped with compute!
    ; ========================================================================
.gemm_k_lp:
    S_IADD3_I           R58, R58, 1, RZ, CTRL_ALU(6)       ; next_k = k + 1
    S_ISETP_U32_R       CMP_LT, P4, R58, R59, CTRL_YLD(13) ; P4 = (next_k < n_k_blks) (CTA-uniform!)
    S_BRA               .gemm_no_pf, PRED_NP4, CTRL_ALU(5)

    ; Prefetch k+1 into R60..R63 (bar 0) & R64 (bar 1) while we compute k!
    S_LDG_E_128         R60, R48, 0, CTRL_WR(0, 1)
    S_LDG_E_U16         R64, R50, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E             R64, R50, 0, CTRL_WR(1, 2), PRED_P3

.gemm_no_pf:
    ; 1. Tensor Core LDSM (all 4 matrix tiles -> bars 2,3) + LDS (8 FP32 scales -> bars 4,5)!
    S_LDSM_16_M88_4     R0,  R54, 0x000, CTRL_WR(2, 1)     ; A0 (16x32 s8) -> R0..R3
    S_LDSM_16_M88_4     R4,  R54, 0x200, CTRL_WR(2, 1)     ; A1 (16x32 s8) -> R4..R7
    S_LDSM_16_M88_2     R8,  R55, 0x000, CTRL_WR(3, 1)     ; B0 (32x8  s8) -> R8..R9
    S_LDSM_16_M88_2     R10, R55, 0x100, CTRL_WR(3, 1)     ; B1 (32x8  s8) -> R10..R11

    S_LDS               R12, R56, 0,  CTRL_WR(4, 1)        ; sw00 (m0)
    S_LDS               R13, R56, 32, CTRL_WR(4, 1)        ; sw01 (m0 + 8)
    S_LDS               R14, R56, 64, CTRL_WR(4, 1)        ; sw10 (m0 + 16)
    S_LDS               R15, R56, 96, CTRL_WR(4, 1)        ; sw11 (m0 + 24)
    S_LDS               R16, R57, 0,  CTRL_WR(5, 1)        ; sx00 (n0)
    S_LDS               R17, R57, 4,  CTRL_WR(5, 1)        ; sx01 (n0 + 1)
    S_LDS               R18, R57, 32, CTRL_WR(5, 1)        ; sx10 (n0 + 8)
    S_LDS               R19, R57, 36, CTRL_WR(5, 2)        ; sx11 (n0 + 9)

    ; 2. Wait for all 4 LDSMs (bars 2+3 = mask 12), fire 3 fixed-latency (~24c) IMMAs!
    ;    Stall 9 + 9 + 9 = 27 cycles before reading R20..R23 (zero RAW hazard!)
    S_IMMA_16832_S8     R20, R0, R8,  RZ, CTRL_WAIT(12, 9) ; IMMA #0 (A0, B0) -> R20..R23
    S_IMMA_16832_S8     R24, R0, R10, RZ, CTRL_ALU(9)      ; IMMA #1 (A0, B1) -> R24..R27
    S_IMMA_16832_S8     R28, R4, R8,  RZ, CTRL_ALU(9)      ; IMMA #2 (A1, B0) -> R28..R31

    ; 3. Accumulate IMMA #0 (wait bars 4+5 = mask 48 for scales!) into R32..R35!
    ;    Tight 1,1,1,3 stalls give exact 6c RAW spacing for every register!
    S_I2F_S32           R20, R20, CTRL_WAIT(48, 1)
    S_I2F_S32           R21, R21, CTRL_ALU(1)
    S_I2F_S32           R22, R22, CTRL_ALU(1)
    S_I2F_S32           R23, R23, CTRL_ALU(3)
    S_FMUL_R            R20, R20, R16, CTRL_ALU(1)         ; d0 * sx00
    S_FMUL_R            R21, R21, R17, CTRL_ALU(1)         ; d1 * sx01
    S_FMUL_R            R22, R22, R16, CTRL_ALU(1)         ; d2 * sx00
    S_FMUL_R            R23, R23, R17, CTRL_ALU(3)         ; d3 * sx01
    S_FFMA_R            R32, R20, R12, R32, CTRL_ALU(1)    ; acc0 += (d0*sx00)*sw00
    S_FFMA_R            R33, R21, R12, R33, CTRL_ALU(1)    ; acc1 += (d1*sx01)*sw00
    S_FFMA_R            R34, R22, R13, R34, CTRL_ALU(1)    ; acc2 += (d2*sx00)*sw01
    S_FFMA_R            R35, R23, R13, R35, CTRL_ALU(1)    ; acc3 += (d3*sx01)*sw01

    ; Fire IMMA #3 (A1, B1) into R20..R23 while accumulating IMMA #1 & #2 (36c cover!)
    S_IMMA_16832_S8     R20, R4, R10, RZ, CTRL_ALU(4)

    ; 4. Accumulate IMMA #1 into R36..R39!
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(3)
    S_FMUL_R            R24, R24, R18, CTRL_ALU(1)         ; d0 * sx10
    S_FMUL_R            R25, R25, R19, CTRL_ALU(1)         ; d1 * sx11
    S_FMUL_R            R26, R26, R18, CTRL_ALU(1)         ; d2 * sx10
    S_FMUL_R            R27, R27, R19, CTRL_ALU(3)         ; d3 * sx11
    S_FFMA_R            R36, R24, R12, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R25, R12, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R26, R13, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R27, R13, R39, CTRL_ALU(1)

    ; 5. Accumulate IMMA #2 into R40..R43!
    S_I2F_S32           R28, R28, CTRL_ALU(1)
    S_I2F_S32           R29, R29, CTRL_ALU(1)
    S_I2F_S32           R30, R30, CTRL_ALU(1)
    S_I2F_S32           R31, R31, CTRL_ALU(3)
    S_FMUL_R            R28, R28, R16, CTRL_ALU(1)         ; d0 * sx00
    S_FMUL_R            R29, R29, R17, CTRL_ALU(1)         ; d1 * sx01
    S_FMUL_R            R30, R30, R16, CTRL_ALU(1)         ; d2 * sx00
    S_FMUL_R            R31, R31, R17, CTRL_ALU(3)         ; d3 * sx01
    S_FFMA_R            R40, R28, R14, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R29, R14, R41, CTRL_ALU(1)
    S_FFMA_R            R42, R30, R15, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R31, R15, R43, CTRL_ALU(1)

    ; 6. Accumulate IMMA #3 (now 36c old!) into R44..R47!
    S_I2F_S32           R20, R20, CTRL_ALU(1)
    S_I2F_S32           R21, R21, CTRL_ALU(1)
    S_I2F_S32           R22, R22, CTRL_ALU(1)
    S_I2F_S32           R23, R23, CTRL_ALU(3)
    S_FMUL_R            R20, R20, R18, CTRL_ALU(1)         ; d0 * sx10
    S_FMUL_R            R21, R21, R19, CTRL_ALU(1)         ; d1 * sx11
    S_FMUL_R            R22, R22, R18, CTRL_ALU(1)         ; d2 * sx10
    S_FMUL_R            R23, R23, R19, CTRL_ALU(3)         ; d3 * sx11
    S_FFMA_R            R44, R20, R14, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R21, R14, R45, CTRL_ALU(1)
    S_FFMA_R            R46, R22, R15, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R23, R15, R47, CTRL_ALU(2)

    ; 7. If final K-tile (!P4), exit to epilogue barrier!
    S_BRA               .gemm_k_done, PRED_NP4, CTRL_ALU(5)

    ; Store prefetched k+1 into write stage (R52, R53), advance ptrs, swap stage, 1 BAR.SYNC!
    S_STS_128           R52, 0, R60, CTRL_RD_WAIT(5, 1, 2)
    S_F16_TO_F32_H0     R64, R64, CTRL_WAIT(2, 6), PRED_P2
    S_STS               R53, 0, R64, CTRL_RD_WAIT(5, 2, 2), PRED_P1

    S_IMAD_WIDE_U32_I   R48, R65, 32, R48, CTRL_WAIT(35, 1) ; wait bars 0+1+5 (zero WAR!)
    S_IMAD_WIDE_U32_I   R50, R65, 2,  R50, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R50, R65, 4,  R50, CTRL_ALU(1), PRED_P3

    ; Flip bit 13 (0x2000) on all 6 SMEM offsets to swap read <-> write stages!
    S_LOP3_I            R52, R52, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R53, R53, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R54, R54, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R55, R55, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R56, R56, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R57, R57, 0x2000, LOP3_XOR, CTRL_ALU(6)

    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .gemm_k_lp, PRED_PT, CTRL_ALU(5)

.gemm_k_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; EPILOGUE: Bank-conflict-free SMEM transpose (64 tokens x 68 floats, 272B)
    ;           -> 100% coalesced global write Y[b, m] (+ optional add_res!)
    ; ========================================================================
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 4)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(2, 4)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)

    ; Compute ep_base = (warp_n*16 + tid_in_grp*2) * 272 + (warp_m*32 + groupID) * 4 -> R10
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)         ; warp (wait bar 0+3)
    S_SHF_R_U32_I       R5, R4, 2, CTRL_ALU(4)             ; warp_m
    S_LOP3_I            R6, R4, 3, LOP3_AND, CTRL_ALU(4)   ; warp_n
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(4)             ; groupID
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)   ; tid_in_grp
    S_IMAD_I            R9, R5, 32, R7, CTRL_ALU(4)        ; m0 = warp_m*32 + groupID
    S_SHL_I             R8, R8, 1, CTRL_ALU(6)             ; tid_in_grp * 2
    S_IMAD_I            R10, R6, 16, R8, CTRL_ALU(6)       ; b0 = warp_n*16 + tid_in_grp*2
    S_SHL_I             R9, R9, 2, CTRL_ALU(6)             ; m0 * 4
    S_IMAD_I            R10, R10, 272, R9, CTRL_ALU(6)     ; ep_base = b0*272 + m0*4

    ; 16 back-to-back bank-conflict-free STS to smem_ep!
    S_STS               R10, 0,    R32, CTRL_ALU(1)        ; (m0,    b0)
    S_STS               R10, 272,  R33, CTRL_ALU(1)        ; (m0,    b0+1)
    S_STS               R10, 32,   R34, CTRL_ALU(1)        ; (m0+8,  b0)
    S_STS               R10, 304,  R35, CTRL_ALU(1)        ; (m0+8,  b0+1)
    S_STS               R10, 2176, R36, CTRL_ALU(1)        ; (m0,    b0+8)
    S_STS               R10, 2448, R37, CTRL_ALU(1)        ; (m0,    b0+9)
    S_STS               R10, 2208, R38, CTRL_ALU(1)        ; (m0+8,  b0+8)
    S_STS               R10, 2480, R39, CTRL_ALU(1)        ; (m0+8,  b0+9)
    S_STS               R10, 64,   R40, CTRL_ALU(1)        ; (m0+16, b0)
    S_STS               R10, 336,  R41, CTRL_ALU(1)        ; (m0+16, b0+1)
    S_STS               R10, 96,   R42, CTRL_ALU(1)        ; (m0+24, b0)
    S_STS               R10, 368,  R43, CTRL_ALU(1)        ; (m0+24, b0+1)
    S_STS               R10, 2240, R44, CTRL_ALU(1)        ; (m0+16, b0+8)
    S_STS               R10, 2512, R45, CTRL_ALU(1)        ; (m0+16, b0+9)
    S_STS               R10, 2272, R46, CTRL_ALU(1)        ; (m0+24, b0+8)
    S_STS               R10, 2544, R47, CTRL_ALU(6)        ; (m0+24, b0+9)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Load Y_va, state_va -> batch_B, M, add_res
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)            ; Y_va lo
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)            ; Y_va hi
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)            ; state_va lo
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)            ; state_va hi
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)            ; M
    S_MOV_C0            R17, 0x194, CTRL_ALU(4)            ; add_res
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 4)        ; batch_B

    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(4)    ; P5 = (add_res != 0)
    ; Coalesced write layout: m_loc = tid & 63, b_loc = tid >> 6 (step +4 up to 63!)
    S_LOP3_I            R19, R0, 63, LOP3_AND, CTRL_ALU(4) ; m_loc = 0..63
    S_SHF_R_U32_I       R20, R0, 6, CTRL_ALU(6)            ; b_loc = 0..3
    ; Wait bar 1+2 (mask=6): m_glob = ctaid_x*64 + m_loc, b_cta_base = ctaid_y*64
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)  ; m_glob
    S_SHL_I             R22, R2, 6, CTRL_ALU(6)            ; b_cta_base

    ; Advance Y_va by m_glob * 4 once -> R12:R13 = &Y[0, m_glob]
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(6)
    ; s_ep_off = b_loc * 272 + m_loc * 4 -> R23 (step +1088 per iter!)
    S_SHL_I             R24, R19, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 272, R24, CTRL_ALU(6)
    ; Wait bar 4 (mask=16, batch_B in R18)
    S_MOV_I             R25, 0, CTRL_WAIT(16, 4)           ; iter = 0..15 (16 iters x 4 = 64 tokens)
.gemm_ep_lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)     ; b_glob = b_cta_base + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13) ; P0 = (b_glob < B)
    S_BRA               .gemm_ep_done, PRED_NP0, CTRL_ALU(5)

    S_LDS               R27, R23, 0, CTRL_WR_WAIT(0, 4, 4) ; wait prev STG rd bar 2 before overwriting R27/R28!
    ; g_out_ptr (R28:R29) = &Y[b_glob, m_glob] = (R12:R13) + (b_glob * M) * 4
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)     ; b_glob * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)
    S_BRA               .gemm_ep_store, PRED_NP5, CTRL_ALU(5)

    S_LDG_E             R31, R28, 0, CTRL_WR(1, 4)         ; residual
    S_FADD_R            R27, R27, R31, CTRL_WAIT(3, 6)     ; val += residual
    S_STG_E             R28, 0, R27, CTRL_RD(2, 4)
    S_BRA               .gemm_ep_next, PRED_PT, CTRL_ALU(5)

.gemm_ep_store:
    S_STG_E             R28, 0, R27, CTRL_RD_WAIT(2, 1, 4)

.gemm_ep_next:
    S_IADD3_I           R20, R20, 4, RZ, CTRL_ALU(4)
    S_IADD3_I           R23, R23, 1088, RZ, CTRL_ALU(4)    ; 4 * 272
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 16, CTRL_YLD(13)
    S_BRA               .gemm_ep_lp, PRED_P1, CTRL_ALU(5)

.gemm_ep_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 5A2: k_gemm_imma_64x128_q8_0 (HIGH-THROUGHPUT 64x128x64 IMMA!)
; Tile: BM = 64, BN = 128, BK = 64 (2 native Q8_0 blocks per BAR.SYNC!)
; CTA:  256 threads = 8 warps = 2x4 warp grid (each warp: 32x32 = 32 FP32 accs)
; Grid: grid_x = B_pad / 128 (fastest -> 100% L2 reuse on W!), grid_y = M / 64
; Regs: 128, SMEM: 0x7800 (30 KB -> 2 CTAs/SM = 16 warps/SM @ 64KB carveout!)
;   Stage 0: 0x0000..0x0FFF smem_A[64,64B] XOR-swizzled
;            0x1000..0x2FFF smem_B[128,64B] XOR-swizzled
;            0x3000..0x31FF smem_sw[2 x 64] f32
;            0x3200..0x35FF smem_sx[2 x 128] f32
;   Stage 1: Stage 0 ^ 0x4000 (0x4000..0x75FF)
;   Epilogue: 2-pass 16 KB XOR-swizzled SMEM transpose -> 128-bit STG.E.128!
;   Zero I2FP (Magic-Float IADD3 + FADD), 2x coalesced scale LDG/LDS.64,
;   overlapped k1 LDSMs, identical cbuf0 ABI to k_gemm_imma_q8_0 (requires K%64==0).
; ============================================================================
; Hybrid 8-way interleaved IMMA accumulator for 2 consecutive 16x8 tiles:
;   Tile A (%1, %2) uses Magic-Float (IADD3+FADD on INT+FP32 pipes)
;   Tile B (%3, %4) uses I2FP.F32.S32 (on independent XU pipe -> 284 TFLOP/s!)
;   Every single instruction has stall=1 (ZERO bubbles, 8c RAW spacing > 6c)!
;   Params: accA, intA, sxA0, sxA1, accB, intB, sxB0, sxB1, sw0, sw1
%macro EMIT_IMMA64x128_ACC8 10
    S_IADD3_R           (%2 + 0), (%2 + 0), R116, RZ, CTRL_ALU(1)
    S_IADD3_R           (%2 + 1), (%2 + 1), R116, RZ, CTRL_ALU(1)
    S_IADD3_R           (%2 + 2), (%2 + 2), R116, RZ, CTRL_ALU(1)
    S_IADD3_R           (%2 + 3), (%2 + 3), R116, RZ, CTRL_ALU(1)
    S_I2F_S32           (%6 + 0), (%6 + 0), CTRL_ALU(1)
    S_I2F_S32           (%6 + 1), (%6 + 1), CTRL_ALU(1)
    S_I2F_S32           (%6 + 2), (%6 + 2), CTRL_ALU(1)
    S_I2F_S32           (%6 + 3), (%6 + 3), CTRL_ALU(1)
    S_FADD_R            (%2 + 0), (%2 + 0), R117, CTRL_ALU(1)
    S_FADD_R            (%2 + 1), (%2 + 1), R117, CTRL_ALU(1)
    S_FADD_R            (%2 + 2), (%2 + 2), R117, CTRL_ALU(1)
    S_FADD_R            (%2 + 3), (%2 + 3), R117, CTRL_ALU(1)
    S_FMUL_R            (%6 + 0), (%6 + 0), %7, CTRL_ALU(1)
    S_FMUL_R            (%6 + 1), (%6 + 1), %8, CTRL_ALU(1)
    S_FMUL_R            (%6 + 2), (%6 + 2), %7, CTRL_ALU(1)
    S_FMUL_R            (%6 + 3), (%6 + 3), %8, CTRL_ALU(1)
    S_FMUL_R            (%2 + 0), (%2 + 0), %3, CTRL_ALU(1)
    S_FMUL_R            (%2 + 1), (%2 + 1), %4, CTRL_ALU(1)
    S_FMUL_R            (%2 + 2), (%2 + 2), %3, CTRL_ALU(1)
    S_FMUL_R            (%2 + 3), (%2 + 3), %4, CTRL_ALU(1)
    S_FFMA_R            (%5 + 0), (%6 + 0), %9,  (%5 + 0), CTRL_ALU(1)
    S_FFMA_R            (%5 + 1), (%6 + 1), %9,  (%5 + 1), CTRL_ALU(1)
    S_FFMA_R            (%5 + 2), (%6 + 2), %10, (%5 + 2), CTRL_ALU(1)
    S_FFMA_R            (%5 + 3), (%6 + 3), %10, (%5 + 3), CTRL_ALU(1)
    S_FFMA_R            (%1 + 0), (%2 + 0), %9,  (%1 + 0), CTRL_ALU(1)
    S_FFMA_R            (%1 + 1), (%2 + 1), %9,  (%1 + 1), CTRL_ALU(1)
    S_FFMA_R            (%1 + 2), (%2 + 2), %10, (%1 + 2), CTRL_ALU(1)
    S_FFMA_R            (%1 + 3), (%2 + 3), %10, (%1 + 3), CTRL_ALU(1)
%endmacro

%macro EMIT_IMMA64x128_EP_STS 0
    S_STS               R48, 0,    R64, CTRL_ALU(1)
    S_STS               R48, 256,  R65, CTRL_ALU(1)
    S_STS               R49, 0,    R66, CTRL_ALU(1)
    S_STS               R49, 256,  R67, CTRL_ALU(1)
    S_STS               R48, 2048, R68, CTRL_ALU(1)
    S_STS               R48, 2304, R69, CTRL_ALU(1)
    S_STS               R49, 2048, R70, CTRL_ALU(1)
    S_STS               R49, 2304, R71, CTRL_ALU(1)
    S_STS               R48, 4096, R72, CTRL_ALU(1)
    S_STS               R48, 4352, R73, CTRL_ALU(1)
    S_STS               R49, 4096, R74, CTRL_ALU(1)
    S_STS               R49, 4352, R75, CTRL_ALU(1)
    S_STS               R48, 6144, R76, CTRL_ALU(1)
    S_STS               R48, 6400, R77, CTRL_ALU(1)
    S_STS               R49, 6144, R78, CTRL_ALU(1)
    S_STS               R49, 6400, R79, CTRL_ALU(1)
    S_STS               R50, 0,    R80, CTRL_ALU(1)
    S_STS               R50, 256,  R81, CTRL_ALU(1)
    S_STS               R51, 0,    R82, CTRL_ALU(1)
    S_STS               R51, 256,  R83, CTRL_ALU(1)
    S_STS               R50, 2048, R84, CTRL_ALU(1)
    S_STS               R50, 2304, R85, CTRL_ALU(1)
    S_STS               R51, 2048, R86, CTRL_ALU(1)
    S_STS               R51, 2304, R87, CTRL_ALU(1)
    S_STS               R50, 4096, R88, CTRL_ALU(1)
    S_STS               R50, 4352, R89, CTRL_ALU(1)
    S_STS               R51, 4096, R90, CTRL_ALU(1)
    S_STS               R51, 4352, R91, CTRL_ALU(1)
    S_STS               R50, 6144, R92, CTRL_ALU(1)
    S_STS               R50, 6400, R93, CTRL_ALU(1)
    S_STS               R51, 6144, R94, CTRL_ALU(1)
    S_STS               R51, 6400, R95, CTRL_ALU(6)
%endmacro

%macro EMIT_IMMA64x128_EP_BLAST 2
    ; Blasts 64x64 floats from smem_ep[0..0x3FFF] -> Y[b_base + %2 .. +63, m_glob]
    ; 256 threads: 16 threads/row x 16 rows/iter x 4 iters = 64 rows, 128-bit STG.E.128!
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
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[b_glob, m_glob]
    S_BRA               .%1_st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R36, R28, 0, CTRL_WR(1, 4)
    S_FADD_R            R32, R32, R36, CTRL_WAIT(3, 1)
    S_FADD_R            R33, R33, R37, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(1)
    S_FADD_R            R35, R35, R39, CTRL_ALU(4)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4)
    S_BRA               .%1_nx, PRED_PT, CTRL_ALU(5)
.%1_st:
    S_STG_E_128         R28, 0, R32, CTRL_RD_WAIT(2, 1, 4)
.%1_nx:
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 4, CTRL_YLD(13)
    S_BRA               .%1_lp, PRED_P1, CTRL_ALU(5)
.%1_done:
%endmacro

; Split-K variant: stores the 64 rows of partials to P[split][b_glob][m_glob]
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

; SM120 split-K (k_gemm_imma_64x128_sk_q8_0): the same tile, but CTA z of a grid
; of depth 2 (QMD CTA_RASTER_DEPTH) takes BK=64 steps
; [z * c0[0x198], (z + 1) * c0[0x198]) and stores its partial 64x128 tile to
; P[z][b][m] (c0[0x1a0], row stride M, split stride MAX_PREFILL_CHUNK rows).
; It then counts itself on the tile's u32 at c0[0x1a8] (ATOMG.INC with limit
; c0[0x19c] = splits - 1 = 1 wraps it back to 0). The last CTA of the tile adds
; P[0] + P[1] from L2, plus Y when add_res, and writes Y, so the result does
; not depend on which CTA comes last.
%macro EMIT_GEMM_IMMA_64x128 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = 0..255
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)       ; bm_idx = ctaid.y (slow -> L2 W reuse!)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(2, 1)       ; bn_idx = ctaid.x (fast)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)        ; lane = 0..31
%if %1
    S_S2R               R60, SR_CTAID_Z, CTRL_WR(4, 1)      ; split (R60 persists to the epilogue)
%endif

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
%if %1
    S_MOV_C0            R114, 0x198, CTRL_ALU(1)            ; n_iters = BK=64 steps per split
%else
    S_SHF_R_U32_I       R114, R4, 6, CTRL_ALU(1)            ; n_iters = K >> 6
%endif
    S_SHF_R_U32_I       R6,   R4, 5, CTRL_ALU(4)            ; n_k_blks = K >> 5
%if %1
    S_IMAD_R            R62, R60, R114, RZ, CTRL_WAIT(16, 6) ; k_start = split * n_iters (wait bar 4)
%endif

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
%if %1
    ; A, B0 and B1 start at k_start * 64 bytes
    S_IMAD_WIDE_U32_I   R96,  R62, 64, R96,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R98,  R62, 64, R98,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R100, R62, 64, R100, CTRL_ALU(2)
%endif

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
%if %1
    S_IMAD_WIDE_U32_I   R102, R62, 4, R102, CTRL_ALU(2)     ; two FP16 scales per BK=64 step
%endif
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
%if %1
    S_IMAD_WIDE_U32_I   R102, R62, 8, R102, CTRL_ALU(2)     ; two FP32 scales per BK=64 step
%endif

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
.g64x128_k_lp:
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R113, R114, CTRL_YLD(13)
    S_BRA               .g64x128_no_pf, PRED_NP4, CTRL_ALU(5)

    ; Prefetch next BK=64 into R32..R45 (bars 0,1) while computing 16 IMMAs!
    S_LDG_E_128         R32, R96,  0, CTRL_WR(0, 1)
    S_LDG_E_128         R36, R98,  0, CTRL_WR(0, 1)
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
    S_LDG_E             R44, R102, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_64          R44, R102, 0, CTRL_WR(1, 2), PRED_P3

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
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 1)         ; batch_B (bar 4)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(2)     ; P5 = (add_res != 0)

    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(6)  ; m4_idx (0..15)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4..60)
    S_IMAD_I            R21, R1, 64, R19, CTRL_WAIT(6, 6)   ; m_glob (wait bar 1+2)
    S_SHL_I             R22, R2, 7, CTRL_ALU(6)             ; b_base = bn_idx * 128
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_WAIT(16, 6)  ; &Y[0, m_glob] (wait bar 4 = B!)
%if %1
    ; R40:R41 = &P[0][0][m_glob], R43 = split * MAX_PREFILL_CHUNK * M (row offset of P[split])
    S_MOV_C0            R40, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R41, 0x1a4, CTRL_ALU(1)
    S_SHL_I             R43, R60, 9, CTRL_ALU(6)
    S_IMAD_R            R43, R43, R16, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R21, 4, R40, CTRL_ALU(6)
%endif

    ; --- PASS 0: warp_n in {0, 1} -> b_base + 0..63 ---
    S_BRA               .g64x128_p0_sync, PRED_NP4, CTRL_ALU(5)
    EMIT_IMMA64x128_EP_STS
.g64x128_p0_sync:
    S_BAR_SYNC          CTRL_ALU(6)
%if %1
    EMIT_IMMA64x128_EP_BLAST_SK g64x128_p0
%else
    EMIT_IMMA64x128_EP_BLAST g64x128_p0, 0
%endif
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- PASS 1: warp_n in {2, 3} -> b_base + 64..127 ---
    S_IADD3_I           R22, R22, 64, RZ, CTRL_ALU(4)       ; b_half_base = bn_idx*128 + 64
    S_BRA               .g64x128_p1_sync, PRED_P4, CTRL_ALU(5)
    EMIT_IMMA64x128_EP_STS
.g64x128_p1_sync:
    S_BAR_SYNC          CTRL_ALU(6)
%if %1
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

    ; Last CTA: Y[b, m] = P[0][b][m] + P[1][b][m] (+ Y when add_res), the
    ; partials read from L2. 16 threads per row x 4 floats; each thread takes
    ; rows b_loc + 16k (k = 0..3) in one batch with every load in flight, then
    ; the next 64 rows. Row k > 0 is guarded by P1..P3 (rows left > 16k); the
    ; epilogue STS still read R48..R51 and R64..R95, so this stays off them.
    S_SHL_I             R42, R16, 11, CTRL_ALU(1)           ; split stride = 512 * M * 4 bytes
    S_SHL_I             R24, R16, 6, CTRL_ALU(1)            ; 16 rows = 16 * M * 4 bytes
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(1)             ; b_loc = 0..15
    S_SHL_I             R22, R2, 7, CTRL_ALU(6)             ; b_base = bn_idx * 128
%assign _sk_it 0
%rep 2
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)      ; b_0
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_ALU(1)   ; b_0 < batch_B
    S_ISUB_R            R23, R18, R26, CTRL_ALU(5)          ; rows left from b_0
    S_ISETP_U32_I       CMP_GE, P1, R23, 17, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P2, R23, 33, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P3, R23, 49, CTRL_YLD(13)
    S_BRA               .g64x128_sk_done, PRED_NP0, CTRL_ALU(5)
    ; Wait the previous batch's STGs (rd bar 2) before their registers are rewritten.
    S_IMAD_R            R27, R26, R16, RZ, CTRL_WAIT(4, 6)  ; b_0 * M
    S_IMAD_WIDE_U32_I   R44, R27, 4, R40, CTRL_ALU(1)       ; &P[0][b_0][m_glob]
    S_IMAD_WIDE_U32_I   R4,  R27, 4, R12, CTRL_ALU(5)       ; &Y[b_0, m_glob]
    S_IMAD_WIDE_U32_I   R56, R42, 1, R44, CTRL_ALU(1)       ; &P[1][b_0]
    S_IMAD_WIDE_U32_I   R46, R24, 1, R44, CTRL_ALU(1)       ; &P[0][b_1]
    S_IMAD_WIDE_U32_I   R6,  R24, 1, R4,  CTRL_ALU(4)       ; &Y[b_1]
    S_LDG_E_128_STRONG_GPU R96,  R44, 0, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU R112, R56, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R0,  R4, 0, CTRL_WR(1, 1)
    S_IMAD_WIDE_U32_I   R58, R42, 1, R46, CTRL_ALU(1)       ; &P[1][b_1]
    S_IMAD_WIDE_U32_I   R52, R24, 1, R46, CTRL_ALU(1)       ; &P[0][b_2]
    S_IMAD_WIDE_U32_I   R8,  R24, 1, R6,  CTRL_ALU(4)       ; &Y[b_2]
    S_LDG_E_128_STRONG_GPU R100, R46, 0, CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128_STRONG_GPU R116, R58, 0, CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128         R28, R6, 0, CTRL_WR(1, 1), PRED_P1
    S_IMAD_WIDE_U32_I   R60, R42, 1, R52, CTRL_ALU(1)       ; &P[1][b_2]
    S_IMAD_WIDE_U32_I   R54, R24, 1, R52, CTRL_ALU(1)       ; &P[0][b_3]
    S_IMAD_WIDE_U32_I   R10, R24, 1, R8,  CTRL_ALU(4)       ; &Y[b_3]
    S_LDG_E_128_STRONG_GPU R104, R52, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128_STRONG_GPU R120, R60, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128         R32, R8, 0, CTRL_WR(1, 1), PRED_P2
    S_IMAD_WIDE_U32_I   R62, R42, 1, R54, CTRL_ALU(5)       ; &P[1][b_3]
    S_LDG_E_128_STRONG_GPU R108, R54, 0, CTRL_WR(1, 1), PRED_P3
    S_LDG_E_128_STRONG_GPU R124, R62, 0, CTRL_WR(1, 1), PRED_P3
    S_LDG_E_128         R36, R10, 0, CTRL_WR(1, 2), PRED_P3
    ; p0 + p1, then + Y, per element in that order.
%assign _sk_k 0
%rep 4
    S_FADD_R            (R96 + 4*_sk_k), (R96 + 4*_sk_k), (R112 + 4*_sk_k), CTRL_WAIT(2, 1)
    S_FADD_R            (R97 + 4*_sk_k), (R97 + 4*_sk_k), (R113 + 4*_sk_k), CTRL_ALU(1)
    S_FADD_R            (R98 + 4*_sk_k), (R98 + 4*_sk_k), (R114 + 4*_sk_k), CTRL_ALU(1)
    S_FADD_R            (R99 + 4*_sk_k), (R99 + 4*_sk_k), (R115 + 4*_sk_k), CTRL_ALU(1)
%assign _sk_k _sk_k + 1
%endrep
%assign _sk_k 0
%rep 4
%if _sk_k == 0
%define _SK_Y R0
%else
%define _SK_Y (R24 + 4*_sk_k)
%endif
    S_FADD_R            (R96 + 4*_sk_k), (R96 + 4*_sk_k), (_SK_Y + 0), CTRL_ALU(1), PRED_P5
    S_FADD_R            (R97 + 4*_sk_k), (R97 + 4*_sk_k), (_SK_Y + 1), CTRL_ALU(1), PRED_P5
    S_FADD_R            (R98 + 4*_sk_k), (R98 + 4*_sk_k), (_SK_Y + 2), CTRL_ALU(1), PRED_P5
    S_FADD_R            (R99 + 4*_sk_k), (R99 + 4*_sk_k), (_SK_Y + 3), CTRL_ALU(1), PRED_P5
%assign _sk_k _sk_k + 1
%endrep
    S_NOP               CTRL_ALU(4)
    S_STG_E_128         R4,  0, R96,  CTRL_RD(2, 1)
    S_STG_E_128         R6,  0, R100, CTRL_RD(2, 1), PRED_P1
    S_STG_E_128         R8,  0, R104, CTRL_RD(2, 1), PRED_P2
    S_STG_E_128         R10, 0, R108, CTRL_RD(2, 2), PRED_P3
%if _sk_it == 0
    S_IADD3_I           R20, R20, 64, RZ, CTRL_ALU(6)       ; next 64 rows (read by the next IADD3)
%endif
%assign _sk_it _sk_it + 1
%endrep
.g64x128_sk_done:
%else
    EMIT_IMMA64x128_EP_BLAST g64x128_p1, 64
%endif

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

align 256
k_gemm_imma_64x128_q8_0:
    EMIT_GEMM_IMMA_64x128 0

%ifdef SASS_SM120
align 256
k_gemm_imma_64x128_sk_q8_0:
    EMIT_GEMM_IMMA_64x128 1
%endif

; ============================================================================
; PREFILL KERNEL 5B: k_gemm_imma_16x16_sk4_q8_0 (IN-CTA SPLIT-K=4 TENSOR GEMM!)
; 2-Stage Software-Pipelined Tensor Core GEMM (BM=16, BN=16, Split-K=4 across
; 4 warps = 128 threads/CTA -> 4x weight MLP, 4x fewer K-iters, 100% coalesced,
; zero wasted A-predication, zero wasted B-padding at pp32/pp128!).
;
; Designed for short/medium B (pp32: all 4 GEMMs; pp128..192: O & Down):
;   - O-proj (K=2048): 16 K-iters, 128 CTAs @ pp32 (100% of 82 SMs!), 512 @ pp128!
;   - Down   (K=3072): 24 K-iters, 128 CTAs @ pp32, 512 @ pp128 (W fits in 6MB L2!)
;   - QKV/GU (K=1024):  8 K-iters, 512/768 CTAs @ pp32!
;
; SMEM (9216B = 0x2400 -> 6 CTAs/SM @ 64KB SMEM!):
;   Data  (XOR 0x1000 flip): 0x0000..0x0FFF (Stage 0) | 0x1000..0x1FFF (Stage 1)
;     Per warp w (0..3) at w*1024: +0x000..0x1FF smem_A (16x32B XOR-swizzled)
;                                  +0x200..0x3FF smem_B (16x32B XOR-swizzled)
;   Scale (XOR 0x0200 flip): 0x2000..0x21FF (Stage 0) | 0x2200..0x23FF (Stage 1)
;     Per warp w (0..3) at 0x2000+w*128: +0x00..0x3F smem_sw[16] f32
;                                        +0x40..0x7F smem_sx[16] f32
;   Epilogue reuses 0x0000..0x10FF as smem_ep[4 warps x 16 tokens x 17 floats]
;   (68B token stride, 1088B warp stride) -> 2 unrolled outputs/thread, zero loop!
;
;   grid_x = M / 16, grid_y = ceil(B / 16), block_x = 128, regs = 64, shmem = 0x2400
;   Requires K multiple of 128 (true for dim=1024, q_dim=2048, hidden_dim=3072).
;   Same cbuf0 layout as k_gemm_imma_q8_0!
; ============================================================================
align 256
k_gemm_imma_16x16_sk4_q8_0:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)         ; tid = 0..127
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)       ; bm_idx = ctaid.x
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 4)       ; bn_idx = ctaid.y
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)        ; lane = 0..31

    ; Zero 8 FP32 accumulators (R32..R39) while S2R completes
    S_MOV_I             R32, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R33, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R34, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R35, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(1)

    ; Load K (R4), W_row_stride (R5), n_k_blks = K>>5 (R14), n_iters = K>>7 (R30)
    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)              ; K
    S_MOV_C0            R5, 0x190, CTRL_ALU(6)              ; W_row_stride
    S_SHF_R_U32_I       R14, R4, 5, CTRL_ALU(6)             ; n_k_blks = K / 32
    S_SHF_R_U32_I       R30, R14, 2, CTRL_ALU(4)            ; n_iters  = K / 128

    ; Wait bar 0+1+2+3 (mask=15): w = tid >> 5 (0..3), P2=(lane<16), P3=(lane>=16)
    S_SHF_R_U32_I       R6, R0, 5, CTRL_WAIT(15, 6)         ; w = 0..3 (Split-K slice!)
    S_ISETP_U32_I       CMP_LT, P2, R3, 16, CTRL_YLD(13)    ; P2: lanes 0..15 load sw
    S_ISETP_U32_I       CMP_GE, P3, R3, 16, CTRL_YLD(13)    ; P3: lanes 16..31 load sx

    ; Per-warp cooperative load coords (ALL 32 lanes load A & B, zero predication!):
    ;   row = lane >> 1 (0..15), chunk = lane & 1 (0..1)
    S_SHF_R_U32_I       R8, R3, 1, CTRL_ALU(6)              ; row = 0..15
    S_LOP3_I            R9, R3, 1, LOP3_AND, CTRL_ALU(6)    ; chunk = 0..1
    S_SHL_I             R7, R6, 10, CTRL_ALU(6)             ; w_data_base = w * 1024

    ; Swizzled SMEM store offsets:
    ;   R23 = w*1024 + row*32 + (chunk ^ ((row>>2)&1))*16
    ;   R22 = R23 + 0x200
    S_SHF_R_U32_I       R10, R8, 2, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R10, R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R10, R10, 4, CTRL_ALU(6)
    S_IMAD_I            R10, R8, 32, R10, CTRL_ALU(6)
    S_IADD3_R           R23, R7, R10, RZ, CTRL_ALU(6)       ; s_store_a_off
    S_IADD3_I           R22, R23, 0x200, RZ, CTRL_ALU(4)    ; s_store_b_off

    ; K byte offset for warp w + chunk: R12 = w*32 + chunk*16
    S_SHL_I             R12, R6, 5, CTRL_ALU(6)
    S_IMAD_I            R12, R9, 16, R12, CTRL_ALU(6)

    ; Global B pointer R48:R49 = X_q8_va + (bn_idx*16 + row)*K + w*32 + chunk*16
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(6)
    S_IMAD_I            R11, R2, 16, R8, CTRL_ALU(6)        ; b_row
    S_IMAD_WIDE_U32_R   R48, R11, R4, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R12, 1, R48, CTRL_ALU(6)

    ; Global A pointer R50:R51 = W_va + (bm_idx*16 + row)*W_row_stride + w*32 + chunk*16
    S_MOV_C0            R50, 0x168, CTRL_ALU(1)
    S_MOV_C0            R51, 0x16c, CTRL_ALU(6)
    S_IMAD_I            R11, R1, 16, R8, CTRL_ALU(6)        ; m_row
    S_IMAD_WIDE_U32_R   R50, R11, R5, R50, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R12, 1, R50, CTRL_ALU(6)

    ; Global Scale pointer R52:R53 (lanes 0..15 -> sw, lanes 16..31 -> sx; branchless!)
    ;   sw_ptr = W_va + (bm_idx*16 + lane)*W_row_stride + K + w*2
    S_MOV_C0            R52, 0x168, CTRL_ALU(1)
    S_MOV_C0            R53, 0x16c, CTRL_ALU(6)
    S_IMAD_I            R11, R1, 16, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R52, R11, R5, R52, CTRL_ALU(6)
    S_IMAD_I            R12, R6, 2, R4, CTRL_ALU(6)         ; K + w*2
    S_IMAD_WIDE_U32_I   R52, R12, 1, R52, CTRL_ALU(6)

    ;   sx_ptr (R16:R17) = X_sc_va + ((bn_idx*16 + (lane - 16))*n_k_blks + w)*4
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(6)
    S_IADD3_I           R11, R3, -16, RZ, CTRL_ALU(6)       ; lane - 16
    S_IMAD_I            R11, R2, 16, R11, CTRL_ALU(6)       ; bn_idx*16 + (lane-16)
    S_IMAD_R            R11, R11, R14, R6, CTRL_ALU(6)      ; * n_k_blks + w
    S_IMAD_WIDE_U32_I   R16, R11, 4, R16, CTRL_ALU(6)
    S_MOV_R             R52, R16, CTRL_ALU(1), PRED_P3
    S_MOV_R             R53, R17, CTRL_ALU(6), PRED_P3

    ; Scale SMEM base: R13 = 0x2000 + w*128, R24 = R13 + lane*4
    S_SHL_I             R13, R6, 7, CTRL_ALU(6)
    S_IADD3_I           R13, R13, 0x2000, RZ, CTRL_ALU(6)
    S_IMAD_I            R24, R3, 4, R13, CTRL_ALU(4)        ; s_store_sc_off (both sw & sx!)

    ; R25 = s_ldsm_a_off = w*1024 + r_a*32 + ((lane>>4) ^ ((r_a>>2)&1))*16
    S_LOP3_I            R15, R3, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R16, R3, 4, CTRL_ALU(6)
    S_SHF_R_U32_I       R17, R15, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 32, R17, CTRL_ALU(6)
    S_IADD3_R           R25, R7, R17, RZ, CTRL_ALU(4)

    ; R26 = s_ldsm_b_off = w*1024 + 0x200 + r_b*32 + (((lane>>3)&1) ^ ((r_b>>2)&1))*16
    S_LOP3_I            R15, R3, 7, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R16, R3, 3, CTRL_ALU(6)
    S_LOP3_I            R16, R16, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R17, R15, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 32, R17, CTRL_ALU(6)
    S_IADD3_R           R26, R7, R17, RZ, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 0x200, RZ, CTRL_ALU(4)

    ; R27 = s_sw_read_off = 0x2000 + w*128 + (lane>>2)*4
    ; R28 = s_sx_read_off = 0x2000 + w*128 + 0x40 + (lane&3)*8
    S_SHF_R_U32_I       R15, R3, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R15, 4, R13, CTRL_ALU(4)
    S_LOP3_I            R16, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R28, R16, 8, R13, CTRL_ALU(6)
    S_IADD3_I           R28, R28, 0x40, RZ, CTRL_ALU(4)

    S_MOV_I             R31, 1, CTRL_ALU(1)                 ; const 1
    S_MOV_I             R29, 0, CTRL_ALU(6)                 ; k_iter = 0

    ; --- PROLOGUE: Load iter 0 (k = w) -> Stage 0, advance +4 blocks, flip write stage ---
    S_LDG_E_128         R44, R48, 0, CTRL_WR(0, 1)          ; B[k=w] (all 128 threads!)
    S_LDG_E_128         R40, R50, 0, CTRL_WR(0, 1)          ; A[k=w] (all 128 threads!)
    S_LDG_E_U16         R54, R52, 0, CTRL_WR(1, 1), PRED_P2 ; sw[k=w]
    S_LDG_E             R54, R52, 0, CTRL_WR(1, 4), PRED_P3 ; sx[k=w]

    S_STS_128           R22, 0, R44, CTRL_RD_WAIT(5, 1, 2)
    S_STS_128           R23, 0, R40, CTRL_RD_WAIT(5, 1, 2)
    S_F16_TO_F32_H0     R54, R54, CTRL_WAIT(2, 6), PRED_P2
    S_STS               R24, 0, R54, CTRL_RD_WAIT(5, 2, 2)

    ; Wait bar 0+1+5 (mask=35) before advancing global pointers (+128B A/B, +8B sw, +16B sx)
    S_IMAD_WIDE_U32_I   R48, R31, 128, R48, CTRL_WAIT(35, 1)
    S_IMAD_WIDE_U32_I   R50, R31, 128, R50, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R31, 8,   R52, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R52, R31, 16,  R52, CTRL_ALU(1), PRED_P3
    S_LOP3_I            R22, R22, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R24, R24, 0x0200, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- MAIN 2-STAGE SOFTWARE-PIPELINED SPLIT-K=4 LOOP (8/16/24 iters!) ---
.g16sk_k_lp:
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R29, R30, CTRL_YLD(13)  ; CTA-uniform!
    S_BRA               .g16sk_no_pf, PRED_NP4, CTRL_ALU(5)

    S_LDG_E_128         R44, R48, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R40, R50, 0, CTRL_WR(0, 1)
    S_LDG_E_U16         R54, R52, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E             R54, R52, 0, CTRL_WR(1, 2), PRED_P3

.g16sk_no_pf:
    S_LDSM_16_M88_4     R0, R25, 0x000, CTRL_WR(2, 1)       ; A0 -> R0..R3
    S_LDSM_16_M88_2     R4, R26, 0x000, CTRL_WR(3, 1)       ; B0 -> R4..R5
    S_LDSM_16_M88_2     R6, R26, 0x100, CTRL_WR(3, 1)       ; B1 -> R6..R7
    S_LDS               R8,  R27, 0,  CTRL_WR(4, 1)         ; sw00
    S_LDS               R9,  R27, 32, CTRL_WR(4, 1)         ; sw01
    S_LDS               R56, R28, 0,  CTRL_WR(5, 1)         ; sx00
    S_LDS               R57, R28, 4,  CTRL_WR(5, 1)         ; sx01
    S_LDS               R58, R28, 32, CTRL_WR(5, 1)         ; sx10
    S_LDS               R59, R28, 36, CTRL_WR(5, 2)         ; sx11

    S_IMMA_16832_S8     R12, R0, R4, RZ, CTRL_WAIT(12, 10)  ; IMMA #0 (A0, B0) -> R12..R15
    S_IMMA_16832_S8     R16, R0, R6, RZ, CTRL_ALU(10)       ; IMMA #1 (A0, B1) -> R16..R19
    S_NOP               CTRL_ALU(6)

    ; Accumulate IMMA #0 into R32..R35 (wait bars 4+5 = mask 48)
    S_I2F_S32           R12, R12, CTRL_WAIT(48, 1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_I2F_S32           R14, R14, CTRL_ALU(1)
    S_I2F_S32           R15, R15, CTRL_ALU(3)
    S_FMUL_R            R12, R12, R56, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R57, CTRL_ALU(1)
    S_FMUL_R            R14, R14, R56, CTRL_ALU(1)
    S_FMUL_R            R15, R15, R57, CTRL_ALU(3)
    S_FFMA_R            R32, R12, R8,  R32, CTRL_ALU(1)
    S_FFMA_R            R33, R13, R8,  R33, CTRL_ALU(1)
    S_FFMA_R            R34, R14, R9,  R34, CTRL_ALU(1)
    S_FFMA_R            R35, R15, R9,  R35, CTRL_ALU(1)

    ; Accumulate IMMA #1 into R36..R39
    S_I2F_S32           R16, R16, CTRL_ALU(1)
    S_I2F_S32           R17, R17, CTRL_ALU(1)
    S_I2F_S32           R18, R18, CTRL_ALU(1)
    S_I2F_S32           R19, R19, CTRL_ALU(3)
    S_FMUL_R            R16, R16, R58, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R59, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R58, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R59, CTRL_ALU(3)
    S_FFMA_R            R36, R16, R8,  R36, CTRL_ALU(1)
    S_FFMA_R            R37, R17, R8,  R37, CTRL_ALU(1)
    S_FFMA_R            R38, R18, R9,  R38, CTRL_ALU(1)
    S_FFMA_R            R39, R19, R9,  R39, CTRL_ALU(2)

    S_BRA               .g16sk_k_done, PRED_NP4, CTRL_ALU(5)

    ; Store prefetched k+4 into write stage, advance ptrs, flip stage bits, 1 BAR.SYNC!
    S_STS_128           R22, 0, R44, CTRL_RD_WAIT(5, 1, 2)
    S_STS_128           R23, 0, R40, CTRL_RD_WAIT(5, 1, 2)
    S_F16_TO_F32_H0     R54, R54, CTRL_WAIT(2, 6), PRED_P2
    S_STS               R24, 0, R54, CTRL_RD_WAIT(5, 2, 2)

    S_IMAD_WIDE_U32_I   R48, R31, 128, R48, CTRL_WAIT(35, 1)
    S_IMAD_WIDE_U32_I   R50, R31, 128, R50, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R31, 8,   R52, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_I   R52, R31, 16,  R52, CTRL_ALU(1), PRED_P3

    S_LOP3_I            R22, R22, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R24, R24, 0x0200, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x0200, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 0x0200, LOP3_XOR, CTRL_ALU(6)

    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .g16sk_k_lp, PRED_PT, CTRL_ALU(5)

.g16sk_k_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- EPILOGUE: 4-warp Split-K reduction in SMEM (smem_ep[w][b][m], 68B/row, 1088B/warp) ---
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 4)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)

    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)          ; w (0..3)
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(6)              ; m0 = lane >> 2 (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; tid_in_grp (0..3)
    S_SHL_I             R8, R8, 1, CTRL_ALU(6)              ; b0 = tid_in_grp * 2 (0,2,4,6)
    S_SHL_I             R9, R7, 2, CTRL_ALU(6)              ; m0 * 4
    S_IMAD_I            R10, R8, 68, R9, CTRL_ALU(6)        ; b0*68 + m0*4
    S_IMAD_I            R10, R4, 1088, R10, CTRL_ALU(6)     ; w*1088 + b0*68 + m0*4

    S_STS               R10, 0,   R32, CTRL_ALU(1)          ; (m0,   b0)
    S_STS               R10, 68,  R33, CTRL_ALU(1)          ; (m0,   b0+1)
    S_STS               R10, 32,  R34, CTRL_ALU(1)          ; (m0+8, b0)
    S_STS               R10, 100, R35, CTRL_ALU(1)          ; (m0+8, b0+1)
    S_STS               R10, 544, R36, CTRL_ALU(1)          ; (m0,   b0+8)
    S_STS               R10, 612, R37, CTRL_ALU(1)          ; (m0,   b0+9)
    S_STS               R10, 576, R38, CTRL_ALU(1)          ; (m0+8, b0+8)
    S_STS               R10, 644, R39, CTRL_ALU(6)          ; (m0+8, b0+9)
    S_BAR_SYNC          CTRL_ALU(6)

    ; 128 threads cooperatively reduce 4 warps & store 16x16=256 floats (2 outputs/thread, zero loop!)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x194, CTRL_ALU(6)             ; add_res
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 4)         ; batch_B

    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(4)     ; P5 = (add_res != 0)
    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(6)  ; m_loc = 0..15
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(6)             ; b_loc0 = 0..7
    S_IMAD_I            R21, R1, 16, R19, CTRL_WAIT(6, 6)   ; m_glob = ctaid_x*16 + m_loc
    S_IMAD_I            R22, R2, 16, R20, CTRL_ALU(6)       ; b_glob0 = ctaid_y*16 + b_loc0
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(6)       ; &Y[0, m_glob]
    S_SHL_I             R21, R19, 2, CTRL_ALU(6)            ; m_loc * 4
    S_IMAD_I            R23, R20, 68, R21, CTRL_WAIT(16, 6) ; s0 = b_loc0*68 + m_loc*4 (wait bar 4 = batch_B!)

    ; --- Output 0: b_glob0 (if b_glob0 >= batch_B, b_glob1 is also OOB -> exit!) ---
    S_ISETP_U32_R       CMP_LT, P0, R22, R18, CTRL_YLD(13)
    S_BRA               .g16sk_ep_done, PRED_NP0, CTRL_ALU(5)

    S_LDS               R24, R23, 0,    CTRL_WR(0, 1)       ; warp 0
    S_LDS               R25, R23, 1088, CTRL_WR(0, 1)       ; warp 1
    S_LDS               R26, R23, 2176, CTRL_WR(0, 1)       ; warp 2
    S_LDS               R27, R23, 3264, CTRL_WR(0, 2)       ; warp 3
    S_IMAD_R            R30, R22, R16, RZ, CTRL_ALU(6)      ; b_glob0 * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[b_glob0, m_glob]
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(4)
    S_FADD_R            R24, R24, R26, CTRL_ALU(4)
    S_BRA               .g16sk_st0, PRED_NP5, CTRL_ALU(5)
    S_LDG_E             R31, R28, 0, CTRL_WR(1, 4)
    S_FADD_R            R24, R24, R31, CTRL_WAIT(2, 6)
.g16sk_st0:
    S_STG_E             R28, 0, R24, CTRL_RD(2, 4)

    ; --- Output 1: b_glob1 = b_glob0 + 8 ---
    S_IADD3_I           R22, R22, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R18, CTRL_YLD(13)
    S_BRA               .g16sk_ep_done, PRED_NP1, CTRL_ALU(5)

    ; Wait bar 2 (mask=4) so Output 0's STG has read R24 & R28:R29 before reuse!
    S_LDS               R24, R23, 544,  CTRL_WR_WAIT(0, 4, 1) ; warp 0 (+8*68)
    S_LDS               R25, R23, 1632, CTRL_WR(0, 1)         ; warp 1
    S_LDS               R26, R23, 2720, CTRL_WR(0, 1)         ; warp 2
    S_LDS               R27, R23, 3808, CTRL_WR(0, 2)         ; warp 3
    S_IMAD_R            R30, R22, R16, RZ, CTRL_ALU(6)        ; b_glob1 * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)         ; &Y[b_glob1, m_glob]
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(4)
    S_FADD_R            R24, R24, R26, CTRL_ALU(4)
    S_BRA               .g16sk_st1, PRED_NP5, CTRL_ALU(5)
    S_LDG_E             R31, R28, 0, CTRL_WR(1, 4)
    S_FADD_R            R24, R24, R31, CTRL_WAIT(2, 6)
.g16sk_st1:
    S_STG_E             R28, 0, R24, CTRL_ALU(4)

.g16sk_ep_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 6: k_qk_norm_rope_kv_batch
; 1 warp per (head, token), zero BAR.SYNC!
;   ctaid.x < n_heads: RMSNorm(q_norm) + RoPE in-place on PQKV[b, h*128]
;   ctaid.x >= n_heads (kh = ctaid.x - n_heads): RMSNorm(k_norm) + RoPE on K
;                      -> k_cache_l[kh, start_pos+b], copy V -> v_cache_l[kh, start_pos+b]
;   grid_x = n_heads + n_kv_heads (24), grid_y = B, block_x = 32, regs = 40, shmem = 1024
;   c0[0x160] u64 pqkv_va         [B, qkv_dim] f32
;   c0[0x168] u64 q_norm_va       [128] f32
;   c0[0x170] u64 k_norm_va       [128] f32
;   c0[0x178] u64 k_cache_l_va
;   c0[0x180] u64 v_cache_l_va
;   c0[0x188] u64 rope_cos_va     [max_seq, 64] f32
;   c0[0x190] u64 rope_sin_va     [max_seq, 64] f32
;   c0[0x198] u64 state_va        ([+20] = start_pos)
;   c0[0x1a0] u32 qkv_dim         (4096)
;   c0[0x1a4] u32 n_heads         (16)
;   c0[0x1a8] u32 n_kv_heads      (8)
;   c0[0x1ac] u32 kv_head_stride  (max_seq * 128 * 4)
;   c0[0x1b0] f32 rms_eps
;   c0[0x1b4] f32 inv_hdim        (1/128.0f)
; ============================================================================
align 256
%assign MODEL_BIAS 0
%rep 2
%assign CACHE_HALF 0
%rep 2
%if MODEL_BIAS
%if CACHE_HALF
global k_qk_norm_rope_kv_batch_bias_f16
k_qk_norm_rope_kv_batch_bias_f16:
%else
global k_qk_norm_rope_kv_batch_bias
k_qk_norm_rope_kv_batch_bias:
%endif
%else
%if CACHE_HALF
global k_qk_norm_rope_kv_batch_f16
k_qk_norm_rope_kv_batch_f16:
%else
k_qk_norm_rope_kv_batch:
%endif
%endif
    S_S2R               R0, SR_LANEID, CTRL_WR(0, 4)        ; lane = 0..31
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)       ; h = 0..n_heads+n_kv_heads-1
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 4)       ; b = 0..B-1

    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; pqkv_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x198, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1a0, CTRL_ALU(1)              ; qkv_dim
    S_MOV_C0            R9, 0x1a4, CTRL_ALU(4)              ; n_heads

    S_LDG_E             R10, R6, 20, CTRL_WR(3, 4)          ; start_pos = state[+20]

    ; Advance pqkv_va to token b: pqkv_tok = pqkv_va + (b * qkv_dim) * 4
    S_IMAD_R            R11, R2, R8, RZ, CTRL_WAIT(4, 6)    ; b * qkv_dim (wait bar 2)
    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, CTRL_ALU(6)         ; pqkv_tok (R4:R5)

    ; Load RoPE cos/sin for pos = start_pos + b:
    ;   cos_ptr = rope_cos_va + pos * 256 + lane * 4 (c0 at +0, c1 at +128)
    S_IADD3_R           R10, R10, R2, RZ, CTRL_WAIT(9, 6)   ; pos (wait bar 0+3!)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R15, 0x194, CTRL_ALU(4)
    S_IMAD_I            R16, R10, 64, R0, CTRL_ALU(6)       ; pos * 64 + lane
    S_IMAD_WIDE_U32_I   R12, R16, 4, R12, CTRL_ALU(6)       ; &cos[pos, lane]
    S_IMAD_WIDE_U32_I   R14, R16, 4, R14, CTRL_ALU(6)       ; &sin[pos, lane]
    S_LDG_E             R24, R12, 0,   CTRL_WR_RD_WAIT(0, RB120(4), 0, 1) ; c0
    S_LDG_E             R25, R12, 128, CTRL_WR_RD_WAIT(0, RB120(4), 0, 1) ; c1
    S_LDG_E             R26, R14, 0,   CTRL_WR_RD_WAIT(0, RB120(4), 0, 1) ; s0
    S_LDG_E             R27, R14, 128, CTRL_WR_RD_WAIT(0, RB120(4), 0, 4) ; s1

    ; Wait bar 1 (h=R1): P0 = (h >= n_heads)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(2, 13)

    ; vec_ptr (R16:R17) = pqkv_tok + (h * 128 + lane) * 4 (works for BOTH Q[0..15] and K[16..23]!)
    S_IMAD_I            R18, R1, 128, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R18, 4, R4, CTRL_ALU(6)

    ; Load 4 floats of Q or K: v0..v3 (R20..R23, bar 1)
    S_LDG_E             R20, R16, 0,   CTRL_WR(1, 1)
    S_LDG_E             R21, R16, 128, CTRL_WR(1, 1)
    S_LDG_E             R22, R16, 256, CTRL_WR(1, 1)
    S_LDG_E             R23, R16, 384, CTRL_WR(1, 4)

%if MODEL_BIAS
    ; Q, K, V bias vectors are contiguous in projection order.
    S_MOV_C0 R34,0x1c0,CTRL_ALU(1)
    S_MOV_C0 R35,0x1c4,CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R34,R18,4,R34,CTRL_ALU(6)
    S_LDG_E R36,R34,0,CTRL_WR(2,1)
    S_LDG_E R37,R34,128,CTRL_WR(2,1)
    S_LDG_E R38,R34,256,CTRL_WR(2,1)
    S_LDG_E R39,R34,384,CTRL_WR(2,4)
    S_FADD_R R20,R20,R36,CTRL_WAIT(6,1)
    S_FADD_R R21,R21,R37,CTRL_ALU(1)
    S_FADD_R R22,R22,R38,CTRL_ALU(1)
    S_FADD_R R23,R23,R39,CTRL_ALU(6)
%endif
    S_MOV_C0 R12,0x1b8,CTRL_WAIT(WB120(16),6) ; SM120: cos/sin LDG read R12/R14
    S_ISETP_U32_I CMP_EQ,P1,R12,0,CTRL_WAIT_YLD(2,13)
    S_BRA .no_qk_norm,PRED_P1,CTRL_ALU(5)
    ; Select norm weight pointer: q_norm (P0=0) or k_norm (P0=1)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)
    S_MOV_C0            R13, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1), PRED_P0
    S_MOV_C0            R13, 0x174, CTRL_ALU(4), PRED_P0
    S_IMAD_WIDE_U32_I   R12, R0, 4, R12, CTRL_ALU(6)
    S_LDG_E             R28, R12, 0,   CTRL_WR(2, 1)        ; nw0
    S_LDG_E             R29, R12, 128, CTRL_WR(2, 1)        ; nw1
    S_LDG_E             R30, R12, 256, CTRL_WR(2, 1)        ; nw2
    S_LDG_E             R31, R12, 384, CTRL_WR(2, 4)        ; nw3

    ; RMSNorm sum_sq over 128 floats (wait bar 1: v0..v3)
    S_FMUL_R            R14, R20, R20, CTRL_WAIT(2, 4)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(6)
    S_FFMA_R            R14, R22, R22, R14, CTRL_ALU(6)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(6)
    S_SHFL_BFLY         R15, R14, 16, CTRL_WR(3, 4)
    S_FADD_R            R14, R14, R15, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R15, R14, 8, CTRL_WR(3, 4)
    S_FADD_R            R14, R14, R15, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R15, R14, 4, CTRL_WR(3, 4)
    S_FADD_R            R14, R14, R15, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R15, R14, 2, CTRL_WR(3, 4)
    S_FADD_R            R14, R14, R15, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R15, R14, 1, CTRL_WR(3, 4)
    S_FADD_R            R14, R14, R15, CTRL_WAIT(8, 6)

    S_MOV_C0            R15, 0x1b4, CTRL_ALU(1)             ; inv_hdim
    S_MOV_C0            R18, 0x1b0, CTRL_ALU(6)             ; rms_eps
    S_FFMA_R            R14, R14, R15, R18, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R14, R14, CTRL_WR(3, 4)   ; rrms

    ; Scale v0..v3 by rrms * nw0..nw3 (wait bar 2+3 = mask 12)
    S_FMUL_R            R20, R20, R14, CTRL_WAIT(12, 1)
    S_FMUL_R            R21, R21, R14, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R14, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R14, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)          ; v0_norm
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)          ; v1_norm
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)          ; v2_norm
    S_FMUL_R            R23, R23, R31, CTRL_ALU(6)          ; v3_norm

.no_qk_norm:
    ; Apply RoPE (wait bar 0 = mask 1: c0,c1,s0,s1 in R24..R27):
    ;   o0 = v0*c0 - v2*s0, o2 = v0*s0 + v2*c0
    ;   o1 = v1*c1 - v3*s1, o3 = v1*s1 + v3*c1
    S_FMUL_R            R28, R20, R24, CTRL_WAIT(1, 1)      ; v0*c0
    S_FMUL_R            R29, R22, R26, CTRL_ALU(1)          ; v2*s0
    S_FMUL_R            R30, R20, R26, CTRL_ALU(1)          ; v0*s0
    S_FMUL_R            R31, R21, R25, CTRL_ALU(1)          ; v1*c1
    S_FMUL_R            R32, R23, R27, CTRL_ALU(1)          ; v3*s1
    S_FMUL_R            R33, R21, R27, CTRL_ALU(6)          ; v1*s1

    S_FSUB_R            R28, R28, R29, CTRL_ALU(1)          ; o0
    S_FFMA_R            R30, R22, R24, R30, CTRL_ALU(1)     ; o2
    S_FSUB_R            R31, R31, R32, CTRL_ALU(1)          ; o1
    S_FFMA_R            R33, R23, R25, R33, CTRL_ALU(6)     ; o3

    ; If Q head (P0=0): store o0..o3 back to pqkv_tok (R16:R17) and exit!
    S_BRA               .qkr_kv, PRED_P0, CTRL_ALU(5)
    S_STG_E             R16, 0,   R28, CTRL_ALU(1)
    S_STG_E             R16, 128, R31, CTRL_ALU(1)
    S_STG_E             R16, 256, R30, CTRL_ALU(1)
    S_STG_E             R16, 384, R33, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.qkr_kv:
    ; KV head kh = h - n_heads -> store RoPEd K to k_cache_l[kh, pos], copy V -> v_cache_l[kh, pos]
    S_ISUB_R            R11, R1, R9, CTRL_ALU(6)            ; kh = h - n_heads
    S_MOV_C0            R12, 0x1ac, CTRL_ALU(1)             ; kv_head_stride (bytes)
    S_MOV_C0            R13, 0x1a8, CTRL_ALU(4)             ; n_kv_heads
    ; kv_off_bytes = kh * kv_head_stride + pos * 512 + lane * 4
    S_IMAD_R            R14, R11, R12, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R10, (512 >> CACHE_HALF), R14, CTRL_ALU(6)
    S_IMAD_I            R14, R0, (4 >> CACHE_HALF), R14, CTRL_ALU(6)

    S_MOV_C0            R6, 0x178, CTRL_ALU(1)              ; k_cache_l_va
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)              ; v_cache_l_va
    S_MOV_C0            R9, 0x184, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R14, 1, R6, CTRL_ALU(6)         ; &k_cache[kh, pos, lane]
    S_IMAD_WIDE_U32_I   R8, R14, 1, R8, CTRL_ALU(6)         ; &v_cache[kh, pos, lane]

    ; Store RoPEd K -> k_cache
%if CACHE_HALF
    S_F32_TO_F16_PACK R28,RZ,R28,CTRL_ALU(1)
    S_F32_TO_F16_PACK R31,RZ,R31,CTRL_ALU(1)
    S_F32_TO_F16_PACK R30,RZ,R30,CTRL_ALU(1)
    S_F32_TO_F16_PACK R33,RZ,R33,CTRL_ALU(6)
    S_STG_E_U16 R6,0,R28,CTRL_ALU(4)
    S_STG_E_U16 R6,64,R31,CTRL_ALU(4)
    S_STG_E_U16 R6,128,R30,CTRL_ALU(4)
    S_STG_E_U16 R6,192,R33,CTRL_ALU(4)
%else
    S_STG_E             R6, 0,   R28, CTRL_ALU(1)
    S_STG_E             R6, 128, R31, CTRL_ALU(1)
    S_STG_E             R6, 256, R30, CTRL_ALU(1)
    S_STG_E             R6, 384, R33, CTRL_ALU(4)

%endif
    ; Load V from pqkv_tok + ((n_heads + n_kv_heads + kh)*128 + lane)*4 = vec_ptr + n_kv_heads*512!
    S_IMAD_WIDE_U32_I   R16, R13, 512, R16, CTRL_ALU(6)
    S_LDG_E             R20, R16, 0,   CTRL_WR(4, 1)
    S_LDG_E             R21, R16, 128, CTRL_WR(4, 1)
    S_LDG_E             R22, R16, 256, CTRL_WR(4, 1)
    S_LDG_E             R23, R16, 384, CTRL_WR(4, 4)

%if MODEL_BIAS
    S_IMAD_WIDE_U32_I R34,R13,512,R34,CTRL_ALU(6)
    S_LDG_E R36,R34,0,CTRL_WR(2,1)
    S_LDG_E R37,R34,128,CTRL_WR(2,1)
    S_LDG_E R38,R34,256,CTRL_WR(2,1)
    S_LDG_E R39,R34,384,CTRL_WR(2,4)
    S_FADD_R R20,R20,R36,CTRL_WAIT(20,1)
    S_FADD_R R21,R21,R37,CTRL_ALU(1)
    S_FADD_R R22,R22,R38,CTRL_ALU(1)
    S_FADD_R R23,R23,R39,CTRL_ALU(6)
%endif
%if CACHE_HALF
    S_F32_TO_F16_PACK R20,RZ,R20,CTRL_WAIT(16,1)
    S_F32_TO_F16_PACK R21,RZ,R21,CTRL_ALU(1)
    S_F32_TO_F16_PACK R22,RZ,R22,CTRL_ALU(1)
    S_F32_TO_F16_PACK R23,RZ,R23,CTRL_ALU(6)
    S_STG_E_U16 R8,0,R20,CTRL_ALU(4)
    S_STG_E_U16 R8,64,R21,CTRL_ALU(4)
    S_STG_E_U16 R8,128,R22,CTRL_ALU(4)
    S_STG_E_U16 R8,192,R23,CTRL_ALU(4)
%else
    S_STG_E             R8, 0,   R20, CTRL_WAIT(16, 1)
    S_STG_E             R8, 128, R21, CTRL_ALU(1)
    S_STG_E             R8, 256, R22, CTRL_ALU(1)
    S_STG_E             R8, 384, R23, CTRL_ALU(6)
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%assign CACHE_HALF 1
%endrep
%assign MODEL_BIAS 1
%endrep


; ============================================================================
; PREFILL KERNEL 7: k_causal_gqa_batch V2 (4x-UNROLLED FLASH-ATTENTION-2 + FUSED Q8_0!)
; 1 CTA = 8 warps (256 threads) = 2 GQA Q-heads x 4 consecutive tokens!
; Shares ONE cooperative 16-token K/V tile load (2 rows/warp, 4 parallel LDG.E.128s)
; 4x-unrolled FlashAttention-2 inner loop: computes 4 scores/iter with overlapped
; LDS.128 + 4-way SHFL_BFLY + 5-way MUFU.EX2 and 1 rescale per 4 KV tokens!
; Fused epilogue quantizes o[b, q_h, 0..127] -> PX_Q8 (coalesced 32b STG via PRMT)
; and PX_SC directly in registers, eliminating k_quant_q8_batch & PATT traffic!
;
; SMEM (16 KB = 0x4000 -> up to 4 CTAs/SM @ 64KB SMEM!):
;   0x0000..0x1FFF (8 KB): smem_K[16 tokens x 128 f32]
;   0x2000..0x3FFF (8 KB): smem_V[16 tokens x 128 f32]
;
;   grid_x = n_heads / 2 (8), grid_y = ceil(B / 4), block_x = 256, regs = 64, shmem = 0x4000
;   c0[0x160] u64 px_q8_va        [B_pad, q_dim] s8
;   c0[0x168] u64 px_sc_va        [B_pad, q_dim/32] f32
;   c0[0x170] u64 pqkv_va         [B, qkv_dim] f32
;   c0[0x178] u64 k_cache_l_va
;   c0[0x180] u64 v_cache_l_va
;   c0[0x188] u64 state_va        ([+16] = batch_B, [+20] = start_pos)
;   c0[0x190] u32 qkv_dim         (4096)
;   c0[0x194] u32 q_dim           (2048)
;   c0[0x198] u32 kv_head_stride  (max_seq * 512)
;   c0[0x19c] u32 gqa_recip (ceil(65536 / group_size))
;   c0[0x1a0] f32 att_scale       (1/sqrt(128))
; ============================================================================
align 256
%macro LOAD_HALF4 3
    S_LDG_E_U16 %1,%2,0,CTRL_WR(%3,1)
    S_LDG_E_U16 (%1+1),%2,2,CTRL_WR(%3,1)
    S_LDG_E_U16 (%1+2),%2,4,CTRL_WR(%3,1)
    S_LDG_E_U16 (%1+3),%2,6,CTRL_WR(%3,4)
    S_F16_TO_F32_H0 %1,%1,CTRL_WAIT(1 << %3,1)
    S_F16_TO_F32_H0 (%1+1),(%1+1),CTRL_ALU(1)
    S_F16_TO_F32_H0 (%1+2),(%1+2),CTRL_ALU(1)
    S_F16_TO_F32_H0 (%1+3),(%1+3),CTRL_ALU(6)
%endmacro
%assign OUT_HALF 0
%rep 2
%assign CACHE_HALF 0
%rep 2
%if OUT_HALF
%if CACHE_HALF
global k_causal_gqa_batch_f16_outf16
k_causal_gqa_batch_f16_outf16:
%else
global k_causal_gqa_batch_outf16
k_causal_gqa_batch_outf16:
%endif
%else
%if CACHE_HALF
global k_causal_gqa_batch_f16
k_causal_gqa_batch_f16:
%else
k_causal_gqa_batch:
%endif
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)         ; tid = 0..255
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)       ; pair_idx = 0..n_heads/2-1
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 4)       ; qb_idx = 0..ceil(B/4)-1
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)        ; lane = 0..31

    S_MOV_C0            R4, 0x188, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x18c, CTRL_ALU(6)
    S_LDG_E             R6, R4, 16, CTRL_WR(4, 1)           ; R6 = batch_B
    S_LDG_E             R7, R4, 20, CTRL_WR(4, 4)           ; R7 = start_pos

    ; Wait bar 0+1+2+3 (mask=15): warp (0..7), q_h, kv_h, b
    S_SHF_R_U32_I       R8, R0, 5, CTRL_WAIT(15, 6)         ; R8 = warp = 0..7
    S_SHF_R_U32_I       R9, R8, 2, CTRL_ALU(4)              ; sub_h = warp >> 2 (0..1)
    S_LOP3_I            R10, R8, 3, LOP3_AND, CTRL_ALU(6)   ; b_loc = warp & 3 (0..3)
    S_IMAD_I            R11, R1, 2, R9, CTRL_ALU(6)         ; R11 = q_h = pair_idx*2 + sub_h
    S_IMAD_I            R12, R2, 4, R10, CTRL_ALU(6)        ; R12 = b = qb_idx*4 + b_loc

    S_MOV_C0 R14,0x1a4,CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ,P6,R14,1,CTRL_YLD(13)
    S_SEL_R R11,R1,R11,P6,CTRL_ALU(6)
    S_IMAD_R R13,R1,R14,RZ,CTRL_ALU(6)
    S_MOV_C0 R14,0x19c,CTRL_ALU(6)
    S_IMAD_R R13,R13,R14,RZ,CTRL_ALU(6)
    S_SHF_R_U32_I R13,R13,16,CTRL_ALU(6)
    ; Wait bar 4 (mask=16): batch_B (R6), start_pos (R7)
    S_ISETP_U32_R       CMP_LT, P0, R12, R6, CTRL_WAIT_YLD(16, 13) ; P0 = P_VALID (b < B)
    S_ISETP_U32_I CMP_NE,P6,R9,0,CTRL_YLD(13), PRED_P6
    S_ISETP_U32_I CMP_NE,P0,RZ,0,CTRL_YLD(13), PRED_P6
    S_IADD3_R           R14, R7, R12, RZ, CTRL_ALU(4)       ; R14 = q_pos = start_pos + b

    ; max_kv_cta = start_pos + min(qb_idx*4 + 3, B - 1) -> R15 (strict 6c IMAD->IADD3!)
    S_IMAD_I            R16, R2, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, 3, RZ, CTRL_ALU(6)        ; qb_idx*4 + 3
    S_IADD3_I           R17, R6, -1, RZ, CTRL_ALU(6)        ; B - 1
    S_ISETP_U32_R       CMP_LT, P5, R16, R17, CTRL_YLD(13)
    S_SEL_R             R16, R16, R17, P5, CTRL_ALU(6)
    S_IADD3_R           R15, R7, R16, RZ, CTRL_ALU(6)       ; R15 = max_kv_cta

    ; Load Q[b, q_h, lane*4..+3] into R16..R19 (128-bit aligned!) if P_VALID
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)
    S_MOV_C0            R20, 0x170, CTRL_ALU(1)             ; pqkv_va
    S_MOV_C0            R21, 0x174, CTRL_ALU(1)
    S_MOV_C0            R22, 0x190, CTRL_ALU(6)             ; qkv_dim
    S_IMAD_R            R23, R12, R22, RZ, CTRL_ALU(6)      ; b * qkv_dim
    S_IMAD_I            R23, R11, 128, R23, CTRL_ALU(6)     ; + q_h * 128
    S_IMAD_I            R23, R3, 4, R23, CTRL_ALU(6)        ; + lane * 4
    S_IMAD_WIDE_U32_I   R20, R23, 4, R20, CTRL_ALU(6)
    S_LDG_E_128         R16, R20, 0, CTRL_WR(0, 4), PRED_P0

    ; Precompute KV cache base pointers for kv_h (+ lane * 16 byte offset):
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)             ; k_cache_l_va
    S_MOV_C0            R37, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x180, CTRL_ALU(1)             ; v_cache_l_va
    S_MOV_C0            R39, 0x184, CTRL_ALU(1)
    S_MOV_C0            R22, 0x198, CTRL_ALU(6)             ; kv_head_stride
    S_IMAD_R            R23, R13, R22, RZ, CTRL_ALU(6)
    S_IMAD_I            R23, R3, (16 >> CACHE_HALF), R23, CTRL_ALU(6)       ; + lane * 16
    S_IMAD_WIDE_U32_I   R36, R23, 1, R36, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R23, 1, R38, CTRL_ALU(6)

    ; Precompute SMEM offsets & constants:
    S_SHL_I             R41, R3, 4, CTRL_ALU(6)             ; lane * 16
    S_IMAD_I            R40, R8, 512, R41, CTRL_ALU(6)      ; warp*512 + lane*16 (0..0x0FF0)
    S_MOV_C0            R42, 0x1a0, CTRL_ALU(1)             ; att_scale
    S_MOV_I             R43, 0, CTRL_ALU(1)                 ; kv_tile = 0

    ; Wait bar 0 (mask=1): Q load [R20:R21] -> R16..R19 MUST finish BEFORE zeroing R20:R21!
    ; Online softmax accumulators: R20..R23 = o0..o3, R24 = m (-inf), R25 = l (0)
    S_MOV_I             R20, F32_ZERO, CTRL_WAIT(1, 1)
    S_MOV_I             R21, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R22, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R23, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R25, F32_ZERO, CTRL_ALU(4)

    ; ========================================================================
    ; OUTER KV TILE LOOP: kv_tile = 0, 16, 32, ... <= max_kv_cta (CTA-uniform)
    ; ========================================================================
.gqa_tile_lp:
    ; Cooperative load: 8 warps load 16 KV rows (t0 = kv_tile+w, t1 = t0+8) in parallel!
    S_IADD3_R           R26, R43, R8, RZ, CTRL_ALU(6)       ; t0 = kv_tile + warp
    S_ISETP_U32_R       CMP_LE, P1, R26, R15, CTRL_YLD(13)  ; P1 = (t0 <= max_kv_cta)
    S_BRA               .gqa_skip_ld, PRED_NP1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R0, R26, (512 >> CACHE_HALF), R36, CTRL_ALU(4)      ; &K[t0]
    S_IMAD_WIDE_U32_I   R2, R26, (512 >> CACHE_HALF), R38, CTRL_ALU(6)      ; &V[t0]
%if CACHE_HALF
    LOAD_HALF4 R28,R0,0
%else
    S_LDG_E_128         R28, R0, 0, CTRL_WR(0, 1)           ; K0 -> R28..R31 (bar 0)
%endif
%if CACHE_HALF
    LOAD_HALF4 R32,R2,1
%else
    S_LDG_E_128         R32, R2, 0, CTRL_WR(1, 2)           ; V0 -> R32..R35 (bar 1)
%endif

    S_IADD3_I           R27, R26, 8, RZ, CTRL_ALU(6)        ; t1 = t0 + 8
    S_ISETP_U32_R       CMP_LE, P5, R27, R15, CTRL_YLD(13)  ; P5 = (t1 <= max_kv_cta)
    S_BRA               .gqa_st_t0, PRED_NP5, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R4, R27, (512 >> CACHE_HALF), R36, CTRL_ALU(4)      ; &K[t1]
    S_IMAD_WIDE_U32_I   R6, R27, (512 >> CACHE_HALF), R38, CTRL_ALU(6)      ; &V[t1]
%if CACHE_HALF
    LOAD_HALF4 R44,R4,2
%else
    S_LDG_E_128         R44, R4, 0, CTRL_WR(2, 1)           ; K1 -> R44..R47 (bar 2)
%endif
%if CACHE_HALF
    LOAD_HALF4 R48,R6,3
%else
    S_LDG_E_128         R48, R6, 0, CTRL_WR(3, 2)           ; V1 -> R48..R51 (bar 3)
%endif

.gqa_st_t0:
    S_STS_128           R40, 0x0000, R28, CTRL_RD_WAIT(RB120(5), 1, 2)
    S_STS_128           R40, 0x2000, R32, CTRL_RD_WAIT(RB120(5), 2, 2)
    S_BRA               .gqa_skip_ld, PRED_NP5, CTRL_ALU(5)
    S_STS_128           R40, 0x1000, R44, CTRL_RD_WAIT(RB120(5), 4, 2)
    S_STS_128           R40, 0x3000, R48, CTRL_RD_WAIT(RB120(5), 8, 2)

.gqa_skip_ld:
    ; SM120: wait the STS reads (bar 5) before the inner loop reloads R28..R51;
    ; bars 2/3 are idle on the !P5 path and already waited on the P5 path.
    S_BAR_SYNC          CTRL_WAIT(WB120(32 | 4 | 8), 6)

    ; Inner causal loop (100% warp-uniform skip if !P_VALID or q_pos < kv_tile!)
    S_BRA               .gqa_after_inner, PRED_NP0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P2, R14, R43, CTRL_YLD(13)
    S_BRA               .gqa_after_inner, PRED_P2, CTRL_ALU(5)

    ; j_limit = min((q_pos - kv_tile) + 1, 16) -> R0 (1..16); j_vec = j_limit & ~3 -> R26
    S_ISUB_R            R0, R14, R43, CTRL_ALU(6)
    S_IADD3_I           R0, R0, 1, RZ, CTRL_ALU(6)
    S_IMIN_S32_I        R0, R0, 16, CTRL_ALU(6)
    S_LOP3_I            R26, R0, 0x1c, LOP3_AND, CTRL_ALU(6) ; j_vec = 0, 4, 8, 12, 16
    S_MOV_I             R1, 0, CTRL_ALU(1)                  ; j = 0
    S_MOV_R             R2, R41, CTRL_ALU(1)                ; s_rd_off = lane * 16
    S_MOV_I             R10, F32_NEG_80, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P3, R26, 0, CTRL_YLD(13)
    S_BRA               .gqa_tail_chk, PRED_P3, CTRL_ALU(5)

    ; ========================================================================
    ; FAST 4x-UNROLLED FLASH-ATTENTION-2 INNER LOOP (4 KV TOKENS / ITER!)
    ; ========================================================================
.gqa_vec4_lp:
    ; 1. Issue 4 parallel LDS.128 for K[j..j+3]
    S_LDS_128           R28, R2, 0x0000, CTRL_WR(0, 1)      ; k0
    S_LDS_128           R32, R2, 0x0200, CTRL_WR(1, 1)      ; k1
    S_LDS_128           R44, R2, 0x0400, CTRL_WR(2, 1)      ; k2
    S_LDS_128           R48, R2, 0x0600, CTRL_WR(3, 2)      ; k3

    ; 2. 4-way interleaved dot4 (16 FP32 ops, exact 6c RAW spacing!) -> R4..R7
    S_FMUL_R            R4, R16, R28, CTRL_WAIT(1, 1)
    S_FMUL_R            R5, R16, R32, CTRL_WAIT(2, 1)
    S_FMUL_R            R6, R16, R44, CTRL_WAIT(4, 1)
    S_FMUL_R            R7, R16, R48, CTRL_WAIT(8, 3)

    S_FFMA_R            R4, R17, R29, R4, CTRL_ALU(1)
    S_FFMA_R            R5, R17, R33, R5, CTRL_ALU(1)
    S_FFMA_R            R6, R17, R45, R6, CTRL_ALU(1)
    S_FFMA_R            R7, R17, R49, R7, CTRL_ALU(3)

    S_FFMA_R            R4, R18, R30, R4, CTRL_ALU(1)
    S_FFMA_R            R5, R18, R34, R5, CTRL_ALU(1)
    S_FFMA_R            R6, R18, R46, R6, CTRL_ALU(1)
    S_FFMA_R            R7, R18, R50, R7, CTRL_ALU(3)

    S_FFMA_R            R4, R19, R31, R4, CTRL_ALU(1)
    S_FFMA_R            R5, R19, R35, R5, CTRL_ALU(1)
    S_FFMA_R            R6, R19, R47, R6, CTRL_ALU(1)
    S_FFMA_R            R7, R19, R51, R7, CTRL_ALU(2)

    ; 3. Pre-issue all 4 LDS.128 for V[j..j+3] RIGHT NOW (100% hidden under SHFL + EX2!)
    S_LDS_128           R28, R2, 0x2000, CTRL_WR(0, 1)      ; v0 (bar 0)
    S_LDS_128           R32, R2, 0x2200, CTRL_WR(1, 1)      ; v1 (bar 1)
    S_LDS_128           R44, R2, 0x2400, CTRL_WR(2, 1)      ; v2 (bar 2)
    S_LDS_128           R48, R2, 0x2600, CTRL_WR(3, 2)      ; v3 (bar 3)

    ; 4. 4-way interleaved warp butterfly reduction (bars 4 & 5!)
    S_SHFL_BFLY         R52, R4, 16, CTRL_WR(4, 1)
    S_SHFL_BFLY         R53, R5, 16, CTRL_WR(4, 1)
    S_SHFL_BFLY         R54, R6, 16, CTRL_WR(5, 1)
    S_SHFL_BFLY         R55, R7, 16, CTRL_WR(5, 2)
    S_FADD_R            R4, R4, R52, CTRL_WAIT(16, 1)
    S_FADD_R            R5, R5, R53, CTRL_ALU(1)
    S_FADD_R            R6, R6, R54, CTRL_WAIT(32, 1)
    S_FADD_R            R7, R7, R55, CTRL_ALU(3)

    S_SHFL_BFLY         R52, R4, 8, CTRL_WR(4, 1)
    S_SHFL_BFLY         R53, R5, 8, CTRL_WR(4, 1)
    S_SHFL_BFLY         R54, R6, 8, CTRL_WR(5, 1)
    S_SHFL_BFLY         R55, R7, 8, CTRL_WR(5, 2)
    S_FADD_R            R4, R4, R52, CTRL_WAIT(16, 1)
    S_FADD_R            R5, R5, R53, CTRL_ALU(1)
    S_FADD_R            R6, R6, R54, CTRL_WAIT(32, 1)
    S_FADD_R            R7, R7, R55, CTRL_ALU(3)

    S_SHFL_BFLY         R52, R4, 4, CTRL_WR(4, 1)
    S_SHFL_BFLY         R53, R5, 4, CTRL_WR(4, 1)
    S_SHFL_BFLY         R54, R6, 4, CTRL_WR(5, 1)
    S_SHFL_BFLY         R55, R7, 4, CTRL_WR(5, 2)
    S_FADD_R            R4, R4, R52, CTRL_WAIT(16, 1)
    S_FADD_R            R5, R5, R53, CTRL_ALU(1)
    S_FADD_R            R6, R6, R54, CTRL_WAIT(32, 1)
    S_FADD_R            R7, R7, R55, CTRL_ALU(3)

    S_SHFL_BFLY         R52, R4, 2, CTRL_WR(4, 1)
    S_SHFL_BFLY         R53, R5, 2, CTRL_WR(4, 1)
    S_SHFL_BFLY         R54, R6, 2, CTRL_WR(5, 1)
    S_SHFL_BFLY         R55, R7, 2, CTRL_WR(5, 2)
    S_FADD_R            R4, R4, R52, CTRL_WAIT(16, 1)
    S_FADD_R            R5, R5, R53, CTRL_ALU(1)
    S_FADD_R            R6, R6, R54, CTRL_WAIT(32, 1)
    S_FADD_R            R7, R7, R55, CTRL_ALU(3)

    S_SHFL_BFLY         R52, R4, 1, CTRL_WR(4, 1)
    S_SHFL_BFLY         R53, R5, 1, CTRL_WR(4, 1)
    S_SHFL_BFLY         R54, R6, 1, CTRL_WR(5, 1)
    S_SHFL_BFLY         R55, R7, 1, CTRL_WR(5, 2)
    S_FADD_R            R4, R4, R52, CTRL_WAIT(16, 1)
    S_FADD_R            R5, R5, R53, CTRL_ALU(1)
    S_FADD_R            R6, R6, R54, CTRL_WAIT(32, 1)
    S_FADD_R            R7, R7, R55, CTRL_ALU(3)

    ; 5. Scale 4 scores + block max + 5x overlapped MUFU.EX2!
    S_FMUL_R            R4, R4, R42, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R42, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R42, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R42, CTRL_ALU(PAD120(3, 1))

    S_FMAX_R            R52, R4, R5, CTRL_ALU(1)
    S_FMAX_R            R53, R6, R7, CTRL_ALU(5)
    S_FMAX_R            R52, R52, R53, CTRL_ALU(6)
    S_FMAX_R            R52, R52, R24, CTRL_ALU(6)          ; R52 = m_new

    S_FSUB_R            R53, R24, R52, CTRL_ALU(1)          ; m_old - m_new
    S_FSUB_R            R4,  R4,  R52, CTRL_ALU(1)          ; s0 - m_new
    S_FSUB_R            R5,  R5,  R52, CTRL_ALU(1)          ; s1 - m_new
    S_FSUB_R            R6,  R6,  R52, CTRL_ALU(1)          ; s2 - m_new
    S_FSUB_R            R7,  R7,  R52, CTRL_ALU(2)          ; s3 - m_new

    S_FMUL_I            R53, R53, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R4,  R4,  F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R5,  R5,  F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R6,  R6,  F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R7,  R7,  F32_LOG2E, CTRL_ALU(2)

    S_FMAX_R            R53, R53, R10, CTRL_ALU(1)
    S_FMAX_R            R4,  R4,  R10, CTRL_ALU(1)
    S_FMAX_R            R5,  R5,  R10, CTRL_ALU(1)
    S_FMAX_R            R6,  R6,  R10, CTRL_ALU(1)
    S_FMAX_R            R7,  R7,  R10, CTRL_ALU(2)

    S_MUFU MUFU_EX2,R53,R53,CTRL_WR(5,1)
    S_MUFU MUFU_EX2,R4,R4,CTRL_WR_WAIT(0,15,1)
    S_MUFU MUFU_EX2,R5,R5,CTRL_WR(1,1)
    S_MUFU MUFU_EX2,R6,R6,CTRL_WR(2,1)
    S_MUFU MUFU_EX2,R7,R7,CTRL_WR(4,2)

    ; 6. Update m = m_new, rescale l & o0..o3 ONCE per 4 KV tokens!
    S_MOV_R             R24, R52, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R53, CTRL_WAIT(32, 1)     ; l *= alpha (wait bar 4)
    S_FMUL_R            R20, R20, R53, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R53, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R53, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R53, CTRL_ALU(3)

    ; 7. Accumulate p0*v0 + p1*v1 + p2*v2 + p3*v3 (wait bar 5 for p0..p3 & bars 0..3 for V!)
    S_FADD_R            R54, R4, R5, CTRL_WAIT(23, 1)
    S_FADD_R            R55, R6, R7, CTRL_ALU(1)

    S_FFMA_R            R20, R4, R28, R20, CTRL_WAIT(1, 1)
    S_FFMA_R            R21, R4, R29, R21, CTRL_ALU(1)
    S_FFMA_R            R22, R4, R30, R22, CTRL_ALU(1)
    S_FFMA_R            R23, R4, R31, R23, CTRL_ALU(3)

    S_FFMA_R            R20, R5, R32, R20, CTRL_WAIT(2, 1)
    S_FFMA_R            R21, R5, R33, R21, CTRL_ALU(1)
    S_FFMA_R            R22, R5, R34, R22, CTRL_ALU(1)
    S_FFMA_R            R23, R5, R35, R23, CTRL_ALU(3)

    S_FFMA_R            R20, R6, R44, R20, CTRL_WAIT(4, 1)
    S_FFMA_R            R21, R6, R45, R21, CTRL_ALU(1)
    S_FFMA_R            R22, R6, R46, R22, CTRL_ALU(1)
    S_FFMA_R            R23, R6, R47, R23, CTRL_ALU(3)

    S_FFMA_R            R20, R7, R48, R20, CTRL_WAIT(8, 1)
    S_FFMA_R            R21, R7, R49, R21, CTRL_ALU(1)
    S_FFMA_R            R22, R7, R50, R22, CTRL_ALU(1)
    S_FFMA_R            R23, R7, R51, R23, CTRL_ALU(1)

    S_FADD_R            R25, R25, R54, CTRL_ALU(6)
    S_FADD_R            R25, R25, R55, CTRL_ALU(2)

    S_IADD3_I           R2, R2, 2048, RZ, CTRL_ALU(4)       ; next 4 K/V rows in SMEM
    S_IADD3_I           R1, R1, 4, RZ, CTRL_ALU(6)          ; j += 4
    S_ISETP_U32_R       CMP_LT, P3, R1, R26, CTRL_YLD(13)
    S_BRA               .gqa_vec4_lp, PRED_P3, CTRL_ALU(5)

    ; ========================================================================
    ; SCALAR CAUSAL TAIL (0..3 remaining tokens on the diagonal tile!)
    ; ========================================================================
.gqa_tail_chk:
    S_ISETP_U32_R       CMP_LT, P3, R1, R0, CTRL_YLD(13)
    S_BRA               .gqa_after_inner, PRED_NP3, CTRL_ALU(5)

.gqa_inner_lp:
    S_LDS_128           R28, R2, 0x0000, CTRL_WR(0, 1)
    S_LDS_128           R32, R2, 0x2000, CTRL_WR(1, 2)

    S_FMUL_R            R4, R16, R28, CTRL_WAIT(1, 6)
    S_FFMA_R            R4, R17, R29, R4, CTRL_ALU(6)
    S_FFMA_R            R4, R18, R30, R4, CTRL_ALU(6)
    S_FFMA_R            R4, R19, R31, R4, CTRL_ALU(6)

    S_SHFL_BFLY         R5, R4, 16, CTRL_WR(2, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R5, R4, 8, CTRL_WR(2, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R5, R4, 4, CTRL_WR(2, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(2, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R5, R4, 1, CTRL_WR(2, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(4, 6)
    S_FMUL_R            R4, R4, R42, CTRL_ALU(6)

    S_FMAX_R            R6, R24, R4, CTRL_ALU(6)
    S_FSUB_R            R7, R24, R6, CTRL_ALU(1)
    S_FSUB_R            R9, R4,  R6, CTRL_ALU(5)
    S_FMUL_I            R7, R7, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R9, R9, F32_LOG2E, CTRL_ALU(5)
    S_FMAX_R            R7, R7, R10, CTRL_ALU(1)
    S_FMAX_R            R9, R9, R10, CTRL_ALU(5)
    S_MUFU              MUFU_EX2, R7, R7, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R9, R9, CTRL_WR(4, 2)

    S_MOV_R             R24, R6, CTRL_ALU(1)
    S_FFMA_R            R25, R25, R7, R9, CTRL_WAIT(24, 1)

    S_FMUL_R            R20, R20, R7, CTRL_WAIT(2, 1)
    S_FMUL_R            R21, R21, R7, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R7, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R7, CTRL_ALU(3)
    S_FFMA_R            R20, R9, R32, R20, CTRL_ALU(1)
    S_FFMA_R            R21, R9, R33, R21, CTRL_ALU(1)
    S_FFMA_R            R22, R9, R34, R22, CTRL_ALU(1)
    S_FFMA_R            R23, R9, R35, R23, CTRL_ALU(2)

    S_IADD3_I           R2, R2, 512, RZ, CTRL_ALU(4)
    S_IADD3_I           R1, R1, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R1, R0, CTRL_YLD(13)
    S_BRA               .gqa_inner_lp, PRED_P3, CTRL_ALU(5)

.gqa_after_inner:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R43, R43, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, R43, R15, CTRL_YLD(13)
    S_BRA               .gqa_tile_lp, PRED_P4, CTRL_ALU(5)

    ; ========================================================================
    ; FUSED Q8_0 QUANTIZATION EPILOGUE (writes PX_Q8 & PX_SC directly!)
    ; Each 32-element Q8_0 block = 8 consecutive lanes x 4 floats (R20..R23)!
    ; ========================================================================
    S_EXIT              PRED_NP0, CTRL_ALU(5)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(0, 4)   ; inv_l = 1/l

    ; Normalize o0..o3 = o0..o3 * inv_l
    S_FMUL_R            R20, R20, R25, CTRL_WAIT(1, 1)
    S_FMUL_R            R21, R21, R25, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R25, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R25, CTRL_ALU(PAD120(3, 1))

%if OUT_HALF
    ; The O projection consumes half pairs in HMMA operand order.
    S_F32_TO_F16_PACK R24, R21, R20, CTRL_ALU(1)
    S_F32_TO_F16_PACK R25, R23, R22, CTRL_ALU(6)
    S_MOV_C0            R0, 0x160, CTRL_ALU(1)              ; out_patt_va
    S_MOV_C0            R1, 0x164, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(4)              ; q_dim
    S_SHF_R_U32_I       R9, R41, 2, CTRL_ALU(6)             ; lane * 4
    S_IMAD_I R10, R11, 128, R9, CTRL_ALU(6)
    HMMA_B_ADDRESS R0, R0, R12, R10, R7, R26
    S_STG_E R0, 0, R24, CTRL_ALU(1)
    S_STG_E R0, 16, R25, CTRL_ALU(6)
%else
    ; Local max-abs across 4 floats -> R4
    S_FMAX_ABS_R        R4, RZ, R20, CTRL_ALU(1)
    S_FMAX_ABS_R        R5, RZ, R21, CTRL_ALU(5)
    S_FMAX_ABS_R        R4, R4, R22, CTRL_ALU(1)
    S_FMAX_ABS_R        R5, R5, R23, CTRL_ALU(5)
    S_FMAX_R            R4, R4, R5,  CTRL_ALU(6)

    ; 8-lane sub-warp butterfly reduction (xor 4, 2, 1 -> exact 32-float Q8_0 block!)
    S_SHFL_BFLY         R5, R4, 4, CTRL_WR(1, 2)
    S_FMAX_R            R4, R4, R5, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(1, 2)
    S_FMAX_R            R4, R4, R5, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R5, R4, 1, CTRL_WR(1, 2)
    S_FMAX_R            R4, R4, R5, CTRL_WAIT(2, 6)         ; R4 = amax(32 floats)

    ; sc = amax / 127.0f (R5), inv_sc = (amax > 0) ? 127.0f / amax : 0.0f (R6)
    S_FMUL_I            R5, R4, F32_INV_127, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R6, R4, CTRL_WR(1, 4)
    S_FSETP_R           CMP_GT, P5, R4, RZ, CTRL_YLD(13)
    S_FSEL_R            R6, R6, RZ, P5, CTRL_WAIT(2, 6)
    S_FMUL_I            R6, R6, F32_127, CTRL_ALU(6)

    ; Quantize R20..R23 -> clamp(round(o * inv_sc), -127, 127) and pack 4x s8 -> 1 u32!
    S_FMUL_R            R20, R20, R6, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R6, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R6, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R6, CTRL_ALU(3)
    S_F2I_S32_RN        R20, R20, CTRL_WR(0, 1)
    S_F2I_S32_RN        R21, R21, CTRL_WR(1, 1)
    S_F2I_S32_RN        R22, R22, CTRL_WR(2, 1)
    S_F2I_S32_RN        R23, R23, CTRL_WR(4, 2)
    S_IMIN_S32_I        R20, R20, 127, CTRL_WAIT(23, 1)
    S_IMIN_S32_I        R21, R21, 127, CTRL_ALU(1)
    S_IMIN_S32_I        R22, R22, 127, CTRL_ALU(1)
    S_IMIN_S32_I        R23, R23, 127, CTRL_ALU(3)
    S_IMAX_S32_I        R20, R20, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R21, R21, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R22, R22, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R23, R23, -127, CTRL_ALU(5)
    S_PRMT_I            R20, R20, 0x0040, R21, CTRL_ALU(1)  ; {0, 0, q1, q0}
    S_PRMT_I            R22, R22, 0x0040, R23, CTRL_ALU(5)  ; {0, 0, q3, q2}
    S_PRMT_I            R20, R20, 0x5410, R22, CTRL_ALU(6)  ; {q3, q2, q1, q0}

    ; Store coalesced u32 -> PX_Q8[b, q_h*128 + lane*4] (R41>>2 = lane*4!)
    S_MOV_C0            R0, 0x160, CTRL_ALU(1)              ; px_q8_va
    S_MOV_C0            R1, 0x164, CTRL_ALU(1)
    S_MOV_C0            R2, 0x168, CTRL_ALU(1)              ; px_sc_va
    S_MOV_C0            R3, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(6)              ; q_dim (2048)

    S_SHF_R_U32_I       R9, R41, 2, CTRL_ALU(4)             ; lane * 4
    S_IMAD_R            R10, R12, R7, RZ, CTRL_ALU(6)       ; b * q_dim
    S_IMAD_I            R10, R11, 128, R10, CTRL_ALU(6)     ; + q_h * 128
    S_IADD3_R           R10, R10, R9, RZ, CTRL_ALU(6)       ; + lane * 4
    S_IMAD_WIDE_U32_I   R0, R10, 1, R0, CTRL_ALU(6)
    S_STG_E             R0, 0, R20, CTRL_ALU(2)             ; coalesced 32-bit Q8 store!

    ; Store scale -> PX_SC[b, q_h*4 + (lane>>3)] from (lane & 7) == 0 (R41 & 0x70 == 0!)
    S_LOP3_I            R9, R41, 0x70, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R9, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R7, R7, 5, CTRL_ALU(6)              ; q_dim >> 5 (64 blocks)
    S_SHF_R_U32_I       R9, R41, 7, CTRL_ALU(6)             ; blk_in_head = lane >> 3 (0..3)
    S_IMAD_R            R10, R12, R7, RZ, CTRL_ALU(6)       ; b * (q_dim >> 5)
    S_IMAD_I            R10, R11, 4, R10, CTRL_ALU(6)       ; + q_h * 4
    S_IADD3_R           R10, R10, R9, RZ, CTRL_ALU(6)       ; + blk_in_head
    S_IMAD_WIDE_U32_I   R2, R10, 4, R2, CTRL_ALU(6)
    S_STG_E             R2, 0, R5, CTRL_ALU(6), PRED_P5
%endif

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%assign CACHE_HALF 1
%endrep
%assign OUT_HALF 1
%endrep


; ============================================================================
; PREFILL KERNEL 7B: k_causal_gqa_hmma_batch
; Hand-Assembled Ampere SM86 FP16 Tensor Core (HMMA.16816.F32.F16) FlashAttention-2
; with Fused Q8_0 Quantization Epilogue! (71 TFLOPS FP16->FP32 on RTX 3090!)
;
; Tile: Br=16 Q-tokens x Bc=16 KV-tokens x D=128, 2 GQA Q-heads/CTA (64 threads = 2 warps!)
;   - Warp 0 owns Q-head h0 = 2*ctaid.x, Warp 1 owns Q-head h1 = 2*ctaid.x + 1
;   - Both warps share the exact same KV head kh = ctaid.x -> 2x KV bandwidth reuse!
;   - O[16, 128] lives 100% in FP32 registers R60..R123 (16 x 4-aligned HMMA tiles!)
;   - Q*att_scale, K, V staged as 8 x [16, 32B] XOR-swizzled FP16 subtiles (4KB each):
;       0x0000..0x0FFF: smem_Q0 (4KB)
;       0x1000..0x1FFF: smem_Q1 (4KB)
;       0x2000..0x2FFF: smem_K  (4KB)
;       0x3000..0x3FFF: smem_V  (4KB) -> 16 KB total (0x4000 -> 4 CTAs/SM @ 64KB!)
;   - S = Q @ K^T: 8x LDSM.16.M88.4 (Q) + 8x LDSM.16.M88.4 (K) + 16x HMMA.16816.F32!
;   - P goes straight from S0/S1 -> 4x F2FP.PACK_AB -> HMMA A-fragment (zero SMEM roundtrip!)
;   - O += P @ V: 8x LDSM.16.MT88.4 (transposed V!) + 16x HMMA.16816.F32 (4-way rotated!)
;   - Fused Q8_0 epilogue quantizes O directly in registers via 2x SHFL_BFLY + I2IP.S8.S32.SAT
;     -> STS.U16 -> BAR.SYNC -> coalesced 128-bit STG.E.128 to PX_Q8 + STG.E to PX_SC!
;
;   grid_x = n_heads / 2 (8), grid_y = ceil(B / 16), block_x = 64, regs = 128, shmem = 0x4000
;   Identical cbuf0 ABI to k_causal_gqa_batch!
; ============================================================================
%define F32_NEG_1E20    0xe0ad78ec  ; -1.0e20f (safe m init)
%define F32_NEG_1P6E30  0xf1a00000  ; -1.58e30f (masked score)

; Helper macro: cooperatively load [16, 128] FP32 -> [16, 128] FP16 XOR-swizzled SMEM
;   %1 = global ptr lo reg (R32 for K, R34 for V)
;   %2 = SMEM offset from R39 (0 for K, 0x1000 for V)
;   Requires P0 = (t_base + r_kv <= max_kv_cta). Clobbers R40..R55.
%macro HMMA_LOAD_KV_TILE 2
%if CACHE_HALF
    %assign sub_tile 0
    %rep 4
        S_LDG_E_128 R40,%1,(64*sub_tile),CTRL_WR_WAIT(0,32,4),PRED_P0
        S_MOV_I R40,0,CTRL_ALU(1),PRED_NP0
        S_MOV_I R41,0,CTRL_ALU(1),PRED_NP0
        S_MOV_I R42,0,CTRL_ALU(1),PRED_NP0
        S_MOV_I R43,0,CTRL_ALU(6),PRED_NP0
        S_STS_128 R39,(%2+1024*sub_tile),R40,CTRL_RD_WAIT(5,1,2)
        %assign sub_tile sub_tile+1
    %endrep
%else
    ; Chunks j=0,1 (d=0..63 -> smem +0, +1024): 4 parallel LDG.E.128!
    S_LDG_E_128         R40, %1, 0,   CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R44, %1, 16,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R48, %1, 128, CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128         R52, %1, 144, CTRL_WR(1, 2), PRED_P0

    S_F32_TO_F16_PACK   R40, R41, R40, CTRL_WAIT(1, 1), PRED_P0
    S_F32_TO_F16_PACK   R41, R43, R42, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R42, R45, R44, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R43, R47, R46, CTRL_ALU(1), PRED_P0
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R43, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R39, (%2 + 0), R40, CTRL_RD(5, 1)

    S_F32_TO_F16_PACK   R48, R49, R48, CTRL_WAIT(2, 1), PRED_P0
    S_F32_TO_F16_PACK   R49, R51, R50, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R50, R53, R52, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R51, R55, R54, CTRL_ALU(1), PRED_P0
    S_MOV_I             R48, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R49, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R50, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R51, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R39, (%2 + 1024), R48, CTRL_RD(5, 2)

    ; Chunks j=2,3 (d=64..127 -> smem +2048, +3072): wait bar 5 before reusing R40..R55!
    S_LDG_E_128         R40, %1, 256, CTRL_WR_WAIT(0, 32, 1), PRED_P0
    S_LDG_E_128         R44, %1, 272, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R48, %1, 384, CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128         R52, %1, 400, CTRL_WR(1, 2), PRED_P0

    S_F32_TO_F16_PACK   R40, R41, R40, CTRL_WAIT(1, 1), PRED_P0
    S_F32_TO_F16_PACK   R41, R43, R42, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R42, R45, R44, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R43, R47, R46, CTRL_ALU(1), PRED_P0
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R43, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R39, (%2 + 2048), R40, CTRL_RD(5, 1)

    S_F32_TO_F16_PACK   R48, R49, R48, CTRL_WAIT(2, 1), PRED_P0
    S_F32_TO_F16_PACK   R49, R51, R50, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R50, R53, R52, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R51, R55, R54, CTRL_ALU(1), PRED_P0
    S_MOV_I             R48, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R49, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R50, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R51, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R39, (%2 + 3072), R48, CTRL_RD(5, 2)
%endif
%endmacro

; SM120, FP16 cache: K and V tiles in one round trip. HMMA_LOAD_KV_TILE issues each
; LDG only after the previous STS has read its registers, so a 16-key tile costs eight
; dependent global loads. Here the four K loads (R40..R55, bar 0) and the four V loads
; (R0..R15, bar 1) issue together. R0..R15 hold only per-iteration LDSM/HMMA values and
; the epilogue re-reads its inputs, so they are free at the top of the loop.
;   Requires P0 as for HMMA_LOAD_KV_TILE. Clobbers R0..R15, R40..R55.
%ifdef SASS_SM120
%ifdef KV_TILE_AHEAD
; Private staging bank R128..159. P0 guards every 16-byte transaction,
; including the speculative iteration beyond the last causal tile.
%macro HMMA_FETCH_NEXT 0
    %assign _i 0
    %rep 4
        S_LDG_E_128 (128+4*_i),R32,(64*_i),CTRL_WR(0,1),PRED_P0
        S_LDG_E_128 (144+4*_i),R34,(64*_i),CTRL_WR(1,1),PRED_P0
        %assign _i _i+1
    %endrep
    %assign _i 128
    %rep 32
        S_MOV_I _i,0,CTRL_ALU(1),PRED_NP0
        %assign _i _i+1
    %endrep
    S_NOP CTRL_ALU(6)
%endmacro
%endif
%endif

%macro HMMA_LOAD_KV_TILES_F16 0
    S_LDG_E_128 R40,R32,0,CTRL_WR(0,1),PRED_P0
    S_LDG_E_128 R44,R32,64,CTRL_WR(0,1),PRED_P0
    S_LDG_E_128 R48,R32,128,CTRL_WR(0,1),PRED_P0
    S_LDG_E_128 R52,R32,192,CTRL_WR(0,1),PRED_P0
    S_LDG_E_128 R0,R34,0,CTRL_WR(1,1),PRED_P0
    S_LDG_E_128 R4,R34,64,CTRL_WR(1,1),PRED_P0
    S_LDG_E_128 R8,R34,128,CTRL_WR(1,1),PRED_P0
    S_LDG_E_128 R12,R34,192,CTRL_WR(1,1),PRED_P0
    %assign kv_zi 40
    %rep 16
        S_MOV_I kv_zi,0,CTRL_ALU(1),PRED_NP0
        %assign kv_zi kv_zi+1
    %endrep
    %assign kv_zi 0
    %rep 15
        S_MOV_I kv_zi,0,CTRL_ALU(1),PRED_NP0
        %assign kv_zi kv_zi+1
    %endrep
    S_MOV_I R15,0,CTRL_ALU(6),PRED_NP0
    S_STS_128 R39,0x0000,R40,CTRL_RD_WAIT(5,1,1)
    S_STS_128 R39,0x0400,R44,CTRL_RD(5,1)
    S_STS_128 R39,0x0800,R48,CTRL_RD(5,1)
    S_STS_128 R39,0x0c00,R52,CTRL_RD(5,1)
    S_STS_128 R39,0x1000,R0,CTRL_RD_WAIT(5,2,1)
    S_STS_128 R39,0x1400,R4,CTRL_RD(5,1)
    S_STS_128 R39,0x1800,R8,CTRL_RD(5,1)
    S_STS_128 R39,0x1c00,R12,CTRL_RD(5,2)
%endmacro

; Helper macro: quantize one 32-float Q8_0 block (8 floats/lane across 4 lanes t=0..3)
;   %1 = base O reg (60 + 16*blk + row_off, where row_off=0 for row0, 2 for row1)
;   %2 = smem_out base reg for this row (R24 or R25)
;   %3 = blk index (0..3)
;   %4 = global PX_SC base ptr lo reg (R26 or R28)
;   %5 = predicate for storing PX_SC (PRED_P5 or PRED_P6)
;   Clobbers R0..R11, P0.
%macro HMMA_QUANT_BLK 5
    S_FMAX_ABS_R        R0, RZ, (%1 + 0), CTRL_ALU(1)
    S_FMAX_ABS_R        R1, RZ, (%1 + 4), CTRL_ALU(1)
    S_FMAX_ABS_R        R2, RZ, (%1 + 8), CTRL_ALU(1)
    S_FMAX_ABS_R        R3, RZ, (%1 + 12), CTRL_ALU(6)
    S_FMAX_ABS_R        R0, R0, (%1 + 1), CTRL_ALU(1)
    S_FMAX_ABS_R        R1, R1, (%1 + 5), CTRL_ALU(1)
    S_FMAX_ABS_R        R2, R2, (%1 + 9), CTRL_ALU(1)
    S_FMAX_ABS_R        R3, R3, (%1 + 13), CTRL_ALU(6)
    S_FMAX_R            R0, R0, R1, CTRL_ALU(1)
    S_FMAX_R            R2, R2, R3, CTRL_ALU(6)
    S_FMAX_R            R0, R0, R2, CTRL_ALU(6)
    ; 2x SHFL_BFLY across 4-lane quad (t=0..3 = exact 32-float Q8_0 block!)
    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(0, 4)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 1, CTRL_WR(0, 4)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)         ; R0 = amax

    S_FMUL_I            R1, R0, F32_INV_127, CTRL_ALU(6)    ; scale = amax / 127
    S_STG_E             %4, ((%3) * 4), R1, CTRL_RD(3, 1), %5 ; PX_SC[b, h*4 + blk]
    S_FSETP_R           CMP_GT, P0, R0, RZ, CTRL_ALU(6)     ; P0 = (amax > 0)
    S_MUFU              MUFU_RCP, R2, R0, CTRL_WR(0, 4)
    S_FMUL_I            R2, R2, F32_127, CTRL_WAIT(1, 6)    ; 127 / amax
    S_FSEL_R            R2, R2, RZ, P0, CTRL_ALU(6)         ; inv_scale

    ; Scale all 8 floats -> F2I.RN (distinct wr_bars!) -> clamp >= -127 -> I2IP.S8.S32.SAT -> STS.U16!
    S_FMUL_R            R4,  (%1 + 0),  R2, CTRL_WAIT(WB120(32), 1) ; SM120: previous block's STS read R4..R11
    S_FMUL_R            R5,  (%1 + 1),  R2, CTRL_ALU(1)
    S_FMUL_R            R6,  (%1 + 4),  R2, CTRL_ALU(1)
    S_FMUL_R            R7,  (%1 + 5),  R2, CTRL_ALU(1)
    S_FMUL_R            R8,  (%1 + 8),  R2, CTRL_ALU(1)
    S_FMUL_R            R9,  (%1 + 9),  R2, CTRL_ALU(1)
    S_FMUL_R            R10, (%1 + 12), R2, CTRL_ALU(1)
    S_FMUL_R            R11, (%1 + 13), R2, CTRL_ALU(6)

    S_F2I_S32_RN        R4,  R4,  CTRL_WR(0, 1)
    S_F2I_S32_RN        R5,  R5,  CTRL_WR(1, 1)
    S_F2I_S32_RN        R6,  R6,  CTRL_WR(2, 1)
    S_F2I_S32_RN        R7,  R7,  CTRL_WR(4, 2)
    S_IMAX_S32_I        R4, R4, -127, CTRL_WAIT(23, 1)
    S_IMAX_S32_I        R5, R5, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R6, R6, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R7, R7, -127, CTRL_ALU(6)
    S_I2IP_S8_S32_SAT   R4, R5, R4, RZ, CTRL_ALU(1)         ; bytes (2t, 2t+1)
    S_I2IP_S8_S32_SAT   R6, R7, R6, RZ, CTRL_ALU(6)         ; bytes (8+2t, 8+2t+1)
    S_STS_U16           %2, ((%3)*32 + 0), R4, CTRL_RD(RB120(5), 1)
    S_STS_U16           %2, ((%3)*32 + 8), R6, CTRL_RD(RB120(5), 1)

    S_F2I_S32_RN        R8,  R8,  CTRL_WR(0, 1)
    S_F2I_S32_RN        R9,  R9,  CTRL_WR(1, 1)
    S_F2I_S32_RN        R10, R10, CTRL_WR(2, 1)
    S_F2I_S32_RN        R11, R11, CTRL_WR(4, 2)
    S_IMAX_S32_I        R8,  R8,  -127, CTRL_WAIT(23, 1)
    S_IMAX_S32_I        R9,  R9,  -127, CTRL_ALU(1)
    S_IMAX_S32_I        R10, R10, -127, CTRL_ALU(1)
    S_IMAX_S32_I        R11, R11, -127, CTRL_ALU(6)
    S_I2IP_S8_S32_SAT   R8,  R9,  R8,  RZ, CTRL_ALU(1)      ; bytes (16+2t, 16+2t+1)
    S_I2IP_S8_S32_SAT   R10, R11, R10, RZ, CTRL_ALU(6)      ; bytes (24+2t, 24+2t+1)
    S_STS_U16           %2, ((%3)*32 + 16), R8,  CTRL_RD(RB120(5), 1)
    S_STS_U16           %2, ((%3)*32 + 24), R10, CTRL_RD_WAIT(RB120(5), 8, 4)
%endmacro

align 256
%assign OUT_HALF 0
%rep 2
%assign CACHE_HALF 0
%rep 2
%if OUT_HALF
%if CACHE_HALF
global k_causal_gqa_hmma_batch_f16_outf16
k_causal_gqa_hmma_batch_f16_outf16:
%else
global k_causal_gqa_hmma_batch_outf16
k_causal_gqa_hmma_batch_outf16:
%endif
%else
%if CACHE_HALF
global k_causal_gqa_hmma_batch_f16
k_causal_gqa_hmma_batch_f16:
%else
k_causal_gqa_hmma_batch:
%endif
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)         ; tid = 0..63
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)       ; kh = 0..7 (KV head)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 4)       ; b_tile = 0..ceil(B/16)-1
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)        ; lane = 0..31

    ; Zero all 64 FP32 O accumulators (R60..R123) while S2R completes!
    %assign hmma_oi 60
    %rep 64
        S_MOV_I         hmma_oi, F32_ZERO, CTRL_ALU(1)
        %assign hmma_oi hmma_oi+1
    %endrep

    ; Initialize online softmax state: m0=m1=-1e20, l0=l1=0
    S_MOV_I             R20, F32_NEG_1E20, CTRL_ALU(1)      ; m0
    S_MOV_I             R21, F32_NEG_1E20, CTRL_ALU(1)      ; m1
    S_MOV_I             R22, F32_ZERO, CTRL_ALU(1)          ; l0
    S_MOV_I             R23, F32_ZERO, CTRL_ALU(1)          ; l1
    S_MOV_I             R56, 1, CTRL_ALU(1)                 ; const 1
    S_MOV_I             R58, F32_LOG2E, CTRL_ALU(1)         ; log2(e)
    S_MOV_C0            R59, 0x1a0, CTRL_ALU(1)             ; att_scale (1/sqrt(128))

    ; Load state_va -> B (R4) and start_pos (R5)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(6)
    S_LDG_E             R4, R6, 16, CTRL_WR(4, 1)           ; B
    S_LDG_E             R5, R6, 20, CTRL_WR(4, 4)           ; start_pos

    ; Compute warp w = tid>>5 (0..1), q_h = kh*2 + w, b_base = ctaid.y * 16 (wait S2R bars 0..3 = 15)
    S_SHF_R_U32_I       R8,  R0, 5, CTRL_WAIT(15, 6)        ; w = 0..1
    S_SHL_I             R9,  R1, 1, CTRL_ALU(6)             ; kh * 2
    S_IADD3_R           R9,  R9, R8, RZ, CTRL_ALU(6)        ; q_h = 2*kh + w
    S_MOV_C0 R17,0x1a4,CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ,P1,R17,1,CTRL_YLD(13)
    S_SEL_R R9,R1,R9,P1,CTRL_ALU(6)
    S_IMAD_R R1,R1,R17,RZ,CTRL_ALU(6)
    S_MOV_C0 R17,0x19c,CTRL_ALU(6)
    S_IMAD_R R1,R1,R17,RZ,CTRL_ALU(6)
    S_SHF_R_U32_I R1,R1,16,CTRL_ALU(6)
    S_SHL_I             R10, R2, 4, CTRL_ALU(6)             ; b_base = ctaid.y * 16

    ; Wait bar 4 (mask=16) for B (R4) & start_pos (R5)
    ;   R57 = start_pos + b_base (lowest query pos in CTA -> fast interior tile check!)
    ;   R29 = max_kv_cta = start_pos + min(B - 1, b_base + 15)
    S_IADD3_R           R57, R5, R10, RZ, CTRL_WAIT(16, 6)  ; start_pos + b_base
    S_IADD3_I           R11, R4, -1, RZ, CTRL_ALU(6)        ; B - 1
    S_IADD3_I           R12, R10, 15, RZ, CTRL_ALU(6)       ; b_base + 15
    S_ISETP_U32_R       CMP_LT, P0, R12, R11, CTRL_YLD(13)
    S_SEL_R             R11, R12, R11, P0, CTRL_ALU(6)      ; min(B-1, b_base+15)
    S_IADD3_R           R29, R5, R11, RZ, CTRL_ALU(4)       ; max_kv_cta

    ; Per-lane query positions: g = lane>>2 (0..7) -> q0_pos (R30), q1_pos (R31)
    S_SHF_R_U32_I       R12, R3, 2, CTRL_ALU(6)             ; g = 0..7
    S_IADD3_R           R30, R57, R12, RZ, CTRL_ALU(6)      ; q0_pos = start_pos + b_base + g
    S_IADD3_I           R31, R30, 8, RZ, CTRL_ALU(4)        ; q1_pos = q0_pos + 8

    ; --- PROLOGUE: Each warp loads its Q[16, 128] * att_scale -> smem_Q[w] (4KB FP16) ---
    ; Warp-private: r_q = lane>>1 (0..15), h_q = lane&1 (0..1), loop sub = 0..7
    S_SHF_R_U32_I       R13, R3, 1, CTRL_ALU(6)             ; r_q = 0..15
    S_LOP3_I            R14, R3, 1, LOP3_AND, CTRL_ALU(6)   ; h_q = 0..1
    S_IADD3_R           R15, R10, R13, RZ, CTRL_ALU(6)      ; b_q = b_base + r_q
    S_ISETP_U32_R       CMP_LT, P0, R15, R4, CTRL_YLD(13)   ; P0 = (b_q < B)

    ; g_q_ptr (R32:R33) = pqkv_va + (b_q * qkv_dim + q_h * 128 + h_q * 8) * 4
    S_MOV_C0            R32, 0x170, CTRL_ALU(1)
    S_MOV_C0            R33, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(6)             ; qkv_dim (4096)
    S_IMAD_R            R17, R15, R16, RZ, CTRL_ALU(6)      ; b_q * qkv_dim
    S_IMAD_I            R17, R9, 128, R17, CTRL_ALU(6)      ; + q_h * 128
    S_IMAD_I            R17, R14, 8, R17, CTRL_ALU(6)       ; + h_q * 8
    S_IMAD_WIDE_U32_I   R32, R17, 4, R32, CTRL_ALU(6)

    ; s_q_st (R18) = w*0x1000 + r_q*32 + (h_q ^ ((r_q>>2)&1))*16
    S_SHF_R_U32_I       R19, R13, 2, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R14, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R18, R13, 32, R19, CTRL_ALU(6)
    S_SHL_I             R19, R8, 12, CTRL_ALU(6)            ; w * 0x1000
    S_IADD3_R           R18, R18, R19, RZ, CTRL_ALU(6)      ; s_q_st
    S_MOV_I             R19, 0, CTRL_ALU(6)                 ; sub = 0..7

.hmma_load_q_lp:
    S_LDG_E_128         R40, R32, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R44, R32, 16, CTRL_WR(0, 4), PRED_P0
    S_FMUL_R            R40, R40, R59, CTRL_WAIT(1, 1), PRED_P0
    S_FMUL_R            R41, R41, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R42, R42, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R43, R43, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R44, R44, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R45, R45, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R46, R46, R59, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R47, R47, R59, CTRL_ALU(4), PRED_P0
    S_F32_TO_F16_PACK   R40, R41, R40, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R41, R43, R42, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R42, R45, R44, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   R43, R47, R46, CTRL_ALU(1), PRED_P0
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R43, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R18, 0, R40, CTRL_RD(5, 2)
    ; Wait bar 5 (mask=32) before advancing R32:R33 / R18 (also LDG already done via WAIT(1)!)
    S_IMAD_WIDE_U32_I   R32, R56, 64, R32, CTRL_WAIT(32, 1)
    S_IADD3_I           R18, R18, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R19, 8, CTRL_YLD(13)
    S_BRA               .hmma_load_q_lp, PRED_P1, CTRL_ALU(5)

    ; --- Setup persistent K/V global pointers & LDSM/STS SMEM pointers ---
    ; Cooperative K/V load (64 threads): r_kv = tid>>2 (0..15), c_kv = tid&3 (0..3)
    ;   sub0 = c_kv>>1 (0..1), h_kv = c_kv&1 (0..1)
    ;   R39 = s_kv_st = 0x2000 + sub0*512 + r_kv*32 + (h_kv ^ ((r_kv>>2)&1))*16
    S_SHF_R_U32_I       R13, R0, 2, CTRL_ALU(6)             ; r_kv = 0..15
    S_LOP3_I            R14, R0, 3, LOP3_AND, CTRL_ALU(6)   ; c_kv = 0..3
    S_SHF_R_U32_I       R15, R14, 1, CTRL_ALU(6)            ; sub0 = 0..1
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(6)  ; h_kv = 0..1
    S_SHF_R_U32_I       R17, R13, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R13, 32, R17, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 512, R17, CTRL_ALU(6)
    S_IADD3_I           R39, R17, 0x2000, RZ, CTRL_ALU(4)   ; s_kv_st (K at +0, V at +0x1000)

    ; g_k_ptr (R32:R33) = k_cache_l + kh*kv_head_stride + r_kv*512 + c_kv*32
    ; g_v_ptr (R34:R35) = v_cache_l + kh*kv_head_stride + r_kv*512 + c_kv*32
    S_MOV_C0            R32, 0x178, CTRL_ALU(1)
    S_MOV_C0            R33, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x180, CTRL_ALU(1)
    S_MOV_C0            R35, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(6)             ; kv_head_stride
    S_IMAD_R            R17, R1, R16, RZ, CTRL_ALU(6)       ; kh * kv_head_stride
    S_IMAD_I            R17, R13, (512 >> CACHE_HALF), R17, CTRL_ALU(6)     ; + r_kv * 512
    S_IMAD_I            R17, R14, (32 >> CACHE_HALF), R17, CTRL_ALU(6)      ; + c_kv * 32
    S_IMAD_WIDE_U32_I   R32, R17, 1, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R17, 1, R34, CTRL_ALU(4)

    ; R36 = s_q_ldsm = w*0x1000 + (lane&15)*32 + ((lane>>4) ^ (((lane&15)>>2)&1))*16
    ; R38 = s_v_ldsm = 0x3000   + (lane&15)*32 + ((lane>>4) ^ (((lane&15)>>2)&1))*16
    S_LOP3_I            R15, R3, 15, LOP3_AND, CTRL_ALU(6)  ; r_l = lane & 15
    S_SHF_R_U32_I       R16, R3, 4, CTRL_ALU(6)             ; h_l = lane >> 4
    S_SHF_R_U32_I       R17, R15, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 32, R17, CTRL_ALU(6)      ; common [16,32B] offset
    S_SHL_I             R18, R8, 12, CTRL_ALU(6)            ; w * 0x1000
    S_IADD3_R           R36, R18, R17, RZ, CTRL_ALU(1)      ; s_q_ldsm
    S_IADD3_I           R38, R17, 0x3000, RZ, CTRL_ALU(4)   ; s_v_ldsm

    ; R37 = s_k_ldsm = 0x2000 + r_k*32 + (((lane>>3)&1) ^ ((r_k>>2)&1))*16
    ;   where r_k = (lane & 7) + ((lane >> 4) * 8) -> packs K0(R4..R5) & K1(R6..R7) in ONE LDSM.x4!
    S_LOP3_I            R15, R3, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R15, R16, 8, R15, CTRL_ALU(6)       ; r_k = (lane&7) + (lane>>4)*8
    S_SHF_R_U32_I       R16, R3, 3, CTRL_ALU(6)
    S_LOP3_I            R16, R16, 1, LOP3_AND, CTRL_ALU(6)  ; (lane>>3)&1
    S_SHF_R_U32_I       R17, R15, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 32, R17, CTRL_ALU(6)
    S_IADD3_I           R37, R17, 0x2000, RZ, CTRL_ALU(4)   ; s_k_ldsm

    ; Keep R59 = r_kv (0..15, replaces att_scale now that Q is pre-scaled!)
    ; Keep R28 = t_base = 0 (steps by +16 while t_base <= max_kv_cta!)
    S_MOV_R             R59, R13, CTRL_ALU(1)               ; R59 = r_kv (tid >> 2)
    S_MOV_I             R28, 0, CTRL_ALU(6)                 ; t_base = 0
    S_BAR_SYNC          CTRL_ALU(6)                         ; publish smem_Q0 & smem_Q1

    ; ========================================================================
    ; MAIN KV-TILE LOOP (Bc = 16): t_base = 0, 16, ..., <= max_kv_cta
    ; ========================================================================
%assign PIPE_KV 0
%ifdef KV_TILE_AHEAD
%ifdef SASS_SM120
%assign PIPE_KV CACHE_HALF
%endif
%endif
%if PIPE_KV
    ; Prime once. Backedges arrive after the previous iteration's QK drain.
    S_ISETP_U32_R CMP_LE, P0, R59, R29, CTRL_YLD(13)
    HMMA_FETCH_NEXT
    S_NOP CTRL_WAIT(3,6)
.hmma_kv_lp:
    %assign _i 0
    %rep 8
        S_STS_128 R39,(0x400*_i),(128+4*_i),CTRL_RD(5,2)
        %assign _i _i+1
    %endrep
%else
.hmma_kv_lp:
    ; P0 = (t_base + r_kv <= max_kv_cta)
    S_IADD3_R           R40, R28, R59, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R40, R29, CTRL_YLD(13)

    ; Cooperatively load K -> 0x2000..0x2FFF and V -> 0x3000..0x3FFF (FP32 -> FP16)
%ifdef SASS_SM120
%define HMMA_KV_ONE_TRIP CACHE_HALF
%else
%define HMMA_KV_ONE_TRIP 0
%endif
%if HMMA_KV_ONE_TRIP
    HMMA_LOAD_KV_TILES_F16
%else
    HMMA_LOAD_KV_TILE   R32, 0x0000
    ; Wait bar 5 (mask=32) before reusing R40..R55 for V!
    S_NOP               CTRL_WAIT(32, 1)
    HMMA_LOAD_KV_TILE   R34, 0x1000
%endif
%endif
    ; Wait bar 5 (mask=32) before advancing K/V pointers by 16*512 = 8192 bytes!
    S_IMAD_WIDE_U32_I   R32, R56, (8192 >> CACHE_HALF), R32, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R34, R56, (8192 >> CACHE_HALF), R34, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                         ; publish smem_K & smem_V!

%if PIPE_KV
    ; QK uses scoreboards 2..5; overlap the next global reads on 0 and 1.
    S_IADD3_R R40, R28, R59, RZ, CTRL_ALU(6)
    S_IADD3_I R40, R40, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LE, P0, R40, R29, CTRL_YLD(13)
    HMMA_FETCH_NEXT
%endif
    ; --- 1. S = Q @ K^T ([16,128] @ [128,16] -> S0=R8..R11, S1=R12..R15): 16 HMMAs! ---
    ; Double-buffered LDSM (R0..R7 on bars 2+3, R40..R47 on bars 4+5), >=26c HMMA chain!
    S_LDSM_16_M88_4     R0,  R36, 0x000, CTRL_WR(2, 1)      ; Q[0]
    S_LDSM_16_M88_4     R4,  R37, 0x000, CTRL_WR(3, 1)      ; K[0]

    S_LDSM_16_M88_4     R40, R36, 0x200, CTRL_WR(4, 1)      ; Q[1]
    S_LDSM_16_M88_4     R44, R37, 0x200, CTRL_WR(5, 1)      ; K[1]
    S_HMMA_16816_F32    R8,  R0,  R4,  RZ, CTRL_WAIT_YLD(12, 12)
    S_HMMA_16816_F32    R12, R0,  R6,  RZ, CTRL_YLD(12)

    S_LDSM_16_M88_4     R0,  R36, 0x400, CTRL_WR(2, 1)      ; Q[2]
    S_LDSM_16_M88_4     R4,  R37, 0x400, CTRL_WR(3, 1)      ; K[2]
    S_HMMA_16816_F32    R8,  R40, R44, R8,  CTRL_WAIT_YLD(48, 12)
    S_HMMA_16816_F32    R12, R40, R46, R12, CTRL_YLD(12)

    S_LDSM_16_M88_4     R40, R36, 0x600, CTRL_WR(4, 1)      ; Q[3]
    S_LDSM_16_M88_4     R44, R37, 0x600, CTRL_WR(5, 1)      ; K[3]
    S_HMMA_16816_F32    R8,  R0,  R4,  R8,  CTRL_WAIT_YLD(12, 12)
    S_HMMA_16816_F32    R12, R0,  R6,  R12, CTRL_YLD(12)

    S_LDSM_16_M88_4     R0,  R36, 0x800, CTRL_WR(2, 1)      ; Q[4]
    S_LDSM_16_M88_4     R4,  R37, 0x800, CTRL_WR(3, 1)      ; K[4]
    S_HMMA_16816_F32    R8,  R40, R44, R8,  CTRL_WAIT_YLD(48, 12)
    S_HMMA_16816_F32    R12, R40, R46, R12, CTRL_YLD(12)

    S_LDSM_16_M88_4     R40, R36, 0xa00, CTRL_WR(4, 1)      ; Q[5]
    S_LDSM_16_M88_4     R44, R37, 0xa00, CTRL_WR(5, 1)      ; K[5]
    S_HMMA_16816_F32    R8,  R0,  R4,  R8,  CTRL_WAIT_YLD(12, 12)
    S_HMMA_16816_F32    R12, R0,  R6,  R12, CTRL_YLD(12)

    S_LDSM_16_M88_4     R0,  R36, 0xc00, CTRL_WR(2, 1)      ; Q[6]
    S_LDSM_16_M88_4     R4,  R37, 0xc00, CTRL_WR(3, 1)      ; K[6]
    S_HMMA_16816_F32    R8,  R40, R44, R8,  CTRL_WAIT_YLD(48, 12)
    S_HMMA_16816_F32    R12, R40, R46, R12, CTRL_YLD(12)

    S_LDSM_16_M88_4     R40, R36, 0xe00, CTRL_WR(4, 1)      ; Q[7]
    S_LDSM_16_M88_4     R44, R37, 0xe00, CTRL_WR(5, 1)      ; K[7]
    S_HMMA_16816_F32    R8,  R0,  R4,  R8,  CTRL_WAIT_YLD(12, 12)
    S_HMMA_16816_F32    R12, R0,  R6,  R12, CTRL_YLD(12)

    S_HMMA_16816_F32    R8,  R40, R44, R8,  CTRL_WAIT_YLD(48, 12)
    S_HMMA_16816_F32    R12, R40, R46, R12, CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)                        ; S0 & S1 >= 24c ready!

%if PIPE_KV
    S_NOP CTRL_WAIT(3,1) ; drain before masking and softmax reuse 0/1
%endif
    ; --- 2. Causal Mask (skipped completely on all interior tiles where t_base+15 <= start_pos+b_base!) ---
    S_IADD3_I           R40, R28, 15, RZ, CTRL_ALU(6)       ; t_end = t_base + 15
    S_ISETP_U32_R       CMP_LE, P1, R40, R57, CTRL_YLD(13)  ; CTA-uniform!
    S_BRA               .hmma_softmax, PRED_P1, CTRL_ALU(5)

    ; Diagonal / tail tile: mask any kv_col > q_pos to -1.58e30f
    S_S2R               R45, SR_LANEID, CTRL_WR(0, 4)
    S_MOV_I             R40, F32_NEG_1P6E30, CTRL_ALU(1)
    S_LOP3_I            R41, R45, 3, LOP3_AND, CTRL_WAIT(1, 6) ; t = lane & 3
    S_IMAD_I            R41, R41, 2, R28, CTRL_ALU(6)       ; c0 = t_base + 2*t
    S_IADD3_I           R42, R41, 1, RZ, CTRL_ALU(1)        ; c1 = c0 + 1
    S_IADD3_I           R43, R41, 8, RZ, CTRL_ALU(1)        ; c2 = c0 + 8
    S_IADD3_I           R44, R41, 9, RZ, CTRL_ALU(6)        ; c3 = c0 + 9

    ; Row 0 (q0_pos = R30)
    S_ISETP_U32_R       CMP_GT, P1, R41, R30, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GT, P2, R42, R30, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GT, P3, R43, R30, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GT, P4, R44, R30, CTRL_YLD(13)
    S_MOV_R             R8,  R40, CTRL_ALU(1), PRED_P1
    S_MOV_R             R9,  R40, CTRL_ALU(1), PRED_P2
    S_MOV_R             R12, R40, CTRL_ALU(1), PRED_P3
    S_MOV_R             R13, R40, CTRL_ALU(1), PRED_P4

    ; Row 1 (q1_pos = R31)
    S_ISETP_U32_R       CMP_GT, P1, R41, R31, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GT, P2, R42, R31, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GT, P3, R43, R31, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GT, P4, R44, R31, CTRL_YLD(13)
    S_MOV_R             R10, R40, CTRL_ALU(1), PRED_P1
    S_MOV_R             R11, R40, CTRL_ALU(1), PRED_P2
    S_MOV_R             R14, R40, CTRL_ALU(1), PRED_P3
    S_MOV_R             R15, R40, CTRL_ALU(6), PRED_P4

.hmma_softmax:
    ; --- 3. Online Softmax (Row 0 & Row 1 interleaved: only 2 SHFL_BFLY per row!) ---
    S_FMAX_R            R40, R8,  R9,  CTRL_ALU(1)
    S_FMAX_R            R41, R12, R13, CTRL_ALU(1)
    S_FMAX_R            R42, R10, R11, CTRL_ALU(1)
    S_FMAX_R            R43, R14, R15, CTRL_ALU(4)
    S_FMAX_R            R40, R40, R41, CTRL_ALU(1)          ; row0 local max
    S_FMAX_R            R42, R42, R43, CTRL_ALU(4)          ; row1 local max

    S_SHFL_BFLY         R41, R40, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R43, R42, 2, CTRL_WR(1, 4)
    S_FMAX_R            R40, R40, R41, CTRL_WAIT(1, 1)
    S_FMAX_R            R42, R42, R43, CTRL_WAIT(2, 4)
    S_SHFL_BFLY         R41, R40, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R43, R42, 1, CTRL_WR(1, 4)
    S_FMAX_R            R40, R40, R41, CTRL_WAIT(1, 1)      ; row0 tile max
    S_FMAX_R            R42, R42, R43, CTRL_WAIT(2, 4)      ; row1 tile max

    ; new_m0 (R24) = max(m0, row0_max), new_m1 (R25) = max(m1, row1_max)
    S_FMAX_R            R24, R20, R40, CTRL_ALU(1)
    S_FMAX_R            R25, R21, R42, CTRL_ALU(4)

    ; alpha0 = exp2((m0 - new_m0)*LOG2E), alpha1 = exp2((m1 - new_m1)*LOG2E)
    S_FSUB_R            R40, R20, R24, CTRL_ALU(1)
    S_FSUB_R            R42, R21, R25, CTRL_ALU(4)
    S_FMUL_R            R40, R40, R58, CTRL_ALU(1)
    S_FMUL_R            R42, R42, R58, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R26, R40, CTRL_WR(0, 1)   ; alpha0 -> R26 (bar 0)
    S_MUFU              MUFU_EX2, R27, R42, CTRL_WR(1, 1)   ; alpha1 -> R27 (bar 1)

    ; Update m0 = new_m0, m1 = new_m1
    S_MOV_R             R20, R24, CTRL_ALU(1)
    S_MOV_R             R21, R25, CTRL_ALU(1)

    ; Compute all 8 p_j = exp2((s_j - new_m) * LOG2E) interleaved across Row 0 & Row 1!
    S_FSUB_R            R8,  R8,  R24, CTRL_ALU(1)
    S_FSUB_R            R9,  R9,  R24, CTRL_ALU(1)
    S_FSUB_R            R12, R12, R24, CTRL_ALU(1)
    S_FSUB_R            R13, R13, R24, CTRL_ALU(1)
    S_FSUB_R            R10, R10, R25, CTRL_ALU(1)
    S_FSUB_R            R11, R11, R25, CTRL_ALU(1)
    S_FSUB_R            R14, R14, R25, CTRL_ALU(1)
    S_FSUB_R            R15, R15, R25, CTRL_ALU(4)

    S_FMUL_R            R8,  R8,  R58, CTRL_ALU(1)
    S_FMUL_R            R9,  R9,  R58, CTRL_ALU(1)
    S_FMUL_R            R12, R12, R58, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R58, CTRL_ALU(1)
    S_FMUL_R            R10, R10, R58, CTRL_ALU(1)
    S_FMUL_R            R11, R11, R58, CTRL_ALU(1)
    S_FMUL_R            R14, R14, R58, CTRL_ALU(1)
    S_FMUL_R            R15, R15, R58, CTRL_ALU(4)

    S_MUFU MUFU_EX2,R8,R8,CTRL_WR_WAIT(0,3,1)
    S_MUFU MUFU_EX2,R9,R9,CTRL_WR(1,1)
    S_MUFU MUFU_EX2,R12,R12,CTRL_WR(2,1)
    S_MUFU MUFU_EX2,R13,R13,CTRL_WR(4,1)
    S_MUFU MUFU_EX2,R10,R10,CTRL_WR_WAIT(0,23,1)
    S_MUFU MUFU_EX2,R11,R11,CTRL_WR(1,1)
    S_MUFU MUFU_EX2,R14,R14,CTRL_WR(2,1)
    S_MUFU MUFU_EX2,R15,R15,CTRL_WR(4,1)

    ; Rescale all 64 O accumulators by alpha0 (R26) & alpha1 (R27) WHILE EX2(bars 0,1,2,4) RUNS!
    ; (bar 0 + bar 1 for alpha0/alpha1 were already drained by CTRL_WR_WAIT(0,3,1) above)
    S_FMUL_R            R60, R60, R26, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R26, CTRL_ALU(1)
    S_FMUL_R            R62, R62, R27, CTRL_ALU(1)
    S_FMUL_R            R63, R63, R27, CTRL_ALU(1)
    %assign hmma_ri 64
    %rep 15
        S_FMUL_R        (hmma_ri+0), (hmma_ri+0), R26, CTRL_ALU(1)
        S_FMUL_R        (hmma_ri+1), (hmma_ri+1), R26, CTRL_ALU(1)
        S_FMUL_R        (hmma_ri+2), (hmma_ri+2), R27, CTRL_ALU(1)
        S_FMUL_R        (hmma_ri+3), (hmma_ri+3), R27, CTRL_ALU(1)
        %assign hmma_ri hmma_ri+4
    %endrep

    ; Row sums l0 = l0*alpha0 + sum(p_row0), l1 = l1*alpha1 + sum(p_row1) (wait bar 1+2 = mask 6!)
    S_FADD_R            R40, R8,  R9,  CTRL_WAIT(23, 1)
    S_FADD_R            R41, R12, R13, CTRL_ALU(1)
    S_FADD_R            R42, R10, R11, CTRL_ALU(1)
    S_FADD_R            R43, R14, R15, CTRL_ALU(4)
    S_FADD_R            R40, R40, R41, CTRL_ALU(1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(4)

    S_SHFL_BFLY         R41, R40, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R43, R42, 2, CTRL_WR(1, 4)
    S_FADD_R            R40, R40, R41, CTRL_WAIT(1, 1)
    S_FADD_R            R42, R42, R43, CTRL_WAIT(2, 4)
    S_SHFL_BFLY         R41, R40, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R43, R42, 1, CTRL_WR(1, 4)
    S_FADD_R            R40, R40, R41, CTRL_WAIT(1, 1)
    S_FADD_R            R42, R42, R43, CTRL_WAIT(2, 4)
    S_FFMA_R            R22, R22, R26, R40, CTRL_ALU(1)     ; l0 = l0*alpha0 + sum0
    S_FFMA_R            R23, R23, R27, R42, CTRL_ALU(1)     ; l1 = l1*alpha1 + sum1

    ; Pack P directly into HMMA A-fragment R16..R19 (zero SMEM roundtrip!)
    S_F32_TO_F16_PACK   R16, R9,  R8,  CTRL_ALU(1)          ; a0: (g,   2t..2t+1)
    S_F32_TO_F16_PACK   R17, R11, R10, CTRL_ALU(1)          ; a1: (g+8, 2t..2t+1)
    S_F32_TO_F16_PACK   R18, R13, R12, CTRL_ALU(1)          ; a2: (g,   8+2t..8+2t+1)
    S_F32_TO_F16_PACK   R19, R15, R14, CTRL_ALU(6)          ; a3: (g+8, 8+2t..8+2t+1)

    ; --- 4. O += P @ V ([16,16] @ [16,128] -> R60..R123): 8x LDSM.MT88.4 + 16x HMMA! ---
    ; 4-way rotating V fragment regs: R4..R7 (bar0), R8..R11 (bar1), R40..R43 (bar2), R44..R47 (bar3)
    S_LDSM_16_MT88_4    R4,  R38, 0x000, CTRL_WR(0, 1)      ; V[0]: d=0..15
    S_LDSM_16_MT88_4    R8,  R38, 0x200, CTRL_WR(1, 1)      ; V[1]: d=16..31
    S_HMMA_16816_F32    R60, R16, R4,  R60, CTRL_WAIT(1, 4)
    S_HMMA_16816_F32    R64, R16, R6,  R64, CTRL_ALU(4)

    S_LDSM_16_MT88_4    R40, R38, 0x400, CTRL_WR(2, 1)      ; V[2]: d=32..47
    S_HMMA_16816_F32    R68, R16, R8,  R68, CTRL_WAIT(2, 4)
    S_HMMA_16816_F32    R72, R16, R10, R72, CTRL_ALU(4)

    S_LDSM_16_MT88_4    R44, R38, 0x600, CTRL_WR(3, 1)      ; V[3]: d=48..63
    S_HMMA_16816_F32    R76, R16, R40, R76, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R80, R16, R42, R80, CTRL_ALU(4)

    S_LDSM_16_MT88_4    R4,  R38, 0x800, CTRL_WR(0, 1)      ; V[4]: d=64..79
    S_HMMA_16816_F32    R84, R16, R44, R84, CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    R88, R16, R46, R88, CTRL_ALU(4)

    S_LDSM_16_MT88_4    R8,  R38, 0xa00, CTRL_WR(1, 1)      ; V[5]: d=80..95
    S_HMMA_16816_F32    R92, R16, R4,  R92, CTRL_WAIT(1, 4)
    S_HMMA_16816_F32    R96, R16, R6,  R96, CTRL_ALU(4)

    S_LDSM_16_MT88_4    R40, R38, 0xc00, CTRL_WR(2, 1)      ; V[6]: d=96..111
    S_HMMA_16816_F32    R100, R16, R8,  R100, CTRL_WAIT(2, 4)
    S_HMMA_16816_F32    R104, R16, R10, R104, CTRL_ALU(4)

    S_LDSM_16_MT88_4    R44, R38, 0xe00, CTRL_WR(3, 1)      ; V[7]: d=112..127
    S_HMMA_16816_F32    R108, R16, R40, R108, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R112, R16, R42, R112, CTRL_ALU(4)

    S_HMMA_16816_F32    R116, R16, R44, R116, CTRL_WAIT(8, 4)
    S_HMMA_16816_F32    R120, R16, R46, R120, CTRL_YLD(12)

    ; Advance t_base += 16; loop while t_base <= max_kv_cta
    S_IADD3_I           R28, R28, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P1, R28, R29, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)                         ; protect smem_K/V before next iter OR smem_out!
    S_BRA               .hmma_kv_lp, PRED_P1, CTRL_ALU(5)

    ; ========================================================================
    ; FUSED Q8_0 QUANTIZATION EPILOGUE: O (R60..R123) -> PX_Q8 & PX_SC!
    ; ========================================================================
    S_NOP               CTRL_YLD(12)                        ; ensure R120..R123 finished (12+6+6+12>24c)

    ; Normalize O by inv_l0 = 1/l0, inv_l1 = 1/l1
    S_MUFU              MUFU_RCP, R22, R22, CTRL_WR(0, 1)   ; inv_l0 (bar 0)
    S_MUFU              MUFU_RCP, R23, R23, CTRL_WR(1, 4)   ; inv_l1 (bar 1)
    S_FMUL_R            R60, R60, R22, CTRL_WAIT(3, 1)      ; wait bar 0 + bar 1
    S_FMUL_R            R61, R61, R22, CTRL_ALU(1)
    S_FMUL_R            R62, R62, R23, CTRL_ALU(1)
    S_FMUL_R            R63, R63, R23, CTRL_ALU(1)
    %assign hmma_ni 64
    %rep 15
        S_FMUL_R        (hmma_ni+0), (hmma_ni+0), R22, CTRL_ALU(1)
        S_FMUL_R        (hmma_ni+1), (hmma_ni+1), R22, CTRL_ALU(1)
        S_FMUL_R        (hmma_ni+2), (hmma_ni+2), R23, CTRL_ALU(1)
        S_FMUL_R        (hmma_ni+3), (hmma_ni+3), R23, CTRL_ALU(1)
        %assign hmma_ni hmma_ni+4
    %endrep

    ; Re-read tid, ctaid_x, ctaid_y, lane & batch_B for epilogue addresses
    S_S2R               R12, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R13, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R14, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R15, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)
    S_LDG_E             R18, R16, 16, CTRL_WR(4, 4)         ; batch_B

    ; w = tid>>5, q_h = kh*2 + w, b_base = ctaid_y*16, g = lane>>2, t = lane&3
    S_SHF_R_U32_I       R19, R12, 5, CTRL_WAIT(15, 6)       ; w (0..1)
    S_SHL_I             R20, R13, 1, CTRL_ALU(6)
    S_IADD3_R           R20, R20, R19, RZ, CTRL_ALU(6)      ; q_h (0..15)
    S_SHL_I             R21, R14, 4, CTRL_ALU(6)            ; b_base
    S_MOV_C0 R24,0x1a4,CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ,P1,R24,1,CTRL_YLD(13)
    S_SEL_R R20,R13,R20,P1,CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE,P1,R19,0,CTRL_YLD(13),PRED_P1
    S_MOV_R R21,R18,CTRL_WAIT(16,6),PRED_P1
    S_SHF_R_U32_I       R22, R15, 2, CTRL_ALU(6)            ; g (0..7)
    S_LOP3_I            R23, R15, 3, LOP3_AND, CTRL_ALU(6)  ; t (0..3)

%if OUT_HALF
    ; Each accumulator pair spans two adjacent head columns. Write the two
    ; token rows directly, keeping the short final tile predicated.
    S_IADD3_R R30, R21, R22, RZ, CTRL_WAIT(16,6)
    S_IADD3_I R31, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P5, R30, R18, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P6, R31, R18, CTRL_YLD(13)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R32, 0x194, CTRL_ALU(1)
    S_SHL_I R24, R23, 1, CTRL_ALU(6)
    S_IMAD_I R24, R20, 128, R24, CTRL_ALU(6)
    HMMA_B_ADDRESS R6, R4, R30, R24, R32, R34
    %assign _tile 0
    %rep 2
        %assign _j 0
        %rep 8
            S_F32_TO_F16_PACK (R40+_j), (R61+_tile*32+_j*4), (R60+_tile*32+_j*4), CTRL_WAIT(32,1)
            S_F32_TO_F16_PACK (R48+_j), (R63+_tile*32+_j*4), (R62+_tile*32+_j*4), CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 8
            S_STG_E R6, (_tile*2048+(_j>>1)*512+(_j&1)*4), (R40+_j), CTRL_RD(5,1), PRED_P5
            S_STG_E R6, (_tile*2048+(_j>>1)*512+(_j&1)*4+8), (R48+_j), CTRL_RD(5,1+(_j==7)), PRED_P6
            %assign _j _j+1
        %endrep
        %assign _tile _tile+1
    %endrep
%else
    ; smem_out_row0 (R24) = w*2048 + g*128 + t*2; smem_out_row1 (R25) = R24 + 1024
    S_SHL_I             R24, R19, 11, CTRL_ALU(6)           ; w * 2048
    S_IMAD_I            R24, R22, 128, R24, CTRL_ALU(6)     ; + g * 128
    S_IMAD_I            R24, R23, 2, R24, CTRL_ALU(6)       ; + t * 2
    S_IADD3_I           R25, R24, 1024, RZ, CTRL_ALU(4)     ; + 8 * 128

    ; PX_SC base ptrs: R26:R27 for b_row0, R28:R29 for b_row1; P5=(t==0 && b0<B), P6=(t==0 && b1<B)
    S_IADD3_R           R30, R21, R22, RZ, CTRL_WAIT(16, 6) ; b_row0 = b_base + g (wait bar 4 = B!)
    S_IADD3_I           R31, R30, 8, RZ, CTRL_ALU(6)        ; b_row1 = b_base + g + 8
    S_ISETP_U32_I       CMP_EQ, P1, R23, 0, CTRL_YLD(13)    ; P1 = (t == 0)
    S_ISETP_U32_R       CMP_LT, P5, R30, R18, CTRL_YLD(13)  ; b_row0 < B
    S_ISETP_U32_R       CMP_LT, P6, R31, R18, CTRL_YLD(13)  ; b_row1 < B
    ; Mask P5 &= P1, P6 &= P1 (use S_SEL_R -> ISETP? Simpler: predicated ISETP with PRED_P1? No, if !P1 P5 stays!)
    ; Cleanest: P5 = (b_row0 < B) only if P1, else false: initialize via S_ISETP_U32_I CMP_NE P5, RZ, RZ then overwrite PRED_P1!
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_YLD(13)     ; P5 = false
    S_ISETP_U32_I       CMP_NE, P6, RZ, 0, CTRL_YLD(13)     ; P6 = false
    S_ISETP_U32_R       CMP_LT, P5, R30, R18, CTRL_YLD(13), PRED_P1
    S_ISETP_U32_R       CMP_LT, P6, R31, R18, CTRL_YLD(13), PRED_P1

    S_MOV_C0            R26, 0x168, CTRL_ALU(1)             ; px_sc_va
    S_MOV_C0            R27, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x194, CTRL_ALU(6)             ; q_dim (2048)
    S_SHF_R_U32_I       R33, R32, 5, CTRL_ALU(6)            ; n_q_blks = q_dim >> 5 (64)
    S_IMAD_R            R34, R30, R33, RZ, CTRL_ALU(6)      ; b_row0 * n_q_blks
    S_IMAD_I            R34, R20, 4, R34, CTRL_ALU(6)       ; + q_h * 4
    S_IMAD_WIDE_U32_I   R26, R34, 4, R26, CTRL_ALU(6)       ; &PX_SC[b_row0, q_h*4]
    S_SHL_I             R35, R33, 5, CTRL_ALU(6)            ; 8 * n_q_blks * 4 bytes!
    S_MOV_R             R28, R26, CTRL_ALU(1)
    S_MOV_R             R29, R27, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R35, 1, R28, CTRL_ALU(6)       ; &PX_SC[b_row1, q_h*4]

    ; Quantize all 4 Q8_0 blocks for Row 0 and Row 1 into smem_out[0..1][0..15][128B]!
    HMMA_QUANT_BLK      60,  R24, 0, R26, PRED_P5
    HMMA_QUANT_BLK      76,  R24, 1, R26, PRED_P5
    HMMA_QUANT_BLK      92,  R24, 2, R26, PRED_P5
    HMMA_QUANT_BLK      108, R24, 3, R26, PRED_P5

    HMMA_QUANT_BLK      62,  R25, 0, R28, PRED_P6
    HMMA_QUANT_BLK      78,  R25, 1, R28, PRED_P6
    HMMA_QUANT_BLK      94,  R25, 2, R28, PRED_P6
    HMMA_QUANT_BLK      110, R25, 3, R28, PRED_P6

    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)             ; publish smem_out (4 KB int8)!

    ; Coalesced 128-bit STG.E.128 blast -> PX_Q8[b, q_h*128 + vec*16] (4 full 128B cache lines/iter!)
    ;   w = R19 (0..1), q_h = R20, b_base = R21, batch_B = R18, q_dim = R32 (2048), lane = R15
    S_SHF_R_U32_I       R0, R15, 3, CTRL_ALU(6)             ; sub_tok = lane >> 3 (0..3)
    S_LOP3_I            R1, R15, 7, LOP3_AND, CTRL_ALU(6)   ; vec = lane & 7 (0..7 -> 16B chunk)
    ; s_rd (R2) = w*2048 + sub_tok*128 + vec*16
    S_SHL_I             R2, R19, 11, CTRL_ALU(6)
    S_IMAD_I            R2, R0, 128, R2, CTRL_ALU(6)
    S_IMAD_I            R2, R1, 16, R2, CTRL_ALU(6)

    ; g_out (R4:R5) = px_q8_va + (b_base + sub_tok)*q_dim + q_h*128 + vec*16
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_IADD3_R           R3, R21, R0, RZ, CTRL_ALU(6)        ; b_cur = b_base + sub_tok
    S_IMAD_R            R6, R3, R32, RZ, CTRL_ALU(6)        ; b_cur * q_dim
    S_IMAD_I            R6, R20, 128, R6, CTRL_ALU(6)       ; + q_h * 128
    S_IMAD_I            R6, R1, 16, R6, CTRL_ALU(6)         ; + vec * 16
    S_IMAD_WIDE_U32_I   R4, R6, 1, R4, CTRL_ALU(6)
    S_SHL_I             R7, R32, 2, CTRL_ALU(6)             ; 4 * q_dim bytes stride!
    S_MOV_I             R8, 0, CTRL_ALU(6)                  ; iter = 0..3

.hmma_ep_st_lp:
    S_ISETP_U32_R       CMP_LT, P0, R3, R18, CTRL_YLD(13)   ; P0 = (b_cur < B)
    S_BRA               .hmma_ep_done, PRED_NP0, CTRL_ALU(5)
    S_LDS_128           R40, R2, 0, CTRL_WR(0, 4)
    S_STG_E_128         R4, 0, R40, CTRL_RD_WAIT(1, 1, 2)
    ; Wait bar 1 (mask=2, STG rd_bar!) before advancing R4:R5 / R2!
    S_IMAD_WIDE_U32_I   R4, R7, 1, R4, CTRL_WAIT(2, 1)
    S_IADD3_I           R2, R2, 512, RZ, CTRL_ALU(1)        ; + 4 * 128 bytes in smem_out
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(1)          ; b_cur += 4
    S_IADD3_I           R8, R8, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R8, 4, CTRL_YLD(13)
    S_BRA               .hmma_ep_st_lp, PRED_P1, CTRL_ALU(5)
%endif

.hmma_ep_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%assign CACHE_HALF 1
%endrep
%assign OUT_HALF 1
%endrep


; ============================================================================
; PREFILL KERNEL 8: k_copy_last_x
; Copies PX[batch_B - 1, 0..dim-1] -> decode buf_x[0..dim-1] (4 KB) so existing
; final_rmsnorm -> lm_head -> argmax_p1/p2 run untouched with zero cbuf patch!
;   grid_x = dim / 256, block_x = 256, regs = 24, shmem = 1024
;   c0[0x160] u64 dst_x_va     (decode buf_x)
;   c0[0x168] u64 src_px_va    (batched PX)
;   c0[0x170] u64 state_va     ([+16] = batch_B)
;   c0[0x178] u32 dim
; ============================================================================
align 256
k_copy_last_x:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)              ; dst_x_va
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; src_px_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(4)              ; dim

    S_LDG_E             R9, R6, 16, CTRL_WR(2, 4)           ; batch_B
    S_IMAD_I            R10, R1, 256, R0, CTRL_WAIT(3, 6)   ; idx
    S_ISETP_U32_R       CMP_GE, P0, R10, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_I           R9, R9, -1, RZ, CTRL_WAIT(4, 6)     ; last_b = B - 1
    S_IMAD_R            R11, R9, R8, R10, CTRL_ALU(6)       ; last_b * dim + idx
    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, CTRL_ALU(6)         ; &src_px[last_b, idx]
    S_IMAD_WIDE_U32_I   R2, R10, 4, R2, CTRL_ALU(4)         ; &dst_x[idx]
    S_LDG_E             R12, R4, 0, CTRL_WR(0, 4)
    S_STG_E             R2, 0, R12, CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 9: k_embed_batch_q4_k
; Dequantizes prompt_ids[0..B-1] rows of Q4_K embed -> PX[B, dim] f32
;   grid = (dim/256, B, 1), block = 256, regs = 32, shmem = 0x400
;   c0[0x160] u64 emb_va, 0x168 u64 out_px_va, 0x170 u64 prompt_ids_va,
;   0x178 u32 dim, 0x17c u32 row_stride ((dim/256)*144)
; ============================================================================
align 256
k_embed_batch_q4_k:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R24, SR_CTAID_Y, CTRL_WR(3, 4)      ; b = 0..B-1 (bar 3)
    S_MOV_C0            R2, 0x160, CTRL_ALU(6)
    S_MOV_C0            R3, 0x164, CTRL_ALU(6)
    S_MOV_C0            R4, 0x168, CTRL_ALU(6)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)
    S_MOV_C0            R6, 0x170, CTRL_ALU(6)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_MOV_C0            R8, 0x178, CTRL_ALU(6)              ; dim
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)              ; row_stride

    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)   ; idx
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R6, R24, 4, R6, CTRL_WAIT(8, 6)     ; &prompt_ids[b] (wait bar 3)
    S_LDG_E             R10, R6, 0, CTRL_WR(2, 1)           ; token_id (bar 2)
    S_IMAD_R            R25, R24, R8, R11, CTRL_ALU(6)      ; b * dim + idx
    S_IMAD_WIDE_U32_I   R4, R25, 4, R4, CTRL_ALU(6)         ; &out_px[b, idx]

    S_IMAD_WIDE_U32_R   R2, R10, R9, R2, CTRL_WAIT(4, 6)    ; row_ptr (wait bar 2)
    S_SHF_R_U32_I       R26, R8, 1, CTRL_ALU(6)
    S_IMAD_I            R26, R1, 32, R26, CTRL_ALU(6)
    S_SHF_R_U32_I       R27, R0, 6, CTRL_ALU(6)
    S_IMAD_I            R26, R27, 8, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R26, 1, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R2, R1, 128, R2, CTRL_ALU(6)
    S_LDG_E_64          R12, R26, 0, CTRL_WR(0, 1)

    S_SHF_R_U32_I       R16, R0, 6, CTRL_ALU(6)
    S_LOP3_I            R17, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R16, R16, 32, R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R16, 1, R2, CTRL_ALU(6)
    S_LDG_E_U8          R20, R18, 0, CTRL_WR(1, 1)

    S_SHF_R_U32_I       R16, R0, 5, CTRL_ALU(6)
    S_LOP3_I            R17, R16, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R17, 0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P2, R16, 4, CTRL_ALU(6)
    S_LOP3_I            R23, R16, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R23, 0, CTRL_YLD(13)

    S_NOP               CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R20, R20, 4, CTRL_ALU(6), PRED_P1
    S_LOP3_I            R20, R20, 0x0f, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R20, R20, 0xcb400000, CTRL_ALU(6)

    S_F16_TO_F32_H0     R21, R12, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R22, R12, CTRL_ALU(6)

    S_MOV_R R6, R13, CTRL_ALU(1)
    S_SHF_R_U32_I R7, R13, 16, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R6, 8,  CTRL_ALU(6), PRED_P1
    S_SHF_R_U32_I       R7, R7, 8,  CTRL_ALU(6), PRED_P1
    S_LOP3_I            R6, R6, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R7, R7, 0xff, LOP3_AND, CTRL_ALU(6)

    S_IADD3_I           R6, R6, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R6, R6, 0xcb400000, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R7, R7, 0xcb400000, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R6, CTRL_ALU(6)
    S_FMUL_R            R22, R22, R7, CTRL_ALU(6)
    S_FFMA_NEGC_R       R20, R21, R20, R22, CTRL_ALU(6)

    S_STG_E             R4, 0, R20, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(6)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 10: k_embed_batch_q6_k
; Dequantizes prompt_ids[0..B-1] rows of Q6_K embed -> PX[B, dim] f32
;   grid = (dim/256, B, 1), block = 256, regs = 32, shmem = 0x400
;   c0[0x160] u64 emb_va, 0x168 u64 out_px_va, 0x170 u64 prompt_ids_va,
;   0x178 u32 dim, 0x17c u32 row_stride ((dim/256)*224)
; ============================================================================
align 256
k_embed_batch_q6_k:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R24, SR_CTAID_Y, CTRL_WR(3, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(6)
    S_MOV_C0            R3, 0x164, CTRL_ALU(6)
    S_MOV_C0            R4, 0x168, CTRL_ALU(6)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)
    S_MOV_C0            R6, 0x170, CTRL_ALU(6)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_MOV_C0            R8, 0x178, CTRL_ALU(6)
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)

    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R6, R24, 4, R6, CTRL_WAIT(8, 6)
    S_LDG_E             R10, R6, 0, CTRL_WR(2, 1)
    S_IMAD_R            R25, R24, R8, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R25, 4, R4, CTRL_ALU(6)

    S_IMAD_WIDE_U32_R   R2, R10, R9, R2, CTRL_WAIT(4, 6)
    S_SHF_R_U32_I       R30, R8, 8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R30, 192, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R30, 208, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R1, 16, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R1, 2, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R1, 192, R2, CTRL_ALU(6)

    S_SHF_R_U32_I       R12, R0, 7, CTRL_ALU(6)
    S_SHF_R_U32_I       R13, R0, 5, CTRL_ALU(6)
    S_LOP3_I            R14, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R0, 4, CTRL_ALU(6)
    S_LOP3_I            R13, R13, 3, LOP3_AND, CTRL_ALU(6)

    S_LOP3_I            R16, R13, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R17, R13, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R16, 0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R17, 0, CTRL_ALU(6)

    S_IMAD_I            R18, R12, 64, R14, CTRL_ALU(6)
    S_IMAD_I            R18, R16, 32, R18, CTRL_ALU(6)
    S_IMAD_I            R19, R12, 32, R14, CTRL_ALU(6)
    S_IADD3_I           R19, R19, 128, RZ, CTRL_ALU(6)


    S_IMAD_WIDE_U32_I   R6,  R18, 1, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R19, 1, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R15, 1, R26, CTRL_ALU(6)

    S_LDG_E_U8          R20, R6,  0,   CTRL_WR(0, 1)
    S_LDG_E_U8          R21, R8,  0,   CTRL_WR(1, 1)
    S_LDG_E_S8          R22, R16, 0,   CTRL_WR(2, 1)
    S_LDG_E_U16         R23, R28, 0, CTRL_WR(3, 1)

    S_NOP               CTRL_WAIT(3, 1)
    S_SHF_R_U32_I       R20, R20, 4, CTRL_ALU(6), PRED_P2
    S_LOP3_I            R20, R20, 0x0f, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R21, R21, 4, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R21, R21, 2, CTRL_ALU(6), PRED_P1
    S_LOP3_I            R21, R21, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_IADD3_I           R20, R20, -32, RZ, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R20, R20, 0xcb400000, CTRL_ALU(6)

    S_IADD3_I           R22, R22, 0x4b400000, RZ, CTRL_WAIT(12, 6)
    S_FADD_I            R22, R22, 0xcb400000, CTRL_ALU(6)
    S_F16_TO_F32_H0     R23, R23, CTRL_ALU(6)
    S_FMUL_R            R22, R22, R23, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R22, CTRL_ALU(6)
    S_STG_E             R4, 0, R20, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(6)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 11: k_rmsnorm_batch_outf16 (128-bit vectorized FP32 RMSNorm!)
;   out_x[b, d] = in_x[b, d] * rrms(in_x[b]) * norm_w[d]
;   grid = (B, 1, 1), block = 256, regs = 64, shmem = 0x400
;   c0[0x160] u64 out_va, 0x168 u64 in_x_va, 0x170 u64 norm_w_va,
;   0x178 u64 state_va, 0x180 u32 dim (multiple of 4), 0x184 f32 eps, 0x188 f32 inv_dim
; ============================================================================
align 256
k_rmsnorm_batch_outf16:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; b = 0..B-1
    S_S2R               R2, SR_LANEID, CTRL_WR(2, 4)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R8,  0x168, CTRL_ALU(1)             ; in_x_va
    S_MOV_C0            R9,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(4)             ; dim

    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_WAIT_YLD(4, 13)
    S_IMAD_R            R17, R1, R14, RZ, CTRL_WAIT(2, 6)   ; b * dim
    S_IMAD_WIDE_U32_I   R8, R17, 4, R8, CTRL_ALU(6)         ; in_row

    ; Pass 1: 128-bit vectorized sum_sq (4 floats/thread, step +1024 floats!)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R19, R0, 2, CTRL_WAIT(1, 6)         ; off = tid * 4
.rnf_ss_lp:
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_YLD(13)
    S_BRA               .rnf_ss_done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R19, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R24, R20, 0, CTRL_WR(0, 4)
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(4)
    S_FFMA_R            R18, R24, R24, R18, CTRL_WAIT(1, 6)
    S_FFMA_R            R18, R25, R25, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R26, R26, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R27, R27, R18, CTRL_ALU(6)
    S_BRA               .rnf_ss_lp, PRED_PT, CTRL_ALU(5)

.rnf_ss_done:
    S_SHFL_BFLY         R22, R18, 16, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R18, 8, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R18, 4, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R18, 2, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R18, 1, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R22, CTRL_WAIT(1, 6)

    S_SHF_R_U32_I       R23, R0, 5, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_STS               R23, 0, R18, CTRL_RD(RB120(2), 6), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .rnf_skip_t0, PRED_P1, CTRL_ALU(5)
    S_LDS               R18, RZ, 0x00, CTRL_WR(0, 1)
    S_LDS               R19, RZ, 0x04, CTRL_WR(0, 1)
    S_LDS               R20, RZ, 0x08, CTRL_WR(0, 1)
    S_LDS               R21, RZ, 0x0c, CTRL_WR(0, 1)
    S_LDS               R22, RZ, 0x10, CTRL_WR(0, 1)
    S_LDS               R23, RZ, 0x14, CTRL_WR(0, 1)
    S_LDS               R24, RZ, 0x18, CTRL_WR(0, 1)
    S_LDS               R25, RZ, 0x1c, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R19, CTRL_WAIT(1, 1)
    S_FADD_R            R20, R20, R21, CTRL_ALU(1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(6)
    S_FADD_R            R18, R18, R20, CTRL_ALU(1)
    S_FADD_R            R22, R22, R24, CTRL_ALU(6)
    S_FADD_R            R18, R18, R22, CTRL_ALU(6)
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)             ; inv_dim
    S_MOV_C0            R27, 0x184, CTRL_ALU(6)             ; rms_eps
    S_FFMA_R            R18, R18, R26, R27, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R18, R18, CTRL_WR(1, 4)
    S_STS               RZ, 0, R18, CTRL_RD_WAIT(RB120(2), 2, 6), PRED_P5
.rnf_skip_t0:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_LDS               R18, RZ, 0, CTRL_WR(0, 4)           ; rrms
    S_SHL_I             R19, R0, 2, CTRL_WAIT(1, 6)         ; off = tid * 4

    ; Pass 2: 128-bit vectorized normalize & store -> out_va
    HMMA_B_ADDRESS R32, R4, R1, R19, R14, R34
    S_MOV_I R36, 1, CTRL_ALU(1)
.rnf_st_lp:
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_YLD(13)
    S_BRA               .rnf_done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R19, 4, R8,  CTRL_WAIT(32, 1)  ; wait prev STG rd_bar 5
    S_IMAD_WIDE_U32_I   R22, R19, 4, R10, CTRL_ALU(PAD120(1, 3))
    S_LDG_E_128         R24, R20, 0, CTRL_WR(0, 1)          ; x[0..3]
    S_LDG_E_128         R28, R22, 0, CTRL_WR(1, 2)          ; w[0..3]
    S_FMUL_R            R24, R24, R18, CTRL_WAIT(1, 1)
    S_FMUL_R            R25, R25, R18, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R18, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R18, CTRL_ALU(3)
    S_FMUL_R            R24, R24, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R29, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R30, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R31, CTRL_ALU(4)
    S_F32_TO_F16_PACK   R34, R25, R24, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R35, R27, R26, CTRL_ALU(6)
    S_STG_E R32, 0, R34, CTRL_RD(5,1)
    S_STG_E R32, 16, R35, CTRL_RD(5,2)
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R32, R36, 32768, R32, CTRL_WAIT(32,6)
    S_BRA               .rnf_st_lp, PRED_PT, CTRL_ALU(5)

.rnf_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; PREFILL KERNEL 12: k_swiglu_batch_f32 (128-bit vectorized FP32 SwiGLU!)
;   out[b, i] = silu(gate[b, i]) * up[b, i]  (safe in-place when out == gate!)
;   grid = ((H+1023)/1024, B, 1), block = 256, regs = 32, shmem = 0x400
;   c0[0x160] u64 out_va, 0x168 u64 gate_va, 0x170 u64 up_va, 0x178 u32 H
; ============================================================================
%assign SWIGLU_OUT_HALF 0
%rep 2
align 256
%if SWIGLU_OUT_HALF
global k_swiglu_batch_outf16
k_swiglu_batch_outf16:
%else
k_swiglu_batch_f32:
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 4)       ; b = 0..B-1
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; up_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)             ; H

    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R11, R11, 2, CTRL_ALU(6)            ; idx = (ctaid_x*256 + tid)*4
    S_ISETP_U32_R       CMP_GE, P0, R11, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R12, R2, R10, R11, CTRL_WAIT(4, 6)  ; elem_off = b*H + idx
%if SWIGLU_OUT_HALF
    HMMA_B_ADDRESS R4, R4, R2, R11, R10, R16
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6) ; source leading dimension
    S_IMAD_R            R12, R2, R13, R11, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)
%endif
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)

    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 1)           ; gate[0..3]
    S_LDG_E_128         R20, R8, 0, CTRL_WR(1, 2)           ; up[0..3]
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
    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)      ; wait up (bar 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(4)
%if SWIGLU_OUT_HALF
    S_F32_TO_F16_PACK   R24, R17, R16, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R25, R19, R18, CTRL_ALU(6)
    S_STG_E R4, 0, R24, CTRL_ALU(1)
    S_STG_E R4, 16, R25, CTRL_ALU(6)
%else
    S_STG_E_128         R4, 0, R16, CTRL_ALU(6)
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%assign SWIGLU_OUT_HALF 1
%endrep
