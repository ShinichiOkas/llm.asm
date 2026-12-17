; ============================================================================
; kernels_prefill_sm70.asm - Volta SM70 Batched Prefill Kernels (Non-GEMM)
;   Row-major FP16 activations + Volta HMMA.884 GEMMs in q4k/kernels_q4k_prefill_sm70.asm
; ============================================================================

%define F32_127         0x42fe0000  ; 127.0f
%define F32_INV_127     0x3c010204  ; 1.0f / 127.0f

global k_embed_batch
global k_rmsnorm_quant_q8_batch
global k_quant_q8_batch
global k_swiglu_quant_q8_batch
global k_gemm_imma_q8_0
global k_gemm_imma_64x128_q8_0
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
    S_LOP3_R            R2, R0, R1, LOP3_OR, CTRL_WAIT(7, 6)
    S_LOP3_R            R2, R2, R16, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .eb_no_mir, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R2, 0x180, CTRL_ALU(1)      ; state_va
    S_MOV_C0            R3, 0x184, CTRL_ALU(1)
    S_MOV_C0            R4, 0x188, CTRL_ALU(1)      ; vram_state_va
    S_MOV_C0            R5, 0x18c, CTRL_ALU(6)
    S_LDG_E_128         R12, R2, 16, CTRL_WR(3, 4)
    S_STG_E_128         R4, 16, R12, CTRL_WAIT(8, 6)
.eb_no_mir:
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
    S_F16_TO_F32_H0     R1,  R1,  CTRL_ALU(9)
    S_FMUL_R            R10, R10, R1, CTRL_ALU(6)
    S_STG_E             R4, 0, R10, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256


%macro STUB_SM70_UNUSED 1
align 256
%1:
    S_EXIT PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro
STUB_SM70_UNUSED k_rmsnorm_quant_q8_batch
STUB_SM70_UNUSED k_quant_q8_batch
STUB_SM70_UNUSED k_swiglu_quant_q8_batch
STUB_SM70_UNUSED k_gemm_imma_q8_0
STUB_SM70_UNUSED k_gemm_imma_64x128_q8_0
STUB_SM70_UNUSED k_gemm_imma_16x16_sk4_q8_0
global k_causal_gqa_hmma_batch_outf16, k_causal_gqa_hmma_batch_f16
STUB_SM70_UNUSED k_causal_gqa_hmma_batch
STUB_SM70_UNUSED k_causal_gqa_hmma_batch_f16
STUB_SM70_UNUSED k_causal_gqa_hmma_batch_outf16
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
    S_LDG_E             R24, R12, 0,   CTRL_WR(0, 1)        ; c0
    S_LDG_E             R25, R12, 128, CTRL_WR(0, 1)        ; c1
    S_LDG_E             R26, R14, 0,   CTRL_WR(0, 1)        ; s0
    S_LDG_E             R27, R14, 128, CTRL_WR(0, 4)        ; s1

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
    S_MOV_C0 R12,0x1b8,CTRL_ALU(6)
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
    S_F2F_F16_F32 R28,R28,CTRL_WR(0,1)
    S_F2F_F16_F32 R31,R31,CTRL_WR(1,1)
    S_F2F_F16_F32 R30,R30,CTRL_WR(2,1)
    S_F2F_F16_F32 R33,R33,CTRL_WR(3,4)
    S_STG_E_U16 R6,0,R28,CTRL_WAIT(1,4)
    S_STG_E_U16 R6,64,R31,CTRL_WAIT(2,4)
    S_STG_E_U16 R6,128,R30,CTRL_WAIT(4,4)
    S_STG_E_U16 R6,192,R33,CTRL_WAIT(8,4)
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
    S_F2F_F16_F32 R20,R20,CTRL_WR_WAIT(0,16,1)
    S_F2F_F16_F32 R21,R21,CTRL_WR(1,1)
    S_F2F_F16_F32 R22,R22,CTRL_WR(2,1)
    S_F2F_F16_F32 R23,R23,CTRL_WR(3,4)
    S_STG_E_U16 R8,0,R20,CTRL_WAIT(1,4)
    S_STG_E_U16 R8,64,R21,CTRL_WAIT(2,4)
    S_STG_E_U16 R8,128,R22,CTRL_WAIT(4,4)
    S_STG_E_U16 R8,192,R23,CTRL_WAIT(8,4)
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
    S_F16_TO_F32_H0 (%1+3),(%1+3),CTRL_ALU(9)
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
    S_STS_128           R40, 0x0000, R28, CTRL_WAIT(1, 2)
    S_STS_128           R40, 0x2000, R32, CTRL_WAIT(2, 2)
    S_BRA               .gqa_skip_ld, PRED_NP5, CTRL_ALU(5)
    S_STS_128           R40, 0x1000, R44, CTRL_WAIT(4, 2)
    S_STS_128           R40, 0x3000, R48, CTRL_WAIT(8, 2)

.gqa_skip_ld:
    S_BAR_SYNC          CTRL_ALU(6)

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
    S_FMUL_R            R7, R7, R42, CTRL_ALU(6)

    S_FMAX_R            R52, R4, R5, CTRL_ALU(1)
    S_FMAX_R            R53, R6, R7, CTRL_ALU(6)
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
    S_FMUL_I            R7,  R7,  F32_LOG2E, CTRL_ALU(3)

    S_FMAX_R            R53, R53, R10, CTRL_ALU(1)
    S_FMAX_R            R4,  R4,  R10, CTRL_ALU(1)
    S_FMAX_R            R5,  R5,  R10, CTRL_ALU(1)
    S_FMAX_R            R6,  R6,  R10, CTRL_ALU(1)
    S_FMAX_R            R7,  R7,  R10, CTRL_ALU(3)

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
    S_FMUL_R            R23, R23, R25, CTRL_ALU(3)

%if OUT_HALF
    ; The O projection consumes half pairs in HMMA operand order.
    S_F2F_F16_F32       R20, R20, CTRL_WR(0, 1)
    S_F2F_F16_F32       R21, R21, CTRL_WR(1, 1)
    S_F2F_F16_F32       R22, R22, CTRL_WR(2, 1)
    S_F2F_F16_F32       R23, R23, CTRL_WR(3, 1)
    S_MOV_C0            R0, 0x160, CTRL_ALU(1)              ; out_f16_va (row-major!)
    S_MOV_C0            R1, 0x164, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(4)              ; q_dim
    S_SHF_R_U32_I       R9, R41, 2, CTRL_ALU(6)             ; lane * 4
    S_IMAD_I            R10, R11, 128, R9, CTRL_ALU(6)      ; col = q_h*128 + lane*4
    S_IMAD_R            R10, R12, R7, R10, CTRL_ALU(6)      ; b*q_dim + col
    S_IMAD_WIDE_U32_I   R0, R10, 2, R0, CTRL_ALU(2)         ; &out_f16[b, col]
    S_PRMT_I            R24, R20, 0x5410, R21, CTRL_WAIT(3, 1)
    S_PRMT_I            R25, R22, 0x5410, R23, CTRL_WAIT(12, 6)
    S_STG_E_64          R0, 0, R24, CTRL_ALU(6)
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
    S_LOP3_R            R2, R0, R1, LOP3_OR, CTRL_WAIT(11, 6)
    S_LOP3_R            R2, R2, R24, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .eb4_no_mir, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R2, 0x180, CTRL_ALU(1)
    S_MOV_C0            R3, 0x184, CTRL_ALU(1)
    S_MOV_C0            R4, 0x188, CTRL_ALU(1)
    S_MOV_C0            R5, 0x18c, CTRL_ALU(6)
    S_LDG_E_128         R12, R2, 16, CTRL_WR(2, 4)
    S_STG_E_128         R4, 16, R12, CTRL_WAIT(4, 6)
.eb4_no_mir:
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
    S_LOP3_R            R2, R0, R1, LOP3_OR, CTRL_WAIT(11, 6)
    S_LOP3_R            R2, R2, R24, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .eb6_no_mir, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R2, 0x180, CTRL_ALU(1)
    S_MOV_C0            R3, 0x184, CTRL_ALU(1)
    S_MOV_C0            R4, 0x188, CTRL_ALU(1)
    S_MOV_C0            R5, 0x18c, CTRL_ALU(6)
    S_LDG_E_128         R12, R2, 16, CTRL_WR(2, 4)
    S_STG_E_128         R4, 16, R12, CTRL_WAIT(4, 6)
.eb6_no_mir:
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
    S_F16_TO_F32_H0     R23, R23, CTRL_ALU(9)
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
    S_STS               R23, 0, R18, CTRL_ALU(6), PRED_P5
    S_BAR_SYNC          CTRL_ALU(6)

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
    S_STS               RZ, 0, R18, CTRL_WAIT(2, 6), PRED_P5
.rnf_skip_t0:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R18, RZ, 0, CTRL_WR(0, 4)           ; rrms
    S_SHL_I             R19, R0, 2, CTRL_WAIT(1, 6)         ; off = tid * 4

    ; Pass 2: 128-bit vectorized normalize & store -> out_va
    S_IMAD_R            R34, R1, R14, R19, CTRL_ALU(6)      ; b*dim + off
    S_IMAD_WIDE_U32_I   R32, R34, 2, R4, CTRL_ALU(6)        ; &out_f16[b, off] (row-major!)
    S_MOV_I             R36, 1, CTRL_ALU(1)
.rnf_st_lp:
    S_ISETP_U32_R       CMP_LT, P1, R19, R14, CTRL_YLD(13)
    S_BRA               .rnf_done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R19, 4, R8,  CTRL_WAIT(32, 1)  ; wait prev STG rd_bar 5
    S_IMAD_WIDE_U32_I   R22, R19, 4, R10, CTRL_ALU(6)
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
    S_F2F_F16_F32       R24, R24, CTRL_WR(0, 1)
    S_F2F_F16_F32       R25, R25, CTRL_WR(1, 1)
    S_F2F_F16_F32       R26, R26, CTRL_WR(2, 1)
    S_F2F_F16_F32       R27, R27, CTRL_WR(3, 4)
    S_PRMT_I            R34, R24, 0x5410, R25, CTRL_WAIT(3, 1)
    S_PRMT_I            R35, R26, 0x5410, R27, CTRL_WAIT(12, 6)
    S_STG_E_64          R32, 0, R34, CTRL_RD(5, 2)
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R36, 2048, R32, CTRL_WAIT(32, 6)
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
    S_IMAD_WIDE_U32_I   R4, R12, 2, R4, CTRL_ALU(1)         ; &out_f16[b, idx] (row-major!)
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
    S_F2F_F16_F32       R16, R16, CTRL_WR(0, 1)
    S_F2F_F16_F32       R17, R17, CTRL_WR(1, 1)
    S_F2F_F16_F32       R18, R18, CTRL_WR(2, 1)
    S_F2F_F16_F32       R19, R19, CTRL_WR(3, 4)
    S_PRMT_I            R24, R16, 0x5410, R17, CTRL_WAIT(3, 1)
    S_PRMT_I            R25, R18, 0x5410, R19, CTRL_WAIT(12, 6)
    S_STG_E_64          R4, 0, R24, CTRL_ALU(6)
%else
    S_STG_E_128         R4, 0, R16, CTRL_ALU(6)
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%assign SWIGLU_OUT_HALF 1
%endrep
