; ============================================================================
; kernels_sm37.asm - Kepler GK210 (SM37, Tesla K80) kernel pack
;
; Assembled by NASM with sass_sm37.inc. Zero nvcc. Zero ptxas.
; The pack includes a smoke kernel and eight inference kernels. No driver path.
;
; Kernels (each 256-byte aligned in .rodata, as in the SM86 pack):
;   1. k_smoke   out[i] = i * 3 + base, i = ctaid.x * ntid.x + tid.x
;                A smoke kernel for a first run on a K80. Its instructions
;                and schedule bytes are those CUDA 11.4 ptxas emits for "smoke" in
;                tools/sass-toolchain/sm37_reference.ptx, and its bytes equal
;                tools/sass-toolchain/hello_sm37.sass (make test).
;   2. k_embed_dequant   Q8_0 embedding row -> FP32
;   3. k_rmsnorm         RMSNorm of one FP32 vector
;   4. k_matvec_q8_0     y (+)= W x, Q8_0 weights, FP32 x and y
;   5. k_argmax_p1       per-block argmax of the logits
;   6. k_argmax_p2       argmax of the 64 block winners
;   7. k_matvec_swiglu_q8_0  silu(W_gate x) * (W_up x), Q8_0 weights
;   8. k_matvec_q8_0_4w  y (+)= W x as k_matvec_q8_0, one block of 4 warps per row
;   9. k_fused_qk_rope_gqa  Q/K norm, RoPE, KV-cache write and GQA attention
;
; Kernels 2-9 were written in PTX (kernels_sm37.ptx), compiled with CUDA
; 11.4.152 ptxas -arch=sm_37, and transcribed to NASM macros. See README.md
; for source credits. The instructions and schedule bytes are ptxas's, and
; test_kernels_sm37.py checks the bytes against ptxas when PTXAS_SM37 is set
; and runs every kernel on the SM37 emulator against NumPy.
; Each computes what its SM86 counterpart computes, with the same parameters
; in the same order, from c[0x0][0x140] instead of c[0x0][0x160].
;
; Constant bank 0 on Kepler: c[0x0][0x28] = ntid.x, c[0x0][0x44] = the stack
; top that ptxas loads into R1, and kernel parameters from c[0x0][0x140].
; ============================================================================

bits 64

%include "sass_sm37.inc"

section .rodata align=256

global sass_kernels_start
global sass_kernels_end
global k_smoke
global k_embed_dequant
global k_rmsnorm
global k_matvec_q8_0
global k_argmax_p1
global k_argmax_p2
global k_matvec_swiglu_q8_0
global k_matvec_q8_0_4w
global k_fused_qk_rope_gqa

sass_kernels_start:

; ----------------------------------------------------------------------------
; k_smoke(u64 out, u32 base)    params: out at c[0x0][0x140], base at 0x148
; ----------------------------------------------------------------------------
k_smoke:
    K_MOV_C0             R1, 0x44, 0x30                 ; R1 = stack top
    K_S2R                R0, SR_CTAID_X, 0x04
    K_MOV32I             R4, 3, 0x23
    K_S2R                R3, SR_TID_X, 0x28
    K_IMAD_C0            R0, R0, 0x28, R3, 0x04         ; i = ctaid.x * ntid.x + tid.x
    K_MOV32I             R3, 4, 0x28
    K_ISCADD_CC_C0       R2, R0, 0x140, 2, 0x20         ; R2 = lo(out + 4 * i)
    K_IMAD_R_C0          R4, R0, R4, 0x148, 0x2b        ; R4 = i * 3 + base
    K_IMAD_U32_HI_X_R_C0 R3, R0, R3, 0x144, 0x28        ; R3 = hi(out + 4 * i)
    K_ST_E               R2, 0, R4, 0x04                ; out[i] = R4
    K_EXIT               0x2e
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_embed_dequant(u64 emb, u64 out, u64 state, u32 dim, u32 row_stride)
;   params: emb 0x140, out 0x148, state 0x150, dim 0x158, row_stride 0x15c
;   out[i] = int8 emb[row][i] * FP16 scale[i / 32], row = state[0]
;   grid = ceil(dim / 256), block = 256
; ----------------------------------------------------------------------------
k_embed_dequant:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R0, SR_CTAID_X, 0x23
    K_S2R                  R3, SR_TID_X, 0x28
    K_IMAD_I               R0, R0, 0x100, R3, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x158, PRED_PT, 0x2c
    K_EXIT                 0x2e, PRED_P0
    K_MOV_C0               R2, 0x150, 0x20
    K_MOV_C0               R3, 0x154, 0x04
    K_SHR_U32_I            R5, R0, 0x5, 0x28
    K_LD_E                 R2, R2, 0x0, 0x04
    K_ISCADD_C0            R6, R5, 0x158, 0x1, 0x20
    K_MOV_C0               R4, 0x15c, 0x3f
    K_IMAD_U32_CC_R_C0     R7, R2, R4, 0x140, 0x2c
    K_IMAD_U32_HI_X_R_C0   R8, R2, R4, 0x144, 0x20
    K_IADD_CC              R4, R0, R7, 0x2c
    K_IADD_X               R5, RZ, R8, 0x04
    K_IADD_CC              R6, R6, R7, 0x2c
    K_IADD_X               R7, RZ, R8, 0x04
    K_LDG_E_S8_T           R4, R4, 0x20
    K_LDG_E_U16_P          R6, R6, 0x31
    K_ISCADD_CC_C0         R2, R0, 0x148, 0x2, 0x20
    K_MOV32I               R3, 0x4, 0x2b
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x14c, 0x20
    K_TEXDEPBAR            0x1, 0xc2
    K_I2F_F32_S32          R0, R4, 0x20
    K_TEXDEPBAR            0x0, 0x23
    K_F2F_F32_F16          R6, R6, 0x28
    K_FMUL                 R6, R6, R0, 0x28
    K_ST_E                 R2, 0x0, R6, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_rmsnorm(u64 out, u64 in, u64 w, u32 dim, f32 eps, f32 inv_dim)
;   params: out 0x140, in 0x148, w 0x150, dim 0x158, eps 0x15c, inv_dim 0x160
;   out[i] = (in[i] * rsqrt(sum(in^2) * inv_dim + eps)) * w[i], dim % 4 == 0
;   grid = 1, block = 256, shared = 36 bytes (8 warp sums, then the factor)
; ----------------------------------------------------------------------------
k_rmsnorm:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R12, SR_TID_X, 0x04
    K_SSY                  .L_00c0, 0x28
    K_MOV                  R5, RZ, 0x04
    K_SHF_L                R4, RZ, 0x2, R12, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R4, 0x158, PRED_PT, 0x2c
    K_NOP_S                0x2f, PRED_P0
    K_MOV                  R0, R4, 0x2f
.L_0050:
    K_ISCADD_CC_C0         R2, R0, 0x148, 0x2, 0x04
    K_MOV32I               R3, 0x4, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x14c, 0x20
    K_LDG_E_128_P          R8, R2, 0x31
    K_IADD32I              R0, R0, 0x400, 0x28
    K_ISETP_GE_U32_AND_C0  P1, PT, R0, 0x158, PRED_PT, 0x20
    K_TEXDEPBAR            0x0, 0xc2
    K_FFMA                 R5, R8, R8, R5, 0x28
    K_FFMA                 R5, R9, R9, R5, 0x28
    K_FFMA                 R5, R10, R10, R5, 0x28
    K_FFMA                 R5, R11, R11, R5, 0x04
    K_BRA                  .L_0050, 0x2e, PRED_NP1
    K_NOP_S                0x2f
.L_00c0:
    K_SHFL_BFLY_I          PT, R0, R5, 0x10, 0x1f, 0x04
    K_SHF_R                R2, R12, 0x5, RZ, 0x20
    K_SSY                  .L_01e8, 0x27
    K_ISETP_NE_AND         P1, PT, R2, RZ, PRED_PT, 0x2e
    K_FADD                 R3, R0, R5, 0x28
    K_SHF_L                R5, RZ, 0x2, R2, 0x04
    K_SHFL_BFLY_I          PT, R0, R3, 0x8, 0x1f, 0x37
    K_FADD                 R6, R3, R0, 0x28
    K_SHFL_BFLY_I          PT, R0, R6, 0x4, 0x1f, 0x37
    K_FADD                 R7, R6, R0, 0x28
    K_SHFL_BFLY_I          PT, R0, R7, 0x2, 0x1f, 0x37
    K_FADD                 R8, R7, R0, 0x04
    K_LOP32I_AND           R0, R12, 0x1f, 0x28
    K_SHFL_BFLY_I          PT, R9, R8, 0x1, 0x1f, 0x20
    K_ISETP_NE_AND         P2, PT, R0, RZ, PRED_PT, 0x36
    K_FADD                 R9, R8, R9, 0x28
    K_STS                  R5, 0x0, R9, 0x2e, PRED_NP2
    K_BAR_SYNC             0x20
    K_NOP_S                0x2f, PRED_P1
    K_BFI_I                R0, R0, 0x302, RZ, 0x04
    K_MOV_C0               R6, 0x160, 0x28
    K_LDS                  R0, R0, 0x0, 0x37
    K_SHFL_BFLY_I          PT, R3, R0, 0x4, 0x1f, 0x37
    K_FADD                 R3, R0, R3, 0x28
    K_SHFL_BFLY_I          PT, R2, R3, 0x2, 0x1f, 0x37
    K_FADD                 R2, R3, R2, 0x28
    K_SHFL_BFLY_I          PT, R5, R2, 0x1, 0x1f, 0x37
    K_FADD                 R5, R2, R5, 0x28
    K_FFMA_R_C0            R5, R5, R6, 0x15c, 0x28
    K_MUFU_RSQ             R5, R5, 0x28
    K_STS                  RZ, 0x20, R5, 0x04, PRED_NP2
    K_NOP_S                0x2f
.L_01e8:
    K_BAR_SYNC             0x20
    K_EXIT                 0x2f, PRED_P0
    K_LDS                  R0, RZ, 0x20, 0x20
    K_MOV                  R16, R4, 0x2f
.L_0210:
    K_ISCADD_CC_C0         R2, R16, 0x148, 0x2, 0x04
    K_MOV32I               R11, 0x4, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R16, R11, 0x14c, 0x20
    K_ISCADD_CC_C0         R4, R16, 0x150, 0x2, 0x2c
    K_IMAD_U32_HI_X_R_C0   R5, R16, R11, 0x154, 0x20
    K_LDG_E_128_T          R12, R2, 0x20
    K_LDG_E_128_P          R4, R4, 0x31
    K_ISCADD_CC_C0         R2, R16, 0x140, 0x2, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R16, R11, 0x144, 0x04
    K_IADD32I              R16, R16, 0x400, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R16, 0x158, PRED_PT, 0x20
    K_TEXDEPBAR            0x1, 0xc2
    K_FMUL                 R8, R0, R12, 0x20
    K_FMUL                 R9, R0, R13, 0x20
    K_FMUL                 R10, R0, R14, 0x20
    K_FMUL                 R11, R0, R15, 0x20
    K_TEXDEPBAR            0x0, 0x92
    K_FMUL                 R4, R4, R8, 0x04
    K_FMUL                 R5, R5, R9, 0x20
    K_FMUL                 R6, R6, R10, 0x20
    K_FMUL                 R7, R7, R11, 0x28
    K_ST_E_128             R2, 0x0, R4, 0x04
    K_BRA                  .L_0210, 0x2e, PRED_NP0
    K_MOV                  RZ, RZ, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_matvec_q8_0(u64 y, u64 w, u64 x, u32 M, u32 K, u32 row_stride, u32 add_res)
;   params: y 0x140, w 0x148, x 0x150, M 0x158, K 0x15c, row_stride 0x160,
;           add_res 0x164
;   y[row] (+)= sum_k w[row][k] * x[k], Q8_0 rows, K % 256 == 0
;   One warp per row: grid = ceil(M / 4), block = 128
; ----------------------------------------------------------------------------
k_matvec_q8_0:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R14, SR_TID_X, 0x23
    K_S2R                  R3, SR_CTAID_X, 0x24
    K_SHF_R                R0, R14, 0x5, RZ, 0x28
    K_IMAD_I               R0, R3, 0x4, R0, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x158, PRED_PT, 0x2c
    K_EXIT                 0x2e, PRED_P0
    K_MOV_C0               R2, 0x15c, 0x04
    K_LOP32I_AND           R14, R14, 0x1f, 0x20
    K_MOV                  R16, RZ, 0x27
    K_PRMT_I               R2, RZ, 0x765, R2, 0x28
    K_ISETP_NE_AND         P0, PT, R2, RZ, PRED_PT, 0x2c
    K_BRA                  .L_0298, 0x2f, PRED_NP0
    K_ISCADD_CC_C0         R18, R14, 0x150, 0x5, 0x20
    K_MOV32I               R3, 0x20, 0x04
    K_MOV                  R15, R2, 0x20
    K_MOV_C0               R23, 0x160, 0x2a
    K_IMAD_U32_HI_X_R_C0   R4, R14, R3, 0x154, 0x20
    K_SHR_U32_I            R3, R14, 0x2, 0x22
    K_IMAD_U32_CC_R_C0     R5, R0, R23, 0x148, 0x25
    K_ISCADD_C0            R3, R3, 0x15c, 0x1, 0x26
    K_IMAD_U32_HI_X_R_C0   R23, R0, R23, 0x14c, 0x23
    K_IMAD_U32_CC_I        R24, R14, 0x8, R5, 0x2c
    K_IMAD_U32_HI_X_I      R25, R14, 0x8, R23, 0x20
    K_IADD_CC              R22, R3, R5, 0x2c
    K_IADD_X               R23, RZ, R23, 0x2f
.L_00f0:
    K_MOV                  R2, R18, 0x04
    K_MOV                  R3, R4, 0x20
    K_MOV                  R4, R24, 0x04
    K_MOV                  R5, R25, 0x22
    K_MOV                  R12, R22, 0x04
    K_MOV                  R13, R23, 0x24
    K_IADD32I_CC           R6, R2, 0x10, 0x2c
    K_IADD_X               R7, RZ, R3, 0x04
    K_LDG_E_64_T           R18, R4, 0x20
    K_LDG_E_128_T          R8, R2, 0x20
    K_LDG_E_128_T          R4, R6, 0x20
    K_LDG_E_U16_P          R12, R12, 0x31
    K_IADD32I              R15, R15, 0xffffffff, 0x28
    K_ISETP_NE_AND         P0, PT, R15, RZ, PRED_PT, 0x20
    K_TEXDEPBAR            0x3, 0xc2
    K_I2F_F32_S8           R17, R18, 0, 0x23
    K_PRMT_I               R13, RZ, 0xfff7, R18, 0x04
    K_I2F_F32_S8           R20, R18, 1, 0x23
    K_I2F_F32_S8           R21, R18, 2, 0x20
    K_TEXDEPBAR            0x2, 0x23
    K_FMUL                 R17, R8, R17, 0x20
    K_FMUL                 R20, R9, R20, 0x04
    K_IADD32I_CC           R18, R2, 0x400, 0x20
    K_I2F_F32_S32          R13, R13, 0x04
    K_PRMT_I               R2, RZ, 0xfff7, R19, 0x23
    K_I2F_F32_S8           R8, R19, 0, 0x22
    K_FFMA                 R17, R10, R21, R17, 0x20
    K_I2F_F32_S8           R9, R19, 1, 0x23
    K_FFMA                 R20, R11, R13, R20, 0x04
    K_I2F_F32_S32          R2, R2, 0x21
    K_TEXDEPBAR            0x1, 0x23
    K_FFMA                 R8, R4, R8, R17, 0x20
    K_IADD_X               R4, RZ, R3, 0x04
    K_IADD32I_CC           R24, R24, 0x100, 0x20
    K_I2F_F32_S8           R19, R19, 2, 0x20
    K_FFMA                 R9, R5, R9, R20, 0x20
    K_TEXDEPBAR            0x0, 0xa2
    K_F2F_F32_F16          R3, R12, 0x04
    K_FFMA                 R2, R7, R2, R9, 0x20
    K_FFMA                 R6, R6, R19, R8, 0x20
    K_IADD_X               R25, RZ, R25, 0x04
    K_IADD32I_CC           R22, R22, 0x10, 0x2c
    K_FADD                 R6, R6, R2, 0x04
    K_IADD_X               R23, RZ, R23, 0x28
    K_FFMA                 R16, R6, R3, R16, 0x04
    K_BRA                  .L_00f0, 0x2e, PRED_P0
.L_0298:
    K_SHFL_BFLY_I          PT, R3, R16, 0x10, 0x1f, 0x20
    K_ISETP_NE_AND         P0, PT, R14, RZ, PRED_PT, 0x36
    K_FADD                 R3, R3, R16, 0x28
    K_SHFL_BFLY_I          PT, R2, R3, 0x8, 0x1f, 0x37
    K_FADD                 R2, R3, R2, 0x28
    K_SHFL_BFLY_I          PT, R4, R2, 0x4, 0x1f, 0x37
    K_FADD                 R4, R2, R4, 0x28
    K_SHFL_BFLY_I          PT, R5, R4, 0x2, 0x1f, 0x37
    K_FADD                 R5, R4, R5, 0x28
    K_SHFL_BFLY_I          PT, R6, R5, 0x1, 0x1f, 0x04
    K_EXIT                 0x2f, PRED_P0
    K_ISCADD_CC_C0         R2, R0, 0x140, 0x2, 0x20
    K_ISETP_NE_AND_C0      P0, PT, RZ, 0x164, PRED_PT, 0x04
    K_FADD                 R6, R5, R6, 0x20
    K_MOV32I               R3, 0x4, 0x2b
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x144, 0x04
    K_BRA                  .L_0340, 0x2e, PRED_NP0
    K_LD_E                 R0, R2, 0x0, 0x3f
    K_FADD                 R6, R0, R6, 0x2f
.L_0340:
    K_ST_E                 R2, 0x0, R6, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_argmax_p1(u64 logits, u64 scratch, u32 vocab_size)
;   params: logits 0x140, scratch 0x148, vocab_size 0x150
;   Block b's largest logit and its index (smallest on ties, NaN skipped) to
;   scratch[b] and scratch[64 + b]. vocab_size % 4 == 0.
;   grid = 64, block = 256, shared = 64 bytes (8 values, then 8 indices)
; ----------------------------------------------------------------------------
k_argmax_p1:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R12, SR_TID_X, 0x04
    K_SSY                  .L_0120, 0x20
    K_MOV32I               R4, 0xff800000, 0x04
    K_MOV                  R5, RZ, 0x22
    K_S2R                  R13, SR_CTAID_X, 0x28
    K_IMAD_I               R0, R13, 0x100, R12, 0x28
    K_SHF_L                R0, RZ, 0x2, R0, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x150, PRED_PT, 0x2c
    K_NOP_S                0x2f, PRED_P0
.L_0060:
    K_ISCADD_CC_C0         R2, R0, 0x140, 0x2, 0x04
    K_MOV32I               R3, 0x4, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x144, 0x20
    K_LDG_E_128_P          R8, R2, 0x31
    K_TEXDEPBAR            0x0, 0xc2
    K_FSETP_GT_AND         P1, PT, R8, R4, PRED_PT, 0x2c
    K_SEL                  R4, R8, R4, PRED_P1, 0x20
    K_SEL                  R5, R0, R5, PRED_P1, 0x27
    K_FSETP_GT_AND         P2, PT, R9, R4, PRED_PT, 0x2c
    K_SEL                  R4, R9, R4, PRED_P2, 0x04
    K_IADD32I              R5, R0, 0x1, 0x28, PRED_P2
    K_FSETP_GT_AND         P0, PT, R10, R4, PRED_PT, 0x2c
    K_SEL                  R4, R10, R4, PRED_P0, 0x28
    K_IADD32I              R5, R0, 0x2, 0x04, PRED_P0
    K_FSETP_GT_AND         P1, PT, R11, R4, PRED_PT, 0x2c
    K_IADD32I              R5, R0, 0x3, 0x04, PRED_P1
    K_IADD32I              R0, R0, 0x10000, 0x20
    K_SEL                  R4, R11, R4, PRED_P1, 0x27
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x150, PRED_PT, 0x2c
    K_BRA                  .L_0060, 0x2e, PRED_NP0
    K_NOP_S                0x2f
.L_0120:
    K_SHFL_BFLY_I          PT, R2, R5, 0x10, 0x1f, 0x04
    K_SSY                  .L_02b0, 0x23
    K_SHFL_BFLY_I          PT, R0, R4, 0x10, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R2, R5, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R0, R4, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R0, R4, PRED_P0, 0x2c
    K_SEL                  R2, R2, R5, PRED_P0, 0x28
    K_SEL                  R0, R0, R4, PRED_P0, 0x04
    K_SHFL_BFLY_I          PT, R6, R2, 0x8, 0x1f, 0x28
    K_SHFL_BFLY_I          PT, R3, R0, 0x8, 0x1f, 0x2e
    K_ISETP_GE_U32_AND     P0, PT, R6, R2, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R3, R0, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R3, R0, PRED_P0, 0x2c
    K_SEL                  R6, R6, R2, PRED_P0, 0x28
    K_SEL                  R3, R3, R0, PRED_P0, 0x04
    K_SHFL_BFLY_I          PT, R5, R6, 0x4, 0x1f, 0x28
    K_SHFL_BFLY_I          PT, R4, R3, 0x4, 0x1f, 0x2e
    K_ISETP_GE_U32_AND     P0, PT, R5, R6, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R4, R3, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R4, R3, PRED_P0, 0x2c
    K_SEL                  R5, R5, R6, PRED_P0, 0x20
    K_SEL                  R4, R4, R3, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R2, R5, 0x2, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R0, R4, 0x2, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R2, R5, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R0, R4, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R0, R4, PRED_P0, 0x2c
    K_SEL                  R6, R2, R5, PRED_P0, 0x04
    K_SHF_R                R2, R12, 0x5, RZ, 0x20
    K_SEL                  R3, R0, R4, PRED_P0, 0x27
    K_LOP32I_AND           R0, R12, 0x1f, 0x04
    K_ISETP_NE_AND         P2, PT, R2, RZ, PRED_PT, 0x20
    K_SHFL_BFLY_I          PT, R8, R6, 0x1, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R7, R3, 0x1, 0x1f, 0x23
    K_ISETP_NE_AND         P1, PT, R0, RZ, PRED_PT, 0x2f
    K_ISETP_GE_U32_AND     P0, PT, R8, R6, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R7, R3, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R7, R3, PRED_P0, 0x2c
    K_SEL                  R7, R7, R3, PRED_P0, 0x21
    K_SEL                  R6, R8, R6, PRED_P0, 0x04
    K_NOP_S                0x2f, PRED_P1
    K_SHF_L                R2, RZ, 0x2, R2, 0x28
    K_STS                  R2, 0x0, R7, 0x2e
    K_STS_S                R2, 0x20, R6, 0x2f
.L_02b0:
    K_BAR_SYNC             0x20
    K_EXIT                 0x2f, PRED_P2
    K_BFI_I                R0, R0, 0x302, RZ, 0x28
    K_LDS                  R3, R0, 0x20, 0x23
    K_LDS                  R2, R0, 0x0, 0x33
    K_SHFL_BFLY_I          PT, R5, R3, 0x4, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R4, R2, 0x4, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R5, R3, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R4, R2, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R4, R2, PRED_P0, 0x2c
    K_SEL                  R5, R5, R3, PRED_P0, 0x20
    K_SEL                  R4, R4, R2, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R6, R5, 0x2, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R7, R4, 0x2, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R6, R5, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R7, R4, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R7, R4, PRED_P0, 0x2c
    K_SEL                  R6, R6, R5, PRED_P0, 0x20
    K_SEL                  R7, R7, R4, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R8, R6, 0x1, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R0, R7, 0x1, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R8, R6, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R0, R7, PRED_NP0, 0x20
    K_EXIT                 0x2f, PRED_P1
    K_ISCADD_CC_C0         R2, R13, 0x148, 0x2, 0x04
    K_MOV32I               R3, 0x4, 0x20
    K_FSETP_GT_OR          P0, PT, R0, R7, PRED_P0, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R13, R3, 0x14c, 0x04
    K_SEL                  R6, R8, R6, PRED_P0, 0x20
    K_SEL                  R7, R0, R7, PRED_P0, 0x27
    K_ST_E                 R2, 0x100, R6, 0x2e
    K_ST_E                 R2, 0x0, R7, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_argmax_p2(u64 scratch, u64 state)
;   params: scratch 0x140, state 0x148
;   One warp reduces k_argmax_p1's 64 winners; the index goes to the u32 at
;   state + 8 bytes. grid = 1, block = 32
; ----------------------------------------------------------------------------
k_argmax_p2:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R8, SR_TID_X, 0x04
    K_MOV32I               R3, 0x4, 0x28
    K_ISCADD_CC_C0         R2, R8, 0x140, 0x2, 0x2c
    K_IMAD_U32_HI_X_R_C0   R3, R8, R3, 0x144, 0x04
    K_ISETP_NE_AND         P1, PT, R8, RZ, PRED_PT, 0x28
    K_LD_E                 R4, R2, 0x100, 0x23
    K_LD_E                 R7, R2, 0x180, 0x23
    K_LD_E                 R0, R2, 0x0, 0x23
    K_LD_E                 R5, R2, 0x80, 0x3f
    K_ISETP_GE_U32_AND     P0, PT, R7, R4, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R5, R0, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R5, R0, PRED_P0, 0x2c
    K_SEL                  R4, R7, R4, PRED_P0, 0x28
    K_SEL                  R0, R5, R0, PRED_P0, 0x04
    K_SHFL_BFLY_I          PT, R7, R4, 0x10, 0x1f, 0x28
    K_SHFL_BFLY_I          PT, R5, R0, 0x10, 0x1f, 0x2e
    K_ISETP_GE_U32_AND     P0, PT, R7, R4, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R5, R0, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R5, R0, PRED_P0, 0x2c
    K_SEL                  R7, R7, R4, PRED_P0, 0x20
    K_SEL                  R5, R5, R0, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R3, R7, 0x8, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R2, R5, 0x8, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R3, R7, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R2, R5, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R2, R5, PRED_P0, 0x2c
    K_SEL                  R3, R3, R7, PRED_P0, 0x20
    K_SEL                  R2, R2, R5, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R0, R3, 0x4, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R4, R2, 0x4, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R0, R3, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R4, R2, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R4, R2, PRED_P0, 0x2c
    K_SEL                  R0, R0, R3, PRED_P0, 0x20
    K_SEL                  R4, R4, R2, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R6, R0, 0x2, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R5, R4, 0x2, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R6, R0, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R5, R4, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R5, R4, PRED_P0, 0x2c
    K_SEL                  R6, R6, R0, PRED_P0, 0x20
    K_SEL                  R5, R5, R4, PRED_P0, 0x27
    K_SHFL_BFLY_I          PT, R3, R6, 0x1, 0x1f, 0x23
    K_SHFL_BFLY_I          PT, R2, R5, 0x1, 0x1f, 0x33
    K_ISETP_GE_U32_AND     P0, PT, R3, R6, PRED_PT, 0x2c
    K_FSETP_EQ_AND         P0, PT, R2, R5, PRED_NP0, 0x2c
    K_FSETP_GT_OR          P0, PT, R2, R5, PRED_P0, 0x20
    K_EXIT                 0x2f, PRED_P1
    K_SEL                  R6, R3, R6, PRED_P0, 0x04
    K_MOV_C0               R2, 0x148, 0x20
    K_MOV_C0               R3, 0x14c, 0x28
    K_ST_E                 R2, 0x8, R6, 0x04
    K_EXIT                 0x2e
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_matvec_swiglu_q8_0(u64 out, u64 w_gate, u64 x, u32 M, u32 K,
;                      u32 row_stride, u32 unused, u64 w_up)
;   params: out 0x140, w_gate 0x148, x 0x150, M 0x158, K 0x15c,
;           row_stride 0x160, unused 0x164, w_up 0x168
;   out[row] = silu(w_gate[row] . x) * (w_up[row] . x), Q8_0 rows sharing
;   row_stride, K % 256 == 0; silu(g) = g / (1 + 2^clamp(-g log2 e, -80, 80))
;   K = 0 skips the loads; out[row] = +0
;   One warp per row: grid = ceil(M / 4), block = 128, no shared memory
; ----------------------------------------------------------------------------
k_matvec_swiglu_q8_0:
    K_MOV_C0               R1, 0x44, 0x30
    K_S2R                  R16, SR_TID_X, 0x23
    K_S2R                  R3, SR_CTAID_X, 0x24
    K_SHF_R                R0, R16, 0x5, RZ, 0x28
    K_IMAD_I               R0, R3, 0x4, R0, 0x28
    K_ISETP_GE_U32_AND_C0  P0, PT, R0, 0x158, PRED_PT, 0x2c
    K_EXIT                 0x2e, PRED_P0
    K_MOV_C0               R26, 0x15c, 0x04
    K_LOP32I_AND           R16, R16, 0x1f, 0x20
    K_MOV                  R19, RZ, 0x04
    K_MOV                  R17, RZ, 0x27
    K_PRMT_I               R26, RZ, 0x765, R26, 0x28
    K_ISETP_NE_AND         P0, PT, R26, RZ, PRED_PT, 0x2c
    K_BRA                  .L_03c0, 0x2f, PRED_NP0
    K_ISCADD_CC_C0         R12, R16, 0x150, 0x5, 0x04
    K_MOV32I               R13, 0x20, 0x23
    K_MOV_C0               R27, 0x160, 0x04
    K_SHR_U32_I            R2, R16, 0x2, 0x28
    K_IMAD_U32_HI_X_R_C0   R13, R16, R13, 0x154, 0x20
    K_ISCADD_C0            R2, R2, 0x15c, 0x1, 0x22
    K_IMAD_U32_CC_R_C0     R22, R0, R27, 0x148, 0x2c
    K_IMAD_U32_HI_X_R_C0   R23, R0, R27, 0x14c, 0x23
    K_IMAD_U32_CC_R_C0     R3, R0, R27, 0x168, 0x2c
    K_IMAD_U32_HI_X_R_C0   R27, R0, R27, 0x16c, 0x23
    K_IMAD_U32_CC_I        R18, R16, 0x8, R22, 0x2c
    K_IMAD_U32_HI_X_I      R25, R16, 0x8, R23, 0x20
    K_IADD_CC              R22, R2, R22, 0x2c
    K_IADD_X               R23, RZ, R23, 0x20
    K_IMAD_U32_CC_I        R20, R16, 0x8, R3, 0x2c
    K_IMAD_U32_HI_X_I      R21, R16, 0x8, R27, 0x20
    K_IADD_CC              R24, R2, R3, 0x2c
    K_IADD_X               R27, RZ, R27, 0x2f
.L_0128:
    K_IADD32I_CC           R8, R12, 0x10, 0x04
    K_MOV                  R2, R18, 0x20
    K_MOV                  R3, R25, 0x20
    K_MOV                  R30, R24, 0x04
    K_MOV                  R31, R27, 0x2a
    K_IADD_X               R9, RZ, R13, 0x04
    K_LDG_E_64_T           R2, R2, 0x20
    K_LDG_E_64_T           R14, R20, 0x20
    K_LDG_E_128_T          R4, R12, 0x20
    K_LDG_E_128_T          R8, R8, 0x20
    K_LDG_E_U16_T          R28, R22, 0x20
    K_LDG_E_U16_P          R29, R30, 0x31
    K_IADD32I_CC           R12, R12, 0x400, 0x04
    K_IADD32I              R26, R26, 0xffffffff, 0x2c
    K_ISETP_NE_AND         P0, PT, R26, RZ, PRED_PT, 0x04
    K_IADD_X               R13, RZ, R13, 0x20
    K_IADD32I_CC           R18, R18, 0x100, 0x2c
    K_IADD_X               R25, RZ, R25, 0x04
    K_IADD32I_CC           R20, R20, 0x100, 0x2c
    K_IADD_X               R21, RZ, R21, 0x04
    K_IADD32I_CC           R22, R22, 0x10, 0x2c
    K_IADD_X               R23, RZ, R23, 0x04
    K_IADD32I_CC           R24, R24, 0x10, 0x2c
    K_IADD_X               R27, RZ, R27, 0x20
    K_TEXDEPBAR            0x5, 0xc2
    K_I2F_F32_S8           R30, R2, 1, 0x20
    K_TEXDEPBAR            0x4, 0x23
    K_I2F_F32_S8           R31, R2, 0, 0x04
    K_PRMT_I               R35, RZ, 0xfff7, R14, 0x23
    K_I2F_F32_S8           R32, R2, 2, 0x04
    K_PRMT_I               R2, RZ, 0xfff7, R2, 0x21
    K_TEXDEPBAR            0x3, 0x23
    K_I2F_F32_S8           R37, R14, 0, 0x23
    K_FMUL                 R30, R5, R30, 0x04
    K_I2F_F32_S32          R2, R2, 0x23
    K_FMUL                 R31, R4, R31, 0x04
    K_I2F_F32_S32          R35, R35, 0x20
    K_FMUL                 R40, R4, R37, 0x22
    K_PRMT_I               R4, RZ, 0xfff7, R15, 0x04
    K_I2F_F32_S8           R36, R14, 1, 0x20
    K_FFMA                 R30, R7, R2, R30, 0x04
    K_PRMT_I               R2, RZ, 0xfff7, R3, 0x22
    K_I2F_F32_S8           R39, R14, 2, 0x23
    K_FFMA                 R31, R6, R32, R31, 0x04
    K_I2F_F32_S8           R34, R3, 1, 0x23
    K_FMUL                 R36, R5, R36, 0x04
    K_I2F_F32_S8           R33, R3, 0, 0x23
    K_FFMA                 R6, R6, R39, R40, 0x04
    K_I2F_F32_S8           R3, R3, 2, 0x21
    K_TEXDEPBAR            0x2, 0x23
    K_I2F_F32_S8           R5, R15, 0, 0x04
    K_FFMA                 R30, R9, R34, R30, 0x23
    K_FFMA                 R7, R7, R35, R36, 0x04
    K_I2F_F32_S32          R2, R2, 0x23
    K_FFMA                 R31, R8, R33, R31, 0x04
    K_I2F_F32_S32          R4, R4, 0x20
    K_FFMA                 R6, R8, R5, R6, 0x23
    K_I2F_F32_S8           R14, R15, 1, 0x04
    K_FFMA                 R2, R11, R2, R30, 0x22
    K_I2F_F32_S8           R15, R15, 2, 0x20
    K_FFMA                 R3, R10, R3, R31, 0x20
    K_TEXDEPBAR            0x1, 0x23
    K_FFMA                 R7, R9, R14, R7, 0x23
    K_F2F_F32_F16          R28, R28, 0x04
    K_FADD                 R2, R3, R2, 0x20
    K_FFMA                 R6, R10, R15, R6, 0x20
    K_TEXDEPBAR            0x0, 0x23
    K_FFMA                 R7, R11, R4, R7, 0x22
    K_F2F_F32_F16          R29, R29, 0x04
    K_FFMA                 R19, R2, R28, R19, 0x25
    K_FADD                 R6, R6, R7, 0x28
    K_FFMA                 R17, R6, R29, R17, 0x04
    K_BRA                  .L_0128, 0x2e, PRED_P0
.L_03c0:
    K_SHFL_BFLY_I          PT, R2, R19, 0x10, 0x1f, 0x20
    K_ISETP_NE_AND         P0, PT, R16, RZ, PRED_PT, 0x36
    K_FADD                 R3, R2, R19, 0x20
    K_SHFL_BFLY_I          PT, R2, R17, 0x10, 0x1f, 0x27
    K_SHFL_BFLY_I          PT, R4, R3, 0x8, 0x1f, 0x2f
    K_FADD                 R2, R2, R17, 0x27
    K_FADD                 R5, R3, R4, 0x20
    K_SHFL_BFLY_I          PT, R4, R2, 0x8, 0x1f, 0x27
    K_SHFL_BFLY_I          PT, R6, R5, 0x4, 0x1f, 0x2f
    K_FADD                 R4, R2, R4, 0x27
    K_FADD                 R6, R5, R6, 0x20
    K_SHFL_BFLY_I          PT, R7, R4, 0x4, 0x1f, 0x27
    K_SHFL_BFLY_I          PT, R8, R6, 0x2, 0x1f, 0x2f
    K_FADD                 R7, R4, R7, 0x27
    K_FADD                 R8, R6, R8, 0x20
    K_SHFL_BFLY_I          PT, R3, R7, 0x2, 0x1f, 0x27
    K_SHFL_BFLY_I          PT, R11, R8, 0x1, 0x1f, 0x2f
    K_FADD                 R9, R7, R3, 0x27
    K_FADD                 R11, R8, R11, 0x20
    K_SHFL_BFLY_I          PT, R5, R9, 0x1, 0x1f, 0x04
    K_EXIT                 0x2f, PRED_P0
    K_FMUL32I              R2, R11, 0xbfb8aa3b, 0x04
    K_MOV32I               R6, 0x4, 0x20
    K_FADD                 R5, R9, R5, 0x27
    K_FMNMX_I              R2, R2, 0xc2a00000, PRED_NPT, 0x28
    K_FMNMX_I              R2, R2, 0x42a00000, PRED_PT, 0x28
    K_RRO_EX2              R2, R2, 0x28
    K_MUFU_EX2             R2, R2, 0x28
    K_FADD_I               R3, R2, 0x3f800000, 0x20
    K_ISCADD_CC_C0         R2, R0, 0x140, 0x2, 0x27
    K_MUFU_RCP             R4, R3, 0x24
    K_IMAD_U32_HI_X_R_C0   R3, R0, R6, 0x144, 0x23
    K_FMUL                 R4, R11, R4, 0x28
    K_FMUL                 R4, R5, R4, 0x28
    K_ST_E                 R2, 0x0, R4, 0x20
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_matvec_q8_0_4w(u64 y, u64 w, u64 x, u32 M, u32 K, u32 row_stride,
;                  u32 add_res)
;   params as k_matvec_q8_0: y 0x140, w 0x148, x 0x150, M 0x158, K 0x15c,
;           row_stride 0x160, add_res 0x164
;   y[row] (+)= sum_k w[row][k] * x[k], Q8_0 rows, K % 1024 == 0
;   K = 0 skips the loads; the empty sum is +0
;   Four warps per row: grid = M, block = 128, shared = 16 bytes
; ----------------------------------------------------------------------------
k_matvec_q8_0_4w:
    K_MOV_C0               R1, 0x44, 0x30
    K_MOV_C0               R2, 0x15c, 0x04
    K_S2R                  R22, SR_TID_X, 0x23
    K_MOV                  R19, RZ, 0x04
    K_S2R                  R0, SR_CTAID_X, 0x24
    K_SHF_R                R2, R2, 0xa, RZ, 0x04
    K_LOP32I_AND           R13, R22, 0x1f, 0x28
    K_SHF_R                R12, R22, 0x5, RZ, 0x04
    K_ISETP_NE_AND         P0, PT, R2, RZ, PRED_PT, 0x2c
    K_BRA                  .L_0298, 0x2f, PRED_NP0
    K_MOV_C0               R25, 0x160, 0x04
    K_IMAD_I               R3, R12, 0x20, R13, 0x20
    K_SHR_U32_I            R5, R13, 0x2, 0x04
    K_MOV                  R18, R2, 0x27
    K_MOV32I               R8, 0x4, 0x04
    K_IMAD_U32_CC_R_C0     R24, R0, R25, 0x148, 0x20
    K_SHL_I                R3, R3, 0x3, 0x22
    K_IMAD_I               R5, R12, 0x8, R5, 0x28
    K_IMAD_U32_HI_X_R_C0   R25, R0, R25, 0x14c, 0x20
    K_ISCADD_CC_C0         R17, R3, 0x150, 0x2, 0x2c
    K_IMAD_U32_HI_X_R_C0   R8, R3, R8, 0x154, 0x20
    K_IADD_CC              R26, R3, R24, 0x20
    K_ISCADD_C0            R3, R5, 0x15c, 0x1, 0x2b
    K_IADD_X               R27, RZ, R25, 0x20
    K_IADD_CC              R24, R3, R24, 0x2c
    K_IADD_X               R25, RZ, R25, 0x2f
.L_00f0:
    K_MOV                  R2, R17, 0x04
    K_MOV                  R3, R8, 0x20
    K_MOV                  R4, R26, 0x04
    K_MOV                  R5, R27, 0x22
    K_MOV                  R16, R24, 0x04
    K_MOV                  R17, R25, 0x24
    K_IADD32I_CC           R6, R2, 0x10, 0x2c
    K_IADD_X               R7, RZ, R3, 0x04
    K_LDG_E_64_T           R14, R4, 0x20
    K_LDG_E_128_T          R8, R2, 0x20
    K_LDG_E_128_T          R4, R6, 0x20
    K_LDG_E_U16_P          R16, R16, 0x31
    K_IADD32I              R18, R18, 0xffffffff, 0x28
    K_ISETP_NE_AND         P0, PT, R18, RZ, PRED_PT, 0x20
    K_TEXDEPBAR            0x3, 0xc2
    K_I2F_F32_S8           R20, R14, 0, 0x23
    K_PRMT_I               R17, RZ, 0xfff7, R14, 0x04
    K_I2F_F32_S8           R21, R14, 1, 0x23
    K_I2F_F32_S8           R14, R14, 2, 0x20
    K_TEXDEPBAR            0x2, 0x23
    K_FMUL                 R23, R8, R20, 0x20
    K_FMUL                 R21, R9, R21, 0x20
    K_I2F_F32_S32          R8, R17, 0x20
    K_IADD32I_CC           R17, R2, 0x1000, 0x04
    K_PRMT_I               R2, RZ, 0xfff7, R15, 0x22
    K_I2F_F32_S8           R9, R15, 0, 0x22
    K_FFMA                 R10, R10, R14, R23, 0x21
    K_FFMA                 R11, R11, R8, R21, 0x20
    K_I2F_F32_S8           R8, R15, 1, 0x23
    K_I2F_F32_S8           R15, R15, 2, 0x20
    K_TEXDEPBAR            0x1, 0x23
    K_FFMA                 R11, R5, R8, R11, 0x20
    K_IADD_X               R8, RZ, R3, 0x04
    K_IADD32I_CC           R26, R26, 0x400, 0x20
    K_FFMA                 R9, R4, R9, R10, 0x28
    K_I2F_F32_S32          R2, R2, 0x04
    K_FFMA                 R6, R6, R15, R9, 0x21
    K_TEXDEPBAR            0x0, 0x23
    K_IADD_X               R27, RZ, R27, 0x04
    K_IADD32I_CC           R24, R24, 0x40, 0x20
    K_F2F_F32_F16          R4, R16, 0x21
    K_FFMA                 R2, R7, R2, R11, 0x29
    K_FADD                 R2, R6, R2, 0x04
    K_IADD_X               R25, RZ, R25, 0x28
    K_FFMA                 R19, R2, R4, R19, 0x04
    K_BRA                  .L_00f0, 0x2e, PRED_P0
.L_0298:
    K_SHFL_BFLY_I          PT, R2, R19, 0x10, 0x1f, 0x04
    K_SHF_L                R12, RZ, 0x2, R12, 0x20
    K_ISETP_NE_AND         P0, PT, R13, RZ, PRED_PT, 0x20
    K_ISETP_NE_AND         P1, PT, R22, RZ, PRED_PT, 0x35
    K_FADD                 R2, R2, R19, 0x28
    K_SHFL_BFLY_I          PT, R3, R2, 0x8, 0x1f, 0x37
    K_FADD                 R3, R2, R3, 0x28
    K_SHFL_BFLY_I          PT, R4, R3, 0x4, 0x1f, 0x37
    K_FADD                 R4, R3, R4, 0x28
    K_SHFL_BFLY_I          PT, R5, R4, 0x2, 0x1f, 0x37
    K_FADD                 R5, R4, R5, 0x28
    K_SHFL_BFLY_I          PT, R6, R5, 0x1, 0x1f, 0x37
    K_FADD                 R7, R5, R6, 0x28
    K_STS                  R12, 0x0, R7, 0x2e, PRED_NP0
    K_BAR_SYNC             0x20
    K_EXIT                 0x2f, PRED_P1
    K_ISCADD_CC_C0         R2, R0, 0x140, 0x2, 0x04
    K_MOV32I               R3, 0x4, 0x20
    K_ISETP_NE_AND_C0      P0, PT, RZ, 0x164, PRED_PT, 0x20
    K_LDS_128              R4, RZ, 0x0, 0x2a
    K_IMAD_U32_HI_X_R_C0   R3, R0, R3, 0x144, 0x2c
    K_LD_E                 R0, R2, 0x0, 0x04, PRED_P0
    K_FADD                 R4, R4, R5, 0x20
    K_FADD                 R7, R6, R7, 0x28
    K_FADD                 R4, R4, R7, 0x3f
    K_FADD                 R4, R0, R4, 0x28, PRED_P0
    K_ST_E                 R2, 0x0, R4, 0x04
    K_EXIT                 0x2f
    K_END_KERNEL

    K_ALIGN 256

; ----------------------------------------------------------------------------
; k_fused_qk_rope_gqa(u64 att_out, u64 q, u64 k, u64 v, u64 q_norm,
;     u64 k_norm, u64 k_cache, u64 v_cache, u64 cos_table, u64 sin_table,
;     u64 state, u32 kv_head_stride, u32 gqa_recip, f32 att_scale, f32 eps,
;     f32 inv_head_dim, u32 gqa_group, u32 has_norm)
;   params: att_out 0x140, q 0x148, k 0x150, v 0x158, q_norm 0x160,
;           k_norm 0x168, k_cache 0x170, v_cache 0x178, cos_table 0x180,
;           sin_table 0x188, state 0x190 (pos at +4), kv_head_stride 0x198,
;           gqa_recip 0x19c, att_scale 0x1a0, eps 0x1a4, inv_head_dim 0x1a8,
;           gqa_group 0x1ac, has_norm 0x1b0
;   Q/K RMSNorm (if has_norm), NeoX RoPE, the KV-cache write at pos (the
;   group's primary head) and GQA attention over 0..pos, head_dim 128: the
;   SM86 kernel's variant with an FP32 cache and no bias
;   grid = n_heads, block = 512, shared = 9856 bytes (the host passes 0x2800)
; ----------------------------------------------------------------------------
k_fused_qk_rope_gqa:
    K_MOV_C0               R1, 0x44, 0x30
    K_MOV_C0               R4, 0x190, 0x04
    K_MOV_C0               R5, 0x194, 0x28
    K_LD_E                 R0, R4, 0x4, 0x04
    K_S2R                  R20, SR_TID_X, 0x20
    K_SSY                  .L_0438, 0x22
    K_S2R                  R2, SR_CTAID_X, 0x24
    K_SHF_R                R3, R20, 0x5, RZ, 0x04
    K_LOP32I_AND           R20, R20, 0x1f, 0x28
    K_IMUL_C0              R21, R2, 0x19c, 0x04
    K_ISETP_GE_U32_AND_I   P0, PT, R3, 0x2, PRED_PT, 0x2c
    K_PRMT_I               R21, RZ, 0x76, R21, 0x04
    K_NOP_S                0x2f, PRED_P0
    K_SHF_L                R17, RZ, 0x3, R20, 0x20
    K_ICMP_EQ              R16, R2, R21, R3, 0x04
    K_MOV_C0               R4, 0x148, 0x27
    K_IMAD_I               R6, R0, 0x100, R17, 0x20
    K_ICMP_EQ_C0           R9, R4, 0x150, R3, 0x22
    K_MOV_C0               R4, 0x14c, 0x04
    K_IMAD_I               R16, R16, 0x200, R17, 0x28
    K_IADD_CC              R8, R16, R9, 0x20
    K_ICMP_EQ_C0           R4, R4, 0x154, R3, 0x2b
    K_IADD_X               R9, RZ, R4, 0x20
    K_IADD_CC_C0           R4, R6, 0x180, 0x2c
    K_IADD_X_C0            R5, RZ, 0x184, 0x20
    K_IADD_CC_C0           R6, R6, 0x188, 0x2c
    K_IADD_X_C0            R7, RZ, 0x18c, 0x04
    K_IADD32I_CC           R10, R8, 0x100, 0x2c
    K_IADD_X               R11, RZ, R9, 0x04
    K_LDG_E_64_T           R4, R4, 0x20
    K_LDG_E_64_T           R6, R6, 0x20
    K_LDG_E_64_T           R8, R8, 0x20
    K_LDG_E_64_P           R10, R10, 0x31
    K_MOV_C0               R12, 0x160, 0x04
    K_MOV_C0               R13, 0x164, 0x20
    K_ISETP_NE_AND_C0      P0, PT, RZ, 0x1b0, PRED_PT, 0x22
    K_IMUL_C0              R15, R21, 0x1ac, 0x28
    K_ICMP_EQ_C0           R12, R12, 0x168, R3, 0x04
    K_ISETP_NE_AND         P1, PT, R15, R2, PRED_PT, 0x20
    K_ICMP_EQ_C0           R13, R13, 0x16c, R3, 0x27
    K_IADD_CC              R12, R17, R12, 0x2c
    K_IADD_X               R13, RZ, R13, 0x20
    K_IADD32I_CC           R14, R12, 0x100, 0x2c
    K_IADD_X               R15, RZ, R13, 0x04
    K_BRA                  .L_02b8, 0x2f, PRED_NP0
    K_LDG_E_64_T           R12, R12, 0x20
    K_LDG_E_64_P           R14, R14, 0x31
    K_TEXDEPBAR            0x2, 0x23
    K_FMUL                 R19, R8, R8, 0x20
    K_FMUL                 R18, R9, R9, 0x04
    K_MOV_C0               R26, 0x1a8, 0x27
    K_FFMA                 R19, R10, R10, R19, 0x20
    K_FFMA                 R18, R11, R11, R18, 0x28
    K_FADD                 R18, R19, R18, 0x28
    K_SHFL_BFLY_I          PT, R19, R18, 0x10, 0x1f, 0x37
    K_FADD                 R19, R18, R19, 0x28
    K_SHFL_BFLY_I          PT, R22, R19, 0x8, 0x1f, 0x37
    K_FADD                 R22, R19, R22, 0x28
    K_SHFL_BFLY_I          PT, R23, R22, 0x4, 0x1f, 0x37
    K_FADD                 R23, R22, R23, 0x28
    K_SHFL_BFLY_I          PT, R24, R23, 0x2, 0x1f, 0x37
    K_FADD                 R24, R23, R24, 0x28
    K_SHFL_BFLY_I          PT, R25, R24, 0x1, 0x1f, 0x37
    K_FADD                 R25, R24, R25, 0x28
    K_FFMA_R_C0            R25, R25, R26, 0x1a4, 0x28
    K_MUFU_RSQ             R25, R25, 0x20
    K_TEXDEPBAR            0x1, 0xc2
    K_FMUL                 R12, R12, R25, 0x04
    K_FMUL                 R13, R13, R25, 0x21
    K_TEXDEPBAR            0x0, 0x23
    K_FMUL                 R14, R14, R25, 0x04
    K_FMUL                 R15, R15, R25, 0x22
    K_FMUL                 R8, R8, R12, 0x04
    K_FMUL                 R9, R9, R13, 0x25
    K_FMUL                 R10, R10, R14, 0x04
    K_FMUL                 R11, R11, R15, 0x2f
.L_02b8:
    K_TEXDEPBAR            0x0, 0x23
    K_FMUL                 R13, R4, R10, 0x04
    K_FMUL                 R12, R5, R11, 0x20
    K_FMUL                 R4, R4, R8, 0x04
    K_FMUL                 R5, R5, R9, 0x22
    K_FMUL                 R10, R6, R10, 0x04
    K_FMUL                 R11, R7, R11, 0x20
    K_ISETP_NE_AND         P0, PT, R3, RZ, PRED_PT, 0x23
    K_FFMA                 R14, R6, R8, R13, 0x20
    K_FFMA                 R15, R7, R9, R12, 0x22
    K_FSUB                 R12, R4, R10, 0x04
    K_FSUB                 R13, R5, R11, 0x25
    K_FMUL_C0              R6, R14, 0x1a0, 0x04, PRED_NP0
    K_FMUL_C0              R7, R15, 0x1a0, 0x22, PRED_NP0
    K_FMUL_C0              R4, R12, 0x1a0, 0x25, PRED_NP0
    K_FMUL_C0              R5, R13, 0x1a0, 0x04, PRED_NP0
    K_STS_64               R17, 0x2180, R6, 0x2e, PRED_NP0
    K_STS_64               R17, 0x2080, R4, 0x04, PRED_NP0
    K_NOP_S                0x2f, PRED_NP0
    K_IADD_CC_C0           R4, R16, 0x158, 0x2c
    K_IADD_X_C0            R5, RZ, 0x15c, 0x04
    K_IADD32I_CC           R6, R4, 0x100, 0x2c
    K_IADD_X               R7, RZ, R5, 0x04
    K_LDG_E_64_T           R8, R4, 0x20
    K_LDG_E_64_P           R10, R6, 0x31
    K_STS_64               R17, 0x2280, R12, 0x2e
    K_STS_64               R17, 0x2380, R14, 0x20
    K_TEXDEPBAR            0x1, 0xc2
    K_STS_64               R17, 0x2480, R8, 0x20
    K_TEXDEPBAR            0x0, 0xb2
    K_STS_64               R17, 0x2580, R10, 0x04
    K_NOP_S                0x2f, PRED_P1
    K_IMAD_I               R17, R0, 0x200, R17, 0x28
    K_IMAD_C0              R17, R21, 0x198, R17, 0x28
    K_IADD_CC_C0           R4, R17, 0x170, 0x2c
    K_IADD_X_C0            R5, RZ, 0x174, 0x28
    K_IADD_CC_C0           R6, R17, 0x178, 0x04
    K_ST_E_64              R4, 0x0, R12, 0x2e
    K_IADD_X_C0            R7, RZ, 0x17c, 0x04
    K_ST_E_64              R4, 0x100, R14, 0x2e
    K_ST_E_64              R6, 0x0, R8, 0x2e
    K_ST_E_64_S            R6, 0x100, R10, 0x2f
.L_0438:
    K_SHL_I                R22, R20, 0x4, 0x20
    K_BAR_SYNC             0x20
    K_ISETP_NE_AND         P0, PT, R3, RZ, PRED_PT, 0x04
    K_SSY                  .L_05b8, 0x20
    K_ISETP_NE_AND         P1, PT, R20, RZ, PRED_PT, 0x04
    K_MOV32I               R30, 0xf1800000, 0x20
    K_SHL_I                R25, R20, 0x2, 0x04
    K_MOV                  R29, RZ, 0x22
    K_MOV                  R9, RZ, 0x04
    K_MOV                  R10, RZ, 0x23
    K_MOV                  R11, RZ, 0x04
    K_IMAD_I               R8, R3, 0x200, R22, 0x28
    K_LDS_128              R4, R22, 0x2080, 0x04
    K_IMAD_C0              R26, R21, 0x198, R8, 0x20
    K_MOV                  R21, R3, 0x20
    K_IADD_NA              R28, R22, R8, 0x04
    K_MOV                  R8, RZ, 0x28
    K_IADD_CC_C0           R24, R26, 0x170, 0x04
    K_IADD                 R28, R25, R28, 0x20
    K_ISETP_GE_U32_AND     P2, PT, R21, R0, PRED_PT, 0x2b
    K_IADD_X_C0            R23, RZ, 0x174, 0x20
    K_IADD_CC_C0           R26, R26, 0x178, 0x2d
    K_IADD_X_C0            R27, RZ, 0x17c, 0x04
    K_NOP_S                0x2f, PRED_P0
    K_LDS_128              R8, R22, 0x2280, 0x04
    K_MOV32I               R29, 0x3f800000, 0x37
    K_FMUL                 R13, R4, R8, 0x04
    K_FMUL                 R8, R5, R9, 0x28
    K_FFMA                 R10, R6, R10, R13, 0x20
    K_FFMA                 R11, R7, R11, R8, 0x28
    K_FADD                 R12, R10, R11, 0x28
    K_SHFL_BFLY_I          PT, R8, R12, 0x10, 0x1f, 0x37
    K_FADD                 R13, R12, R8, 0x28
    K_SHFL_BFLY_I          PT, R8, R13, 0x8, 0x1f, 0x37
    K_FADD                 R14, R13, R8, 0x28
    K_SHFL_BFLY_I          PT, R8, R14, 0x4, 0x1f, 0x37
    K_FADD                 R15, R14, R8, 0x28
    K_SHFL_BFLY_I          PT, R8, R15, 0x2, 0x1f, 0x37
    K_FADD                 R16, R15, R8, 0x20
    K_LDS_128              R8, R22, 0x2480, 0x27
    K_SHFL_BFLY_I          PT, R30, R16, 0x1, 0x1f, 0x37
    K_FADD_S               R30, R16, R30, 0x2f
.L_05b8:
    K_SSY                  .L_0780, 0x20
    K_NOP_S                0x2f, PRED_P2
.L_05d0:
    K_MOV                  R16, R24, 0x04
    K_MOV                  R17, R23, 0x20
    K_LD_E_128             R12, R26, 0x0, 0x04
    K_IADD32I_CC           R24, R24, 0x2000, 0x27
    K_LD_E_128             R16, R16, 0x0, 0x04
    K_IADD32I              R21, R21, 0x10, 0x2a
    K_IADD_X               R23, RZ, R23, 0x04
    K_IADD32I_CC           R26, R26, 0x2000, 0x20
    K_ISETP_GE_U32_AND     P2, PT, R21, R0, PRED_PT, 0x2b
    K_IADD_X               R27, RZ, R27, 0x3f
    K_FMUL                 R31, R4, R16, 0x04
    K_FMUL                 R32, R5, R17, 0x28
    K_FFMA                 R18, R6, R18, R31, 0x20
    K_FFMA                 R19, R7, R19, R32, 0x28
    K_FADD                 R18, R18, R19, 0x28
    K_SHFL_BFLY_I          PT, R19, R18, 0x10, 0x1f, 0x37
    K_FADD                 R19, R18, R19, 0x28
    K_SHFL_BFLY_I          PT, R31, R19, 0x8, 0x1f, 0x37
    K_FADD                 R31, R19, R31, 0x28
    K_SHFL_BFLY_I          PT, R16, R31, 0x4, 0x1f, 0x37
    K_FADD                 R16, R31, R16, 0x28
    K_SHFL_BFLY_I          PT, R17, R16, 0x2, 0x1f, 0x37
    K_FADD                 R17, R16, R17, 0x28
    K_SHFL_BFLY_I          PT, R32, R17, 0x1, 0x1f, 0x37
    K_FADD                 R32, R17, R32, 0x28
    K_FMNMX                R33, R32, R30, PRED_NPT, 0x28
    K_FRSUB                R18, R33, R30, 0x20
    K_FSUB                 R32, R32, R33, 0x27
    K_FMNMX_I              R18, R18, 0xc2a00000, PRED_NPT, 0x20
    K_FMNMX_I              R32, R32, 0xc2a00000, PRED_NPT, 0x27
    K_FMUL32I              R18, R18, 0x3fb8aa3b, 0x20
    K_FMUL32I              R32, R32, 0x3fb8aa3b, 0x27
    K_RRO_EX2              R18, R18, 0x23
    K_RRO_EX2              R16, R32, 0x24
    K_MUFU_EX2             R30, R18, 0x28
    K_MUFU_EX2             R16, R16, 0x04
    K_FMUL                 R9, R30, R9, 0x20
    K_FMUL                 R17, R30, R8, 0x04
    K_FMUL                 R11, R30, R11, 0x20
    K_FMUL                 R19, R30, R10, 0x26
    K_FFMA                 R29, R30, R29, R16, 0x20
    K_FFMA                 R8, R12, R16, R17, 0x20
    K_FFMA                 R9, R13, R16, R9, 0x20
    K_FFMA                 R10, R14, R16, R19, 0x20
    K_FFMA                 R11, R15, R16, R11, 0x20
    K_MOV                  R30, R33, 0x04
    K_BRA                  .L_05d0, 0x2e, PRED_NP2
    K_NOP_S                0x2f
.L_0780:
    K_STS                  R28, 0x0, R8, 0x04
    K_SSY                  .L_07d8, 0x2e
    K_STS                  R28, 0x80, R9, 0x2e
    K_STS                  R28, 0x100, R10, 0x2e
    K_STS                  R28, 0x180, R11, 0x04
    K_NOP_S                0x2f, PRED_P1
    K_SHF_L                R3, RZ, 0x2, R3, 0x28
    K_STS                  R3, 0x2000, R30, 0x2e
    K_STS_S                R3, 0x2040, R29, 0x2f
.L_07d8:
    K_BAR_SYNC             0x20
    K_EXIT                 0x2f, PRED_P0
    K_BFI_I                R0, R20, 0x402, RZ, 0x04
    K_MOV                  R7, RZ, 0x20
    K_MOV                  R8, RZ, 0x20
    K_MOV                  R9, RZ, 0x04
    K_MOV                  R10, RZ, 0x26
    K_LDS                  R0, R0, 0x2000, 0x37
    K_SHFL_BFLY_I          PT, R3, R0, 0x8, 0x1f, 0x37
    K_FMNMX                R3, R0, R3, PRED_NPT, 0x04
    K_MOV                  R0, RZ, 0x28
    K_SHFL_BFLY_I          PT, R4, R3, 0x4, 0x1f, 0x37
    K_FMNMX                R4, R3, R4, PRED_NPT, 0x28
    K_MOV                  R3, RZ, 0x04
    K_SHFL_BFLY_I          PT, R5, R4, 0x2, 0x1f, 0x37
    K_FMNMX                R5, R4, R5, PRED_NPT, 0x04
    K_MOV                  R4, RZ, 0x28
    K_SHFL_BFLY_I          PT, R6, R5, 0x1, 0x1f, 0x37
    K_FMNMX                R6, R5, R6, PRED_NPT, 0x2f
.L_0880:
    K_LDS                  R5, R4, 0x2000, 0x04
    K_IADD32I              R10, R10, 0x1, 0x28
    K_LDS                  R12, R25, 0x80, 0x04
    K_ISETP_GE_U32_AND_I   P0, PT, R10, 0x10, PRED_PT, 0x20
    K_LDS                  R14, R25, 0x180, 0x2d
    K_FRSUB                R11, R6, R5, 0x04
    K_LDS                  R5, R4, 0x2040, 0x28
    K_FMNMX_I              R13, R11, 0xc2a00000, PRED_NPT, 0x04
    K_LDS                  R11, R25, 0x0, 0x28
    K_IADD32I              R4, R4, 0x4, 0x04
    K_FMUL32I              R15, R13, 0x3fb8aa3b, 0x28
    K_LDS                  R13, R25, 0x100, 0x04
    K_RRO_EX2              R15, R15, 0x28
    K_MUFU_EX2             R16, R15, 0x28
    K_IADD32I              R25, R25, 0x200, 0x04
    K_FFMA                 R8, R12, R16, R8, 0x20
    K_FFMA                 R3, R5, R16, R3, 0x24
    K_FFMA                 R7, R11, R16, R7, 0x04
    K_FFMA                 R0, R13, R16, R0, 0x20
    K_FFMA                 R9, R14, R16, R9, 0x04
    K_BRA                  .L_0880, 0x2e, PRED_NP0
    K_IMAD_I               R2, R2, 0x200, R22, 0x28
    K_MUFU_RCP             R4, R3, 0x04
    K_IADD_CC_C0           R2, R2, 0x140, 0x2c
    K_FMUL                 R12, R7, R4, 0x04
    K_IADD_X_C0            R3, RZ, 0x144, 0x20
    K_FMUL                 R13, R8, R4, 0x04
    K_FMUL                 R15, R9, R4, 0x20
    K_FMUL                 R14, R0, R4, 0x28
    K_ST_E_128             R2, 0x0, R12, 0x04
    K_EXIT                 0x2e
    K_END_KERNEL

sass_kernels_end:
    K_PACK_END
