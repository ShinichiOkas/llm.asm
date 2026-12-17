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
;                      d_x  = FP16(max(|x|) / 127.0f), widened to FP32
;                      s_x8 = FP16(sum of 32 input values) * 0.125f
;
; Kernels exported:
;   1. k_quant_q8_1_vec          - Vectorized FP32 -> Q8_1 quantizer (1 warp / 32 el)
;   2. k_rmsnorm_q8_1            - Fused RMSNorm + Q8_1 quantizer (0 extra QMDs!)
;   3. k_matvec_q4_k_q8_1        - 1-warp/row 2-stage ping-pong dp4a Q4_K GEMV
;   4. k_matvec_q4_k_q8_1_4w     - 4-warp/row 2-stage ping-pong dp4a Q4_K GEMV
;   5. k_matvec_swiglu_q4_k_q8_1 - Fused Gate+Up+SwiGLU 2-stage ping-pong dp4a Q4_K
;   6. k_matvec_q6_k_q8_1        - 1-warp/row dp4a Q6_K GEMV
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
%macro Q8_PAIR_OFFSET 3
    ; Each 64-value group stores words 0,8,1,9,...,7,15.
    ; A Q4_K lane reads both four-byte DP4A operands with one LDG.E.64.
    S_LOP3_I %1, %3, 0xffffffc3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I %2, %3, 3, CTRL_ALU(6)
    S_LOP3_I %2, %2, 4, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R %1, %1, %2, RZ, CTRL_ALU(1)
    S_LOP3_I %2, %3, 0x1c, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I %1, %2, 2, %1, CTRL_ALU(6)
%endmacro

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
    Q8_PAIR_OFFSET R16,R17,R11
    S_IMAD_WIDE_U32_I   R4, R16, 1, R4, CTRL_ALU(1)         ; packed xq address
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
    ; Match the Q8_1 half-precision scale and unquantized sum.
    S_FMUL_I            R12, R16, F32_INV_127, CTRL_ALU(6)
    S_F32_TO_F16_PACK   R11, R17, R12, CTRL_ALU(6)
    S_F16_TO_F32_H0     R12, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R13, R11, CTRL_ALU(6)
    S_FMUL_I            R13, R13, F32_EIGHTH, CTRL_ALU(6)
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
;   Pass 2: each CTA handles up to 32 consecutive Q8_1 blocks.
;   Writes BOTH out_xb_va[dim] f32 AND (xq_va[dim] s8, xds_va[dim/32] {d, s_x8})
;   grid = (ceil(dim/1024), 1, 1), block = 1024, shmem = 0x400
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
    S_STS               R23, 0, R18, CTRL_RD(RB120(2), 6), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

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
    S_STS               RZ, 0, R18, CTRL_RD_WAIT(RB120(2), 2, 6), PRED_P5
.rnq8_skip_t0:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_LDS               R18, RZ, 0, CTRL_WR(0, 4)           ; rrms
    S_S2R               R19, SR_CTAID_X, CTRL_WR(1,1)
    S_IMAD_I            R19, R19, 1024, R0, CTRL_WAIT(3,6)            ; output index

    ; Each CTA normalizes and quantizes one 1024-element output chunk.
    S_ISETP_U32_R       CMP_LT, P1, R19, R8, CTRL_YLD(13)
    S_BRA               .rnq8_done, PRED_NP1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R20, R19, 4, R4, CTRL_WAIT(32, 1)   ; wait prev STG rd_bar 5
    S_IMAD_WIDE_U32_I   R22, R19, 4, R6, CTRL_ALU(6)
    S_LDG_E             R14, R20, 0, CTRL_WR(0, 1)          ; x[off]
    S_LDG_E             R15, R22, 0, CTRL_WR(1, 1)          ; w[off]
    S_IMAD_WIDE_U32_I   R30, R19, 4, R2, CTRL_ALU(1)        ; &out_xb[off]
    Q8_PAIR_OFFSET R16,R17,R19
    S_IMAD_WIDE_U32_I   R32, R16, 1, R26, CTRL_ALU(1)       ; packed xq address
    S_SHF_R_U32_I       R24, R19, 5, CTRL_ALU(6)            ; blk = off >> 5
    S_IMAD_WIDE_U32_I   R34, R24, 8, R28, CTRL_ALU(4)       ; &xds[blk]

    S_FMUL_R            R14, R14, R18, CTRL_WAIT(1, 6)
    S_FMUL_R            R14, R14, R15, CTRL_WAIT(2, 6)      ; v = x * rrms * w
    S_STG_E             R30, 0, R14, CTRL_RD(RB120(5), 1)   ; write FP32 out_xb[off]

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

    ; Match the Q8_1 half-precision scale and unquantized sum.
    S_FMUL_I            R12, R16, F32_INV_127, CTRL_ALU(6)
    S_F32_TO_F16_PACK   R11, R17, R12, CTRL_ALU(6)
    S_F16_TO_F32_H0     R12, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R13, R11, CTRL_ALU(6)
    S_FMUL_I            R13, R13, F32_EIGHTH, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R25, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(4)
    S_STG_E_64          R34, 0, R12, CTRL_RD(5, 1), PRED_P5 ; store {d_x, s_x8}
    S_FMUL_I            R25, R25, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R            R25, R25, RZ, P2, CTRL_ALU(6)

    S_FMUL_R            R14, R14, R25, CTRL_WAIT(WB120(32), 6) ; SM120: out_xb STG read R14
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    S_STG_E_U8          R32, 0, R14, CTRL_RD(5, 2)

.rnq8_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

%ifdef SASS_SM120
%ifdef RMS_PACK_1024
; Same cbuf and outputs as k_rmsnorm_q8_1. One CTA of 256 threads,
; four aligned floats per thread, 40 registers, eight shared warp sums.
global k_rmsnorm_q8_1_pack
k_rmsnorm_q8_1_pack:
    S_S2R R0, SR_TID_X, CTRL_WR(0,1)
    S_S2R R1, SR_LANEID, CTRL_WR(1,1)
    S_MOV_C0 R4, 0x168, CTRL_ALU(1)
    S_MOV_C0 R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R6, 0x170, CTRL_ALU(1)
    S_MOV_C0 R7, 0x174, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I R4, R0, 16, R4, CTRL_WAIT(1,1)
    S_IMAD_WIDE_U32_I R6, R0, 16, R6, CTRL_ALU(1)
    S_MOV_C0 R2, 0x160, CTRL_ALU(1)
    S_MOV_C0 R3, 0x164, CTRL_ALU(3)
    S_LDG_E_128 R32, R4, 0, CTRL_WR(3,2)
    S_LDG_E_128 R36, R6, 0, CTRL_WR(4,2)
    S_MOV_C0 R9, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R13, 0x180, CTRL_ALU(1)
    S_MOV_C0 R10, 0x188, CTRL_ALU(1)
    S_MOV_C0 R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R14, 0x190, CTRL_ALU(1)
    S_MOV_C0 R15, 0x194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R2, R0, 16, R2, CTRL_WAIT(2,1)

    ; The generic path's other 24 warps contribute only zero. Each
    ; eight-lane group reduces the same eight sums in XOR order 4,2,1.
    S_ISETP_U32_I CMP_EQ, P5, R1, 0, CTRL_ALU(1)
    S_SHF_R_U32_I R21, R0, 5, CTRL_ALU(1)
    S_LOP3_I R30, R1, 7, LOP3_AND, CTRL_ALU(1)
    S_FFMA_R R28, R32, R32, RZ, CTRL_WAIT(8,4)
    S_SHL_I R21, R21, 2, CTRL_ALU(1)
    S_FFMA_R R28, R33, R33, R28, CTRL_ALU(4)
    S_SHL_I R31, R30, 2, CTRL_ALU(1)
    S_FFMA_R R28, R34, R34, R28, CTRL_ALU(4)
    S_ISETP_U32_I CMP_EQ, P4, R30, 0, CTRL_ALU(1)
    S_FFMA_R R28, R35, R35, R28, CTRL_ALU(5)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R28, _d, CTRL_WR(0,2)
        S_FADD_R R28, R28, R20, CTRL_WAIT(1,5)
        %assign _d (_d >> 1)
    %endrep
    S_STS R21, 0, R28, CTRL_RD(5,2), PRED_P5
    S_BAR_SYNC CTRL_WAIT(32,6)
    S_LDS R28, R31, 0, CTRL_WR(0,2)
    S_LOP3_I R18, R0, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_SHL_I R21, R0, 2, CTRL_ALU(5)
    Q8_PAIR_OFFSET R16,R20,R21
    S_IMAD_WIDE_U32_I R16, R16, 1, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R18, R18, 1, R14, CTRL_WAIT(1,1)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY R20, R28, _d, CTRL_WR(0,2)
        S_FADD_R R28, R28, R20, CTRL_WAIT(1,5)
        %assign _d (_d >> 1)
    %endrep
    S_FFMA_R R28, R28, R13, R9, CTRL_ALU(5)
    S_MUFU MUFU_RSQ, R28, R28, CTRL_WR(0,2)

    ; One lane retains four consecutive inputs. Eight lanes form a Q8_1
    ; group. Keep the scalar XOR order 16,8,4 across lanes, then 2,1 locally.
    S_FMUL_R R32, R32, R28, CTRL_WAIT(17,1)
    S_FMUL_R R33, R33, R28, CTRL_ALU(1)
    S_FMUL_R R34, R34, R28, CTRL_ALU(1)
    S_FMUL_R R35, R35, R28, CTRL_ALU(2)
    S_FMUL_R R32, R32, R36, CTRL_ALU(1)
    S_FMUL_R R33, R33, R37, CTRL_ALU(1)
    S_FMUL_R R34, R34, R38, CTRL_ALU(1)
    S_FMUL_R R35, R35, R39, CTRL_ALU(3)
    S_FMAX_ABS_R R28, RZ, R32, CTRL_ALU(1)
    S_FMAX_ABS_R R31, RZ, R34, CTRL_ALU(2)
    S_STG_E_128 R2, 0, R32, CTRL_RD(2,2)
    S_FMAX_ABS_R R28, R28, R33, CTRL_ALU(1)
    S_FMAX_ABS_R R31, R31, R35, CTRL_ALU(5)
    S_FMAX_R R28, R28, R31, CTRL_ALU(1)
    S_MOV_R R36, R32, CTRL_ALU(1)
    S_MOV_R R37, R33, CTRL_ALU(1)
    S_MOV_R R38, R34, CTRL_ALU(1)
    S_MOV_R R39, R35, CTRL_ALU(2)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY R24, R36, _d, CTRL_WR(0,2)
        S_SHFL_BFLY R25, R37, _d, CTRL_WR(3,2)
        S_SHFL_BFLY R26, R38, _d, CTRL_WR(4,2)
        S_SHFL_BFLY R27, R39, _d, CTRL_WR(5,2)
        S_FADD_R R36, R36, R24, CTRL_WAIT(1,1)
        S_SHFL_BFLY R31, R28, _d, CTRL_WR(0,2)
        S_FADD_R R37, R37, R25, CTRL_WAIT(8,1)
        S_FADD_R R38, R38, R26, CTRL_WAIT(16,1)
        S_FADD_R R39, R39, R27, CTRL_WAIT(32,1)
        S_FMAX_R R28, R28, R31, CTRL_WAIT(1,5)
        %assign _d (_d >> 1)
    %endrep
    S_FADD_R R36, R36, R38, CTRL_ALU(1)
    S_FADD_R R37, R37, R39, CTRL_ALU(1)
    S_MUFU MUFU_RCP, R20, R28, CTRL_WR(0,2)
    S_FMUL_I R30, R28, F32_INV_127, CTRL_ALU(1)
    S_FSETP_R CMP_GT, P2, R28, RZ, CTRL_ALU(1)
    S_FADD_R R36, R36, R37, CTRL_ALU(5)
    S_F32_TO_F16_PACK R31, R36, R30, CTRL_ALU(6)
    S_F16_TO_F32_H0 R24, R31, CTRL_ALU(1)
    S_F16_TO_F32_H1 R25, R31, CTRL_ALU(1)
    S_FMUL_I R20, R20, F32_127, CTRL_WAIT(1,5)
    S_FMUL_I R25, R25, F32_EIGHTH, CTRL_ALU(1)
    S_FSEL_R R20, R20, RZ, P2, CTRL_ALU(5)
    S_STG_E_64 R18, 0, R24, CTRL_RD(5,2), PRED_P4

    S_FMUL_R R32, R32, R20, CTRL_WAIT(4,1)
    S_FMUL_R R33, R33, R20, CTRL_ALU(1)
    S_FMUL_R R34, R34, R20, CTRL_ALU(1)
    S_FMUL_R R35, R35, R20, CTRL_ALU(2)
    S_F2I_S32_RN R32, R32, CTRL_WR_WAIT(0,32,2)
    S_F2I_S32_RN R33, R33, CTRL_WR(3,2)
    S_F2I_S32_RN R34, R34, CTRL_WR(4,2)
    S_F2I_S32_RN R35, R35, CTRL_WR(5,2)
    S_IMIN_S32_I R32, R32, 127, CTRL_WAIT(1,1)
    S_IMIN_S32_I R33, R33, 127, CTRL_WAIT(8,1)
    S_IMIN_S32_I R34, R34, 127, CTRL_WAIT(16,1)
    S_IMIN_S32_I R35, R35, 127, CTRL_WAIT(32,2)
    S_IMAX_S32_I R32, R32, -127, CTRL_ALU(1)
    S_IMAX_S32_I R33, R33, -127, CTRL_ALU(1)
    S_IMAX_S32_I R34, R34, -127, CTRL_ALU(1)
    S_IMAX_S32_I R35, R35, -127, CTRL_ALU(3)
    S_PRMT_I R32, R32, 0x4440, R33, CTRL_ALU(2)
    S_PRMT_I R34, R34, 0x4440, R35, CTRL_ALU(5)
    S_PRMT_I R32, R32, 0x5410, R34, CTRL_ALU(5)
    S_STG_E R16, 0, R32, CTRL_RD(5,2)
    S_EXIT PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endif
%endif

; ============================================================================
; SHARED MACRO: EMIT_Q4K_DP4A_COMPUTE hdr_base_reg, qs_reg, w_wait_mask, acc_reg
; Multiply each four-term integer dot by its unsigned scale before conversion.
; The product fits within the exact FP32 significand after adding 0x4b400000.
; PRMT places the two minimum bytes into 0x4b000000 | m0 and
; 0x47000000 | (m1 << 8). Subtracting the corresponding constants recovers
; both unsigned minima exactly.
; Inputs:
;   R2 = 0x4b400000, R4 = F32_MAGIC_B0, R5 = F32_MAGIC_B1
;   R30 = x_lo (4x s8), R31 = x_hi (4x s8) [bar 3 = mask 8]
;   R32..R35 = {d_lo, s_lo, d_hi, s_hi}    [bar 4 = mask 16]
; Clobbers R36..R43.
; ============================================================================
%macro EMIT_Q4K_DP4A_COMPUTE 4-6 30,32
    S_SHF_R_U32_I R37, %2, 4, CTRL_WAIT(%3,1)
    S_LOP3_I R36, %2, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R40, (%1+1), 0xff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I R42, (%1+1), 0x4441, RZ, CTRL_ALU(2)
    S_LOP3_I R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8 R36, R36, %5, RZ, CTRL_WAIT(8,1)
    S_PRMT_I R41, (%1+1), 0x7652, R4, CTRL_ALU(1)
    S_PRMT_I R43, (%1+1), 0x7634, R5, CTRL_ALU(3)
    S_IDP4A_S8 R37, R37, (%5+1), RZ, CTRL_ALU(1)
    S_IMAD_R R36, R36, R40, R2, CTRL_ALU(1)
    S_F16_TO_F32_H0 R38, %1, CTRL_ALU(1)
    S_F16_TO_F32_H1 R39, %1, CTRL_ALU(1)
    S_FADD_I R41, R41, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I R43, R43, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_IMAD_R R37, R37, R42, R2, CTRL_ALU(1)
    S_FADD_I R36, R36, 0xcb400000, CTRL_ALU(5)
    S_FADD_I R37, R37, 0xcb400000, CTRL_ALU(1)
    S_FMUL_R R36, R36, %6, CTRL_WAIT(16,1)
    S_FMUL_R R41, R41, (%6+1), CTRL_ALU(1)
    S_FMUL_R R43, R43, (%6+3), CTRL_ALU(6)
    S_FADD_R R41, R41, R43, CTRL_ALU(5)
    S_FFMA_R R36, R37, (%6+2), R36, CTRL_ALU(6)
    S_FFMA_R %4, R38, R36, %4, CTRL_ALU(6)
    S_FFMA_NEGA_R %4, R39, R41, %4, CTRL_ALU(6)
%endmacro

; Interleave the independent Gate and Up accumulators to cover ALU latency.
%macro EMIT_Q4K_GATE_UP 6
    S_SHF_R_U32_I R37, %2, 4, CTRL_WAIT(2,1)
    S_SHF_R_U32_I R69, %4, 4, CTRL_WAIT(4,1)
    S_LOP3_I R36, %2, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R68, %4, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R40, (%1+1), 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R72, (%3+1), 0xff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I R42, (%1+1), 0x4441, RZ, CTRL_ALU(1)
    S_PRMT_I R74, (%3+1), 0x4441, RZ, CTRL_ALU(1)
    S_LOP3_I R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R69, R69, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8 R36, R36, %5, RZ, CTRL_WAIT(8,1)
    S_IDP4A_S8 R68, R68, %5, RZ, CTRL_WAIT(8,1)
    S_PRMT_I R41, (%1+1), 0x7652, R4, CTRL_ALU(1)
    S_PRMT_I R73, (%3+1), 0x7652, R4, CTRL_ALU(1)
    S_PRMT_I R43, (%1+1), 0x7634, R5, CTRL_ALU(1)
    S_PRMT_I R75, (%3+1), 0x7634, R5, CTRL_ALU(1)
    S_IDP4A_S8 R37, R37, (%5+1), RZ, CTRL_ALU(1)
    S_IDP4A_S8 R69, R69, (%5+1), RZ, CTRL_ALU(1)
    S_IMAD_R R36, R36, R40, R2, CTRL_ALU(1)
    S_IMAD_R R68, R68, R72, R2, CTRL_ALU(1)
    S_F16_TO_F32_H0 R38, %1, CTRL_ALU(1)
    S_F16_TO_F32_H0 R70, %3, CTRL_ALU(1)
    S_F16_TO_F32_H1 R39, %1, CTRL_ALU(1)
    S_F16_TO_F32_H1 R71, %3, CTRL_ALU(1)
    S_FADD_I R41, R41, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I R73, R73, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I R43, R43, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I R75, R75, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_IMAD_R R37, R37, R42, R2, CTRL_ALU(1)
    S_IMAD_R R69, R69, R74, R2, CTRL_ALU(1)
    S_FADD_I R36, R36, 0xcb400000, CTRL_ALU(1)
    S_FADD_I R68, R68, 0xcb400000, CTRL_ALU(4)
    S_FADD_I R37, R37, 0xcb400000, CTRL_ALU(1)
    S_FADD_I R69, R69, 0xcb400000, CTRL_ALU(1)
    S_FMUL_R R36, R36, %6, CTRL_WAIT(16,1)
    S_FMUL_R R68, R68, %6, CTRL_WAIT(16,1)
    S_FMUL_R R41, R41, (%6+1), CTRL_ALU(1)
    S_FMUL_R R73, R73, (%6+1), CTRL_ALU(1)
    S_FMUL_R R43, R43, (%6+3), CTRL_ALU(1)
    S_FMUL_R R75, R75, (%6+3), CTRL_ALU(5)
    S_FADD_R R41, R41, R43, CTRL_ALU(1)
    S_FADD_R R73, R73, R75, CTRL_ALU(4)
    S_FFMA_R R36, R37, (%6+2), R36, CTRL_ALU(1)
    S_FFMA_R R68, R69, (%6+2), R68, CTRL_ALU(5)
    S_FFMA_R R29, R38, R36, R29, CTRL_ALU(1)
    S_FFMA_R R44, R70, R68, R44, CTRL_ALU(5)
    S_FFMA_NEGA_R R29, R39, R41, R29, CTRL_ALU(1)
    S_FFMA_NEGA_R R44, R71, R73, R44, CTRL_ALU(5)
%endmacro

%macro EMIT_Q4K_DP4A_ADVANCE 2
    S_IMAD_WIDE_U32_I   R6,  R21, (32 * %2), R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, (128 * %2), R10, CTRL_ALU(1)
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
    S_LDG_E_64         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_64 R30, R8, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q4K_DP4A_ADVANCE %1, %2

.%3_lp:
    S_LDG_E_64         R24, R6,  0,  CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R28, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 2), PRED_P1
    EMIT_Q4K_DP4A_COMPUTE 16, 20, 2, R29
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_64 R30, R8, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q4K_DP4A_ADVANCE %1, %2

    S_LDG_E_64         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1
    EMIT_Q4K_DP4A_COMPUTE 24, 28, 4, R29
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_64 R30, R8, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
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


    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)         ; blk_ptr
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)         ; qs_ptr
    S_SHF_R_U32_I       R5, R3, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R5, R18, 8, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(6)

    ; xq_ptr = xq_va + lane*8; xds_ptr = xds_va + c*16
    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)             ; c (0..3)
    S_SHL_I R14, R0, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R5, 16, R12, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    EMIT_Q4K_DP4A_LOOP  R3, 1, q4d1

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR_WAIT(1, WB120(2), 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)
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


    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)
    S_SHF_R_U32_I       R5, R3, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R5, R18, 8, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R23, 32, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R23, 128, R10, CTRL_ALU(6)

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)             ; c
    S_SHL_I R14, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R14, R23, 256, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)
    S_IMAD_I            R15, R23, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R5, 16, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R15, 1, R12, CTRL_ALU(2)

    S_MOV_R             R3, R23, CTRL_ALU(1)
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    EMIT_Q4K_DP4A_LOOP  R3, 4, q4d4

.q4d4_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR_WAIT(1, WB120(2), 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R23, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)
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
; Fused Gate and Up dot products share two blocks of quantized activations.
;   grid = (ceil(M/8), 1, 1), block = 256, regs = 80.
;   c0[0x160] out_va, 0x168 w_gate_va, 0x170 xq_va, 0x178 M, 0x17c K,
;   0x180 row_stride, 0x188 w_up_va, 0x190 xds_va.
;   SM120: 0x198 u32 quantize-output flag, 0x1a0 out xq_va, 0x1a8 out xds_va,
;   0x1b0 block counters (see .q4sw8_q8).
;   Consecutive 256-weight blocks share one set of activation loads per
;   projection pair. Gate and Up accumulate independently in R29 and R44.
; ============================================================================
%macro Q4_GU_LOAD_PAIR 2
    %assign _blk 0
    %rep 2
        %assign _g (R16+32*_blk)
        %assign _u (R24+32*_blk)
        %assign _xp (R30+32*_blk)
        %assign _ds (R32+32*_blk)
        %assign _pred PRED_PT
        %if _blk
            %assign _pred %2
        %endif
        S_LDG_E_64 _g, R6, (%1+_blk)*32, CTRL_WR_RD_WAIT(1,0,0,1), _pred
        S_LDG_E (_g+4), R10, (%1+_blk)*128, CTRL_WR_RD_WAIT(1,0,0,1), _pred
        S_LDG_E_64 _u, R14, (%1+_blk)*32, CTRL_WR_RD_WAIT(2,0,0,1), _pred
        S_LDG_E (_u+4), R22, (%1+_blk)*128, CTRL_WR_RD_WAIT(2,0,0,1), _pred
        S_LDG_E_64 _xp, R8, (%1+_blk)*256, CTRL_WR_RD_WAIT(3,0,0,1), _pred
        S_LDG_E_128 _ds, R12, (%1+_blk)*64, CTRL_WR_RD_WAIT(4,0,0,2), _pred
        %assign _blk _blk+1
    %endrep
%endmacro

%macro Q4_GU_ADVANCE 1
    S_IMAD_WIDE_U32_I R6, R21, 32*%1, R6, CTRL_WAIT(1,1)
    S_IMAD_WIDE_U32_I R10, R21, 128*%1, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R14, R21, 32*%1, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R22, R21, 128*%1, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R21, 256*%1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R12, R21, 64*%1, R12, CTRL_ALU(1)
%endmacro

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
    S_IMAD_I            R1, R1, 8, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)


    S_IMAD_WIDE_U32_R   R6,  R1, R4, R6,  CTRL_ALU(1)       ; gate_blk
    S_IMAD_WIDE_U32_R   R14, R1, R4, R14, CTRL_ALU(6)       ; up_blk
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6,  CTRL_ALU(1)        ; gate_qs
    S_IMAD_WIDE_U32_I   R22, R5, 1, R14, CTRL_ALU(2)        ; up_qs
    S_SHF_R_U32_I       R5, R3, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R5, R18, 8, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R5, 1, R14, CTRL_ALU(6)

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)             ; c
    S_SHL_I R16, R0, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R16, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R5, 16, R12, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    S_ISETP_U32_I CMP_LT, P1, R3, 4, CTRL_YLD(13)
    S_BRA .q4gu_pair, PRED_P1, CTRL_ALU(5)
.q4gu_four:
    %assign _base 0
    %rep 2
        Q4_GU_LOAD_PAIR _base, PRED_PT
        EMIT_Q4K_GATE_UP R16,R20,R24,R28,R30,R32
        EMIT_Q4K_GATE_UP R48,R52,R56,R60,R62,R64
        %assign _base _base+2
    %endrep
    Q4_GU_ADVANCE 4
    S_IADD3_I R3, R3, -4, RZ, CTRL_ALU(6)
    S_ISETP_U32_I CMP_GE, P1, R3, 4, CTRL_YLD(13)
    S_BRA .q4gu_four, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I CMP_EQ, P1, R3, 0, CTRL_YLD(13)
    S_BRA .q4sw8_done, PRED_P1, CTRL_ALU(5)
.q4gu_pair:
    S_ISETP_U32_I CMP_GT, P1, R3, 1, CTRL_YLD(13)
    Q4_GU_LOAD_PAIR 0, PRED_P1
    Q4_GU_ADVANCE 2
    EMIT_Q4K_GATE_UP R16,R20,R24,R28,R30,R32
    S_BRA .q4sw8_done, PRED_NP1, CTRL_ALU(5)
    EMIT_Q4K_GATE_UP R48,R52,R56,R60,R62,R64
    S_IADD3_I R3, R3, -2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA .q4gu_pair, PRED_P1, CTRL_ALU(5)
.q4sw8_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R44, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R44, R44, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

%ifdef SASS_SM120
    ; c0[0x198] != 0: the down projection is K-quant. The rows are also
    ; quantized to Q8_1 here (c0[0x1a0] xq_va, c0[0x1a8] xds_va) with
    ; k_quant_q8_1_vec's layout, summation order and rounding, and the graph
    ; omits that node. A 32-row Q8_1 block spans four CTAs: each CTA makes its
    ; rows visible, counts itself in on the block's u32 at c0[0x1b0] (zero
    ; between uses: ATOM.INC wraps 3 -> 0), and warp 0 of the fourth quantizes.
    S_MOV_C0            R40, 0x198, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P3, R40, 0, CTRL_YLD(13)
    S_BRA               .q4sw8_q8, PRED_P3, CTRL_ALU(5)
%endif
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
%ifdef SASS_SM120
.q4sw8_q8:
    ; Every lane holds the reduced sums. Lane 0 stores the row; the whole warp
    ; stays for the block quantize.
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)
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
    S_STG_E             R6, 0, R29, CTRL_ALU(1), PRED_P0
    ; Release: the row reaches L2 before the CTA counts itself in.
    S_MEMBAR_ALL_GPU    CTRL_ALU(6)
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LOP3_I            R40, R1, 7, LOP3_AND, CTRL_ALU(5)   ; warp = row & 7
    S_ISETP_U32_I       CMP_NE, P1, R40, 0, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_MOV_C0            R42, 0x1b0, CTRL_ALU(1)             ; block counters
    S_MOV_C0            R43, 0x1b4, CTRL_ALU(1)
    S_SHF_R_U32_I       R41, R1, 5, CTRL_ALU(1)             ; blk = row >> 5
    S_MOV_I             R45, 3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R42, R41, 4, R42, CTRL_ALU(5)
    S_ATOMG_E_INC_STRONG_GPU R46, R42, R45, CTRL_WR(0, 2), PRED_P0
    S_SHFL_IDX          R47, R46, 0, CTRL_WR_WAIT(1, 1, 2)
    S_ISETP_U32_I       CMP_NE, P1, R47, 3, CTRL_WAIT_YLD(2, 13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    ; Fourth CTA of the block: lane i quantizes row 32*blk + i, read from L2.
    S_MOV_C0            R8,  0x160, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R9,  0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1a0, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R11, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)
    S_LOP3_I            R15, R1, 0xffffffe0, LOP3_AND, CTRL_ALU(5)
    S_IADD3_R           R16, R15, R0, RZ, CTRL_ALU(5)       ; idx
    S_IMAD_WIDE_U32_I   R8, R16, 4, R8, CTRL_ALU(5)
    S_LDG_E_STRONG_GPU  R14, R8, 0, CTRL_WR(0, 1)           ; v = out[idx]
    Q8_PAIR_OFFSET R18,R17,R16
    S_IMAD_WIDE_U32_I   R10, R18, 1, R10, CTRL_ALU(1)       ; packed xq address
    S_SHF_R_U32_I       R15, R16, 5, CTRL_ALU(6)            ; blk
    S_IMAD_WIDE_U32_I   R12, R15, 8, R12, CTRL_ALU(4)       ; &xds[blk]
    ; From here on k_quant_q8_1_vec's sequence.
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
    S_FMUL_I            R50, R16, F32_INV_127, CTRL_ALU(6)
    S_F32_TO_F16_PACK   R49, R17, R50, CTRL_ALU(6)
    S_F16_TO_F32_H0     R50, R49, CTRL_ALU(1)
    S_F16_TO_F32_H1     R51, R49, CTRL_ALU(6)
    S_FMUL_I            R51, R51, F32_EIGHTH, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R20, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(4)
    S_STG_E_64          R12, 0, R50, CTRL_ALU(1), PRED_P0   ; {d_x, s_x8}
    S_FMUL_I            R20, R20, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R            R20, R20, RZ, P2, CTRL_ALU(6)
    S_FMUL_R            R14, R14, R20, CTRL_ALU(6)
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    S_STG_E_U8          R10, 0, R14, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endif
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; SHARED MACROS: EMIT_Q6K_DP4A_* (2-Stage Ping-Pong INT8 dp4a Q6_K GEMV!)
; Lane mapping: h = lane>>4 (0..1), g = (lane>>3)&1 (0..1), q = lane&7 (0..7)
;   P4 = (g != 0)
;   Half A W (bar 1): R16..17 (ql), R18..19 (qh), R20..21 (sc_lo, sc_hi), R24 (d)
;   Half B W (bar 2): R30..31 (ql), R32..33 (qh), R34..35 (sc_lo, sc_hi), R36 (d)
;   X (bar 3): R25..26 (xq_lo, xq_hi); Xds (bar 4): R27, R37 (dx_lo, dx_hi)
;   R38 holds four signed -32 bytes. Scratch: R39..R43. Persistent: R0..R15, R22:R23 (xds_ptr), R28=1, R29=acc, R44..45
; ============================================================================
%macro EMIT_Q6K_DP4A_LD_A 1
    S_LDG_E             R16, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    S_LDG_E             R18, R12, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    S_LDG_E_S8          R20, R14, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    S_LDG_E_S8          R21, R14, 4,   CTRL_WR_RD_WAIT(1, 0, 0, 1), %1
    S_LDG_E_U16         R24, R4, 0, CTRL_WR_RD_WAIT(1, 0, 0, 2), %1
%endmacro

%macro EMIT_Q6K_DP4A_LD_B 1
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    S_LDG_E             R32, R12, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    S_LDG_E_S8          R34, R14, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    S_LDG_E_S8          R35, R14, 4,   CTRL_WR_RD_WAIT(2, 0, 0, 1), %1
    S_LDG_E_U16         R36, R4, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2), %1
%endmacro

%macro EMIT_Q6K_DP4A_LD_X 0
    S_LDG_E             R25, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R26, R8,  64, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R27, R22, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E             R37, R22, 16, CTRL_WR_RD_WAIT(4, 0, 0, 2)
%endmacro

%macro EMIT_Q6K_DP4A_ADVANCE 2
    S_IMAD_WIDE_U32_I   R4, R28, (2 * %2), R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, (192 * %2), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R28, (192 * %2), R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, (16 * %2), R14, CTRL_ALU(1)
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

; Multiply the signed four-term dot and int8 sub-block scale in integer
; arithmetic. Bias the product into an FP32 significand before applying
; the FP16 activation and weight deltas.
%macro EMIT_Q6K_DP4A_COMPUTE 6
    S_MOV_R       R39, %2, CTRL_WAIT(%6, 1)
    ; Subtract 32 times the sum of each group of four activation bytes.
    S_IDP4A_S8    R42, R38, R25, RZ, CTRL_WAIT(8,1)
    S_SHF_R_U32_I R41, %1, 4, CTRL_ALU(1)
    S_IDP4A_S8    R43, R38, R26, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0 %5, %5, CTRL_ALU(4)
    S_SHF_R_U32_I R39, R39, 2, CTRL_ALU(6), PRED_P4
    S_LOP3_I      R40, R39, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I      R39, R39, 0x30303030, LOP3_AND, CTRL_ALU(5)
    S_SHL_I       R40, R40, 4, CTRL_ALU(1)
    S_LOP3_3I     R41, R41, 0x0f0f0f0f, R39, LOP3_AB_OR_C, CTRL_ALU(5)
    S_LOP3_3I     R40, %1, 0x0f0f0f0f, R40, LOP3_AB_OR_C, CTRL_ALU(1)
    S_IDP4A_S8    R41, R41, R26, R43, CTRL_ALU(5)
    S_IDP4A_S8    R40, R40, R25, R42, CTRL_ALU(1)
    S_IMAD_R      R41, R41, %4, R2, CTRL_ALU(5)
    S_IMAD_R      R40, R40, %3, R2, CTRL_ALU(1)
    S_FADD_I      R41, R41, 0xcb400000, CTRL_ALU(5)
    S_FADD_I      R40, R40, 0xcb400000, CTRL_ALU(6)
    S_FMUL_R      R40, R40, R27, CTRL_WAIT(16,6)
    S_FFMA_R      R40, R41, R37, R40, CTRL_ALU(6)
    S_FFMA_R      R29, %5, R40, R29, CTRL_ALU(6)
%endmacro

%macro EMIT_Q6K_DP4A_LOOP 3
    EMIT_Q6K_DP4A_LD_A  PRED_PT
    EMIT_Q6K_DP4A_LD_X
    EMIT_Q6K_DP4A_ADVANCE %1, %2

.%3_lp:
    EMIT_Q6K_DP4A_LD_B  PRED_P1
    EMIT_Q6K_DP4A_COMPUTE R16,R18,R20,R21,R24,2
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    EMIT_Q6K_DP4A_LD_X
    EMIT_Q6K_DP4A_ADVANCE %1, %2

    EMIT_Q6K_DP4A_LD_A  PRED_P1
    EMIT_Q6K_DP4A_COMPUTE R30,R32,R34,R35,R36,4
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    EMIT_Q6K_DP4A_LD_X
    EMIT_Q6K_DP4A_ADVANCE %1, %2
    S_BRA               .%3_lp, PRED_PT, CTRL_ALU(5)
.%3_done:
%endmacro

; ============================================================================
; KERNEL 6: k_matvec_q6_k_q8_1 (one warp per row, dp4a Q6_K GEMV)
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
    S_MOV_I             R38, 0xe0e0e0e0, CTRL_ALU(1)
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R3, 8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 192, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R20, 208, R6, CTRL_ALU(6)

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
    S_IMAD_WIDE_U32_I   R14, R20, 1, R14, CTRL_ALU(1)
    ; xq_ptr = xq_va + h*128 + g*4 + q*8; xds_ptr = xds_va + (h*4 + g)*8
    S_SHL_I R20, R18, 1, CTRL_ALU(6)
    S_IMAD_I R20, R16, 128, R20, CTRL_ALU(6)
    S_IMAD_I R20, R17, 4, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1,   R8,  CTRL_ALU(1)
    S_IMAD_I            R20, R16, 4,   R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R20, 8,   R22, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)              ; n_blks

.q6d1_blocks:
    EMIT_Q6K_DP4A_LD_A PRED_PT
    EMIT_Q6K_DP4A_LD_X
    EMIT_Q6K_DP4A_ADVANCE R3, 1
    S_NOP CTRL_WAIT(30, 6)
    EMIT_Q6K_DP4A_COMPUTE R16,R18,R20,R21,R24,2
    S_BRA .q6d1_blocks, PRED_P1, CTRL_ALU(5)
.q6d1_final:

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
    S_MOV_I             R38, 0xe0e0e0e0, CTRL_ALU(1)
    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R3, 8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 192, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R20, 208, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R44, 16, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R44, 2, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R44, 192, R6, CTRL_ALU(6)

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
    S_IMAD_WIDE_U32_I   R14, R20, 1, R14, CTRL_ALU(1)

    S_SHL_I R20, R18, 1, CTRL_ALU(6)
    S_IMAD_I R20, R16, 128, R20, CTRL_ALU(6)
    S_IMAD_I R20, R17, 4, R20, CTRL_ALU(6)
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
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR_WAIT(1, WB120(2), 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R44, 2, CTRL_WAIT(WB120(1), 6)
    S_STS               R5, 0, R29, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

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

%ifndef SASS_SM120                     ; SM86 encodings; built with -DQ4K_VEC (Makefile)
%include "q4k/kernels_q4k_vec_sm86.inc"
%endif
