; ============================================================================
; kernels_kq_imma_sm86.inc - batched prefill GEMMs that read the GGUF Q4_K and
; Q6_K weights directly (device rows as packed by gguf_loader) on int8 tensor
; cores, with the Q8 activations (int8 + FP32 scale per 32) of the Q8_0 path.
; No weight copies: each CTA unpacks its 64-row weight tile to int8 in shared
; memory (Q4_K nibbles 0..15, Q6_K q-32) and applies the sub-block scales per
; 32-deep IMMA step, as llama.cpp's MMQ does (q8_1 activations with block
; sums, d*sc and dmin*m per sub-block, stream-K over the SMs + fixup kernel).
;
; Included by kernels_sm86.asm after kernels_prefill_sm86.asm (it reuses the
; 64x128 epilogue macros there).
;
;   k_q8_sums_batch   grid = (B_pad), block 256, regs 64 (the "prep" kernel)
;     XS: per 64-deep step s and token t < T (T = batch_B rounded up to 128),
;     16 bytes at (s T + t) 16: {sx_2s, sx_2s+1, ss_2s, ss_2s+1}, sx = the Q8
;     scale of a 32-block, ss = sx * sum(q8 of that block) (q8_1's "s", for
;     the Q4_K minimum term). Step-major, so the GEMMs read it coalesced.
;     c0[0x160] XS  [0x168] q8  [0x170] sc  [0x178] u32 K/32  [0x180] state
;
;   k_gemm_kq4_imma_64x128 / k_gemm_kq6_imma_64x128
;     block 256, regs 128, shmem 0x7C00, 64 KB carveout (2 CTAs/SM)
;     Y[B, M] (+)= W[M, K] @ X[B_pad, K]^T, the Q8_0 GEMM's cbuf plus:
;     c0[0x160] Y  [0x168] W  [0x170] Xq8  [0x178] Xsc (unused)  [0x180] state
;     [0x188] u32 Y row stride (M or ldY)  [0x18c] K  [0x190] W row stride
;     [0x194] add_res  [0x198] XS (from k_q8_sums_batch; both classes)
;     [0x1a0] u32 n_ctas: 0 = one 64x128 tile per CTA, grid (ceil(B/128), M/64);
;             else stream-K, grid (n_ctas): T = tiles, R = T mod n, fn = T - R.
;             CTA c first takes whole tiles c, c + n, ... < fn (every CTA at
;             k = 0 together: activations and weights shared in L2), then the
;             BK=64 steps [fn S + c R S / n, fn S + (c+1) R S / n) of the
;             remaining tiles (S = K/64, tile-major, token tiles fastest);
;             a tile it does not finish goes to FX[c]
;     [0x1a4] u32 M/64   [0x1a8] FX: n_ctas x 128 x 64 f32 partial tiles
;
;   k_kq_fixup   grid = (n_ctas), block 256, regs 56 (after a stream-K GEMM)
;     The CTA that finished a split tile started by earlier CTAs adds their FX
;     partials to Y, nearest CTA first (a fixed order: deterministic).
;     c0[0x160] Y  [0x168] FX  [0x170] state  [0x178] ldY  [0x17c] K/64
;     [0x180] M/64  [0x184] n_ctas (0: exit)
;
; Q4_K row (device): K/2 nibble bytes (GGUF qs order), then per 64 weights an
; 8-byte group {f16 d, f16 dmin, sc_lo, sc_hi, m_lo, m_hi} (pack_q4k_row).
; BK = 64 = one group: weights 0..31 are the low nibbles of its 32 bytes
; (sub-block 2j), 32..63 the high nibbles (2j+1).
;   y = sum_j (idot_j dx_j) d sc_j  -  sum_j dmin m_j (dx_j sum_j q)
; idot_j: IMMA.16832 onto the magic 1.5*2^23 (C operand), so int->float is one
; FADD. The second sum on TF32 tensor cores (HMMA.1684) once per two steps,
; all four K lanes used (lanes t < 2: previous step, t >= 2: this step).
; Q6_K row (device): per super-block ql[128] qh[64] (GGUF order), then K/256*16
; int8 scales, then K/256 f16 d. Per 32: v = idot_lo sc_lo + idot_hi sc_hi in
; int32 (IMAD; |v| < 2^24, I2F exact), acc += (v * dx) * d (llama.cpp's
; integer combine).
;
; Stage SMEM (x2, stage 1 = stage 0 ^ 0x4000):
;   0x0000 A[64 rows][64 B] int8, 16-byte chunks XOR-swizzled as the Q8 kernel
;   0x1000 B[128 tok][64 B] int8 (as the Q8 kernel)
;   Q4_K: 0x3000 {sw0, sw1, -mw0, -mw1}[64 rows], 0x3400 sx[2][128 tok],
;         0x3800 {ss0, ss1}[128 tok]
;   Q6_K: 0x3000 {int32 sc[4], f32 d, pad}[64 rows] (32 B), 0x3800 sx[2][128 tok]
; Load roles: tid < 64 (P2) row scales (+ d for Q6_K), 128..255 (P3) XS of one token; every thread A (8 B) and B (2 x 16 B). The KQ_TM switches
; keep a 128-row variant buildable (measured 13-25 % slower, not instantiated).
; Registers kept across tiles: R56 batch_B, R57 K/64, R58 token tiles,
; R59 k0, R60 s, R61 s_end, R62 bm, R63 bn.
; ============================================================================

global k_q8_sums_batch, k_kq_fixup
global k_gemm_kq4_imma_64x128, k_gemm_kq6_imma_64x128

; S_IMMA_16816_S8 Rd4, Ra2, Rb1, Rc4_or_RZ, ctrl [, pred]
; ptxas 12.8 sm_86: IMMA.16816.S8.S8 R12, R4.ROW, R8.COL, RZ
;   => lo=0x00000008040c7237, hi=0x004fe200004054ff
%macro S_IMMA_16816_S8 5-6 PRED_PT
    dq (0x0237 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000405400 | ((%4) & 255) | (%5))
%endmacro

; S_HMMA_1684_TF32 Rd4, Ra2, Rb1, Rc4, ctrl [, pred]
; ptxas 12.8 sm_86: HMMA.1684.F32.TF32 R12, R4, R8, R12
;   => lo=0x00000008040c723c, hi=0x004fde000008500c
%macro S_HMMA_1684_TF32 5-6 PRED_PT
    dq (0x023c | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000085000 | ((%4) & 255) | (%5))
%endmacro



; KQ_DIVU q, r, a, b, t: q = a / b, r = a - q b (unsigned, a < 2^25,
; q < 2^22) by an FP32 reciprocal (Newton from the 0x7EF311C7 bit guess),
; rounding by the 1.5 * 2^23 add, then two +-1 corrections. Fixed-latency
; instructions only: with MUFU.RCP / F2I here the GEMMs went wrong whenever
; a second CTA ran on the SM (A10G). Clobbers t, P0, P1.
%macro KQ_DIVU 5
    S_I2F_S32           %5, %4, CTRL_ALU(6)
    S_MOV_I             %2, 0x7EF311C7, CTRL_ALU(6)
    S_ISUB_R            %2, %2, %5, CTRL_ALU(6)
    S_FMUL_I            %5, %5, 0xbf800000, CTRL_ALU(6)
    %rep 3
    S_FMUL_R            %1, %5, %2, CTRL_ALU(6)
    S_FADD_I            %1, %1, 0x40000000, CTRL_ALU(6)
    S_FMUL_R            %2, %2, %1, CTRL_ALU(6)
    %endrep
    S_MOV_R             %5, %2, CTRL_ALU(6)
    S_I2F_S32           %1, %3, CTRL_ALU(6)
    S_FMUL_R            %1, %1, %5, CTRL_ALU(6)
    S_FADD_I            %1, %1, 0x4b400000, CTRL_ALU(6)     ; round to nearest int (|q| < 2^22)
    S_IADD3_I           %1, %1, -0x4b400000, RZ, CTRL_ALU(6)
    %rep 2
    S_IMAD_R            %2, %1, %4, RZ, CTRL_ALU(6)
    S_ISUB_R            %2, %3, %2, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LT, P0, %2, 0, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_GE, P1, %2, %4, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(1), PRED_P0
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(5), PRED_P1
    %endrep
    S_IMAD_R            %2, %1, %4, RZ, CTRL_ALU(6)
    S_ISUB_R            %2, %3, %2, CTRL_ALU(6)
%endmacro
align 256
k_q8_sums_batch:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)              ; XS
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; q8
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; sc
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)              ; 32-blocks per token
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_I             R9, 0x01010101, CTRL_ALU(4)
    S_LDG_E             R14, R12, 16, CTRL_WR(2, 1)         ; batch_B
    S_SHF_R_U32_I       R15, R8, 1, CTRL_ALU(1)             ; pairs per token
    S_MOV_R             R10, R0, CTRL_WAIT(1, 1)            ; j = tid
    S_IMAD_R            R11, R1, R8, RZ, CTRL_WAIT(2, 6)    ; b * blocks
    S_IADD3_I           R14, R14, 127, RZ, CTRL_WAIT(4, 6)
    S_SHF_R_U32_I       R14, R14, 7, CTRL_ALU(6)
    S_SHL_I             R14, R14, 11, CTRL_ALU(6)           ; T * 16 bytes per step
.ss_lp:
    S_ISETP_U32_R       CMP_LT, P0, R10, R15, CTRL_YLD(13)
    S_BRA               .ss_done, PRED_NP0, CTRL_ALU(5)
    S_IMAD_I            R12, R10, 2, R11, CTRL_ALU(6)       ; i = b * blocks + 2 j
    S_IMAD_WIDE_U32_I   R16, R12, 32, R4, CTRL_ALU(1)       ; &q8[32 i]
    S_IMAD_WIDE_U32_I   R18, R12, 4, R6, CTRL_ALU(5)        ; &sc[i]
    S_LDG_E_128         R20, R16, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R24, R16, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R28, R16, 32, CTRL_WR(0, 1)
    S_LDG_E_128         R32, R16, 48, CTRL_WR(0, 1)
    S_LDG_E_64          R44, R18, 0, CTRL_WR_WAIT(0, 32, 1)  ; (bar 5: last STG read R44..R47)
    S_IMAD_R            R38, R10, R14, RZ, CTRL_ALU(6)      ; j * T * 16
    S_IMAD_I            R38, R1, 16, R38, CTRL_ALU(6)       ; + b * 16
    S_IMAD_WIDE_U32_I   R40, R38, 1, R2, CTRL_ALU(1)        ; &XS[j][b]
    S_IDP4A_S8          R36, R20, R9, RZ, CTRL_WAIT(1, 1)
    S_IDP4A_S8          R37, R28, R9, RZ, CTRL_ALU(4)
    S_IDP4A_S8          R36, R21, R9, R36, CTRL_ALU(1)
    S_IDP4A_S8          R37, R29, R9, R37, CTRL_ALU(4)
    S_IDP4A_S8          R36, R22, R9, R36, CTRL_ALU(1)
    S_IDP4A_S8          R37, R30, R9, R37, CTRL_ALU(4)
    S_IDP4A_S8          R36, R23, R9, R36, CTRL_ALU(1)
    S_IDP4A_S8          R37, R31, R9, R37, CTRL_ALU(4)
    S_IDP4A_S8          R36, R24, R9, R36, CTRL_ALU(1)
    S_IDP4A_S8          R37, R32, R9, R37, CTRL_ALU(4)
    S_IDP4A_S8          R36, R25, R9, R36, CTRL_ALU(1)
    S_IDP4A_S8          R37, R33, R9, R37, CTRL_ALU(4)
    S_IDP4A_S8          R36, R26, R9, R36, CTRL_ALU(1)
    S_IDP4A_S8          R37, R34, R9, R37, CTRL_ALU(4)
    S_IDP4A_S8          R36, R27, R9, R36, CTRL_ALU(1)
    S_IDP4A_S8          R37, R35, R9, R37, CTRL_ALU(5)
    S_I2F_S32           R36, R36, CTRL_ALU(1)
    S_I2F_S32           R37, R37, CTRL_ALU(5)
    S_FMUL_R            R46, R36, R44, CTRL_ALU(1)          ; ss_2j
    S_FMUL_R            R47, R37, R45, CTRL_ALU(5)          ; ss_2j+1
    S_STG_E_128         R40, 0, R44, CTRL_RD(5, 2)
    S_IADD3_I           R10, R10, 256, RZ, CTRL_ALU(6)
    S_BRA               .ss_lp, PRED_PT, CTRL_ALU(5)
.ss_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; k_quant_q8_xs_batch: k_quant_q8_batch (dynamic per-32-block Q8 of in[B, K],
; zero rows for b >= B) that also writes the GEMMs' XS, as k_q8_sums_batch
; would from its output: one pass instead of two. Four elements a thread, eight
; lanes a 32-block, the rounding of k_quant_q8_batch (x * (127 / amax) to the
; nearest, ties to even; the scale amax / 127).
; k_swiglu_quant_q8_xs_batch: the same over silu(gate) * up of in[B, 2K]
; (gate | up), silu as k_swiglu_quant_q8_batch computes it.
;   grid = (T = B rounded up to 128), block 256, regs 48
;   c0[0x160] q8 [T, K] s8  [0x168] sc [T, K/32] f32  [0x170] in [B, K] f32
;   ([B, 2K] for swiglu)  [0x178] state (batch_B at +16)
;   [0x180] u32 K (a multiple of 128)  [0x188] XS (k_q8_sums_batch's layout)
%macro EMIT_QUANT_XS 1      ; 1: swiglu
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; q8
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; sc
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; in
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; K
    S_MOV_C0            R18, 0x188, CTRL_ALU(1)             ; XS
    S_MOV_C0            R19, 0x18c, CTRL_ALU(4)
    S_LDG_E             R13, R10, 16, CTRL_WR(2, 1)         ; batch_B
    S_NOP               CTRL_WAIT(3, 1)                     ; tid, b
    S_IMAD_WIDE_U32_R   R4, R1, R12, R4, CTRL_ALU(1)        ; q8 row b
    S_SHF_R_U32_I       R14, R12, 5, CTRL_ALU(1)            ; K / 32
%if %1
    S_IMAD_R            R15, R1, R12, RZ, CTRL_ALU(6)
    S_SHL_I             R15, R15, 1, CTRL_ALU(1)            ; b 2K
%else
    S_IMAD_R            R15, R1, R12, RZ, CTRL_ALU(1)
%endif
    S_SHL_I             R16, R0, 2, CTRL_ALU(1)             ; e = 4 tid
    S_LOP3_I            R2, R0, 7, LOP3_AND, CTRL_ALU(3)
    S_IMAD_R            R14, R1, R14, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)         ; in row b
    S_IMAD_WIDE_U32_I   R18, R1, 16, R18, CTRL_ALU(1)       ; XS + 16 b
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_ALU(4)      ; P5: first lane of eight
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)         ; sc row b
%if %1
    S_IMAD_WIDE_U32_I   R42, R12, 4, R8, CTRL_ALU(1)        ; up row b
    S_MOV_I             R40, 0xc2a00000, CTRL_ALU(1)        ; -80
    S_MOV_I             R41, 0x42a00000, CTRL_ALU(1)        ; +80
%endif
    S_IADD3_I           R14, R13, 127, RZ, CTRL_WAIT(4, 6)  ; (batch_B)
    S_ISETP_U32_R       CMP_GE, P4, R1, R13, CTRL_ALU(1)    ; P4: a padding row
    S_SHF_R_U32_I       R14, R14, 7, CTRL_ALU(6)
    S_SHL_I             R14, R14, 11, CTRL_ALU(6)           ; XS bytes a step: T * 16
%%lp:
    S_ISETP_U32_R       CMP_LT, P0, R16, R12, CTRL_YLD(13)
    S_BRA               %%done, PRED_NP0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R30, R16, 4, R8, CTRL_WAIT(8, 1)    ; (the last trip's stores read)
%if %1
    S_IMAD_WIDE_U32_I   R44, R16, 4, R42, CTRL_ALU(1)
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_P4
    S_MOV_I             R37, 0, CTRL_ALU(1), PRED_P4
    S_MOV_I             R38, 0, CTRL_ALU(1), PRED_P4
    S_MOV_I             R39, 0, CTRL_ALU(1), PRED_P4
%endif
    S_MOV_I             R20, 0, CTRL_ALU(1), PRED_P4
    S_MOV_I             R21, 0, CTRL_ALU(1), PRED_P4
    S_MOV_I             R22, 0, CTRL_ALU(1), PRED_P4
    S_MOV_I             R23, 0, CTRL_ALU(3), PRED_P4
    S_LDG_E_128         R20, R30, 0, CTRL_WR(0, 2), PRED_NP4
%if %1
    S_LDG_E_128         R36, R44, 0, CTRL_WR(0, 2), PRED_NP4
    S_FMUL_I            R24, R20, 0xbfb8aa3b, CTRL_WAIT(1, 1) ; -x log2 e
    S_FMUL_I            R25, R21, 0xbfb8aa3b, CTRL_ALU(1)
    S_FMUL_I            R26, R22, 0xbfb8aa3b, CTRL_ALU(1)
    S_FMUL_I            R27, R23, 0xbfb8aa3b, CTRL_ALU(3)
    S_FMAX_R            R24, R24, R40, CTRL_ALU(1)
    S_FMAX_R            R25, R25, R40, CTRL_ALU(1)
    S_FMAX_R            R26, R26, R40, CTRL_ALU(1)
    S_FMAX_R            R27, R27, R40, CTRL_ALU(3)
    S_FMIN_R            R24, R24, R41, CTRL_ALU(1)
    S_FMIN_R            R25, R25, R41, CTRL_ALU(1)
    S_FMIN_R            R26, R26, R41, CTRL_ALU(1)
    S_FMIN_R            R27, R27, R41, CTRL_ALU(3)
    S_MUFU              MUFU_EX2, R24, R24, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(5, 1)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(1, 2)      ; one barrier each (XU), 2: set before the wait
    S_FADD_I            R24, R24, 0x3f800000, CTRL_WAIT(0x36, 1)
    S_FADD_I            R25, R25, 0x3f800000, CTRL_ALU(1)
    S_FADD_I            R26, R26, 0x3f800000, CTRL_ALU(1)
    S_FADD_I            R27, R27, 0x3f800000, CTRL_ALU(3)
    S_MUFU              MUFU_RCP, R24, R24, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(5, 1)
    S_MUFU              MUFU_RCP, R27, R27, CTRL_WR(1, 2)      ; one barrier each (XU), 2: set before the wait
    S_FMUL_R            R20, R20, R24, CTRL_WAIT(0x36, 1)      ; silu(g)
    S_FMUL_R            R21, R21, R25, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R26, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R27, CTRL_ALU(3)
    S_FMUL_R            R20, R20, R36, CTRL_ALU(1)          ; silu(g) u
    S_FMUL_R            R21, R21, R37, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R38, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R39, CTRL_ALU(3)
    S_FMAX_ABS_R        R24, RZ, R20, CTRL_ALU(1)
%else
    S_FMAX_ABS_R        R24, RZ, R20, CTRL_WAIT(1, 1)
%endif
    S_FMAX_ABS_R        R25, RZ, R21, CTRL_ALU(1)
    S_FMAX_ABS_R        R26, RZ, R22, CTRL_ALU(1)
    S_FMAX_ABS_R        R27, RZ, R23, CTRL_ALU(6)
    S_FMAX_R            R24, R24, R25, CTRL_ALU(1)
    S_FMAX_R            R26, R26, R27, CTRL_ALU(6)
    S_FMAX_R            R24, R24, R26, CTRL_ALU(6)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY     R25, R24, _d, CTRL_WR(1, 4)
        S_FMAX_R        R24, R24, R25, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R27, R24, CTRL_WR(2, 1)
    S_FMUL_I            R26, R24, 0x3c010204, CTRL_ALU(1)   ; sx = amax / 127
    S_FSETP_R           CMP_GT, P2, R24, RZ, CTRL_YLD(13)
    S_FSEL_R            R27, R27, RZ, P2, CTRL_WAIT(4, 6)
    S_FMUL_I            R27, R27, 0x42fe0000, CTRL_ALU(6)   ; 127 / amax
    S_FMUL_R            R20, R20, R27, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R27, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R27, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R27, CTRL_ALU(6)
    S_FADD_I            R20, R20, 0x4b400000, CTRL_ALU(1)   ; to the nearest int, ties to even
    S_FADD_I            R21, R21, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R22, R22, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R23, R23, 0x4b400000, CTRL_ALU(6)
    S_IADD3_I           R24, R20, -0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R21, -0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R22, -0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R23, -0x4b400000, RZ, CTRL_ALU(1)
    S_PRMT_I            R20, R20, 0x0040, R21, CTRL_ALU(1)
    S_PRMT_I            R22, R22, 0x0040, R23, CTRL_ALU(4)
    S_IADD3_R           R24, R24, R25, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R16, 1, R4, CTRL_ALU(5)        ; &q8[e]
    S_IADD3_R           R24, R24, R29, RZ, CTRL_ALU(1)      ; sum q of the four
    S_PRMT_I            R20, R20, 0x5410, R22, CTRL_ALU(6)
    S_STG_E             R30, 0, R20, CTRL_RD(3, 1)          ; four q8 bytes
    %assign _d 4
    %rep 3
        S_SHFL_BFLY     R25, R24, _d, CTRL_WR(1, 4)
        S_IADD3_R       R24, R24, R25, RZ, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_I2F_S32           R25, R24, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R16, 5, CTRL_ALU(6)            ; the 32-block
    S_FMUL_R            R25, R25, R26, CTRL_ALU(1)          ; ss = sx sum q
    S_SHF_R_U32_I       R29, R28, 1, CTRL_ALU(1)            ; its 64-deep step
    S_IMAD_WIDE_U32_I   R32, R28, 4, R6, CTRL_ALU(1)        ; &sc[block]
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R34, R29, R14, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R28, 4, R34, CTRL_ALU(6)       ; &XS[step][b] + 4 half
    S_STG_E             R32, 0, R26, CTRL_RD(3, 1), PRED_P5 ; sx
    S_STG_E             R34, 0, R26, CTRL_RD(3, 1), PRED_P5 ; XS sx
    S_STG_E             R34, 8, R25, CTRL_RD(3, 1), PRED_P5 ; XS ss
    S_IADD3_I           R16, R16, 1024, RZ, CTRL_ALU(1)
    S_BRA               %%lp, PRED_PT, CTRL_ALU(5)
%%done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

global k_quant_q8_xs_batch, k_swiglu_quant_q8_xs_batch
align 256
k_quant_q8_xs_batch:
    EMIT_QUANT_XS 0
align 256
k_swiglu_quant_q8_xs_batch:
    EMIT_QUANT_XS 1

; Two 16x8 tiles (A: magic float, B: I2F) of one 16-row A tile, as
; EMIT_IMMA64x128_ACC8, plus the Q4_K minimum term first:
;   acc -= mw[row] * ss[tok];  acc += (float(idot) * sx[tok]) * sw[row]
; Params: accA, intA, sxqA, accB, intB, sxqB, wm0, wm1

; 8 accumulators of two 16x8 IMMA tiles whose int32 results sit on the magic
; 1.5*2^23 (C operand R116..R119): x = float bits - 1.5*2^23 exactly (|x| < 2^22),
; then acc += (x * sx[tok]) * sw[row]. 24 FP32 instructions, no INT / XU work.
; Params as EMIT_IMMA64x128_ACC8: accA, intA, sxA0, sxA1, accB, intB, sxB0, sxB1, sw0, sw1
%macro KQ_ACCM 10
    %assign _k 0
    %rep 4
    S_FADD_I            (%2 + _k), (%2 + _k), 0xcb400000, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 4
    S_FADD_I            (%6 + _k), (%6 + _k), 0xcb400000, CTRL_ALU(1)
    %assign _k _k + 1
    %endrep
    S_FMUL_R            (%2 + 0), (%2 + 0), %3, CTRL_ALU(1)
    S_FMUL_R            (%2 + 1), (%2 + 1), %4, CTRL_ALU(1)
    S_FMUL_R            (%2 + 2), (%2 + 2), %3, CTRL_ALU(1)
    S_FMUL_R            (%2 + 3), (%2 + 3), %4, CTRL_ALU(1)
    S_FMUL_R            (%6 + 0), (%6 + 0), %7, CTRL_ALU(1)
    S_FMUL_R            (%6 + 1), (%6 + 1), %8, CTRL_ALU(1)
    S_FMUL_R            (%6 + 2), (%6 + 2), %7, CTRL_ALU(1)
    S_FMUL_R            (%6 + 3), (%6 + 3), %8, CTRL_ALU(1)
    S_FFMA_R            (%1 + 0), (%2 + 0), %9,  (%1 + 0), CTRL_ALU(1)
    S_FFMA_R            (%1 + 1), (%2 + 1), %9,  (%1 + 1), CTRL_ALU(1)
    S_FFMA_R            (%1 + 2), (%2 + 2), %10, (%1 + 2), CTRL_ALU(1)
    S_FFMA_R            (%1 + 3), (%2 + 3), %10, (%1 + 3), CTRL_ALU(1)
    S_FFMA_R            (%5 + 0), (%6 + 0), %9,  (%5 + 0), CTRL_ALU(1)
    S_FFMA_R            (%5 + 1), (%6 + 1), %9,  (%5 + 1), CTRL_ALU(1)
    S_FFMA_R            (%5 + 2), (%6 + 2), %10, (%5 + 2), CTRL_ALU(1)
    S_FFMA_R            (%5 + 3), (%6 + 3), %10, (%5 + 3), CTRL_ALU(1)
%endmacro

; ---------------------------------------------------------------------------
; Q4_K
; ---------------------------------------------------------------------------
; Store phase: prefetched step (R32:R33 nibbles, R36..R43 B, R44:R45 header
; (P2) or sx (P3), R46:R47 ss (P3)) -> write stage. Temps R0..R11.
%macro KQ4_STORE 0
    S_LOP3_I            R0, R32, 0x0f0f0f0f, LOP3_AND, CTRL_WAIT(1, 1)
    S_LOP3_I            R1, R33, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R32, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R33, 4, CTRL_ALU(1)
    S_LOP3_I            R4, R104, 0x20, LOP3_XOR, CTRL_ALU(2)
    S_STS_128           R105, 0,      R36, CTRL_RD(5, 1)
%if KQ_TM == 64
    S_STS_128           R105, 0x1000, R40, CTRL_RD(5, 1)
%else
    S_NOP               CTRL_ALU(1)
%endif
    S_LOP3_I            R2, R2, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R3, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_STS_64            R104, 0, R0, CTRL_RD(5, 1)
    S_STS_64            R4, 0, R2, CTRL_RD(5, 1)
    S_NOP               CTRL_WAIT(2, 1)                     ; bar 1: header / sx / ss
    S_F16_TO_F32_H0     R6, R44, CTRL_ALU(1), PRED_P2       ; d
    S_F16_TO_F32_H1     R7, R44, CTRL_ALU(1), PRED_P2       ; dmin
    S_PRMT_I            R8, R45, 0x4440, RZ, CTRL_ALU(1), PRED_P2   ; sc_lo
    S_PRMT_I            R9, R45, 0x4441, RZ, CTRL_ALU(1), PRED_P2   ; sc_hi
    S_PRMT_I            R10, R45, 0x4442, RZ, CTRL_ALU(1), PRED_P2  ; m_lo
    S_PRMT_I            R11, R45, 0x4443, RZ, CTRL_ALU(1), PRED_P2  ; m_hi
    S_FMUL_I            R7, R7, 0xbf800000, CTRL_ALU(1), PRED_P2    ; -dmin
    S_I2F_S32           R8, R8, CTRL_ALU(1), PRED_P2
    S_I2F_S32           R9, R9, CTRL_ALU(1), PRED_P2
    S_I2F_S32           R10, R10, CTRL_ALU(1), PRED_P2
    S_I2F_S32           R11, R11, CTRL_ALU(1), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x200, R45, CTRL_RD(5, 1), PRED_P3
    S_STS_64            R125, 0,     R46, CTRL_RD(5, 1), PRED_P3
    S_FMUL_R            R8, R8, R6, CTRL_ALU(1), PRED_P2    ; sw0
    S_FMUL_R            R9, R9, R6, CTRL_ALU(1), PRED_P2    ; sw1
    S_FMUL_R            R10, R10, R7, CTRL_ALU(1), PRED_P2  ; -mw0
    S_FMUL_R            R11, R11, R7, CTRL_ALU(5), PRED_P2  ; -mw1
    S_STS_128           R106, 0, R8, CTRL_RD(5, 2), PRED_P2
%endmacro

%macro KQ4_PREFETCH 0
    S_LDG_E_64          R32, R96,  0, CTRL_WR(0, 1)
    S_LDG_E_128         R36, R98,  0, CTRL_WR(0, 1)
%if KQ_TM == 64
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
%endif
    S_LDG_E_64          R44, R102, 0, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128         R44, R102, 0, CTRL_WR(1, 1), PRED_P3   ; {sx, sx, ss, ss} of this token and step
%endmacro

%macro KQ4_ADVANCE 0
    S_IMAD_WIDE_U32_I   R96,  R115, 32, R96,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R98,  R115, 64, R98,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R115, 64, R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R115, 8,  R102, CTRL_ALU(1), PRED_P2
    S_IMAD_WIDE_U32_R   R102, R35, R115, R102, CTRL_ALU(1), PRED_P3   ; XS: next step
%endmacro

%macro KQ4_FLIP 0
    %assign _r 104
    %rep 9
    S_LOP3_I            _r, _r, KQ_STG, LOP3_XOR, CTRL_ALU(1)
    %assign _r _r + 1
    %endrep
    S_LOP3_I            R34, R34, KQ_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R124, R124, KQ_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R125, R125, KQ_STG, LOP3_XOR, CTRL_ALU(6)
%endmacro

; One 32-deep sub-step: the Q8_0 kernel's (EMIT_IMMA64x128_ACC8) with the
; Q4_K sw = d sc per row and sub-block.
%macro KQ4_SUBSTEP 1
%if %1 == 0
    S_LDSM_16_M88_4     R0,  R107, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R107, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R109, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R109, 0x400, CTRL_WR(2, 1)
%endif
    S_LDS               R120, R111, (4*%1 + 0),   CTRL_WR(3, 1)
    S_LDS               R121, R111, (4*%1 + 128), CTRL_WR(3, 1)
    S_LDS               R122, R111, (4*%1 + 256), CTRL_WR(3, 1)
    S_LDS               R123, R111, (4*%1 + 384), CTRL_WR(3, 1)
    S_LDS_64            R48, R112, (0x200*%1 + 0),  CTRL_WR(3, 1)
    S_LDS_64            R50, R112, (0x200*%1 + 32), CTRL_WR(3, 1)
    S_LDS_64            R52, R112, (0x200*%1 + 64), CTRL_WR(3, 1)
    S_LDS_64            R54, R112, (0x200*%1 + 96), CTRL_WR(3, 2)

    S_IMMA_16832_S8     R16, R0, R8,  R116, CTRL_WAIT(20, 6)  ; bars 2 (LDSM), 4 (prefetch address read)
    S_IMMA_16832_S8     R20, R0, R10, R116, CTRL_ALU(6)
    S_IMMA_16832_S8     R24, R0, R12, R116, CTRL_ALU(6)
    S_IMMA_16832_S8     R28, R0, R14, R116, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(8, 1)

    KQ_ACCM 64, 16, R48, R49, 68, 20, R50, R51, R120, R121
    S_IMMA_16832_S8     R16, R4, R8,  R116, CTRL_ALU(1)
    S_IMMA_16832_S8     R20, R4, R10, R116, CTRL_ALU(1)
    KQ_ACCM 72, 24, R52, R53, 76, 28, R54, R55, R120, R121
    S_IMMA_16832_S8     R24, R4, R12, R116, CTRL_ALU(1)
    S_IMMA_16832_S8     R28, R4, R14, R116, CTRL_ALU(1)
    KQ_ACCM 80, 16, R48, R49, 84, 20, R50, R51, R122, R123
%if %1 == 0
    S_LDSM_16_M88_4     R0,  R108, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R108, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R110, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R110, 0x400, CTRL_WR(2, 1)
%endif
    KQ_ACCM 88, 24, R52, R53, 92, 28, R54, R55, R122, R123
%endmacro

; Minimum term of one BK=64 step on TF32 tensor cores, into the accumulators:
; acc[row, tok] += sum_k {-mw0, -mw1, x, x}[row] * {ss0, ss1, 0, 0}[tok]
; (m16n8k4; lanes t >= 2 carry k = 2, 3: A finite, B zero via P6).
%macro KQ4_MIN_TF32 0
    S_ISUB_R            R8, R113, R59, CTRL_ALU(6)          ; steps done in this range
    S_LOP3_I            R8, R8, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)     ; P0: the pair is not complete
    S_BRA               %%full, PRED_NP0, CTRL_ALU(5)
    S_BRA               %%skip, PRED_P4, CTRL_ALU(5)        ; first step of a pair: later
    ; unpaired last step: lanes t < 2 (the previous step, already counted) give 0
    S_MOV_I             R4, 0, CTRL_ALU(1)
    S_MOV_I             R5, 0, CTRL_ALU(1)
    S_MOV_I             R6, 0, CTRL_ALU(1)
    S_MOV_I             R7, 0, CTRL_ALU(1)
    S_LDS               R4, R124, 0,   CTRL_WR(3, 1), PRED_NP6
    S_LDS               R5, R124, 64,  CTRL_WR(3, 1), PRED_NP6
    S_LDS               R6, R124, 128, CTRL_WR(3, 1), PRED_NP6
    S_LDS               R7, R124, 192, CTRL_WR(3, 1), PRED_NP6
    S_BRA               %%go, PRED_PT, CTRL_ALU(5)
%%full:
    S_LDS               R4, R124, 0,   CTRL_WR(3, 1)
    S_LDS               R5, R124, 64,  CTRL_WR(3, 1)
    S_LDS               R6, R124, 128, CTRL_WR(3, 1)
    S_LDS               R7, R124, 192, CTRL_WR(3, 1)
%%go:
    S_LDS               R0, R34, 0,   CTRL_WR(3, 1)
    S_LDS               R1, R34, 128, CTRL_WR(3, 1)
    S_LDS               R2, R34, 256, CTRL_WR(3, 1)
    S_LDS               R3, R34, 384, CTRL_WR(3, 2)
    S_HMMA_1684_TF32    R64, R0, R4, R64, CTRL_WAIT(8, 2)
    S_HMMA_1684_TF32    R68, R0, R5, R68, CTRL_ALU(2)
    S_HMMA_1684_TF32    R72, R0, R6, R72, CTRL_ALU(2)
    S_HMMA_1684_TF32    R76, R0, R7, R76, CTRL_ALU(2)
    S_HMMA_1684_TF32    R80, R2, R4, R80, CTRL_ALU(2)
    S_HMMA_1684_TF32    R84, R2, R5, R84, CTRL_ALU(2)
    S_HMMA_1684_TF32    R88, R2, R6, R88, CTRL_ALU(2)
    S_HMMA_1684_TF32    R92, R2, R7, R92, CTRL_ALU(8)
    S_BAR_SYNC          CTRL_ALU(6)                         ; lanes t < 2 read the stage the next STORE overwrites
%%skip:
%endmacro

; Per-tile pointers (bm = R62, bn = R63, first step k0 = R59) and stage-0
; SMEM offsets. In: R0 tid, R3 lane, R4 K, R5 W stride, R6 K/32.
%macro KQ4_TILE_SETUP 0
    S_SHF_R_U32_I       R8, R0, 2, CTRL_ALU(1)              ; row_ld (0..63)
    S_LOP3_I            R9, R0, 3, LOP3_AND, CTRL_ALU(6)    ; c (0..3)
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(6)  ; swizzle (row>>1)&3
    S_LOP3_R            R11, R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R11, R11, 4, CTRL_ALU(6)
    S_IMAD_I            R105, R8, 64, R11, CTRL_ALU(6)
    S_IADD3_I           R105, R105, KQ_BOFF, RZ, CTRL_ALU(1) ; B store (16 B, chunk c)
    S_SHF_R_U32_I       R11, R9, 1, CTRL_ALU(6)
    S_LOP3_R            R11, R11, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R12, R9, 1, LOP3_AND, CTRL_ALU(5)
    S_SHL_I             R11, R11, 4, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 8, R11, CTRL_ALU(6)
    S_IMAD_I            R104, R8, 64, R11, CTRL_ALU(2)      ; A low-nibble store (8 B); high = ^0x20
    ; A: W + (bm*64 + row_ld) * stride + c*8 + k0*32
    S_MOV_C0            R96, 0x168, CTRL_ALU(1)
    S_MOV_C0            R97, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R62, KQ_TM, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R96, R11, R5, R96, CTRL_ALU(6)
    S_IMAD_I            R12, R59, 4, R9, CTRL_ALU(6)        ; 4 k0 + c
    S_IMAD_WIDE_U32_I   R96, R12, 8, R96, CTRL_ALU(2)
    ; B0 = Xq8 + (bn*128 + row_ld) * K + c*16 + k0*64, B1 = B0 + 64 K
    S_MOV_C0            R98, 0x170, CTRL_ALU(1)
    S_MOV_C0            R99, 0x174, CTRL_ALU(1)
    S_IMAD_I            R11, R63, 128, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R98, R11, R4, R98, CTRL_ALU(6)
    S_IMAD_I            R12, R59, 4, R9, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R12, 16, R98, CTRL_ALU(6)
%if KQ_TM == 64
    S_SHL_I             R12, R4, 6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R100, R12, 1, R98, CTRL_ALU(2)
%else
    S_NOP               CTRL_ALU(2)
%endif
    S_BRA               %%sx, PRED_P3, CTRL_ALU(5)
    ; warps 0..3: header plane of row bm*64 + tid (P2 loads), s_st = 0x3000 + tid*16
    S_MOV_C0            R102, 0x168, CTRL_ALU(1)
    S_MOV_C0            R103, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R62, KQ_TM, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R102, R11, R5, R102, CTRL_ALU(6)
    S_SHF_R_U32_I       R12, R4, 1, CTRL_ALU(6)             ; K/2 nibble bytes
    S_IMAD_I            R12, R59, 8, R12, CTRL_ALU(6)       ; + 8 k0
    S_IMAD_WIDE_U32_I   R102, R12, 1, R102, CTRL_ALU(2)
    S_SHL_I             R106, R0, 4, CTRL_ALU(6)
    S_IADD3_I           R106, R106, KQ_SCOFF, RZ, CTRL_ALU(4)
    S_BRA               %%sx_done, PRED_PT, CTRL_ALU(5)
%%sx:
    ; warps 4..7: t_b = tid - 128; &sx = Xsc + ((bn*128 + t_b) * K/32 + 2 k0) * 4
    S_MOV_C0            R102, 0x198, CTRL_ALU(1)            ; XS
    S_MOV_C0            R103, 0x19c, CTRL_ALU(1)
    S_IADD3_I           R11, R0, -KQ_P3BASE, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R63, 128, R11, CTRL_ALU(1)     ; token
    S_SHL_I             R13, R58, 7, CTRL_ALU(6)            ; T
    S_IMAD_R            R12, R59, R13, R12, CTRL_ALU(6)     ; k0 T + token
    S_IMAD_WIDE_U32_I   R102, R12, 16, R102, CTRL_ALU(2)
    S_SHL_I             R106, R11, 2, CTRL_ALU(6)
    S_IADD3_I           R106, R106, KQ_SXOFF, RZ, CTRL_ALU(1) ; sx store
    S_SHL_I             R125, R11, 3, CTRL_ALU(6)
    S_IADD3_I           R125, R125, KQ_SSOFF, RZ, CTRL_ALU(4) ; ss store
%%sx_done:
    KQ_LDSM_SETUP
    ; R111 = 0x3000 + (warp_m*32 + g)*16, R112 = 0x3400 + (warp_n*32 + 2t)*4
    ; R34 = R111 + 8 + 4*(t&1) (-mw), R124 = 0x3800 + (warp_n*32 + g)*8 + 4*(t&1), P6 = t < 2
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(6)             ; g
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)   ; t
    S_LOP3_I            R19, R3, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R111, R15, 32, R17, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P6, R18, 2, CTRL_ALU(6)
    S_IMAD_I            R124, R16, 32, R17, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)
    S_SHL_I             R111, R111, 4, CTRL_ALU(6)
    S_SHL_I             R124, R124, 3, CTRL_ALU(6)
    S_IMAD_I            R112, R16, 32, R18, CTRL_ALU(6)
    S_IADD3_I           R111, R111, KQ_SCOFF, RZ, CTRL_ALU(6)
    S_IADD3_R           R124, R124, R19, RZ, CTRL_ALU(6)
    S_SHL_I             R112, R112, 2, CTRL_ALU(6)
    S_IADD3_R           R34, R111, R19, RZ, CTRL_ALU(6)
    S_IADD3_I           R124, R124, KQ_SSOFF, RZ, CTRL_ALU(6)
    S_IADD3_I           R112, R112, KQ_SXOFF, RZ, CTRL_ALU(6)
    S_IADD3_I           R34, R34, 8, RZ, CTRL_ALU(6)
    S_LOP3_I            R34, R34, KQ_STG, LOP3_XOR, CTRL_ALU(1), PRED_P6   ; lanes t < 2: one stage behind
    S_LOP3_I            R124, R124, KQ_STG, LOP3_XOR, CTRL_ALU(6), PRED_P6
%endmacro

; ---------------------------------------------------------------------------
; Q6_K
; ---------------------------------------------------------------------------

; One A tile x two B tiles: %1 A frag base (4 regs), %2/%3 B frag pairs,
; %4/%5 accumulators, %6/%7 sx pairs (tok 2t, 2t+1), %8/%9 {wa, wb} rows g, g+8.
; One A tile x two B tiles: %1 A frag, %2/%3 B frag pairs, %4/%5 acc, %6/%7 sx
; pairs, %8/%9 int {sc_lo, sc_hi} of rows g, g+8, %10 f32 {d_g, d_g+8} pair base
; (%11 unused), %12 wait mask of the first scale use.
%macro KQ6_GROUP 12
    S_IMMA_16816_S8     R16, %1, %2, RZ, CTRL_ALU(4)
    S_IMMA_16816_S8     R20, (%1 + 2), (%2 + 1), RZ, CTRL_ALU(4)
    S_IMMA_16816_S8     R24, %1, %3, RZ, CTRL_ALU(4)
    S_IMMA_16816_S8     R28, (%1 + 2), (%3 + 1), RZ, CTRL_ALU(4)
    S_NOP               CTRL_ALU(6)
    S_NOP               CTRL_ALU(6)
    S_IMAD_R            16, 16, %8, RZ, CTRL_WAIT(%12, 1)
    S_IMAD_R            24, 24, %8, RZ, CTRL_ALU(1)
    %assign _i 1
    %rep 3
    S_IMAD_R            (16 + _i), (16 + _i), (%8 + 2*(_i/2) * (%9 - %8) / 2), RZ, CTRL_ALU(1)
    S_IMAD_R            (24 + _i), (24 + _i), (%8 + 2*(_i/2) * (%9 - %8) / 2), RZ, CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_IMAD_R            (16 + _i), (20 + _i), (%8 + 2*(_i/2) * (%9 - %8) / 2 + 1), (16 + _i), CTRL_ALU(1)
    S_IMAD_R            (24 + _i), (28 + _i), (%8 + 2*(_i/2) * (%9 - %8) / 2 + 1), (24 + _i), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_I2F_S32           (16 + _i), (16 + _i), CTRL_ALU(1)
    S_I2F_S32           (24 + _i), (24 + _i), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_FMUL_R            (16 + _i), (16 + _i), (%6 + (_i & 1)), CTRL_ALU(1)
    S_FMUL_R            (24 + _i), (24 + _i), (%7 + (_i & 1)), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    S_FFMA_R            (%4 + _i), (16 + _i), (%10 + (_i / 2)), (%4 + _i), CTRL_ALU(1)
    S_FFMA_R            (%5 + _i), (24 + _i), (%10 + (_i / 2)), (%5 + _i), CTRL_ALU(1)
    %assign _i _i + 1
    %endrep
%endmacro

%macro KQ6_SUBSTEP 1
%if %1 == 0
    S_LDSM_16_M88_4     R0,  R107, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R107, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R109, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R109, 0x400, CTRL_WR(2, 1)
%else
    S_LDSM_16_M88_4     R0,  R108, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R108, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R110, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R110, 0x400, CTRL_WR(2, 1)
%endif
    S_LDS_64            R116, R111, (8*%1 + 0),   CTRL_WR(3, 1)
    S_LDS_64            R118, R111, (8*%1 + 256), CTRL_WR(3, 1)
    S_LDS               R120, R111, 16,       CTRL_WR(3, 1)   ; d of rows g, g+8, g+16, g+24
    S_LDS               R121, R111, 256 + 16, CTRL_WR(3, 1)
    S_LDS               R122, R111, 512 + 16, CTRL_WR(3, 1)
    S_LDS               R123, R111, 768 + 16, CTRL_WR(3, 1)
    S_LDS_64            R48, R112, (0x200*%1 + 0),  CTRL_WR(3, 1)
    S_LDS_64            R50, R112, (0x200*%1 + 32), CTRL_WR(3, 1)
    S_LDS_64            R52, R112, (0x200*%1 + 64), CTRL_WR(3, 1)
    S_LDS_64            R54, R112, (0x200*%1 + 96), CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(28, 1)                    ; bars 2 (LDSM), 3 (LDS), 4 (prefetch address reads)
    KQ6_GROUP R0, R8,  R10, 64, 68, R48, R50, R116, R118, R120, 0, 0
    KQ6_GROUP R0, R12, R14, 72, 76, R52, R54, R116, R118, R120, 0, 0
    S_LDS_64            R116, R111, (8*%1 + 512), CTRL_WR(3, 1)  ; rows g+16, g+24 (after the last reads above)
    S_LDS_64            R118, R111, (8*%1 + 768), CTRL_WR(3, 1)
    KQ6_GROUP R4, R8,  R10, 80, 84, R48, R50, R116, R118, R122, 0, 8
    KQ6_GROUP R4, R12, R14, 88, 92, R52, R54, R116, R118, R122, 0, 0
%endmacro

; Prefetch step s = R113: A = row + 8c + sb*192 + 64n (ql) / + 128 + 32n (qh),
; n = (s >> 1) & 1; P0 = s odd (high nibbles, qh bits 4..7). P2 rows: sc word
; at scales + 4 s and d at scales + nb*16 + 2 sb; P3: sx pair.
%macro KQ6_PREFETCH 0
    S_SHF_R_U32_I       R16, R113, 2, CTRL_ALU(1)           ; sb
    S_LOP3_I            R17, R113, 2, LOP3_AND, CTRL_ALU(1) ; 2n
    S_LOP3_I            R26, R113, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_I            R18, R16, 192, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R26, 0, CTRL_ALU(4)
    S_IMAD_I            R19, R17, 32, R18, CTRL_ALU(1)      ; sb*192 + 64n
    S_IMAD_I            R20, R17, 16, R18, CTRL_ALU(5)      ; sb*192 + 32n
    S_IMAD_WIDE_U32_R   R22, R19, R115, R96, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R24, R20, R115, R96, CTRL_ALU(5)
    S_LDG_E_64          R32, R22, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)   ; RD 4: R16..R31 address temps
    S_LDG_E_64          R34, R22, 32, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_64          R46, R24, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R98,  0, CTRL_WR(0, 1)
%if KQ_TM == 64
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
%endif
    S_IMAD_WIDE_U32_I   R28, R113, 4, R102, CTRL_ALU(1)
    S_MOV_C0            R31, 0x18c, CTRL_ALU(6)             ; K
    S_SHF_R_U32_I       R31, R31, 4, CTRL_ALU(6)            ; nb*16: d plane - scale plane
    S_IMAD_I            R30, R16, 2, R31, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R16, R30, R115, R102, CTRL_ALU(4)
    S_LDG_E             R44, R28, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R45, R16, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R44, R102, 0, CTRL_WR(1, 1), PRED_P3
%endmacro

%macro KQ6_STORE 0
    S_SHF_R_U32_I       R32, R32, 4, CTRL_WAIT(1, 1), PRED_P0
    S_SHF_R_U32_I       R33, R33, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R34, R34, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R35, R35, 4, CTRL_ALU(1), PRED_P0
    S_SHL_I             R46, R46, 4, CTRL_ALU(1), PRED_NP0
    S_SHL_I             R47, R47, 4, CTRL_ALU(5), PRED_NP0
    S_SHF_R_U32_I       R2, R46, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R47, 2, CTRL_ALU(1)
    S_LOP3_I            R0, R46, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1, R47, 0x30303030, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R2, R2, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R3, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R4, R32, 0x0f0f0f0f, R0, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R5, R33, 0x0f0f0f0f, R1, LOP3_AB_OR_C, CTRL_ALU(4)
    S_LOP3_3I           R6, R34, 0x0f0f0f0f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7, R35, 0x0f0f0f0f, R3, LOP3_AB_OR_C, CTRL_ALU(1)
    S_IADD3_I           R4, R4, 0x60606060, RZ, CTRL_ALU(1)
    S_IADD3_I           R5, R5, 0x60606060, RZ, CTRL_ALU(3)
    S_IADD3_I           R6, R6, 0x60606060, RZ, CTRL_ALU(1)
    S_IADD3_I           R7, R7, 0x60606060, RZ, CTRL_ALU(1)
    S_LOP3_I            R4, R4, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R5, R5, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R6, R6, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R8, R104, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_STS_128           R105, 0,      R36, CTRL_RD(5, 1)
%if KQ_TM == 64
    S_STS_128           R105, 0x1000, R40, CTRL_RD(5, 2)
%else
    S_NOP               CTRL_ALU(2)
%endif
    S_STS_64            R104, 0, R4, CTRL_RD(5, 1)
    S_STS_64            R8, 0, R6, CTRL_RD(5, 1)
    S_NOP               CTRL_WAIT(2, 1)
    S_F16_TO_F32_H0     R16, R45, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R20, R44, 0x8880, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R21, R44, 0x9991, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R22, R44, 0xaaa2, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R23, R44, 0xbbb3, RZ, CTRL_ALU(2), PRED_P2
    S_STS               R106, 0,     R44, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x200, R45, CTRL_RD(5, 2), PRED_P3
    S_STS_128           R106, 0, R20, CTRL_RD(5, 1), PRED_P2   ; int32 sc[4] of this step
    S_STS               R106, 16, R16, CTRL_RD(5, 2), PRED_P2  ; d
%endmacro

%macro KQ6_ADVANCE 0
    S_IMAD_WIDE_U32_I   R98,  R115, 64, R98,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R100, R115, 64, R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R102, R124, R115, R102, CTRL_ALU(1), PRED_P3   ; XS: next step
%endmacro

%macro KQ6_FLIP 0
    %assign _r 104
    %rep 9
    S_LOP3_I            _r, _r, KQ_STG, LOP3_XOR, CTRL_ALU(1)
    %assign _r _r + 1
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; Per-tile pointers (bm = R62, bn = R63, k0 = R59) and stage-0 SMEM offsets.
%macro KQ6_TILE_SETUP 0
    S_SHF_R_U32_I       R8, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R9, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R11, R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R11, R11, 4, CTRL_ALU(6)
    S_IMAD_I            R105, R8, 64, R11, CTRL_ALU(6)
    S_IADD3_I           R105, R105, KQ_BOFF, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, R9, 1, CTRL_ALU(6)
    S_LOP3_R            R11, R11, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R12, R9, 1, LOP3_AND, CTRL_ALU(5)
    S_SHL_I             R11, R11, 4, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 8, R11, CTRL_ALU(6)
    S_IMAD_I            R104, R8, 64, R11, CTRL_ALU(2)
    ; A base (static; steps addressed from R113): W + (bm*64 + row_ld) * stride + c * 8
    S_MOV_C0            R96, 0x168, CTRL_ALU(1)
    S_MOV_C0            R97, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R62, KQ_TM, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R96, R11, R5, R96, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R9, 8, R96, CTRL_ALU(2)
    S_MOV_C0            R98, 0x170, CTRL_ALU(1)
    S_MOV_C0            R99, 0x174, CTRL_ALU(1)
    S_IMAD_I            R11, R63, 128, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R98, R11, R4, R98, CTRL_ALU(6)
    S_IMAD_I            R12, R59, 4, R9, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R12, 16, R98, CTRL_ALU(6)
%if KQ_TM == 64
    S_SHL_I             R12, R4, 6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R100, R12, 1, R98, CTRL_ALU(2)
%else
    S_NOP               CTRL_ALU(2)
%endif
    S_BRA               %%sx, PRED_P3, CTRL_ALU(5)
    ; warps 0..3: scale plane of row bm*64 + tid (W + row*stride + nb*192), s_st = 0x3000 + tid*16
    S_MOV_C0            R102, 0x168, CTRL_ALU(1)
    S_MOV_C0            R103, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R62, KQ_TM, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R102, R11, R5, R102, CTRL_ALU(6)
    S_SHF_R_U32_I       R12, R4, 8, CTRL_ALU(6)
    S_IMAD_I            R12, R12, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R102, R12, 1, R102, CTRL_ALU(2)
    S_SHL_I             R106, R0, 5, CTRL_ALU(6)
    S_IADD3_I           R106, R106, KQ_SCOFF, RZ, CTRL_ALU(4)
    S_BRA               %%sx_done, PRED_PT, CTRL_ALU(5)
%%sx:
    S_MOV_C0            R102, 0x198, CTRL_ALU(1)            ; XS
    S_MOV_C0            R103, 0x19c, CTRL_ALU(1)
    S_IADD3_I           R11, R0, -KQ_P3BASE, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R63, 128, R11, CTRL_ALU(1)     ; token
    S_SHL_I             R13, R58, 7, CTRL_ALU(6)            ; T
    S_IMAD_R            R12, R59, R13, R12, CTRL_ALU(6)     ; k0 T + token
    S_IMAD_WIDE_U32_I   R102, R12, 16, R102, CTRL_ALU(2)
    S_SHL_I             R106, R11, 2, CTRL_ALU(6)
    S_IADD3_I           R106, R106, KQ6_SXOFF, RZ, CTRL_ALU(4)
%%sx_done:
    KQ_LDSM_SETUP
    ; R111 = 0x3000 + (warp_m*32 + g)*16, R112 = 0x3400 + (warp_n*32 + 2t)*4
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R111, R15, 32, R17, CTRL_ALU(6)
    S_SHL_I             R111, R111, 5, CTRL_ALU(6)
    S_IADD3_I           R111, R111, KQ_SCOFF, RZ, CTRL_ALU(2)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)
    S_IMAD_I            R112, R16, 32, R18, CTRL_ALU(6)
    S_SHL_I             R112, R112, 2, CTRL_ALU(6)
    S_IADD3_I           R112, R112, KQ6_SXOFF, RZ, CTRL_ALU(6)
%endmacro

; LDSM offsets (stage 0): R14 warp, R15 warp_m, R16 warp_n, R107..R110 (from
; R0 tid, R3 lane), as the 64x128 Q8_0 kernel.
%macro KQ_LDSM_SETUP 0
    S_SHF_R_U32_I       R14, R0, 5, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R14, 2, CTRL_ALU(1)            ; warp_m
    S_LOP3_I            R16, R14, 3, LOP3_AND, CTRL_ALU(6)  ; warp_n
    S_LOP3_I            R17, R3, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R3, 4, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 64, R19, CTRL_ALU(6)
    S_IMAD_I            R107, R15, 0x800, R19, CTRL_ALU(6)
    S_LOP3_I            R108, R107, 0x20, LOP3_XOR, CTRL_ALU(2)
    S_LOP3_I            R17, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R17, R18, 8, R17, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 64, R20, CTRL_ALU(6)
    S_IMAD_I            R109, R16, 0x800, R20, CTRL_ALU(6)
    S_IADD3_I           R109, R109, KQ_BOFF, RZ, CTRL_ALU(6)
    S_LOP3_I            R110, R109, 0x20, LOP3_XOR, CTRL_ALU(2)
%endmacro

; Accumulators -> epilogue SMEM [64 tok][TM rows] f32 (the Q8_0 kernel's
; EMIT_IMMA64x128_EP_STS with the token stride as a parameter).
%macro KQ_EP_STS 0
    S_STS               R48, (0 + 0) * KQ_TM * 4, R64, CTRL_ALU(1)
    S_STS               R48, (0 + 1) * KQ_TM * 4, R65, CTRL_ALU(1)
    S_STS               R49, (0 + 0) * KQ_TM * 4, R66, CTRL_ALU(1)
    S_STS               R49, (0 + 1) * KQ_TM * 4, R67, CTRL_ALU(1)
    S_STS               R48, (8 + 0) * KQ_TM * 4, R68, CTRL_ALU(1)
    S_STS               R48, (8 + 1) * KQ_TM * 4, R69, CTRL_ALU(1)
    S_STS               R49, (8 + 0) * KQ_TM * 4, R70, CTRL_ALU(1)
    S_STS               R49, (8 + 1) * KQ_TM * 4, R71, CTRL_ALU(1)
    S_STS               R48, (16 + 0) * KQ_TM * 4, R72, CTRL_ALU(1)
    S_STS               R48, (16 + 1) * KQ_TM * 4, R73, CTRL_ALU(1)
    S_STS               R49, (16 + 0) * KQ_TM * 4, R74, CTRL_ALU(1)
    S_STS               R49, (16 + 1) * KQ_TM * 4, R75, CTRL_ALU(1)
    S_STS               R48, (24 + 0) * KQ_TM * 4, R76, CTRL_ALU(1)
    S_STS               R48, (24 + 1) * KQ_TM * 4, R77, CTRL_ALU(1)
    S_STS               R49, (24 + 0) * KQ_TM * 4, R78, CTRL_ALU(1)
    S_STS               R49, (24 + 1) * KQ_TM * 4, R79, CTRL_ALU(1)
    S_STS               R50, (0 + 0) * KQ_TM * 4, R80, CTRL_ALU(1)
    S_STS               R50, (0 + 1) * KQ_TM * 4, R81, CTRL_ALU(1)
    S_STS               R51, (0 + 0) * KQ_TM * 4, R82, CTRL_ALU(1)
    S_STS               R51, (0 + 1) * KQ_TM * 4, R83, CTRL_ALU(1)
    S_STS               R50, (8 + 0) * KQ_TM * 4, R84, CTRL_ALU(1)
    S_STS               R50, (8 + 1) * KQ_TM * 4, R85, CTRL_ALU(1)
    S_STS               R51, (8 + 0) * KQ_TM * 4, R86, CTRL_ALU(1)
    S_STS               R51, (8 + 1) * KQ_TM * 4, R87, CTRL_ALU(1)
    S_STS               R50, (16 + 0) * KQ_TM * 4, R88, CTRL_ALU(1)
    S_STS               R50, (16 + 1) * KQ_TM * 4, R89, CTRL_ALU(1)
    S_STS               R51, (16 + 0) * KQ_TM * 4, R90, CTRL_ALU(1)
    S_STS               R51, (16 + 1) * KQ_TM * 4, R91, CTRL_ALU(1)
    S_STS               R50, (24 + 0) * KQ_TM * 4, R92, CTRL_ALU(1)
    S_STS               R50, (24 + 1) * KQ_TM * 4, R93, CTRL_ALU(1)
    S_STS               R51, (24 + 0) * KQ_TM * 4, R94, CTRL_ALU(1)
    S_STS               R51, (24 + 1) * KQ_TM * 4, R95, CTRL_ALU(6)
%endmacro

; The 64x128 Q8_0 GEMM's EMIT_IMMA64x128_EP_BLAST without the early loop exit:
; rows >= batch_B are skipped by predicate, so the warps stay converged for the
; next tile's LDSM / IMMA (a divergent exit there broke stream-K with B < 128).
; Ends with the stores' and loads' register reads done.
%macro KQ_BLAST 2
    S_SHF_R_U32_I       R20, R0, KQ_BSH, CTRL_ALU(1)       ; b_loc = 0..15
    S_MOV_I             R25, 0, CTRL_ALU(6)                 ; iter = 0..3
.%1_lp:
    S_IADD3_R           R26, R22, R20, RZ, CTRL_ALU(6)      ; b_glob = b_half_base + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)  ; b_glob < batch_B
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)            ; sw = ((b_loc>>1)&3)*8
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6); m_swiz
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, KQ_TM * 4, R23, CTRL_ALU(6) ; s_off
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)  ; wait prev STG rd_bar 2
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; b_glob * M
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[b_glob, m_glob]
    S_BRA               .%1_st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R36, R28, 0, CTRL_WR(1, 4), PRED_P0
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R32, R32, R36, CTRL_ALU(1)
    S_FADD_R            R33, R33, R37, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(1)
    S_FADD_R            R35, R35, R39, CTRL_ALU(6)
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4), PRED_P0
    S_BRA               .%1_nx, PRED_PT, CTRL_ALU(5)
.%1_st:
    S_STG_E_128         R28, 0, R32, CTRL_RD_WAIT(2, 1, 4), PRED_P0
.%1_nx:
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 4, CTRL_YLD(13)
    S_BRA               .%1_lp, PRED_P1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(7, 1)
%endmacro

; Epilogue of one tile (bm = R62, bn = R63). P1: the tile is complete -> Y
; (+ Y if add_res); else its partial sums -> FX[ctaid.x] as [128 tok][64] f32.
%macro KQ_EPI 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 4)
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(9, 6)          ; warp (0..7)
    S_SHF_R_U32_I       R5, R4, 2, CTRL_ALU(1)              ; warp_m (0..1)
    S_LOP3_I            R6, R4, 3, LOP3_AND, CTRL_ALU(1)    ; warp_n (0..3)
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t (0..3)
    S_ISETP_U32_I       CMP_LT, P4, R6, 2, CTRL_ALU(1)      ; P4 = (warp_n < 2) (pass 0)
    S_LOP3_I            R6, R6, 1, LOP3_AND, CTRL_ALU(6)    ; sub_wn
    S_IMAD_I            R9,  R5, 32, R7, CTRL_ALU(1)
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)
    S_IMAD_I            R10, R6, 32, R10, CTRL_ALU(1)
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)
    S_IMAD_I            R48, R10, KQ_TM * 4, R9, CTRL_ALU(6)
    S_LOP3_I            R49, R48, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R50, R48, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R48, 96, LOP3_XOR, CTRL_ALU(2)
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)             ; add_res
    S_LOP3_I            R19, R0, KQ_TM / 4 - 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0, 4 .. TM - 4)
    S_BRA               %%part, PRED_NP1, CTRL_ALU(5)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; Y row stride
    S_MOV_R             R18, R56, CTRL_ALU(1)               ; batch_B
    S_IMAD_I            R21, R62, KQ_TM, R19, CTRL_ALU(1)   ; m_glob
    S_SHL_I             R22, R63, 7, CTRL_ALU(1)            ; b_base
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(6)
    S_BRA               %%go, PRED_PT, CTRL_ALU(5)
%%part:
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(1)             ; FX
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)
    S_MOV_I             R16, KQ_TM, CTRL_ALU(1)
    S_MOV_I             R18, 128, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P5, R0, 0, CTRL_ALU(4)      ; false: no residual into FX
    S_IMAD_WIDE_U32_I   R12, R1, KQ_TM * 512, R12, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R12, R19, 4, R12, CTRL_ALU(6)
%%go:
    S_BRA               %%p0_sync, PRED_NP4, CTRL_ALU(5)
    KQ_EP_STS
%%p0_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    KQ_BLAST            %1_p0, 0
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R22, R22, 64, RZ, CTRL_ALU(4)
    S_BRA               %%p1_sync, PRED_P4, CTRL_ALU(5)
    KQ_EP_STS
%%p1_sync:
    S_BAR_SYNC          CTRL_ALU(6)
    KQ_BLAST            %1_p1, 64
%endmacro

; Stream-K schedule (n = c0[0x1a0] CTAs): the whole waves first, one tile per
; CTA at a time (tiles c, c + n, ...: every CTA starts at k = 0 together, so
; the activations and weights of a k-window are shared in L2), then the
; remaining R = T mod n tiles split evenly over all n CTAs (CTA c takes units
; [fn S + c R S / n, fn S + (c+1) R S / n), S = K/64, fn = T - R).
; In: R10 = the tile just finished (signed; c - n at the start), R1 = ctaid.x,
; R7 = n, R57 = S, R58 = token tiles. Out: R60, R61 = next unit range, or EXIT.
; Temps R8, R9, R11..R15, P0, P1.
%macro KQ_NEXT_RANGE 0
    S_MOV_C0            R8, 0x1a4, CTRL_ALU(6)              ; tiles_m
    S_IMAD_R            R9, R8, R58, RZ, CTRL_ALU(6)        ; T
    KQ_DIVU             R13, R14, R9, R7, R12               ; R14 = T mod n
    S_ISUB_R            R15, R9, R14, CTRL_ALU(6)           ; fn = T - R
    S_ISETP_S32_R       CMP_GE, P0, R10, R15, CTRL_YLD(13)  ; finished a split tile: done
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R10, R10, R7, RZ, CTRL_ALU(6)       ; next whole tile
    S_ISETP_S32_R       CMP_GE, P0, R10, R15, CTRL_YLD(13)
    S_BRA               %%split, PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R60, R10, R57, RZ, CTRL_ALU(6)
    S_IADD3_R           R61, R60, R57, RZ, CTRL_ALU(6)
    S_BRA               %%out, PRED_PT, CTRL_ALU(5)
%%split:
    S_IMAD_R            R9, R14, R57, RZ, CTRL_ALU(6)       ; W' = R S
    S_IMAD_R            R11, R1, R9, RZ, CTRL_ALU(6)
    KQ_DIVU             R60, R13, R11, R7, R12
    S_IADD3_R           R11, R11, R9, RZ, CTRL_ALU(6)
    KQ_DIVU             R61, R13, R11, R7, R12
    S_IMAD_R            R13, R15, R57, RZ, CTRL_ALU(6)      ; fn S
    S_IADD3_R           R60, R60, R13, RZ, CTRL_ALU(6)
    S_IADD3_R           R61, R61, R13, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R60, R61, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
%%out:
%endmacro

; The GEMM: %1 = 4 (Q4_K) or 6 (Q6_K) picks the compute (sub-steps, minimum
; term); %2 names the A-tile loader: the macros %2_TILE_SETUP, _PREFETCH,
; _STORE, _ADVANCE, _FLIP (KQ4 / KQ6: device rows as gguf_loader packs them;
; KQ4G / KQ5G / KQ6G in kernels_kq_gguf_sm86.inc: raw GGUF blocks).
%macro EMIT_KQ_GEMM 2
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)              ; K
    S_MOV_C0            R5, 0x190, CTRL_ALU(1)              ; W row stride
    S_MOV_C0            R7, 0x1a0, CTRL_ALU(1)              ; n_ctas
    S_MOV_I             R115, 1, CTRL_ALU(1)
%if %1 == 4
    S_MOV_I             R116, 0x4b400000, CTRL_ALU(1)       ; IMMA C: magic quad R116..R119
    S_MOV_I             R117, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R118, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R119, 0x4b400000, CTRL_ALU(1)
%else
    S_MOV_I             R120, 0x4b400000, CTRL_ALU(1)       ; IMMA C: magic quad R120..R123
    S_MOV_I             R121, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R122, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R123, 0x4b400000, CTRL_ALU(1)
%endif
    S_LDG_E             R56, R12, 16, CTRL_WR(4, 1)         ; batch_B
    S_SHF_R_U32_I       R57, R4, 6, CTRL_ALU(1)             ; K/64 steps per tile
    S_SHF_R_U32_I       R6,  R4, 5, CTRL_ALU(1)             ; 32-blocks per token
%if KQ_TM == 64
    S_ISETP_U32_I       CMP_LT, P2, R0, 64,  CTRL_WAIT(7, 1) ; warps 0..1: row scales
    S_ISETP_U32_I       CMP_GE, P3, R0, 128, CTRL_ALU(1)     ; warps 4..7: sx (+ ss)
%else
    S_IADD3_I           R8, R0, -256, RZ, CTRL_WAIT(7, 1)
    S_ISETP_U32_I       CMP_LT, P2, R0, 128, CTRL_ALU(5)     ; warps 0..3: row scales
    S_ISETP_U32_I       CMP_LT, P3, R8, 128, CTRL_ALU(1)     ; warps 8..11: sx (+ ss)
%endif
    S_IADD3_I           R58, R56, 127, RZ, CTRL_WAIT(16, 6)
    S_SHF_R_U32_I       R58, R58, 7, CTRL_ALU(1)            ; token tiles
    S_ISETP_U32_I       CMP_NE, P4, R7, 0, CTRL_YLD(13)
    S_BRA               %%sk, PRED_P4, CTRL_ALU(5)
    ; one tile per CTA: tile = ctaid.y * tiles_n + ctaid.x
    S_IMAD_R            R60, R2, R58, R1, CTRL_ALU(6)
    S_IMAD_R            R60, R60, R57, RZ, CTRL_ALU(6)
    S_IADD3_R           R61, R60, R57, RZ, CTRL_ALU(6)
    S_BRA               %%tile_lp, PRED_PT, CTRL_ALU(5)
%%sk:
    S_ISUB_R            R10, R1, R7, CTRL_ALU(6)            ; "finished" tile c - n
    KQ_NEXT_RANGE

%%tile_lp:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R5, 0x190, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R4, 5, CTRL_ALU(4)
%if %1 == 4
    S_SHL_I             R35, R58, 11, CTRL_ALU(1)           ; XS bytes per step: T * 16
%else
    S_SHL_I             R124, R58, 11, CTRL_ALU(1)
%endif
    ; whole-tile grid: bm = ctaid.y, bn = ctaid.x, steps 0 .. K/64
    S_MOV_C0            R7, 0x1a0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_YLD(13)
    S_BRA               %%t_sk, PRED_P0, CTRL_ALU(5)
    S_S2R               R62, SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R63, SR_CTAID_X, CTRL_WR(2, 1)
    S_MOV_I             R59, 0, CTRL_ALU(1)
    S_MOV_I             R113, 0, CTRL_ALU(1)
    S_MOV_R             R114, R57, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(6, 6)
    S_BRA               %%t_go, PRED_PT, CTRL_ALU(5)
%%t_sk:
    ; t = s / steps, k0 = s mod steps, end = min(steps, k0 + s_end - s)
    KQ_DIVU             R11, R59, R60, R57, R12
    S_ISUB_R            R12, R61, R60, CTRL_ALU(6)
    S_IADD3_R           R12, R12, R59, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R12, R57, CTRL_YLD(13)
    S_SEL_R             R114, R12, R57, P1, CTRL_ALU(1)
    S_MOV_R             R113, R59, CTRL_ALU(1)
    KQ_DIVU             R62, R63, R11, R58, R12             ; bm, bn
%%t_go:
    %assign _a 64
    %rep 32
        S_MOV_I         _a, F32_ZERO, CTRL_ALU(1)
        %assign _a (_a + 1)
    %endrep
    S_NOP               CTRL_WAIT(9, 4)                     ; tid, lane
    %{2}_TILE_SETUP

    %{2}_PREFETCH
    %{2}_STORE
    %{2}_ADVANCE
    S_LOP3_I            R104, R104, KQ_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R105, R105, KQ_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R106, R106, KQ_STG, LOP3_XOR, CTRL_ALU(1)
%if %1 == 4
    S_LOP3_I            R125, R125, KQ_STG, LOP3_XOR, CTRL_ALU(1)
%endif
    S_NOP               CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

%%k_lp:
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R113, R114, CTRL_YLD(13)
    S_BRA               %%no_pf, PRED_NP4, CTRL_ALU(5)
    %{2}_PREFETCH
%%no_pf:
    KQ%1_SUBSTEP 0
    KQ%1_SUBSTEP 1
%if %1 == 4
    KQ4_MIN_TF32
%endif
    S_BRA               %%k_done, PRED_NP4, CTRL_ALU(5)
    %{2}_STORE
    %{2}_ADVANCE
    %{2}_FLIP
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %%k_lp, PRED_PT, CTRL_ALU(5)

%%k_done:
    S_NOP               CTRL_ALU(8)                         ; last tensor results land
    S_NOP               CTRL_ALU(8)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P1, R114, R57, CTRL_YLD(13) ; tile complete
    KQ_EPI              kq%1ep
    S_ISUB_R            R12, R114, R59, CTRL_ALU(6)
    S_IADD3_R           R60, R60, R12, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R60, R61, CTRL_YLD(13)
    S_BRA               %%more, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R7, 0x1a0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R7, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)                ; whole-tile grid: one tile
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 2)       ; (2: the scoreboard is set before the wait)
    S_IMAD_R            R10, R62, R58, R63, CTRL_WAIT(2, 6) ; the tile just finished
    KQ_NEXT_RANGE
%%more:
    S_BAR_SYNC          CTRL_ALU(6)                         ; epilogue SMEM reads done
    S_BRA               %%tile_lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

%define KQ_TM 64
%define KQ_BSH 4
%define KQ_STG 0x4000
%define KQ_BOFF 0x1000
%define KQ_SCOFF 0x3000
%define KQ_SXOFF 0x3400
%define KQ_SSOFF 0x3800
%define KQ_P3BASE 128
%define KQ6_SXOFF 0x3800
align 256
k_gemm_kq4_imma_64x128:
    EMIT_KQ_GEMM 4, KQ4
align 256
k_gemm_kq6_imma_64x128:
    EMIT_KQ_GEMM 6, KQ6

; ---------------------------------------------------------------------------
; k_kq_fixup: after a stream-K GEMM. CTA c that finished tile t, which earlier
; CTAs started, adds their partials FX[b] (b = c-1, c-2, ...) to Y[t].
; ---------------------------------------------------------------------------
; k_kq_fixup / k_kq_fixup128 (tile TM x 128; block 4 * TM threads)
%macro EMIT_KQ_FIXUP 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)              ; n_ctas
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)             ; state
    S_MOV_C0            R13, 0x174, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R7, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LDG_E             R30, R12, 16, CTRL_WR(4, 1)         ; batch_B
    S_MOV_C0            R4, 0x17c, CTRL_ALU(1)              ; steps per tile
    S_MOV_C0            R8, 0x180, CTRL_ALU(4)              ; tiles_m
    S_IADD3_I           R31, R30, 127, RZ, CTRL_WAIT(16, 6)
    S_SHF_R_U32_I       R31, R31, 7, CTRL_ALU(6)            ; tiles_n
    S_IMAD_R            R9, R8, R31, RZ, CTRL_ALU(6)        ; T
    KQ_DIVU             R13, R5, R9, R7, R12                ; R5 = R = T mod n
    S_ISUB_R            R6, R9, R5, CTRL_ALU(6)             ; fn = T - R: whole tiles
    S_IMAD_R            R9, R5, R4, RZ, CTRL_ALU(6)         ; W' = R S (split units)
    S_IMAD_R            R10, R1, R9, RZ, CTRL_WAIT(2, 6)
    KQ_DIVU             R20, R11, R10, R7, R12              ; s0
    S_IADD3_R           R10, R10, R9, RZ, CTRL_ALU(6)
    KQ_DIVU             R21, R11, R10, R7, R12              ; s1
    KQ_DIVU             R22, R23, R20, R4, R12              ; t, s0 mod steps
    S_ISETP_U32_I       CMP_EQ, P0, R23, 0, CTRL_YLD(13)    ; c started its first tile
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R24, R20, R23, CTRL_ALU(6)          ; tile start
    S_IADD3_R           R25, R24, R4, RZ, CTRL_ALU(6)       ; tile end
    S_ISETP_U32_R       CMP_GT, P0, R25, R21, CTRL_YLD(13)  ; c did not finish it
    S_EXIT              PRED_P0, CTRL_ALU(5)
    ; b_min: the CTA that started the tile (largest b with b W / n <= start)
    S_IADD3_I           R26, R1, -1, RZ, CTRL_ALU(6)        ; b
%%fx_bmin:
    S_IMAD_R            R10, R26, R9, RZ, CTRL_ALU(6)
    KQ_DIVU             R27, R11, R10, R7, R12              ; s0 of b
    S_ISETP_U32_R       CMP_GT, P0, R27, R24, CTRL_YLD(13)
    S_IADD3_I           R26, R26, -1, RZ, CTRL_ALU(1), PRED_P0
    S_BRA               %%fx_bmin, PRED_P0, CTRL_ALU(5)
    ; bm, bn of the tile (fn + its index among the split tiles)
    S_IADD3_R           R22, R22, R6, RZ, CTRL_ALU(6)
    KQ_DIVU             R28, R29, R22, R31, R12
    ; thread -> 16 rows x 16 float4 per pass, 8 passes of 16 tokens
    S_SHF_R_U32_I       R14, R0, KQ_BSH, CTRL_WAIT(1, 1)    ; row (0..15)
    S_LOP3_I            R15, R0, KQ_TM / 4 - 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R15, R15, 2, CTRL_ALU(6)            ; col (0 .. TM - 4)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)             ; ldY
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R32, 0x168, CTRL_ALU(1)
    S_MOV_C0            R33, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R17, R28, KQ_TM, R15, CTRL_ALU(1)   ; m
    S_SHL_I             R18, R29, 7, CTRL_ALU(4)            ; b_base
    S_IMAD_WIDE_U32_I   R2, R17, 4, R2, CTRL_ALU(6)         ; &Y[0, m]
    S_IMAD_I            R19, R14, KQ_TM, R15, CTRL_ALU(6)   ; row*TM + col in a partial
    S_IMAD_WIDE_U32_I   R32, R19, 4, R32, CTRL_ALU(6)       ; &FX[0][row][col]
    S_MOV_I             R34, 0, CTRL_ALU(6)                 ; pass
%%fx_pass:
    S_IMAD_I            R35, R34, 16, R14, CTRL_ALU(6)      ; row in tile
    S_IADD3_R           R36, R18, R35, RZ, CTRL_ALU(6)      ; token
    S_ISETP_U32_R       CMP_GE, P1, R36, R30, CTRL_YLD(13)
    S_BRA               %%fx_done, PRED_P1, CTRL_ALU(5)
    S_IMAD_R            R37, R36, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R37, 4, R2, CTRL_ALU(6)
    S_LDG_E_128         R40, R38, 0, CTRL_WR(0, 1)
    S_IADD3_I           R27, R1, -1, RZ, CTRL_ALU(6)        ; b = c - 1
%%fx_add:
    S_SHL_I             R10, R27, KQ_FXSH, CTRL_ALU(6)      ; b * 128 * TM floats
    S_IMAD_I            R10, R34, 16 * KQ_TM, R10, CTRL_ALU(6) ; + pass * 16 rows * TM
    S_IMAD_WIDE_U32_I   R44, R10, 4, R32, CTRL_ALU(6)
    S_LDG_E_128         R48, R44, 0, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R40, R40, R48, CTRL_ALU(1)
    S_FADD_R            R41, R41, R49, CTRL_ALU(1)
    S_FADD_R            R42, R42, R50, CTRL_ALU(1)
    S_FADD_R            R43, R43, R51, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P0, R27, R26, CTRL_YLD(13)  ; b > b_min: next b
    S_IADD3_I           R27, R27, -1, RZ, CTRL_ALU(6), PRED_P0
    S_BRA               %%fx_add, PRED_P0, CTRL_ALU(5)
    S_STG_E_128         R38, 0, R40, CTRL_RD(2, 4)
    S_IADD3_I           R34, R34, 1, RZ, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_LT, P1, R34, 8, CTRL_YLD(13)
    S_BRA               %%fx_pass, PRED_P1, CTRL_ALU(5)
%%fx_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro
align 256
k_kq_fixup:
%define KQ_TM 64
%define KQ_BSH 4
%define KQ_FXSH 13
    EMIT_KQ_FIXUP
    S_END_KERNEL
    S_PAD_256

