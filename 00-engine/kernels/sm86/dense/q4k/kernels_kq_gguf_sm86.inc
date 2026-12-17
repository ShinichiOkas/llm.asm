; ============================================================================
; kernels_kq_gguf_sm86.inc - A-tile loaders for the K-quant IMMA prefill GEMMs
; (kernels_kq_imma_sm86.inc) that read the raw GGUF blocks, as an engine keeps
; them when it does not repack rows (the qwen35 engine): no weight copies.
; The compute, epilogue, stream-K and fixup parts are the core's, unchanged;
; EMIT_KQ_GEMM takes these loaders by name (KQ4G, KQ5G, KQ6G). Include after
; kernels_kq_imma_sm86.inc. Activation scales: the prep kernel's step-major
; XS (c0[0x198]), as the core's own loaders.
;
;   k_gemm_kq4g_imma_64x128   Q4_K block_q4_K (144 B: f16 d, f16 dmin,
;                             scales[12], qs[128]); W 16-byte aligned
;   k_gemm_kq5g_imma_64x128   Q5_K block_q5_K (176 B: f16 d, f16 dmin,
;                             scales[12], qh[32], qs[128]); W 16-byte aligned
;   k_gemm_kq6g_imma_64x128   Q6_K block_q6_K (210 B: ql[128], qh[64],
;                             int8 scales[16], f16 d); W 2-byte aligned
; cbuf as k_gemm_kq4/kq6_imma_64x128; [0x190] = the GGUF row bytes
; (K/256 * 144, 176 or 210). Shapes: M % 64 == 0, K % 256 == 0.
;
; As llama.cpp's load_tiles_q4_K / load_tiles_q5_K / load_tiles_q6_K (mmq.cuh):
; Q4_K: thread (row r = tid/4, c = tid%4) loads 8 nibble bytes at
;   block(r, s/4) + 16 + 32 (s%4) + 8c per 64-deep step s; the rows' header
;   threads (tid < 64) load the 16-byte block head and unpack the two 6-bit
;   (scale, min) pairs of sub-blocks 2(s%4), 2(s%4)+1 in kernel
;   (unpack_scales_q45_K), into the {d, dmin, sc, sc, m, m} group the core's
;   Q4_K store takes.
; Q5_K: as Q4_K (same head, same scale unpack, same compute: class 4), with
;   the nibbles at block + 48 + 32 (s%4) + 8c and the fifth bits from qh at
;   block + 16 + 8c (bit 2 (s%4) for the low nibbles' sub-block, bit
;   2 (s%4) + 1 for the high nibbles'): q = nibble | bit << 4, 0..31.
; Q6_K: blocks are 2-byte aligned (210 B). Every 8-byte piece a thread takes
;   (ql at 64n + 8c and 64n + 32 + 8c, qh at 128 + 32n + 8c) sits at the same
;   offset mod 4 as its block, so each is read as aligned 32-bit words from
;   (address & ~3) and shifted by 16 bits when the block is 2 mod 4 (as
;   get_int_b2 does with 16-bit loads). The prefetch holds two words per
;   piece; the third (only for 2 mod 4 blocks) and the f16 d are re-read at
;   store time, from L1 (the same sectors the quad's prefetch fetched).
;   The 4 int8 scales of step s: block + 192 + 4 (s%4), also 2-byte aligned.
; ============================================================================

global k_gemm_kq4g_imma_64x128, k_gemm_kq5g_imma_64x128, k_gemm_kq6g_imma_64x128

; ---------------------------------------------------------------------------
; Q4_K / Q5_K, GGUF blocks (compute class 4)
; ---------------------------------------------------------------------------
; The core's KQ4_TILE_SETUP with the A pointers of the block layout:
; R96 = W + (bm*64 + row_ld) * stride + 8c (static; steps addressed from R113);
; warps 0..1 (P2): R102 = W + (bm*64 + tid) * stride (static block row);
; warps 4..7 (P3): XS as the core. R125 (ss store) as the core (Q4_K only).
%macro KQKG_TILE_SETUP 0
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
    ; A: W + (bm*64 + row_ld) * stride + 8c
    S_MOV_C0            R96, 0x168, CTRL_ALU(1)
    S_MOV_C0            R97, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R62, KQ_TM, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R96, R11, R5, R96, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R9, 8, R96, CTRL_ALU(2)
    ; B0 = Xq8 + (bn*128 + row_ld) * K + c*16 + k0*64, B1 = B0 + 64 K
    S_MOV_C0            R98, 0x170, CTRL_ALU(1)
    S_MOV_C0            R99, 0x174, CTRL_ALU(1)
    S_IMAD_I            R11, R63, 128, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R98, R11, R4, R98, CTRL_ALU(6)
    S_IMAD_I            R12, R59, 4, R9, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R12, 16, R98, CTRL_ALU(6)
    S_SHL_I             R12, R4, 6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R100, R12, 1, R98, CTRL_ALU(2)
    S_BRA               %%sx, PRED_P3, CTRL_ALU(5)
    ; warps 0..3: block row bm*64 + tid (P2 loads), s_st = 0x3000 + tid*16
    S_MOV_C0            R102, 0x168, CTRL_ALU(1)
    S_MOV_C0            R103, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R62, KQ_TM, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R102, R11, R5, R102, CTRL_ALU(2)
    S_SHL_I             R106, R0, 4, CTRL_ALU(6)
    S_IADD3_I           R106, R106, KQ_SCOFF, RZ, CTRL_ALU(4)
    S_BRA               %%sx_done, PRED_PT, CTRL_ALU(5)
%%sx:
    ; warps 4..7: t_b = tid - 128; &XS[k0][bn*128 + t_b]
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

%macro KQ4G_TILE_SETUP 0
    KQKG_TILE_SETUP
%endmacro
%macro KQ5G_TILE_SETUP 0
    KQKG_TILE_SETUP
%endmacro

; Unpack the two (scale, min) pairs of step s = R113 from the block head (P2:
; R45..R47 = scales[0..11]) into R45 = {sc_lo, sc_hi, m_lo, m_hi}:
;   s%4 < 2: sc = S0 & 0x3f.., m = S1 & 0x3f..
;   s%4 >= 2: sc = (S2 & 0x0f..) | ((S0 >> 2) & 0x30..), m = ((S2 >> 4) & 0x0f..) | ((S1 >> 2) & 0x30..)
; and bytes 2 (s%2), 2 (s%2) + 1 of each. Waits for bar 1 (head / XS). Temps
; R9..R15, P0, P1.
%macro KQKG_UNPACK_SCALES 0
    S_LOP3_I            R10, R113, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R113, 2, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R10, 0, CTRL_ALU(1)     ; pair in bytes 2, 3
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_ALU(1)     ; sub-blocks 4..7
    S_NOP               CTRL_WAIT(2, 1)                     ; bar 1: block head (P2) / XS (P3)
    S_SHF_R_U32_I       R12, R45, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R13, R46, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R14, R47, 4, CTRL_ALU(1)
    S_LOP3_I            R15, R45, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1)  ; sc0..3
    S_LOP3_I            R9,  R46, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(2)  ; m0..3
    S_LOP3_I            R12, R12, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x30303030, LOP3_AND, CTRL_ALU(5)
    S_LOP3_3I           R12, R47, 0x0f0f0f0f, R12, LOP3_AB_OR_C, CTRL_ALU(1)  ; sc4..7
    S_LOP3_3I           R13, R14, 0x0f0f0f0f, R13, LOP3_AB_OR_C, CTRL_ALU(5)  ; m4..7
    S_MOV_R             R15, R12, CTRL_ALU(1), PRED_P0
    S_MOV_R             R9,  R13, CTRL_ALU(6), PRED_P0
    S_PRMT_I            R10, R15, 0x5410, R9, CTRL_ALU(1), PRED_NP1
    S_PRMT_I            R10, R15, 0x7632, R9, CTRL_ALU(6), PRED_P1
    S_MOV_R             R45, R10, CTRL_ALU(6), PRED_P2
%endmacro

; Q4_K prefetch, step s = R113: nibbles (R32:R33) at R96 + (s/4)*144 + 16 + 32 (s%4);
; P2: block head (R44..R47) at R102 + (s/4)*144; P3: XS {sx, sx, ss, ss} (R44..R47).
%macro KQ4G_PREFETCH 0
    S_SHF_R_U32_I       R18, R113, 2, CTRL_ALU(1)           ; sb
    S_LOP3_I            R19, R113, 3, LOP3_AND, CTRL_ALU(5) ; j
    S_IMAD_I            R20, R18, 144, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 32, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R20, 1, R102, CTRL_ALU(5)      ; block head (P2)
    S_IMAD_WIDE_U32_I   R22, R21, 1, R96, CTRL_ALU(6)
    S_LDG_E_64          R32, R22, 16, CTRL_WR_RD_WAIT(0, 4, 0, 1)   ; RD 4: R16..R31 address temps
    S_LDG_E_128         R36, R98,  0, CTRL_WR(0, 1)
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R44, R24, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_128         R44, R102, 0, CTRL_WR(1, 1), PRED_P3   ; {sx, sx, ss, ss} of this token and step
%endmacro

%macro KQ4G_STORE 0
    KQKG_UNPACK_SCALES
    KQ4_STORE
%endmacro

; B +64 B, P3: XS of the next step (T*16 bytes on); A and the head from s.
%macro KQ4G_ADVANCE 0
    S_IMAD_WIDE_U32_I   R98,  R115, 64, R98,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R100, R115, 64, R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R102, R35, R115, R102, CTRL_ALU(1), PRED_P3
%endmacro

%macro KQ4G_FLIP 0
    KQ4_FLIP
%endmacro

; Q5_K prefetch, step s = R113: nibbles (R32:R33) at R96 + (s/4)*176 + 48 + 32 (s%4),
; their fifth bits qh[8c..8c+7] (R35, R125) at R96 + (s/4)*176 + 16;
; P2: block head (R44..R47) at R102 + (s/4)*176; P3: XS (R44..R47).
; R35 and R125 (the core's XS stride and ss store address for Q4_K) are not
; kept across steps by this loader: KQ5G_ADVANCE and KQ5G_STORE derive them.
%macro KQ5G_PREFETCH 0
    S_SHF_R_U32_I       R18, R113, 2, CTRL_ALU(1)           ; sb
    S_LOP3_I            R19, R113, 3, LOP3_AND, CTRL_ALU(5) ; j
    S_IMAD_I            R20, R18, 176, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 32, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R20, 1, R102, CTRL_ALU(1)      ; block head (P2)
    S_IMAD_WIDE_U32_I   R26, R20, 1, R96, CTRL_ALU(4)       ; block + 8c (qh)
    S_IMAD_WIDE_U32_I   R22, R21, 1, R96, CTRL_ALU(6)       ; block + 32 j + 8c (qs)
    S_LDG_E_64          R32, R22, 48, CTRL_WR_RD_WAIT(0, 4, 0, 1)   ; RD 4: R16..R31 address temps
    S_LDG_E             R35, R26, 16, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R125, R26, 20, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R98,  0, CTRL_WR(0, 1)
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R44, R24, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_128         R44, R102, 0, CTRL_WR(1, 1), PRED_P3
%endmacro

; The core's KQ4_STORE with the fifth bits: low = (qs & 0x0f..) | (qh >> 2j & 1) << 4,
; high = (qs >> 4 & 0x0f..) | (qh >> (2j+1) & 1) << 4; ss store address from
; R106 (sx store: ((tid-128)*4 + 0x3400) ^ stage -> ((tid-128)*8 + 0x3800) ^ stage).
%macro KQ5G_STORE 0
    KQKG_UNPACK_SCALES                                      ; also P0 = j >= 2, P1 = j odd
    S_NOP               CTRL_WAIT(1, 1)                     ; bar 0: qs, qh, B
    S_SHF_R_U32_I       R35, R35, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R125, R125, 4, CTRL_ALU(1), PRED_P0
    S_LOP3_I            R4, R32, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R33, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R6, R32, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R7, R33, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R35, 2, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       R125, R125, 2, CTRL_ALU(1), PRED_P1
    S_LOP3_I            R12, R106, 0x3ff, LOP3_AND, CTRL_ALU(1), PRED_P3
    S_LOP3_I            R13, R106, KQ_STG, LOP3_AND, CTRL_ALU(1), PRED_P3
    S_LOP3_I            R14, R104, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R6, R6, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R0, R35, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1, R125, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R2, R35, 0x02020202, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R125, 0x02020202, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R13, R13, KQ_SSOFF, RZ, CTRL_ALU(1), PRED_P3
    S_STS_128           R105, 0,      R36, CTRL_RD(5, 1)
    S_IMAD_I            R0, R0, 16, R4, CTRL_ALU(1)
    S_IMAD_I            R1, R1, 16, R5, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 8, R6, CTRL_ALU(1)
    S_IMAD_I            R3, R3, 8, R7, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 2, R13, CTRL_ALU(1), PRED_P3      ; ss store
    S_STS_128           R105, 0x1000, R40, CTRL_RD(5, 1)
    S_STS_64            R104, 0, R0, CTRL_RD(5, 2)
    S_STS_64            R14, 0, R2, CTRL_RD(5, 1)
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
    S_STS_64            R12, 0,      R46, CTRL_RD(5, 1), PRED_P3
    S_FMUL_R            R8, R8, R6, CTRL_ALU(1), PRED_P2    ; sw0
    S_FMUL_R            R9, R9, R6, CTRL_ALU(1), PRED_P2    ; sw1
    S_FMUL_R            R10, R10, R7, CTRL_ALU(1), PRED_P2  ; -mw0
    S_FMUL_R            R11, R11, R7, CTRL_ALU(5), PRED_P2  ; -mw1
    S_STS_128           R106, 0, R8, CTRL_RD(5, 2), PRED_P2
%endmacro

; B +64 B, P3: XS of the next step (T*16 bytes on; R35 holds qh here). R15:
; no pending store reads it.
%macro KQ5G_ADVANCE 0
    S_IMAD_WIDE_U32_I   R98,  R115, 64, R98,  CTRL_WAIT(32, 1)
    S_SHL_I             R15, R58, 11, CTRL_ALU(1)           ; XS bytes per step: T * 16
    S_IMAD_WIDE_U32_I   R100, R115, 64, R100, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R102, R15, R115, R102, CTRL_ALU(1), PRED_P3
%endmacro

; KQ4_FLIP without R125 (qh here; the ss store address comes from R106).
%macro KQ5G_FLIP 0
    %assign _r 104
    %rep 9
    S_LOP3_I            _r, _r, KQ_STG, LOP3_XOR, CTRL_ALU(1)
    %assign _r _r + 1
    %endrep
    S_LOP3_I            R34, R34, KQ_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R124, R124, KQ_STG, LOP3_XOR, CTRL_ALU(6)
%endmacro

; ---------------------------------------------------------------------------
; Q6_K, GGUF blocks
; ---------------------------------------------------------------------------
; The core's KQ6_TILE_SETUP: R96 = W + (bm*64 + row_ld) * stride + 8c (static);
; warps 0..1 (P2): R102 = W + (bm*64 + tid) * stride (static block row),
; s_st = 0x3000 + tid*32 ({int32 sc[4], f32 d, pad}); P3: XS as the core.
%macro KQ6G_TILE_SETUP 0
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
    S_SHL_I             R12, R4, 6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R100, R12, 1, R98, CTRL_ALU(2)
    S_BRA               %%sx, PRED_P3, CTRL_ALU(5)
    ; warps 0..3: block row bm*64 + tid, s_st = 0x3000 + tid*32
    S_MOV_C0            R102, 0x168, CTRL_ALU(1)
    S_MOV_C0            R103, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R62, KQ_TM, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R102, R11, R5, R102, CTRL_ALU(2)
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
    ; R111 = 0x3000 + (warp_m*32 + g)*32, R112 = 0x3800 + (warp_n*32 + 2t)*4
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

; Prefetch step s = R113, sb = s/4, n = (s/2)%2, P0 = s odd (high nibbles):
;   ql words (R32, R33), (R34, R35) at (R96 + sb*210 + 64n) & ~3 + {0, 4}, {32, 36}
;   qh words (R46, R47) at (R96 + sb*210 + 128 + 32n) & ~3 + {0, 4}
;   P1: the block is 2 mod 4 (the pieces need their third word and a 16-bit shift)
;   P2: scale words (R44, R45) at (R102 + sb*210 + 192 + 4 (s%4)) & ~3 + {0, 4},
;       P6 = P2 and that address is 2 mod 4;  P3: XS sx pair (R44:R45)
%macro KQ6G_PREFETCH 0
    S_SHF_R_U32_I       R16, R113, 2, CTRL_ALU(1)           ; sb
    S_LOP3_I            R17, R113, 2, LOP3_AND, CTRL_ALU(1) ; 2n
    S_LOP3_I            R26, R113, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R113, 3, LOP3_AND, CTRL_ALU(3)
    S_IMAD_I            R18, R16, 210, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R26, 0, CTRL_ALU(5)
    S_IMAD_I            R19, R17, 32, R18, CTRL_ALU(1)      ; sb*210 + 64n
    S_IMAD_I            R20, R17, 16, R18, CTRL_ALU(1)      ; sb*210 + 32n
    S_IMAD_I            R28, R27, 4, R18, CTRL_ALU(4)       ; sb*210 + 4 (s%4)
    S_IMAD_WIDE_U32_I   R22, R19, 1, R96, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 192, RZ, CTRL_ALU(4)
    S_LOP3_I            R26, R22, 2, LOP3_AND, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R20, 1, R96, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R28, 1, R102, CTRL_ALU(4)
    S_LOP3_I            R22, R22, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R26, 0, CTRL_ALU(1)
    S_LOP3_I            R24, R24, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R28, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P6, RZ, 0, CTRL_ALU(1)      ; P6 = false
    S_LDG_E             R32, R22, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)   ; RD 4: R16..R31 address temps
    S_LDG_E             R33, R22, 4,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R34, R22, 32, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R35, R22, 36, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R46, R24, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R47, R24, 4,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R98,  0, CTRL_WR(0, 1)
    S_LDG_E_128         R40, R100, 0, CTRL_WR(0, 1)
    S_ISETP_U32_I       CMP_NE, P6, R27, 0, CTRL_ALU(1), PRED_P2
    S_LDG_E             R44, R28, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E             R45, R28, 4, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R44, R102, 0, CTRL_WR(1, 1), PRED_P3
%endmacro

; Align the prefetched pieces (P1: third words from L1, 16-bit funnel shifts),
; the P2 scale word (P6) and read the P2 rows' d, then the core store.
; Temps R7..R21 (free between the last IMMA of a step and the core store).
%macro KQ6G_STORE 0
    S_SHF_R_U32_I       R16, R113, 2, CTRL_ALU(1)           ; sb
    S_LOP3_I            R17, R113, 2, LOP3_AND, CTRL_ALU(5) ; 2n
    S_IMAD_I            R18, R16, 210, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 32, R18, CTRL_ALU(1)      ; ql
    S_IMAD_I            R20, R17, 16, R18, CTRL_ALU(1)
    S_IADD3_I           R21, R18, 208, RZ, CTRL_ALU(4)      ; d
    S_IMAD_WIDE_U32_I   R8, R19, 1, R96, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(1)      ; qh
    S_IMAD_WIDE_U32_I   R12, R21, 1, R102, CTRL_ALU(4)
    S_LOP3_I            R8, R8, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R96, CTRL_ALU(5)
    S_LDG_E             R14, R8, 8,  CTRL_WR_RD_WAIT(2, 4, 0, 1), PRED_P1
    S_LOP3_I            R10, R10, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_LDG_E             R15, R8, 40, CTRL_WR_RD_WAIT(2, 4, 0, 5), PRED_P1
    S_LDG_E             R7, R10, 8,  CTRL_WR_RD_WAIT(2, 4, 0, 1), PRED_P1
    S_NOP               CTRL_WAIT(2, 1)                     ; bar 1: scale words (P2) / sx (P3)
    S_SHF_R_U32_2R      R44, R44, 16, R45, CTRL_ALU(1), PRED_P6
    S_LDG_E_U16         R45, R12, 0, CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P2 ; (2: SB4 set before the wait)
    S_NOP               CTRL_WAIT(21, 1)                    ; bars 0 (pieces, B), 2 (third words), 4 (address reads)
    S_SHF_R_U32_2R      R32, R32, 16, R33, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_2R      R33, R33, 16, R14, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_2R      R34, R34, 16, R35, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_2R      R35, R35, 16, R15, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_2R      R46, R46, 16, R47, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_2R      R47, R47, 16, R7, CTRL_ALU(1), PRED_P1
    KQ6_STORE
%endmacro

%macro KQ6G_ADVANCE 0
    KQ6_ADVANCE                                             ; B +64 B, P3 XS +T*16 (A, scales from s)
%endmacro

%macro KQ6G_FLIP 0
    KQ6_FLIP
%endmacro

align 256
k_gemm_kq4g_imma_64x128:
    EMIT_KQ_GEMM 4, KQ4G
align 256
k_gemm_kq5g_imma_64x128:
    EMIT_KQ_GEMM 4, KQ5G
align 256
k_gemm_kq6g_imma_64x128:
    EMIT_KQ_GEMM 6, KQ6G
