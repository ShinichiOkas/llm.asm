; Native K-quant by Q8_1 GEMM. Four warps cover 64 output rows and eight
; tokens. Every warp loads its MMA fragments directly. The scale plane holds
; {d_x, sum_x} as two FP32s per group of 32, in token-major order.
; c0[160,168,170,178] = Y, W, Xq, state; [180..18c] = M,K,W stride,res.
; c0[198] = scale plane. X and scale allocations pad the last batch to eight.
; This comparison kernel is built into the standalone numerical benchmark.

%macro IMMA_KQ_HEADER 3
    ; Input {d|dmin,sc,m,high}; output d,dmin,sc03,m03,sc47,m47.
    S_F16_TO_F32_H0 (%2+0), %1, CTRL_WAIT(%3,6)
    S_F16_TO_F32_H1 (%2+1), %1, CTRL_ALU(6)
    S_LOP3_I (%2+2), (%1+1), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I (%2+3), (%1+2), 0x3f3f3f3f, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I R12, (%1+1), 2, CTRL_ALU(6)
    S_SHF_R_U32_I R13, (%1+2), 2, CTRL_ALU(6)
    S_SHF_R_U32_I R14, (%1+3), 4, CTRL_ALU(6)
    S_LOP3_I R12, R12, 0x30303030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I R13, R13, 0x30303030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I (%2+4), (%1+3), 0x0f0f0f0f, R12, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I (%2+5), R14, 0x0f0f0f0f, R13, LOP3_AB_OR_C, CTRL_ALU(6)
%endmacro

%macro IMMA_KQ_U16_PAIR 3
    S_LDG_E_U16 %1, %2, %3, CTRL_WR(1,1)
    S_LDG_E_U16 (%1+1), %2, (%3+2), CTRL_WR(1,1)
%endmacro

%macro IMMA_Q6_FRAGMENT 4
    ; {%2,%2+1}: ql, {%2+2,%2+3}: qh. %3 selects a 32-element group.
    S_PRMT_I R12, %2, 0x5410, (%2+1), CTRL_WAIT(%4,6)
    S_PRMT_I R13, (%2+2), 0x5410, (%2+3), CTRL_ALU(6)
%if (%3 & 2)
    S_SHF_R_U32_I R12, R12, 4, CTRL_ALU(6)
%endif
%if (%3 & 3)
    S_SHF_R_U32_I R13, R13, (2*(%3&3)), CTRL_ALU(6)
%endif
    S_LOP3_I R12, R12, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I R13, R13, 0x03030303, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R12, R13, 16, R12, CTRL_ALU(6)
    S_IADD3_I R12, R12, 0x60606060, RZ, CTRL_ALU(6)
    S_LOP3_I %1, R12, 0x80808080, LOP3_XOR, CTRL_ALU(6)
%endmacro

%macro IMMA_KQ_GEMM 1
    S_S2R R0, SR_TID_X, CTRL_WR(0,1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1,1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2,1)
    S_MOV_C0 R32, 0x168, CTRL_ALU(6)
    S_MOV_C0 R33, 0x16c, CTRL_ALU(6)
    S_MOV_C0 R40, 0x170, CTRL_ALU(6)
    S_MOV_C0 R41, 0x174, CTRL_ALU(6)
    S_MOV_C0 R42, 0x198, CTRL_ALU(6)
    S_MOV_C0 R43, 0x19c, CTRL_ALU(6)
    S_MOV_C0 R46, 0x160, CTRL_ALU(6)
    S_MOV_C0 R47, 0x164, CTRL_ALU(6)
    S_MOV_C0 R50, 0x178, CTRL_ALU(6)
    S_MOV_C0 R51, 0x17c, CTRL_ALU(6)
    S_MOV_C0 R56, 0x180, CTRL_ALU(6)
    S_MOV_C0 R57, 0x184, CTRL_ALU(6)
    S_MOV_C0 R58, 0x188, CTRL_ALU(6)
    S_MOV_C0 R59, 0x18c, CTRL_ALU(6)
    S_MOV_I R63, 1, CTRL_ALU(6)
    S_MOV_I R60, 0x4b400000, CTRL_ALU(6)
    S_MOV_I R28, 0, CTRL_ALU(6)
    S_MOV_I R29, 0, CTRL_ALU(6)
    S_MOV_I R30, 0, CTRL_ALU(6)
    S_MOV_I R31, 0, CTRL_ALU(6)
    S_LDG_E R55, R50, 16, CTRL_WR(3,1)
    S_SHF_R_U32_I R3, R0, 5, CTRL_WAIT(7,6)
    S_LOP3_I R4, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I R4, R4, 2, CTRL_ALU(6)
    S_IMAD_I R3, R3, 16, R4, CTRL_ALU(6)
    S_IMAD_I R3, R1, 64, R3, CTRL_ALU(6) ; output channel
    S_IMAD_I R6, R2, 8, R4, CTRL_ALU(6)  ; token for the B fragment
    S_SHL_I R7, R2, 3, CTRL_ALU(6)
    S_IMAD_I R7, R5, 2, R7, CTRL_ALU(6)  ; token for output columns
    S_IMAD_R R8, R7, R56, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R46, R8, 4, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R48, R56, 4, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R32, R3, R58, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R34, R58, 8, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R36, R5, 4, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R38, R5, 4, R34, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R40, R6, R57, R40, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R40, R5, 4, R40, CTRL_ALU(6)
    S_SHF_R_U32_I R8, R57, 2, CTRL_ALU(6) ; scale bytes per token
    S_IMAD_WIDE_U32_R R42, R7, R8, R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R44, R8, 1, R42, CTRL_ALU(6)
    S_SHF_R_U32_I R62, R57, 8, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P0, R7, R55, CTRL_WAIT(8,6)
    S_IADD3_I R7, R7, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P1, R7, R55, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P2, R59, 0, CTRL_YLD(13)
%%superblock:
%if %1 == 4
    S_LDG_E_128 R16, R32, 0, CTRL_WR(1,1)
    S_LDG_E_128 R20, R34, 0, CTRL_WR(1,1)
    IMMA_KQ_HEADER R16, R64, 2
    IMMA_KQ_HEADER R20, R70, 0
%else
    S_LDG_E_U16 R16, R32, 208, CTRL_WR(1,1)
    S_LDG_E_U16 R17, R34, 208, CTRL_WR(1,1)
    S_F16_TO_F32_H0 R64, R16, CTRL_WAIT(2,6)
    S_F16_TO_F32_H0 R65, R17, CTRL_ALU(6)
%endif
    %assign _s 0
    %rep 8
    S_LDG_E R4, R40, (32*_s), CTRL_WR(0,1)
    S_LDG_E R5, R40, (32*_s+16), CTRL_WR(0,1)
    S_LDG_E_64 R16, R42, (8*_s), CTRL_WR(0,1)
    S_LDG_E_64 R18, R44, (8*_s), CTRL_WR(0,1)
%if %1 == 4
    %assign _off (16 + 32*(_s/2))
    S_LDG_E R0, R36, _off, CTRL_WR(1,1)
    S_LDG_E R1, R38, _off, CTRL_WR(1,1)
    S_LDG_E R2, R36, (_off+16), CTRL_WR(1,1)
    S_LDG_E R3, R38, (_off+16), CTRL_WR(1,4)
    %assign _r 0
    %rep 4
%if _s&1
    S_SHF_R_U32_I _r, _r, 4, CTRL_WAIT(2,6)
%endif
    S_LOP3_I _r, _r, 0x0f0f0f0f, LOP3_AND, CTRL_WAIT(2,PAD120(6,(_r==3)))
    %assign _r _r+1
    %endrep
    S_IMMA_16832_S8 R8, R0, R4, RZ, CTRL_WAIT(1,6)
    %assign _r 0
    %rep 4
    S_PRMT_I (20+_r), (66+6*(_r/2)+(_r&1)+2*(_s/4)), (0x4440+(_s&3)), RZ, CTRL_ALU(6)
    %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 4
    S_LOP3_R (20+_r), (20+_r), R60, LOP3_OR, CTRL_ALU(6)
    %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 4
    S_FADD_I (20+_r), (20+_r), 0xcb400000, CTRL_ALU(6)
    %assign _r _r+1
    %endrep
    S_FMUL_R R20, R20, R64, CTRL_ALU(6)
    S_FMUL_R R21, R21, R65, CTRL_ALU(6)
    S_FMUL_R R22, R22, R70, CTRL_ALU(6)
    S_FMUL_R R23, R23, R71, CTRL_ALU(6)
    %assign _r 0
    %rep 4
    S_FFMA_NEGA_R (28+_r), (21+2*(_r/2)), (17+2*(_r&1)), (28+_r), CTRL_ALU(6)
    %assign _r _r+1
    %endrep
%else
    %assign _ql (64*(_s/4)+32*(_s&1))
    %assign _qh (128+32*(_s/4))
    %assign _r 0
    %rep 4
    IMMA_KQ_U16_PAIR R68, (36+2*(_r&1)), (_ql+16*(_r/2))
    IMMA_KQ_U16_PAIR R70, (36+2*(_r&1)), (_qh+16*(_r/2))
    IMMA_Q6_FRAGMENT _r, R68, _s, 2
    %assign _r _r+1
    %endrep
    S_MOV_R R7, R5, CTRL_WAIT(1,6)
    S_MOV_I R5, 0, CTRL_ALU(6)
    S_MOV_I R6, 0, CTRL_ALU(6)
    S_IMMA_16832_S8 R8, R0, R4, RZ, CTRL_ALU(6)
    S_IMMA_16832_S8 R76, R0, R6, RZ, CTRL_ALU(6)
    S_LDG_E_S8 R20, R32, (192+2*_s), CTRL_WR(1,1)
    S_LDG_E_S8 R21, R32, (193+2*_s), CTRL_WR(1,1)
    S_LDG_E_S8 R22, R34, (192+2*_s), CTRL_WR(1,1)
    S_LDG_E_S8 R23, R34, (193+2*_s), CTRL_WR(1,1)
    %assign _r 0
    %rep 4
    S_IADD3_I (20+_r), (20+_r), 0x4b400000, RZ, CTRL_WAIT(2,6)
    %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 4
    S_FADD_I (20+_r), (20+_r), 0xcb400000, CTRL_ALU(6)
    %assign _r _r+1
    %endrep
%endif
    ; All integer dot products fit within the exact mantissa range.
    %assign _r 0
    %rep 4
    S_IADD3_I (8+_r), (8+_r), 0x4b400000, RZ, CTRL_ALU(6)
%if %1 == 6
    S_IADD3_I (76+_r), (76+_r), 0x4b400000, RZ, CTRL_ALU(6)
%endif
    %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 4
    S_FADD_I (8+_r), (8+_r), 0xcb400000, CTRL_ALU(6)
%if %1 == 6
    S_FADD_I (76+_r), (76+_r), 0xcb400000, CTRL_ALU(6)
%endif
    %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 4
%if %1 == 6
    S_FMUL_R (8+_r), (8+_r), (20+2*(_r/2)), CTRL_ALU(6)
    S_FFMA_R (8+_r), (76+_r), (21+2*(_r/2)), (8+_r), CTRL_ALU(6)
    S_FMUL_R (24+_r), (64+(_r/2)), (16+2*(_r&1)), CTRL_ALU(6)
%else
    S_FMUL_R (24+_r), (20+2*(_r/2)), (16+2*(_r&1)), CTRL_ALU(6)
%endif
    %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 4
    S_FFMA_R (28+_r), (8+_r), (24+_r), (28+_r), CTRL_ALU(6)
    %assign _r _r+1
    %endrep
    %assign _s _s+1
    %endrep

%if %1 == 4
    %assign _stride 144
%else
    %assign _stride 210
%endif
    %assign _r 32
    %rep 4
    S_IMAD_WIDE_U32_I _r, R63, _stride, _r, CTRL_ALU(6)
    %assign _r _r+2
    %endrep
    S_IMAD_WIDE_U32_I R40, R63, 256, R40, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R42, R63, 64, R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R44, R63, 64, R44, CTRL_ALU(6)
    S_IADD3_I R62, R62, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P3, R62, 0, CTRL_YLD(13)
    S_BRA %%superblock, PRED_P3, CTRL_ALU(5)
    S_BRA %%store, PRED_NP2, CTRL_ALU(5)
    S_LDG_E R0, R46, 0, CTRL_WR(0,1), PRED_P0
    S_LDG_E R1, R48, 0, CTRL_WR(0,1), PRED_P1
    S_LDG_E R2, R46, 32, CTRL_WR(0,1), PRED_P0
    S_LDG_E R3, R48, 32, CTRL_WR(0,1), PRED_P1
    %assign _r 0
    %rep 4
    S_FADD_R (28+_r), (28+_r), _r, CTRL_WAIT(1,6)
    %assign _r _r+1
    %endrep
%%store:
    S_STG_E R46, 0, R28, CTRL_ALU(6), PRED_P0
    S_STG_E R48, 0, R29, CTRL_ALU(6), PRED_P1
    S_STG_E R46, 32, R30, CTRL_ALU(6), PRED_P0
    S_STG_E R48, 32, R31, CTRL_ALU(6), PRED_P1
    S_EXIT PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

global k_gemm_q4_k_imma_sm86, k_gemm_q6_k_imma_sm86
align 256
k_gemm_q4_k_imma_sm86:
    IMMA_KQ_GEMM 4
align 256
k_gemm_q6_k_imma_sm86:
    IMMA_KQ_GEMM 6
