%ifndef SASS_Q4K_EXT_INC
%define SASS_Q4K_EXT_INC
; ============================================================================
; sass_q4k_ext.inc - Extended Ampere SM86 (GA102) SASS Macros for Q4_K / Q6_K
;
; Supplements ../sass_sm86.inc with additional SM86 opcodes for Q4_K / Q6_K kernels.
; Every 128-bit instruction encoding verified against ptxas V12.8 + nvdisasm -b SM86.
; ============================================================================

; --- Additional LOP3 truth table constants ---
; Truth table inputs: A = 0xf0, B = 0xcc, C = 0xaa
%define LOP3_AB_OR_C    0xea    ; (A & B) | C
%define LOP3_A_OR_BC    0xf8    ; A | (B & C)
%define LOP3_AND_NOT_B  0x30    ; A & ~B

; S_LOP3_3I Rd, Ra, imm32, Rc, lut8, ctrl [, pred]
; 3-input bitwise LUT with immediate B and register C:
; Verified: LOP3.LUT R11, R8, 0xf0f0f0f, R9, 0xea, !PT
;   => lo=0x0f0f0f0f080b7812, hi=0x000fe200078eea09
%macro S_LOP3_3I 6-7 PRED_PT
    dq (0x0812 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e0000 | (((%5) & 255) << 8) | ((%4) & 255) | (%6))
%endmacro

; S_LOP3_3R Rd, Ra, Rb, Rc, lut8, ctrl [, pred]
; 3-input bitwise LUT with 3 registers:
; Verified: LOP3.LUT R13, R8, R9, R0, 0xea, !PT
;   => lo=0x00000009080d7212, hi=0x000fe200078eea00
%macro S_LOP3_3R 6-7 PRED_PT
    dq (0x0212 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e0000 | (((%5) & 255) << 8) | ((%4) & 255) | (%6))
%endmacro

; S_SHF_R_U32_2R Rd, Ra_lo, shift_imm, Rb_hi, ctrl [, pred]
; Funnel shift right: Rd = ((uint64(Rb_hi) << 32) | uint64(Ra_lo)) >> shift_imm
; Verified: SHF.R.U32 R21, R8, 0x10, R9
;   => lo=0x0000001008157819, hi=0x000fe20000001609
%macro S_SHF_R_U32_2R 5-6 PRED_PT
    dq (0x0819 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 31) << 32))
    dq (0x0000000000001600 | ((%4) & 255) | (%5))
%endmacro

; S_FFMA_NEGA_R Rd, Ra, Rb, Rc, ctrl [, pred]  (Rd = -Ra * Rb + Rc)
; Verified: FFMA R15, -R4, R5, R11 => lo=0x00000005040f7223, hi=...0000010b
%macro S_FFMA_NEGA_R 5-6 PRED_PT
    dq (0x0223 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000100 | ((%4) & 255) | (%5))
%endmacro

; S_FFMA_NEGC_R Rd, Ra, Rb, Rc, ctrl [, pred]  (Rd = Ra * Rb - Rc)
; Verified: FFMA R17, R4, R5, -R11 => lo=0x0000000504117223, hi=...0000080b
%macro S_FFMA_NEGC_R 5-6 PRED_PT
    dq (0x0223 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000800 | ((%4) & 255) | (%5))
%endmacro

; S_HADD2_R Rd, Ra, Rb, ctrl [, pred]  (packed FP16x2 add: Rd = Ra + Rb)
; Verified: HADD2 R3, R8, R9 => lo=0x0000000908037230, hi=0x004fe20000000000
%macro S_HADD2_R 4-5 PRED_PT
    dq (0x0230 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

; S_HFMA2_R Rd, Ra, Rb, Rc, ctrl [, pred]  (packed FP16x2 FMA: Rd = Ra * Rb + Rc)
; Verified: HFMA2 R9, R0, R7, R6 => lo=0x0000000700097231, hi=0x004fc40000000006
%macro S_HFMA2_R 5-6 PRED_PT
    dq (0x0231 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

; S_HFMA2_NEGC_R Rd, Ra, Rb, Rc, ctrl [, pred]  (packed FP16x2 FMA: Rd = Ra * Rb - Rc)
; Verified: HFMA2 R7, R0, R7, -R6 => lo=0x0000000700077231, hi=0x000fc60000100006
%macro S_HFMA2_NEGC_R 5-6 PRED_PT
    dq (0x0231 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000100000 | ((%4) & 255) | (%5))
%endmacro

; S_HMUL2_R Rd, Ra, Rb, ctrl [, pred]  (packed FP16x2 mul: Rd = Ra * Rb)
; Verified: HMUL2 R3, R3, R0 => lo=0x0000000003037232, hi=0x000fe20000000000
%macro S_HMUL2_R 4-5 PRED_PT
    dq (0x0232 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

; S_LDG_E_U8 Rd, Ra64, imm24, ctrl [, pred]  (unsigned 8-bit global load)
; Verified: LDG.E.U8 R7, [R2.64] => lo=0x0000000402077981, hi=0x000564000c1e1100
; (URZ = 0x3f in lo[37:32] as in sass_sm86.inc)
%macro S_LDG_E_U8 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1100 | (%4))
%endmacro

; S_LDS_64 Rd2, Ra, imm24, ctrl [, pred]
; Verified: LDS.64 R22, [0x10] => lo=0x00001000ff167984, hi=0x000e280000000a00
%macro S_LDS_64 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000a00 | (%4))
%endmacro

; S_STS_64 Ra, imm24, Rb2, ctrl [, pred]
; Verified: STS.64 [RZ], R8 => lo=0x00000008ff007388, hi=0x000fe20000000a00
%macro S_STS_64 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000a00 | (%4))
%endmacro
%endif
