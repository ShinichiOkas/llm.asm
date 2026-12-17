%ifndef SASS_SM37_INC
%define SASS_SM37_INC
; ============================================================================
; sass_sm37.inc - NASM macros that encode NVIDIA Kepler GK210 (SM37, Tesla K80)
;                 SASS machine code.
;
; Kepler code is a series of 64-byte groups: one control word, then seven
; 64-bit instructions. The control word holds one schedule byte for each of
; the seven (bits 2+8k for instruction k), with bits 1:0 = 00 and
; bits 63:58 = 000010. Every instruction macro takes its schedule byte, and
; K_EMIT places the control word: its value is defined by an EQU once the
; group's seventh instruction is in, and NASM resolves the forward reference.
;
; A label placed where a group starts names the group's address, its control
; word. ptxas branches to a group's first instruction the same way.
;
; The encodings are the forms of tools/sass-toolchain/kepler.py, which are
; checked against CUDA 11.4 nvdisasm -b SM37. `make -C kernels/sm37 test`
; checks these macros against kepler.py, and `make verify-sass
; TARGET=nvidia-gk210 NVDISASM=...` checks the pack against nvdisasm.
;
; The meaning of the schedule bits is not established (see the toolchain
; README), so schedules are copied from ptxas output for equivalent code.
; ============================================================================

; --- Registers R0..R254, RZ ---
%assign K_I 0
%rep 255
%xdefine R%[K_I] K_I
%assign K_I K_I+1
%endrep
%define RZ 255

; --- Predicates and guards ---
; A guard is a predicate number (0..6, PT = 7), plus 8 to negate it.
%define P0 0
%define P1 1
%define P2 2
%define P3 3
%define P4 4
%define P5 5
%define P6 6
%define PT 7
%define PRED_P0  0
%define PRED_P1  1
%define PRED_P2  2
%define PRED_P3  3
%define PRED_P4  4
%define PRED_P5  5
%define PRED_P6  6
%define PRED_PT  7
%define PRED_NP0 8
%define PRED_NP1 9
%define PRED_NP2 10
%define PRED_NP3 11
%define PRED_NP4 12
%define PRED_NP5 13
%define PRED_NP6 14
%define PRED_NPT 15         ; !PT: false (a source predicate such as K_SEL's Pr)

; --- Special registers for S2R ---
%define SR_LANEID  0x00
%define SR_TID_X   0x21
%define SR_TID_Y   0x22
%define SR_TID_Z   0x23
%define SR_CTAID_X 0x25
%define SR_CTAID_Y 0x26
%define SR_CTAID_Z 0x27

; --- Field encoders ---
%define K_GUARD(p)  (((p) & 15) << 18)
%define K_D(r)      (((r) & 255) << 2)
%define K_A(r)      (((r) & 255) << 10)
%define K_C(r)      (((r) & 255) << 42)
%define K_B(r)      (((r) & 255) << 23)
; Predicates: destinations P (bit 5) and Q (bit 2), SHFL's Z (bit 51), and a
; source R (bit 42; 8 negates it, as in a guard).
%define K_P(p)      (((p) & 7) << 5)
%define K_Q(p)      (((p) & 7) << 2)
%define K_Z(p)      (((p) & 7) << 51)
%define K_R(p)      (((p) & 15) << 42)
; A 20-bit signed immediate: bits 0-18 at bit 23, bit 19 (the sign) at bit 59.
%define K_I20(v)    ((((v) & 0x7ffff) << 23) | ((((v) >> 19) & 1) << 59))
; A 24-bit shared-memory offset at bit 23.
%define K_OFF24(v)  (((v) & 0xffffff) << 23)
%define K_SYNC      (1 << 22)
; c[0x0][off]: signed 14-bit word index at bit 23, bank (0) at bit 37.
%define K_C0(off)   ((((off) >> 2) & 0x3fff) << 23)
%define K_IMM32(v)  (((v) & 0xffffffff) << 23)
; An FP32 immediate whose low 12 bits are zero: bits 12-30 at bit 23, the
; sign (bit 31) at bit 59.
%define K_FIMM(v)   (((((v) >> 12) & 0x7ffff) << 23) | ((((v) >> 31) & 1) << 59))

%define K_CONTROL_TAG 0x0800000000000000
%define K_NOP_WORD    0x85800000001c3c02

; --- Operand checks: a bad operand stops the build ---
%macro K_CHECK_REG 1
%if (%1) < 0 || (%1) > 255
    %error "sm37: register out of range"
%endif
%endmacro

%macro K_CHECK_GUARD 1
%if (%1) < 0 || (%1) > 15
    %error "sm37: guard out of range (0..15)"
%endif
%endmacro

%macro K_CHECK_PRED 1
%if (%1) < 0 || (%1) > 7
    %error "sm37: predicate out of range (P0..P6, PT)"
%endif
%endmacro

; A 20-bit immediate: -0x80000..0x7ffff.
%macro K_CHECK_I20 1
%if (%1) < -0x80000 || (%1) > 0x7ffff
    %error "sm37: immediate out of the signed 20-bit range"
%endif
%endmacro

%macro K_CHECK_U32 1
%if (%1) < -0x80000000 || (%1) > 0xffffffff
    %error "sm37: immediate out of the 32-bit range"
%endif
%endmacro

; A shared-memory offset: signed 24 bits, or an address below 0x1000000.
%macro K_CHECK_OFF24 1
%if (%1) < -0x800000 || (%1) > 0xffffff
    %error "sm37: shared-memory offset out of the 24-bit range"
%endif
%endmacro

; An FP32 immediate of a 20-bit field: its bits, with the low 12 zero.
%macro K_CHECK_FIMM 1
%if (%1) < 0 || (%1) > 0xffffffff || ((%1) & 0xfff)
    %error "sm37: FP32 immediate must be 32-bit with its low 12 bits zero"
%endif
%endmacro

%macro K_CHECK_UINT 3
%if (%1) < 0 || (%1) > (%2)
    %error %3
%endif
%endmacro

; K_CHECK_VEC Rn, n - the first register of a 64-bit (n = 2) or 128-bit
; (n = 4) value, or of a 64-bit address: a multiple of n, below RZ.
%macro K_CHECK_VEC 2
%if ((%1) % (%2)) || (%1) + (%2) - 1 > 254
    %error "sm37: a 64-bit register pair must start at an even register, a 128-bit quad at a multiple of 4"
%endif
%endmacro

%macro K_CHECK_C0 1
%if ((%1) & 3) || (%1) < 0 || (%1) > 0x7ffc
    %error "sm37: c[0x0] offset must be 4-byte aligned, 0..0x7ffc (a signed 14-bit word index)"
%endif
%endmacro

; ============================================================================
; Groups and control words
; ============================================================================

%assign K_SLOT  0          ; position of the next instruction in its group, 0..6
%assign K_GROUP 0          ; number of the current group, for its EQU name

; K_EMIT word, sched - one instruction and its schedule byte
%macro K_EMIT 2
%if (%2) < 0 || (%2) > 255
    %error "sm37: schedule byte out of range (0..255)"
%endif
%if K_SLOT == 0
    dq ..@k37_ctrl_%[K_GROUP]
    %assign K_CTRL K_CONTROL_TAG
%endif
    dq (%1)
%assign K_CTRL K_CTRL | (((%2) & 255) << (2 + 8 * K_SLOT))
%assign K_SLOT K_SLOT + 1
%if K_SLOT == 7
..@k37_ctrl_%[K_GROUP] equ K_CTRL
    %assign K_GROUP K_GROUP + 1
    %assign K_SLOT 0
%endif
%endmacro

; K_FILL_GROUP - NOPs (schedule 0x00) to the end of the current group
%macro K_FILL_GROUP 0
%if K_SLOT
    %rep 7 - K_SLOT
    K_NOP 0x00
    %endrep
%endif
%endmacro

; K_ALIGN n - close the group, then whole NOP groups up to an n-byte boundary
; of the section. The padding decodes as code, so a pack stays one image.
%macro K_ALIGN 1
    K_FILL_GROUP
    times ((((%1) - (($ - $$) % (%1))) % (%1)) / 64) dq K_CONTROL_TAG, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD
%endmacro

; K_PACK_END - fails the build if a group was left open
%macro K_PACK_END 0
%if K_SLOT
    %error "sm37: a group is still open; end each kernel with K_END_KERNEL"
%endif
%endmacro

; ============================================================================
; Control flow
; ============================================================================

; K_NOP sched
%macro K_NOP 1
    K_EMIT K_NOP_WORD, %1
%endmacro

; K_NOP_S sched [, guard] - NOP.S: sends the threads to the last SSY point
%macro K_NOP_S 1-2 PRED_PT
    K_CHECK_GUARD %2
    K_EMIT (0x8580000000003c02 | K_SYNC | K_GUARD(%2)), %1    ; K_NOP_WORD without its PT guard
%endmacro

; K_SSY target, sched - set the point where diverged threads join again.
;   Not guarded.
%macro K_SSY 2
    K_EMIT (0x1480000000000000 | ((((%1) - ($ + 8)) & 0xffffff) << 23)), %2
%endmacro

; K_BAR_SYNC sched [, guard] - BAR.SYNC 0x0
%macro K_BAR_SYNC 1-2 PRED_PT
    K_CHECK_GUARD %2
    K_EMIT (0x8540dc0000000002 | K_GUARD(%2)), %1
%endmacro

; K_TEXDEPBAR n, sched [, guard] - wait until at most n texture-path loads
;   (LDG) are outstanding
%macro K_TEXDEPBAR 2-3 PRED_PT
    K_CHECK_UINT %1, 63, "sm37: TEXDEPBAR count out of range (0..63)"
    K_CHECK_GUARD %3
    K_EMIT (0x770000000000003e | K_GUARD(%3) | (((%1) & 63) << 23)), %2
%endmacro

; K_EXIT sched [, guard]
%macro K_EXIT 1-2 PRED_PT
    K_CHECK_GUARD %2
    K_EMIT (0x180000000000003c | K_GUARD(%2)), %1
%endmacro

; K_BRA target, sched [, guard] - 24-bit byte displacement from the next instruction
%macro K_BRA 2-3 PRED_PT
    K_CHECK_GUARD %3
    K_EMIT (0x120000000000003c | K_GUARD(%3) | ((((%1) - ($ + 8)) & 0xffffff) << 23)), %2
%endmacro

; K_END_KERNEL - BRA to itself, as ptxas ends a kernel, and NOPs to the end of
; the group. At a group's start the label is the group's address.
%macro K_END_KERNEL 0
%%self:
    K_BRA %%self, 0x00
    K_FILL_GROUP
%endmacro

; ============================================================================
; Moves and special registers
; ============================================================================

; K_MOV_C0 Rd, off, sched [, guard] - MOV Rd, c[0x0][off]
%macro K_MOV_C0 3-4 PRED_PT
    K_CHECK_REG %1
    K_CHECK_C0 %2
    K_CHECK_GUARD %4
    K_EMIT (0x64c03c0000000002 | K_GUARD(%4) | K_D(%1) | K_C0(%2)), %3
%endmacro

; K_MOV32I Rd, imm32, sched [, guard]
%macro K_MOV32I 3-4 PRED_PT
    K_CHECK_REG %1
    K_CHECK_GUARD %4
    K_EMIT (0x740000000003c002 | K_GUARD(%4) | K_D(%1) | K_IMM32(%2)), %3
%endmacro

; K_S2R Rd, SR_*, sched [, guard]
%macro K_S2R 3-4 PRED_PT
    K_CHECK_REG %1
    K_CHECK_GUARD %4
    K_EMIT (0x8640000000000002 | K_GUARD(%4) | K_D(%1) | (((%2) & 255) << 23)), %3
%endmacro

; ============================================================================
; Integer arithmetic
; ============================================================================

; K_IMAD_C0 Rd, Ra, off, Rc, sched [, guard] - IMAD Rd, Ra, c[0x0][off], Rc
%macro K_IMAD_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_C0 %3
    K_CHECK_REG %4
    K_CHECK_GUARD %6
    K_EMIT (0x5108000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C0(%3) | K_C(%4)), %5
%endmacro

; K_IMAD_R_C0 Rd, Ra, Rb, off, sched [, guard] - IMAD Rd, Ra, Rb, c[0x0][off]
%macro K_IMAD_R_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_C0 %4
    K_CHECK_GUARD %6
    K_EMIT (0x9108000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C(%3) | K_C0(%4)), %5
%endmacro

; K_IMAD_U32_HI_X_R_C0 Rd, Ra, Rb, off, sched [, guard]
;   IMAD.U32.U32.HI.X Rd, Ra, Rb, c[0x0][off]: high half of a 64-bit address,
;   with the carry from a preceding .CC instruction.
%macro K_IMAD_U32_HI_X_R_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_C0 %4
    K_CHECK_GUARD %6
    K_EMIT (0x9210000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C(%3) | K_C0(%4)), %5
%endmacro

; K_ISCADD_CC_C0 Rd, Ra, off, shift, sched [, guard]
;   ISCADD Rd.CC, Ra, c[0x0][off], shift: Rd = (Ra << shift) + c, setting the carry.
%macro K_ISCADD_CC_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_C0 %3
    K_CHECK_GUARD %6
%if (%4) < 0 || (%4) > 31
    %error "sm37: ISCADD shift out of range (0..31)"
%endif
    K_EMIT (0x60c4000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C0(%3) | (((%4) & 31) << 42)), %5
%endmacro

; ============================================================================
; Memory
; ============================================================================

; K_ST_E Ra, off, Rs, sched [, guard] - ST.E [Ra+off], Rs (32-bit, 64-bit address in Ra:Ra+1)
%macro K_ST_E 4-5 PRED_PT
    K_CHECK_REG %1
    K_CHECK_VEC %1, 2
    K_CHECK_REG %3
    K_CHECK_GUARD %5
    K_EMIT (0xe480000000000000 | K_GUARD(%5) | K_A(%1) | K_IMM32(%2) | K_D(%3)), %4
%endmacro

; ============================================================================
; Shapes shared by many forms. Each takes the form's fixed bits, its
; operands, the schedule byte and the guard. The named macros below call
; them; kernels use the named macros.
; ============================================================================

; Rd, Rb
%macro K__DB 5
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_GUARD %5
    K_EMIT ((%1) | K_GUARD(%5) | K_D(%2) | K_B(%3)), %4
%endmacro

; Rd, Ra
%macro K__DA 5
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_GUARD %5
    K_EMIT ((%1) | K_GUARD(%5) | K_D(%2) | K_A(%3)), %4
%endmacro

; Rd, Ra, Rb
%macro K__DAB 6
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_REG %4
    K_CHECK_GUARD %6
    K_EMIT ((%1) | K_GUARD(%6) | K_D(%2) | K_A(%3) | K_B(%4)), %5
%endmacro

; Rd, Ra, Rb, Rc
%macro K__DABC 7
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_REG %4
    K_CHECK_REG %5
    K_CHECK_GUARD %7
    K_EMIT ((%1) | K_GUARD(%7) | K_D(%2) | K_A(%3) | K_B(%4) | K_C(%5)), %6
%endmacro

; Rd, Ra, imm20, Rc
%macro K__DAIC 7
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_I20 %4
    K_CHECK_REG %5
    K_CHECK_GUARD %7
    K_EMIT ((%1) | K_GUARD(%7) | K_D(%2) | K_A(%3) | K_I20(%4) | K_C(%5)), %6
%endmacro

; Rd, Ra, imm20
%macro K__DAI 6
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_I20 %4
    K_CHECK_GUARD %6
    K_EMIT ((%1) | K_GUARD(%6) | K_D(%2) | K_A(%3) | K_I20(%4)), %5
%endmacro

; Rd, Ra, imm32
%macro K__DAL 6
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_U32 %4
    K_CHECK_GUARD %6
    K_EMIT ((%1) | K_GUARD(%6) | K_D(%2) | K_A(%3) | K_IMM32(%4)), %5
%endmacro

; Rd, Ra, fimm (an FP32 immediate with its low 12 bits zero)
%macro K__DAF 6
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_FIMM %4
    K_CHECK_GUARD %6
    K_EMIT ((%1) | K_GUARD(%6) | K_D(%2) | K_A(%3) | K_FIMM(%4)), %5
%endmacro

; Rd, Ra, Rc, c[0x0][off]
%macro K__DACK 7
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_REG %4
    K_CHECK_C0 %5
    K_CHECK_GUARD %7
    K_EMIT ((%1) | K_GUARD(%7) | K_D(%2) | K_A(%3) | K_C(%4) | K_C0(%5)), %6
%endmacro

; Rd, Ra, c[0x0][off]
%macro K__DAK 6
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_C0 %4
    K_CHECK_GUARD %6
    K_EMIT ((%1) | K_GUARD(%6) | K_D(%2) | K_A(%3) | K_C0(%4)), %5
%endmacro

; Rd, Ra, c[0x0][off], Rc
%macro K__DAKC 7
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_C0 %4
    K_CHECK_REG %5
    K_CHECK_GUARD %7
    K_EMIT ((%1) | K_GUARD(%7) | K_D(%2) | K_A(%3) | K_C0(%4) | K_C(%5)), %6
%endmacro

; Pp, Pq, Ra, imm20, Pr
%macro K__SETP_I 8
    K_CHECK_PRED %2
    K_CHECK_PRED %3
    K_CHECK_REG %4
    K_CHECK_I20 %5
    K_CHECK_GUARD %6
    K_CHECK_GUARD %8
    K_EMIT ((%1) | K_GUARD(%8) | K_P(%2) | K_Q(%3) | K_A(%4) | K_I20(%5) | K_R(%6)), %7
%endmacro

; Pp, Pq, Ra, Rb, Pr
%macro K__SETP 8
    K_CHECK_PRED %2
    K_CHECK_PRED %3
    K_CHECK_REG %4
    K_CHECK_REG %5
    K_CHECK_GUARD %6
    K_CHECK_GUARD %8
    K_EMIT ((%1) | K_GUARD(%8) | K_P(%2) | K_Q(%3) | K_A(%4) | K_B(%5) | K_R(%6)), %7
%endmacro

; Pp, Pq, Ra, c[0x0][off], Pr
%macro K__SETP_C0 8
    K_CHECK_PRED %2
    K_CHECK_PRED %3
    K_CHECK_REG %4
    K_CHECK_C0 %5
    K_CHECK_GUARD %6
    K_CHECK_GUARD %8
    K_EMIT ((%1) | K_GUARD(%8) | K_P(%2) | K_Q(%3) | K_A(%4) | K_C0(%5) | K_R(%6)), %7
%endmacro

; Rd, Ra, shift, Rc (SHF)
%macro K__SHF 7
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_UINT %4, 63, "sm37: SHF shift out of range (0..63)"
    K_CHECK_REG %5
    K_CHECK_GUARD %7
    K_EMIT ((%1) | K_GUARD(%7) | K_D(%2) | K_A(%3) | (((%4) & 63) << 23) | K_C(%5)), %6
%endmacro

; Rd, [Ra+off] with a 32-bit offset (LD), or [Ra+off], Rd (ST)
%macro K__MEM32 6
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_U32 %4
    K_CHECK_GUARD %6
    K_EMIT ((%1) | K_GUARD(%6) | K_D(%2) | K_A(%3) | K_IMM32(%4)), %5
%endmacro

; Rd, [Ra+off] with a 24-bit offset (LDS), or [Ra+off], Rd (STS)
%macro K__MEM24 6
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_OFF24 %4
    K_CHECK_GUARD %6
    K_EMIT ((%1) | K_GUARD(%6) | K_D(%2) | K_A(%3) | K_OFF24(%4)), %5
%endmacro

; ============================================================================
; Moves
; ============================================================================

; K_MOV Rd, Rb, sched [, guard]
%macro K_MOV 3-4 PRED_PT
    K__DB 0xe4c03c0000000002, %1, %2, %3, %4
%endmacro

; K_SEL Rd, Ra, Rb, Pr, sched [, guard] - Rd = Pr ? Ra : Rb
%macro K_SEL 5-6 PRED_PT
    K_CHECK_GUARD %4
    K__DAB (0xe500000000000002 | K_R(%4)), %1, %2, %3, %5, %6
%endmacro

; ============================================================================
; Integer arithmetic and logic
; ============================================================================

; K_IADD Rd, Ra, Rb, sched [, guard]; _CC sets the carry; _X adds it
%macro K_IADD 4-5 PRED_PT
    K__DAB 0xe080000000000002, %1, %2, %3, %4, %5
%endmacro
%macro K_IADD_CC 4-5 PRED_PT
    K__DAB 0xe084000000000002, %1, %2, %3, %4, %5
%endmacro
%macro K_IADD_X 4-5 PRED_PT
    K__DAB 0xe080400000000002, %1, %2, %3, %4, %5
%endmacro
; K_IADD_NA Rd, Ra, Rb, sched [, guard] - IADD Rd, -Ra, Rb: Rb - Ra
%macro K_IADD_NA 4-5 PRED_PT
    K__DAB 0xe090000000000002, %1, %2, %3, %4, %5
%endmacro
; K_IADD_CC_C0 / K_IADD_X_C0 Rd, Ra, off, sched [, guard] - IADD Rd.CC, Ra,
;   c[0x0][off], and IADD.X Rd, Ra, c[0x0][off] (adds the carry)
%macro K_IADD_CC_C0 4-5 PRED_PT
    K__DAK 0x6084000000000002, %1, %2, %3, %4, %5
%endmacro
%macro K_IADD_X_C0 4-5 PRED_PT
    K__DAK 0x6080400000000002, %1, %2, %3, %4, %5
%endmacro
; K_IMUL_C0 Rd, Ra, off, sched [, guard] - IMUL Rd, Ra, c[0x0][off], low 32 bits
%macro K_IMUL_C0 4-5 PRED_PT
    K__DAK 0x61c0180000000002, %1, %2, %3, %4, %5
%endmacro
; K_ICMP_EQ Rd, Ra, Rb, Rc, sched [, guard] - Rd = (Rc == 0) ? Ra : Rb;
; K_ICMP_EQ_C0 Rd, Ra, off, Rc, ... - the same with c[0x0][off] for Rb
%macro K_ICMP_EQ 5-6 PRED_PT
    K__DABC 0xda28000000000002, %1, %2, %3, %4, %5, %6
%endmacro
%macro K_ICMP_EQ_C0 5-6 PRED_PT
    K__DAKC 0x5a28000000000002, %1, %2, %3, %4, %5, %6
%endmacro

; K_IADD32I Rd, Ra, imm32, sched [, guard]; _CC sets the carry
%macro K_IADD32I 4-5 PRED_PT
    K__DAL 0x4000000000000001, %1, %2, %3, %4, %5
%endmacro
%macro K_IADD32I_CC 4-5 PRED_PT
    K__DAL 0x4080000000000001, %1, %2, %3, %4, %5
%endmacro

; K_IMAD_I Rd, Ra, imm20, Rc, sched [, guard] - IMAD Rd, Ra, imm, Rc (signed)
%macro K_IMAD_I 5-6 PRED_PT
    K__DAIC 0xa108000000000001, %1, %2, %3, %4, %5, %6
%endmacro

; K_IMAD_U32_CC_I Rd, Ra, imm20, Rc, sched [, guard]
;   IMAD.U32.U32 Rd.CC, Ra, imm, Rc: low half of a 64-bit address
%macro K_IMAD_U32_CC_I 5-6 PRED_PT
    K__DAIC 0xa004000000000001, %1, %2, %3, %4, %5, %6
%endmacro

; K_IMAD_U32_HI_X_I Rd, Ra, imm20, Rc, sched [, guard]
;   IMAD.U32.U32.HI.X Rd, Ra, imm, Rc: its high half, with the carry
%macro K_IMAD_U32_HI_X_I 5-6 PRED_PT
    K__DAIC 0xa210000000000001, %1, %2, %3, %4, %5, %6
%endmacro

; K_IMAD_U32_CC_R_C0 Rd, Ra, Rb, off, sched [, guard]
;   IMAD.U32.U32 Rd.CC, Ra, Rb, c[0x0][off]
%macro K_IMAD_U32_CC_R_C0 5-6 PRED_PT
    K__DACK 0x9004000000000002, %1, %2, %3, %4, %5, %6
%endmacro

; K_ISCADD_C0 Rd, Ra, off, shift, sched [, guard] - as K_ISCADD_CC_C0, without .CC
%macro K_ISCADD_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_C0 %3
    K_CHECK_GUARD %6
    K_CHECK_UINT %4, 31, "sm37: ISCADD shift out of range (0..31)"
    K_EMIT (0x60c0000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C0(%3) | (((%4) & 31) << 42)), %5
%endmacro

; K_SHR_U32_I Rd, Ra, imm20, sched [, guard]
%macro K_SHR_U32_I 4-5 PRED_PT
    K__DAI 0xc140000000000001, %1, %2, %3, %4, %5
%endmacro
; K_SHL_I Rd, Ra, imm20, sched [, guard]
%macro K_SHL_I 4-5 PRED_PT
    K__DAI 0xc240000000000001, %1, %2, %3, %4, %5
%endmacro

; K_SHF_L Rd, Ra, shift, Rc, sched [, guard] - funnel shifts of Rc:Ra
%macro K_SHF_L 5-6 PRED_PT
    K__SHF 0xb7c0000000000001, %1, %2, %3, %4, %5, %6
%endmacro
%macro K_SHF_R 5-6 PRED_PT
    K__SHF 0xc7c0000000000001, %1, %2, %3, %4, %5, %6
%endmacro

; K_LOP32I_AND Rd, Ra, imm32, sched [, guard]
%macro K_LOP32I_AND 4-5 PRED_PT
    K__DAL 0x2000000000000000, %1, %2, %3, %4, %5
%endmacro

; K_PRMT_I Rd, Ra, imm20, Rc, sched [, guard] - bytes of Rc:Ra, picked by imm
%macro K_PRMT_I 5-6 PRED_PT
    K__DAIC 0xb600000000000001, %1, %2, %3, %4, %5, %6
%endmacro

; K_BFI_I Rd, Ra, imm20, Rc, sched [, guard] - Rc with Ra's low bits inserted;
;   imm holds the position in bits 0-7 and the width in bits 8-15
%macro K_BFI_I 5-6 PRED_PT
    K__DAIC 0xb780000000000001, %1, %2, %3, %4, %5, %6
%endmacro

; K_ISETP_<cond> Pp, Pq, Ra, Rb, Pr, sched [, guard]
;   Pp = (Ra cond Rb) AND Pr, Pq = !(Ra cond Rb) AND Pr; _C0 compares with c[0x0][off]
%macro K_ISETP_NE_AND 6-7 PRED_PT
    K__SETP 0xdb58000000000002, %1, %2, %3, %4, %5, %6, %7
%endmacro
%macro K_ISETP_NE_AND_C0 6-7 PRED_PT
    K__SETP_C0 0x5b58000000000002, %1, %2, %3, %4, %5, %6, %7
%endmacro
%macro K_ISETP_GE_U32_AND 6-7 PRED_PT
    K__SETP 0xdb60000000000002, %1, %2, %3, %4, %5, %6, %7
%endmacro
%macro K_ISETP_GE_U32_AND_C0 6-7 PRED_PT
    K__SETP_C0 0x5b60000000000002, %1, %2, %3, %4, %5, %6, %7
%endmacro
%macro K_ISETP_GE_U32_AND_I 6-7 PRED_PT
    K__SETP_I 0xb360000000000001, %1, %2, %3, %4, %5, %6, %7
%endmacro

; ============================================================================
; FP32 arithmetic and conversions (round to nearest even, no .FTZ)
; ============================================================================

; K_FADD Rd, Ra, Rb, sched [, guard]; K_FMUL the same
%macro K_FADD 4-5 PRED_PT
    K__DAB 0xe2c0000000000002, %1, %2, %3, %4, %5
%endmacro
%macro K_FMUL 4-5 PRED_PT
    K__DAB 0xe340000000000002, %1, %2, %3, %4, %5
%endmacro
; K_FSUB Rd, Ra, Rb (FADD Rd, Ra, -Rb), K_FRSUB Rd, Ra, Rb (FADD Rd, -Ra, Rb),
; K_FADD_S (FADD.S: ends an SSY region)
%macro K_FSUB 4-5 PRED_PT
    K__DAB 0xe2c1000000000002, %1, %2, %3, %4, %5
%endmacro
%macro K_FRSUB 4-5 PRED_PT
    K__DAB 0xe2c8000000000002, %1, %2, %3, %4, %5
%endmacro
%macro K_FADD_S 4-5 PRED_PT
    K__DAB (0xe2c0000000000002 | K_SYNC), %1, %2, %3, %4, %5
%endmacro
; K_FMUL_C0 Rd, Ra, off, sched [, guard] - FMUL Rd, Ra, c[0x0][off]
%macro K_FMUL_C0 4-5 PRED_PT
    K__DAK 0x6340000000000002, %1, %2, %3, %4, %5
%endmacro
; K_FMNMX Rd, Ra, Rb, Pr, sched [, guard] - min(Ra, Rb) if Pr, else max
%macro K_FMNMX 5-6 PRED_PT
    K_CHECK_GUARD %4
    K__DAB (0xe300000000000002 | K_R(%4)), %1, %2, %3, %5, %6
%endmacro

; K_FADD_I Rd, Ra, fimm, sched [, guard] - Ra + an FP32 immediate whose low
;   12 bits are zero
%macro K_FADD_I 4-5 PRED_PT
    K__DAF 0xc2c0000000000001, %1, %2, %3, %4, %5
%endmacro

; K_FMUL32I Rd, Ra, imm32, sched [, guard] - Ra times any FP32 immediate
%macro K_FMUL32I 4-5 PRED_PT
    K__DAL 0x2000000000000002, %1, %2, %3, %4, %5
%endmacro

; K_FMNMX_I Rd, Ra, fimm, Pr, sched [, guard] - min(Ra, fimm) if Pr, else
;   max; NaN gives the other operand. PRED_PT is min, PRED_NPT max.
%macro K_FMNMX_I 5-6 PRED_PT
    K_CHECK_GUARD %4
    K__DAF (0xc300000000000001 | K_R(%4)), %1, %2, %3, %5, %6
%endmacro

; K_FFMA Rd, Ra, Rb, Rc, sched [, guard] - Ra * Rb + Rc, rounded once
%macro K_FFMA 5-6 PRED_PT
    K__DABC 0xcc00000000000002, %1, %2, %3, %4, %5, %6
%endmacro

; K_FFMA_R_C0 Rd, Ra, Rb, off, sched [, guard] - FFMA Rd, Ra, Rb, c[0x0][off]
%macro K_FFMA_R_C0 5-6 PRED_PT
    K__DACK 0x8c00000000000002, %1, %2, %3, %4, %5, %6
%endmacro

; K_FSETP_<cond>_<op> Pp, Pq, Ra, Rb, Pr, sched [, guard]
;   Pp = (Ra cond Rb) op Pr, Pq = !(Ra cond Rb) op Pr; ordered: false on NaN
%macro K_FSETP_GT_AND 6-7 PRED_PT
    K__SETP 0xdda0000000000002, %1, %2, %3, %4, %5, %6, %7
%endmacro
%macro K_FSETP_GT_OR 6-7 PRED_PT
    K__SETP 0xdda1000000000002, %1, %2, %3, %4, %5, %6, %7
%endmacro
%macro K_FSETP_EQ_AND 6-7 PRED_PT
    K__SETP 0xdd90000000000002, %1, %2, %3, %4, %5, %6, %7
%endmacro

; K_MUFU_RSQ Rd, Ra, sched [, guard] - approximate 1 / sqrt(Ra)
%macro K_MUFU_RSQ 3-4 PRED_PT
    K__DA 0x8400000002800002, %1, %2, %3, %4
%endmacro

; K_MUFU_EX2 Rd, Ra, sched [, guard] - approximate 2^Ra, after K_RRO_EX2;
; K_MUFU_RCP Rd, Ra, sched [, guard] - approximate 1 / Ra
%macro K_MUFU_EX2 3-4 PRED_PT
    K__DA 0x8400000001000002, %1, %2, %3, %4
%endmacro
%macro K_MUFU_RCP 3-4 PRED_PT
    K__DA 0x8400000002000002, %1, %2, %3, %4
%endmacro

; K_RRO_EX2 Rd, Rb, sched [, guard] - range reduction before MUFU.EX2
%macro K_RRO_EX2 3-4 PRED_PT
    K__DB 0xe480040000000002, %1, %2, %3, %4
%endmacro

; K_I2F_F32_S32 Rd, Rb, sched [, guard]
%macro K_I2F_F32_S32 3-4 PRED_PT
    K__DB 0xe5c000000000a802, %1, %2, %3, %4
%endmacro

; K_I2F_F32_S8 Rd, Rb, byte, sched [, guard] - byte 0..3 of Rb, signed
%macro K_I2F_F32_S8 4-5 PRED_PT
    K_CHECK_UINT %3, 3, "sm37: byte select out of range (0..3)"
    K__DB (0xe5c0000000008802 | ((%3) << 44)), %1, %2, %4, %5
%endmacro

; K_F2F_F32_F16 Rd, Rb, sched [, guard] - the low half of Rb, half to float
%macro K_F2F_F32_F16 3-4 PRED_PT
    K__DB 0xe540000000001802, %1, %2, %3, %4
%endmacro

; ============================================================================
; Memory: generic (LD/ST), global through the texture path (LDG), shared
; (LDS/STS), and shuffles. A 64-bit address is in Ra:Ra+1.
; ============================================================================

; K_LD_E Rd, Ra, off, sched [, guard] - LD.E Rd, [Ra+off]
%macro K_LD_E 4-5 PRED_PT
    K_CHECK_VEC %2, 2
    K__MEM32 0xc480000000000000, %1, %2, %3, %4, %5
%endmacro

; K_ST_E_128 Ra, off, Rs, sched [, guard] - ST.E.128 [Ra+off], Rs..Rs+3
%macro K_ST_E_128 4-5 PRED_PT
    K_CHECK_VEC %1, 2
    K_CHECK_VEC %3, 4
    K__MEM32 0xe680000000000000, %3, %1, %2, %4, %5
%endmacro
; K_ST_E_64 Ra, off, Rs, sched [, guard] - ST.E.64 [Ra+off], Rs:Rs+1;
; K_ST_E_64_S adds .S
%macro K_ST_E_64 4-5 PRED_PT
    K_CHECK_VEC %1, 2
    K_CHECK_VEC %3, 2
    K__MEM32 0xe580000000000000, %3, %1, %2, %4, %5
%endmacro
%macro K_ST_E_64_S 4-5 PRED_PT
    K_CHECK_VEC %1, 2
    K_CHECK_VEC %3, 2
    K__MEM32 (0xe580000000000000 | K_SYNC), %3, %1, %2, %4, %5
%endmacro
; K_LD_E_128 Rd, Ra, off, sched [, guard] - LD.E.128 Rd..Rd+3, [Ra+off]
%macro K_LD_E_128 4-5 PRED_PT
    K_CHECK_VEC %1, 4
    K_CHECK_VEC %2, 2
    K__MEM32 0xc680000000000000, %1, %2, %3, %4, %5
%endmacro

; K_LDG_E_<size>_<cache> Rd, Ra, sched [, guard] - LDG.E... Rd, [Ra]
;   .T and .P are cache hints; .128 loads Rd..Rd+3, .64 Rd..Rd+1
%macro K_LDG_E_128_P 3-4 PRED_PT
    K_CHECK_VEC %1, 4
    K_CHECK_VEC %2, 2
    K__DA 0x600310be7f800001, %1, %2, %3, %4
%endmacro
%macro K_LDG_E_128_T 3-4 PRED_PT
    K_CHECK_VEC %1, 4
    K_CHECK_VEC %2, 2
    K__DA 0x600310bd7f800001, %1, %2, %3, %4
%endmacro
%macro K_LDG_E_64_T 3-4 PRED_PT
    K_CHECK_VEC %1, 2
    K_CHECK_VEC %2, 2
    K__DA 0x6002908d7f800001, %1, %2, %3, %4
%endmacro
%macro K_LDG_E_64_P 3-4 PRED_PT
    K_CHECK_VEC %1, 2
    K_CHECK_VEC %2, 2
    K__DA 0x6002908e7f800001, %1, %2, %3, %4
%endmacro
%macro K_LDG_E_U16_P 3-4 PRED_PT
    K_CHECK_VEC %2, 2
    K__DA 0x600110867f800001, %1, %2, %3, %4
%endmacro
%macro K_LDG_E_U16_T 3-4 PRED_PT
    K_CHECK_VEC %2, 2
    K__DA 0x600110857f800001, %1, %2, %3, %4
%endmacro
%macro K_LDG_E_S8_T 3-4 PRED_PT
    K_CHECK_VEC %2, 2
    K__DA 0x600090857f800001, %1, %2, %3, %4
%endmacro

; K_LDS Rd, Ra, off, sched [, guard] - LDS Rd, [Ra+off]
%macro K_LDS 4-5 PRED_PT
    K__MEM24 0x7a60000000000002, %1, %2, %3, %4, %5
%endmacro
; K_LDS_128 Rd, Ra, off, sched [, guard] - LDS.128 Rd..Rd+3, [Ra+off]
%macro K_LDS_128 4-5 PRED_PT
    K_CHECK_VEC %1, 4
    K__MEM24 0x7a70000000000002, %1, %2, %3, %4, %5
%endmacro

; K_STS Ra, off, Rs, sched [, guard] - STS [Ra+off], Rs; K_STS_S adds .S
%macro K_STS 4-5 PRED_PT
    K__MEM24 0x7ae0000000000002, %3, %1, %2, %4, %5
%endmacro
%macro K_STS_S 4-5 PRED_PT
    K__MEM24 (0x7ae0000000000002 | K_SYNC), %3, %1, %2, %4, %5
%endmacro
; K_STS_64 Ra, off, Rs, sched [, guard] - STS.64 [Ra+off], Rs:Rs+1
%macro K_STS_64 4-5 PRED_PT
    K_CHECK_VEC %3, 2
    K__MEM24 0x7ae8000000000002, %3, %1, %2, %4, %5
%endmacro

; K_SHFL_BFLY_I Pz, Rd, Ra, lane, clamp, sched [, guard]
;   SHFL.BFLY Pz, Rd, Ra, lane, clamp: Rd = Ra of the lane at laneid ^ lane
%macro K_SHFL_BFLY_I 6-7 PRED_PT
    K_CHECK_PRED %1
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_UINT %4, 31, "sm37: SHFL lane out of range (0..31)"
    K_CHECK_UINT %5, 0x1fff, "sm37: SHFL clamp out of range (0..0x1fff)"
    K_CHECK_GUARD %7
    K_EMIT (0x7880000780000002 | K_GUARD(%7) | K_Z(%1) | K_D(%2) | K_A(%3) | ((%4) << 23) | ((%5) << 37)), %6
%endmacro

%endif
