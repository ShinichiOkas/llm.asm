%ifndef SASS_SM86_INC
%define SASS_SM86_INC
; ============================================================================
; sass_sm86.inc - Complete Pure NASM Macro-Assembler for NVIDIA Ampere SM86
;                 (GA102: RTX 3090 / RTX 3080 Ti) Native SASS Machine Code
;
; Zero nvcc. Zero ptxas. Zero CUDA Toolkit.
; Every 128-bit Ampere SM86 SASS instruction (dq lo, hi) is encoded directly
; by NASM macros and verified 1:1 against NVIDIA's nvdisasm -b SM86.
; ============================================================================

; --- Register aliases ---
%define R0   0
%define R1   1
%define R2   2
%define R3   3
%define R4   4
%define R5   5
%define R6   6
%define R7   7
%define R8   8
%define R9   9
%define R10  10
%define R11  11
%define R12  12
%define R13  13
%define R14  14
%define R15  15
%define R16  16
%define R17  17
%define R18  18
%define R19  19
%define R20  20
%define R21  21
%define R22  22
%define R23  23
%define R24  24
%define R25  25
%define R26  26
%define R27  27
%define R28  28
%define R29  29
%define R30  30
%define R31  31
%define R32  32
%define R33  33
%define R34  34
%define R35  35
%define R36  36
%define R37  37
%define R38  38
%define R39  39
%define R40  40
%define R41  41
%define R42  42
%define R43  43
%define R44  44
%define R45  45
%define R46  46
%define R47  47
%define R48  48
%define R49  49
%define R50  50
%define R51  51
%define R52  52
%define R53  53
%define R54  54
%define R55  55
%define R56  56
%define R57  57
%define R58  58
%define R59  59
%define R60  60
%define R61  61
%define R62  62
%define R63  63
%define R64  64
%define R65  65
%define R66  66
%define R67  67
%define R68  68
%define R69  69
%define R70  70
%define R71  71
%define R72  72
%define R73  73
%define R74  74
%define R75  75
%define R76  76
%define R77  77
%define R78  78
%define R79  79
%define R80  80
%define R81  81
%define R82  82
%define R83  83
%define R84  84
%define R85  85
%define R86  86
%define R87  87
%define R88  88
%define R89  89
%define R90  90
%define R91  91
%define R92  92
%define R93  93
%define R94  94
%define R95  95
%define R96  96
%define R97  97
%define R98  98
%define R99  99
%define R100 100
%define R101 101
%define R102 102
%define R103 103
%define R104 104
%define R105 105
%define R106 106
%define R107 107
%define R108 108
%define R109 109
%define R110 110
%define R111 111
%define R112 112
%define R113 113
%define R114 114
%define R115 115
%define R116 116
%define R117 117
%define R118 118
%define R119 119
%define R120 120
%define R121 121
%define R122 122
%define R123 123
%define R124 124
%define R125 125
%define R126 126
%define R127 127
%define RZ   255

; --- Predicate guard values (lo[15:12]) ---
%define PRED_P0   0
%define PRED_P1   1
%define PRED_P2   2
%define PRED_P3   3
%define PRED_P4   4
%define PRED_P5   5
%define PRED_P6   6
%define PRED_PT   7
%define PRED_NP0  8
%define PRED_NP1  9
%define PRED_NP2  10
%define PRED_NP3  11
%define PRED_NP4  12
%define PRED_NP5  13
%define PRED_NP6  14

; --- Predicate register indices ---
%define P0   0
%define P1   1
%define P2   2
%define P3   3
%define P4   4
%define P5   5
%define P6   6
%define PT   7

; --- Comparison codes for ISETP / FSETP ---
%define CMP_LT  1
%define CMP_EQ  2
%define CMP_LE  3
%define CMP_GT  4
%define CMP_NE  5
%define CMP_GE  6

; --- Special registers for S2R ---
%define SR_LANEID   0x00
%define SR_TID_X    0x21
%define SR_TID_Y    0x22
%define SR_TID_Z    0x23
%define SR_CTAID_X  0x25
%define SR_CTAID_Y  0x26
%define SR_CTAID_Z  0x27

; --- LOP3 truth table constants ---
%define LOP3_AND    0xc0
%define LOP3_OR     0xfc
%define LOP3_XOR    0x3c

; --- MUFU subop codes (hi[13:10]) ---
%define MUFU_COS    0
%define MUFU_SIN    1
%define MUFU_EX2    2
%define MUFU_LG2    3
%define MUFU_RCP    4
%define MUFU_RSQ    5

; --- Scoreboard control word (hi[63:41]) ---
; SASS_CTRL(stall, yield, wr_bar, rd_bar, wait_mask)
;   stall: 0..15, yield: 1=no-yield / 0=yield, wr_bar: 0..5 (7=none),
;   rd_bar: 0..5 (7=none), wait_mask: 6-bit mask (bit b waits barrier b)
%ifdef SASS_SM120
; SM120 registers a scoreboard one cycle later than SM86: an instruction that sets a
; write/read barrier must stall >= 2 before the next instruction may wait on it.
%define SASS_STALL(st, wr, rd) ((st) + ((((st) & 15) < 2) && ((((wr) & 7) != 7) || (((rd) & 7) != 7))) * (2 - ((st) & 15)))
%else
%define SASS_STALL(st, wr, rd) (st)
%endif
; SM120 dependent-issue latency is 5 cycles when the producer or the consumer runs on the
; ALU pipe (IADD3, LOP3, SHF, FMNMX, F2FP, ...) and for an IMAD.WIDE feeding an address;
; FMA -> FMA stays 4 (ptxas 13.1 sm_120 schedules). Sites the SM86 schedule packs tighter
; than that pad the producer's stall by n on SM120 only, so SM86 bytes are unchanged.
%ifdef SASS_SM120
%define PAD120(st, n) ((st) + (n))
%else
%define PAD120(st, n) (st)
%endif
%define SASS_CTRL(st, yld, wr, rd, wt) (((SASS_STALL(st, wr, rd) & 15) << 41) | (((yld) & 1) << 45) | (((wr) & 7) << 46) | (((rd) & 7) << 49) | (((wt) & 63) << 52))

%define CTRL_ALU(st)                SASS_CTRL(st, 1, 7, 7, 0)
%define CTRL_YLD(st)                SASS_CTRL(st, 0, 7, 7, 0)
%define CTRL_WAIT(wt, st)           SASS_CTRL(st, 1, 7, 7, wt)
%define CTRL_WAIT_YLD(wt, st)       SASS_CTRL(st, 0, 7, 7, wt)
%define CTRL_WR(bar, st)            SASS_CTRL(st, 1, bar, 7, 0)
%define CTRL_WR_WAIT(bar, wt, st)   SASS_CTRL(st, 1, bar, 7, wt)
%define CTRL_RD(bar, st)            SASS_CTRL(st, 1, 7, bar, 0)
%define CTRL_RD_WAIT(bar, wt, st)   SASS_CTRL(st, 1, 7, bar, wt)
%define CTRL_WR_RD_WAIT(w, r, wt, st) SASS_CTRL(st, 1, w, r, wt)

; SM120 decoupled instructions (STS/STG data, LDG/LDS/LDSM address, SHFL source) read
; their registers when their pipe serves them, not at issue. An instruction that may
; overwrite such a register sets a read barrier with RB120 and the overwriting
; instruction waits on it with WB120. Both are no-ops on SM86 (7 = no barrier, 0 = no wait).
%ifdef SASS_SM120
%define RB120(bar)  (bar)
%define WB120(mask) (mask)
%else
%define RB120(bar)  7
%define WB120(mask) 0
%endif

; Constant bank 0 offset encoding: byte_off (4-byte aligned) -> lo[53:40]
%define CBUF0_ENC(off) ((((off) >> 2) & 0x3fff) << 40)

; Blackwell SM120 (-DSASS_SM120): the macros below keep their SM86 operands and
; differ only in encoding. Uniform register index widened 6 -> 8 bits (URZ 63 -> 255),
; BRA offset is in 4-byte units split over lo[23:16] and [81:34], ALU ops lost the
; c[] operand form (S_MOV_C0 becomes LDC + scoreboard wait), IMNMX became VIMNMX.
; See 00-engine/PORTING_SM120.md.
%ifdef SASS_SM120
%define S_URZ 0xff
%else
%define S_URZ 0x3f
%endif

; ============================================================================
; 1. Control Flow, Barriers & System Registers
; ============================================================================

; S_NOP [ctrl]
%macro S_NOP 0-1 CTRL_ALU(1)
    dq (0x7918)
    dq (%1)
%endmacro

; S_CCTL_IVALL [ctrl] - invalidate every L1 data cache line (CCTL.IVALL, as
; ptxas emits after ld.acquire.gpu; encoding taken from sm_120 ptxas output)
%macro S_CCTL_IVALL 0-1 CTRL_ALU(2)
    dq 0x00000000ff00798f
    dq (0x0000000002000000 | (%1))
%endmacro

; SM120 only, encodings taken from sm_120 ptxas 13.1 output.
; fence.acq_rel.gpu without its trailing CCTL.IVALL: MEMBAR.ALL.GPU, ERRBAR, CGAERRBAR.
%macro S_MEMBAR_ALL_GPU 0-1 CTRL_ALU(6)
    dq 0x0000000000007992
    dq (0x000000000000a000 | (%1))
%endmacro

%macro S_ERRBAR 0-1 CTRL_YLD(0)
    dq 0x00000000000079ab
    dq (%1)
%endmacro

%macro S_CGAERRBAR 0-1 CTRL_ALU(6)
    dq 0x00000000000075ab
    dq (%1)
%endmacro

; S_ATOMG_E_INC_STRONG_GPU Rd, Ra64, Rb, ctrl [, pred]  (atom.global.inc.u32:
; Rd = [Ra]; [Ra] = (Rd >= Rb) ? 0 : Rd + 1, at L2; variable latency -> set wr_bar)
%macro S_ATOMG_E_INC_STRONG_GPU 4-5 PRED_PT
    dq (0x80000000000009a8 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000099ef100 | S_URZ | (%4))
%endmacro

; S_LDG_E_STRONG_GPU Rd, Ra64, imm24, ctrl [, pred]  (ld.relaxed.gpu: served by L2, not L1)
%macro S_LDG_E_STRONG_GPU 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1ef900 | (%4))
%endmacro
%macro S_LDG_E_64_STRONG_GPU 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1efb00 | (%4))
%endmacro
%macro S_LDG_E_128_STRONG_GPU 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1efd00 | (%4))
%endmacro

; S_EXIT [pred, ctrl]
%macro S_EXIT 0-2 PRED_PT, CTRL_ALU(5)
    dq (0x094d | (((%1) & 15) << 12))
    dq (0x0000000003800000 | (%2))
%endmacro

; S_END_KERNEL - Self-branch sentinel + 128B NOP pad for instruction prefetcher
%macro S_END_KERNEL 0
%ifdef SASS_SM120
    dq 0xfffffffc00fc7947
%else
    dq 0xfffffff000007947
%endif
    dq 0x000fc0000383ffff
    %rep 8
        S_NOP CTRL_YLD(0)
    %endrep
%endmacro

; S_BRA target_label [, pred, ctrl]
; Relative 50-bit signed byte offset from next instruction (instr_start + 16).
; Note: in the 2nd dq, $ is instr_start + 8, so next_pc is ($ + 8).
%macro S_BRA 1-3 PRED_PT, CTRL_ALU(5)
%ifdef SASS_SM120
    dq (0x0947 | (((%2) & 15) << 12) | (((((%1) - ($ + 16)) >> 2) & 0xff) << 16) | (((((%1) - ($ + 16)) >> 10) & 0x3fffffff) << 34))
    dq (0x0000000003800000 | ((((%1) - ($ + 8)) >> 40) & 0x3ffff) | (%3))
%else
    dq (0x0947 | (((%2) & 15) << 12) | ((((%1) - ($ + 16)) & 0xffffffff) << 32))
    dq (0x0000000003800000 | ((((%1) - ($ + 8)) >> 32) & 0x3ffff) | (%3))
%endif
%endmacro

; S_BAR_SYNC [ctrl] - CTA-wide thread barrier (BAR.SYNC 0x0)
; ptxas emits bar.sync as BAR.SYNC.DEFER_BLOCKING (high-word bit 16) for sm_86 and
; sm_120. SM86 runs the plain form correctly. On SM120 the plain form gave wrong
; Qwen3-4B-Q4_K_M batched-prefill tokens in ~20% of runs (~5% with the bit), so
; SM120 sets it.
%ifdef SASS_SM120
%define BAR_SYNC_DEFER (1 << 16)
%else
%define BAR_SYNC_DEFER 0
%endif
%macro S_BAR_SYNC 0-1 CTRL_ALU(6)
    dq 0x0000000000007b1d
    dq (%1) | BAR_SYNC_DEFER
%endmacro

; S_S2R Rd, SR_*, ctrl [, pred]  (variable latency -> set write barrier!)
%macro S_S2R 3-4 PRED_PT
    dq (0x0919 | (((%4) & 15) << 12) | (((%1) & 255) << 16))
    dq ((((%2) & 255) << 8) | (%3))
%endmacro

; ============================================================================
; 2. Data Movement & Constant Bank 0 Loads
; ============================================================================

; S_MOV_C0 Rd, c0_byte_off, ctrl [, pred]
; SM120: LDC Rd, c[0x0][off] on scoreboard 5 (keeps ctrl's wait mask), then a NOP
; that waits on it with ctrl's stall/yield, so callers keep fixed-latency semantics.
%macro S_MOV_C0 3-4 PRED_PT
%ifdef SASS_SM120
    dq (0x0b82 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | CBUF0_ENC(%2))
    dq (0x0000000000000800 | ((%3) & (63 << 52)) | SASS_CTRL(2, 1, 5, 7, 0))
    dq 0x7918
    dq (((%3) & (31 << 41)) | SASS_CTRL(0, 0, 7, 7, 0x20))
%else
    dq (0x0624 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | CBUF0_ENC(%2))
    dq (0x00000000078e00ff | (%3))
%endif
%endmacro

; S_MOV_I Rd, imm32, ctrl [, pred]
%macro S_MOV_I 3-4 PRED_PT
    dq (0x0424 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | (((%2) & 0xffffffff) << 32))
    dq (0x00000000078e00ff | (%3))
%endmacro

; S_MOV_R Rd, Ra, ctrl [, pred]
%macro S_MOV_R 3-4 PRED_PT
    dq (0x0210 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (255 << 32))
    dq (0x0000000007ffe0ff | (%3))
%endmacro

; S_SEL_R Rd, Ra, Rb, Psrc, ctrl [, pred]  (Rd = Psrc ? Ra : Rb)
%macro S_SEL_R 5-6 PRED_PT
    dq (0x0207 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq ((((%4) & 7) << 23) | (%5))
%endmacro

; ============================================================================
; 3. Integer ALU, Bitwise, Shifts, Byte Permute & DP4A
; ============================================================================

; S_IADD3_R Rd, Ra, Rb, Rc, ctrl [, pred]
%macro S_IADD3_R 5-6 PRED_PT
    dq (0x0210 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000007ffe000 | ((%4) & 255) | (%5))
%endmacro

; S_IADD3_I Rd, Ra, imm32, Rc, ctrl [, pred]
%macro S_IADD3_I 5-6 PRED_PT
    dq (0x0810 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000007ffe000 | ((%4) & 255) | (%5))
%endmacro

; S_ISUB_R Rd, Ra, Rb, ctrl [, pred]  (IADD3 Rd, Ra, RZ, -Rb; hi[11]=0x800 negates Rc!)
; Verified: IADD3 R5, R0, c[0][0x168], -R5 => hi=0x000fca0007ffe805
%macro S_ISUB_R 4-5 PRED_PT
    dq (0x0210 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (255 << 32))
    dq (0x0000000007ffe800 | ((%3) & 255) | (%4))
%endmacro

; S_IMAD_R Rd, Ra, Rb, Rc, ctrl [, pred]  (Rd = Ra * Rb + Rc, low 32b)
%macro S_IMAD_R 5-6 PRED_PT
    dq (0x0224 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e0000 | ((%4) & 255) | (%5))
%endmacro

; S_IMAD_I Rd, Ra, imm32, Rc, ctrl [, pred]
%macro S_IMAD_I 5-6 PRED_PT
    dq (0x0824 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e0000 | ((%4) & 255) | (%5))
%endmacro

; S_IMAD_WIDE_U32_I Rd64, Ra, imm32, Rc64, ctrl [, pred]
; 64-bit: (Rd, Rd+1) = u64(Ra) * u64(imm32) + u64(Rc, Rc+1)
%macro S_IMAD_WIDE_U32_I 5-6 PRED_PT
    dq (0x0825 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e0000 | ((%4) & 255) | (%5))
%endmacro

; S_IMAD_WIDE_U32_R Rd64, Ra, Rb, Rc64, ctrl [, pred]
%macro S_IMAD_WIDE_U32_R 5-6 PRED_PT
    dq (0x0225 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e0000 | ((%4) & 255) | (%5))
%endmacro

; S_SHF_R_U32_I Rd, Ra, shift_imm, ctrl [, pred]  (Rd = uint32(Ra) >> shift_imm)
; Verified: SHF.R.U32.HI R11, RZ, 0x5, R18 => lo=0x00000005ff0b7819, hi=0x000fc60000011612
%macro S_SHF_R_U32_I 4-5 PRED_PT
    dq (0x0819 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | (((%3) & 31) << 32))
    dq (0x0000000000011600 | ((%2) & 255) | (%4))
%endmacro

; S_SHL_I Rd, Ra, shift_imm, ctrl [, pred]  (via IMAD Ra * (1 << shift) + RZ)
%macro S_SHL_I 4-5 PRED_PT
    S_IMAD_I %1, %2, (1 << (%3)), RZ, %4, %5
%endmacro

; S_LOP3_I Rd, Ra, imm32, lut8, ctrl [, pred]  (e.g. LOP3_AND=0xc0, LOP3_OR=0xfc, LOP3_XOR=0x3c)
; Verified: LOP3.LUT R0, R10, 0x1f, RZ, 0xc0, !PT => lo=0x0000001f0a007812, hi=0x000fe200078ec0ff
%macro S_LOP3_I 5-6 PRED_PT
    dq (0x0812 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e00ff | (((%4) & 255) << 8) | (%5))
%endmacro

; S_LOP3_R Rd, Ra, Rb, lut8, ctrl [, pred]
%macro S_LOP3_R 5-6 PRED_PT
    dq (0x0212 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e00ff | (((%4) & 255) << 8) | (%5))
%endmacro

; S_PRMT_I Rd, Ra, mode16, Rc, ctrl [, pred]
; Byte extract with sign-extension from Ra (Rc=RZ):
;   byte 0 -> mode 0x8880, byte 1 -> 0x9991, byte 2 -> 0xaaa2, byte 3 -> 0xbbb3
;   zero-extend: 0x4440, 0x4441, 0x4442, 0x4443
; Verified: PRMT R11, R18, 0x9990, RZ => lo=0x00009990120b7816, hi=0x000fe400000000ff
%macro S_PRMT_I 5-6 PRED_PT
    dq (0x0816 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffff) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

; S_IDP4A_S8 Rd, Ra, Rb, Rc, ctrl [, pred]
; 4x int8 dot-product accumulate: Rd = dot4_s8(Ra, Rb) + Rc (1 cycle on Ampere!)
; Verified: IDP.4A.S8.S8 R7, R0, R5, R4 => lo=0x0000000500077226, hi=0x000fe20000000604
%macro S_IDP4A_S8 5-6 PRED_PT
    dq (0x0226 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000600 | ((%4) & 255) | (%5))
%endmacro

; S_IMMA_16832_S8 Rd4, Ra4, Rb2, Rc4_or_RZ, ctrl [, pred]
; Ampere SM86 Tensor Core 16x8x32 INT8 -> INT32 matrix multiply-accumulate (282 TOPS on RTX 3090!)
;   Rd4 (4 aligned regs): D[16x8] s32
;   Ra4 (4 aligned regs): A[16x32] s8 row-major (from LDSM.16.M88.4)
;   Rb2 (2 aligned regs): B[32x8]  s8 col-major (from LDSM.16.M88.2)
;   Rc4 (4 aligned regs or RZ=255 for zero-init): C[16x8] s32
; Fixed latency (~24c on GA102): do NOT set wr_bar; schedule >=24c stall before reading Rd4.
; Verified: IMMA.16832.S8.S8 R8, R4.ROW, R2.COL, RZ => lo=0x0000000204087237, hi=0x001fee0000405cff
%macro S_IMMA_16832_S8 5-6 PRED_PT
    dq (0x0237 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000405c00 | ((%4) & 255) | (%5))
%endmacro

; S_HMMA_16816_F32 Rd4, Ra4, Rb2, Rc4_or_RZ, ctrl [, pred]
; Ampere SM86 Tensor Core 16x8x16 FP16 -> FP32 matrix multiply-accumulate (71 TFLOPS on RTX 3090!)
; Verified against ptxas V12.8.93: HMMA.16816.F32 R12, R12, R4, RZ => lo=0x000000040c0c723c, hi=0x000fe600000018ff
; Fixed latency (~24c): Rd/Ra/Rc 4-aligned (or Rc=RZ=255), Rb 2-aligned, max stall with yield=1 is 12.
%macro S_HMMA_16816_F32 5-6 PRED_PT
    dq (0x023c | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000001800 | ((%4) & 255) | (%5))
%endmacro

; S_F32_TO_F16_PACK Rd, Rhi, Rlo, ctrl [, pred]  (F2FP.PACK_AB: Rlo->low f16, Rhi->high f16)
; Verified against ptxas V12.8.93: F2FP.PACK_AB R34, R14, R15 => lo=0x0000000f0e22723e, hi=...000000ff
%macro S_F32_TO_F16_PACK 4-5 PRED_PT
    dq (0x023e | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000000000ff | (%4))
%endmacro

; S_I2IP_S8_S32_SAT Rd, Rb1, Rb0, Rold, ctrl [, pred]  (saturate & pack 2 s32->s8 + Rold.lo->hi)
; Verified against ptxas V12.8.93: I2IP.S8.S32.SAT R8, R32, R11, RZ => lo=0x0000000b20087239, hi=...000010ff
%macro S_I2IP_S8_S32_SAT 5-6 PRED_PT
    dq (0x0239 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
%ifdef SASS_SM120
    dq (0x0000000000001400 | ((%4) & 255) | (%5))     ; .SAT moved to hi[10]
%else
    dq (0x0000000000001000 | ((%4) & 255) | (%5))
%endif
%endmacro

; S_IMIN_S32_I Rd, Ra, imm32, ctrl [, pred]  (IMNMX Rd, Ra, imm32, PT  => signed min)
; Verified: IMNMX R2, R2, 0x7f, PT => lo=0x0000007f02027817, hi=0x004fc80003800200
%macro S_IMIN_S32_I 4-5 PRED_PT
%ifdef SASS_SM120
    dq (0x0848 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000003fe0100 | (%4))                  ; VIMNMX.S32
%else
    dq (0x0817 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000003800200 | (%4))
%endif
%endmacro

; S_IMAX_S32_I Rd, Ra, imm32, ctrl [, pred]  (IMNMX Rd, Ra, imm32, !PT => signed max)
; Verified: IMNMX R13, R2, -0x7f, !PT => lo=0xffffff81020d7817, hi=0x000fe40007800200
%macro S_IMAX_S32_I 4-5 PRED_PT
%ifdef SASS_SM120
    dq (0x0848 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000007fe0100 | (%4))                  ; VIMNMX.S32
%else
    dq (0x0817 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000007800200 | (%4))
%endif
%endmacro

; S_ISETP_U32_R cmp, Pd, Ra, Rb, ctrl [, pred]
; Verified: ISETP.GE.U32.AND P0, PT, R4, R7, PT => lo=0x000000070400720c, hi=0x008fc80003f06070
%macro S_ISETP_U32_R 5-6 PRED_PT
    dq (0x020c | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000003f00070 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

; S_ISETP_U32_I cmp, Pd, Ra, imm32, ctrl [, pred]
%macro S_ISETP_U32_I 5-6 PRED_PT
    dq (0x080c | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 0xffffffff) << 32))
    dq (0x0000000003f00070 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

; S_ISETP_S32_R cmp, Pd, Ra, Rb, ctrl [, pred] (bit 9 = 0x200 => signed S32!)
%macro S_ISETP_S32_R 5-6 PRED_PT
    dq (0x020c | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000003f00270 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

; S_ISETP_S32_I cmp, Pd, Ra, imm32, ctrl [, pred]
%macro S_ISETP_S32_I 5-6 PRED_PT
    dq (0x080c | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 0xffffffff) << 32))
    dq (0x0000000003f00270 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

; ============================================================================
; 4. FP32 / FP16 ALU, Conversions & SFU (MUFU)
; ============================================================================

; S_I2F_S32 Rd, Ra, ctrl [, pred]  (I2FP.F32.S32 Rd, Ra)
; Verified: I2FP.F32.S32 R4, R4 => lo=0x0000000400047245, hi=0x004fe20000201400
%macro S_I2F_S32 3-4 PRED_PT
    dq (0x0245 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000201400 | (%3))
%endmacro

; S_F2I_S32_RN Rd, Ra, ctrl [, pred]  (F2I.NTZ: round to nearest even int32; .NTZ is not a
; rounding mode, F2I.TRUNC.NTZ sets the rounding field to 3 -> variable latency, set wr_bar!)
; Verified: F2I.NTZ R17, R15 => lo=0x0000000f00117305, hi=0x000e220000203100
%macro S_F2I_S32_RN 3-4 PRED_PT
    dq (0x0305 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000203100 | (%3))
%endmacro

; S_F16_TO_F32_H0 Rd, Ra, ctrl [, pred]  (HADD2.F32 Rd, -RZ, Ra.H0_H0 - low 16b FP16 -> FP32)
; Verified: lo=0x20000002ff007230, hi=0x000fe40000004100
%macro S_F16_TO_F32_H0 3-4 PRED_PT
    dq (0x20000000ff000230 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000004100 | (%3))
%endmacro

; S_F16_TO_F32_H1 Rd, Ra, ctrl [, pred]  (HADD2.F32 Rd, -RZ, Ra.H1_H1 - high 16b FP16 -> FP32)
; Verified: lo=0x30000002ff0b7230, hi=0x000fc60000004100
%macro S_F16_TO_F32_H1 3-4 PRED_PT
    dq (0x30000000ff000230 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000004100 | (%3))
%endmacro

; S_FADD_R Rd, Ra, Rb, ctrl [, pred]
%macro S_FADD_R 4-5 PRED_PT
    dq (0x0221 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

; S_FSUB_R Rd, Ra, Rb, ctrl [, pred]  (FADD Rd, Ra, -Rb; lo[63]=1 negates Rb!)
%macro S_FSUB_R 4-5 PRED_PT
    dq (0x8000000000000221 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

; S_FADD_I Rd, Ra, f32_hex, ctrl [, pred]
; Verified: FADD R0, R0, 1 => lo=0x3f80000000007421, hi=0x000fe20000000000
%macro S_FADD_I 4-5 PRED_PT
    dq (0x0421 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (%4)
%endmacro

; S_FMUL_R Rd, Ra, Rb, ctrl [, pred]
; Verified: FMUL R7, R4, R7 => lo=0x0000000704077220, hi=0x000fe20000400000
%macro S_FMUL_R 4-5 PRED_PT
    dq (0x0220 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000400000 | (%4))
%endmacro

; S_FMUL_I Rd, Ra, f32_hex, ctrl [, pred]
; Verified: FMUL R7, R7, 0.5 => lo=0x3f00000007078820, hi=0x000fc80000400000
%macro S_FMUL_I 4-5 PRED_PT
    dq (0x0820 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000000400000 | (%4))
%endmacro

; S_FFMA_R Rd, Ra, Rb, Rc, ctrl [, pred]  (Rd = Ra * Rb + Rc)
%macro S_FFMA_R 5-6 PRED_PT
    dq (0x0223 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

; S_FFMA_I Rd, Ra, f32_hex, Rc, ctrl [, pred]  (Rd = Ra * imm32 + Rc)
%macro S_FFMA_I 5-6 PRED_PT
    dq (0x0823 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

; S_FMAX_R Rd, Ra, Rb, ctrl [, pred]  (FMNMX Rd, Ra, Rb, !PT)
%macro S_FMAX_R 4-5 PRED_PT
    dq (0x0209 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000007800000 | (%4))
%endmacro

; S_FMIN_R Rd, Ra, Rb, ctrl [, pred]  (FMNMX Rd, Ra, Rb, PT)
%macro S_FMIN_R 4-5 PRED_PT
    dq (0x0209 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000003800000 | (%4))
%endmacro

; S_FMAX_ABS_R Rd, Ra, Rb, ctrl [, pred]  (FMNMX Rd, Ra, |Rb|, !PT)
%macro S_FMAX_ABS_R 4-5 PRED_PT
    dq (0x4000000000000209 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000007800000 | (%4))
%endmacro

; S_FSETP_R cmp, Pd, Ra, Rb, ctrl [, pred]
; Verified: FSETP.GT.AND P0, PT, R0, R5, PT => lo=0x000000050000720b, hi=0x004fc80003f04000
%macro S_FSETP_R 5-6 PRED_PT
    dq (0x020b | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000003f00000 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

; S_FSEL_R Rd, Ra, Rb, Psrc, ctrl [, pred]  (Rd = Psrc ? Ra : Rb)
%macro S_FSEL_R 5-6 PRED_PT
    dq (0x0208 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq ((((%4) & 7) << 23) | (%5))
%endmacro

; S_MUFU op, Rd, Ra, ctrl [, pred]  (variable latency -> set wr_bar!)
; Verified: COS=0(0x0000), SIN=1(0x0400), EX2=2(0x0800), LG2=3(0x0c00), RCP=4(0x1000), RSQ=5(0x1400)
%macro S_MUFU 4-5 PRED_PT
    dq (0x0308 | (((%5) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 32))
    dq ((((%1) & 15) << 10) | (%4))
%endmacro

; ============================================================================
; 5. Warp Shuffles (Variable Latency -> set wr_bar!)
; ============================================================================

; S_SHFL_BFLY Rd, Ra, lane_xor_imm5, ctrl [, pred]
; Verified: SHFL.BFLY PT, R3, R3, imm, 0x1f
%macro S_SHFL_BFLY 4-5 PRED_PT
    dq (0x0c001f0000000f89 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 31) << 53))
    dq (0x00000000000e0000 | (%4))
%endmacro

; S_SHFL_IDX Rd, Ra, src_lane_imm5, ctrl [, pred]
%macro S_SHFL_IDX 4-5 PRED_PT
    dq (0x00001f0000000f89 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 31) << 53))
    dq (0x00000000000e0000 | (%4))
%endmacro

; ============================================================================
; 6. Global & Shared Memory Loads / Stores (Variable Latency -> set wr_bar!)
; ============================================================================

; LDG.E size codes in hi[11:9]:
;   S8=0x1300, U16=0x1500, 32=0x1900, 64=0x1b00, 128=0x1d00
;   lo[37:32] = 0x3f (URZ = zero uniform descriptor register!); SM120: lo[39:32] = 0xff
;   (Never leave lo[37:32]=0x00/0x04 unless UR0/UR4 was initialized via ULDC.64!)
%macro S_LDG_E_S8 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1300 | (%4))
%endmacro

%macro S_LDG_E_U16 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1500 | (%4))
%endmacro

%macro S_LDG_E 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1900 | (%4))
%endmacro

%macro S_LDG_E_64 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1b00 | (%4))
%endmacro

%macro S_LDG_E_128 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1d00 | (%4))
%endmacro

; STG.E [Ra64 + imm24], Rb, ctrl [, pred]  (hi[5:0] = 0x3f = URZ!)
%macro S_STG_E_U8 4-5 PRED_PT
    dq (0x0986 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000c101100 | S_URZ | (%4))
%endmacro

%macro S_STG_E_U16 4-5 PRED_PT
    dq (0x0986 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000c101500 | S_URZ | (%4))
%endmacro

%macro S_STG_E 4-5 PRED_PT
    dq (0x0986 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000c101900 | S_URZ | (%4))
%endmacro

%macro S_STG_E_64 4-5 PRED_PT
    dq (0x0986 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000c101b00 | S_URZ | (%4))
%endmacro

%macro S_STG_E_128 4-5 PRED_PT
    dq (0x0986 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000c101d00 | S_URZ | (%4))
%endmacro

; Shared memory 16/32/128-bit load/store & Ampere LDSM Tensor Core matrix loads:
; Verified: LDS R11, [R0+0x4]       => lo=0x00000400000b7984, hi=0x0000620000000800
;           STS [R0], R9            => lo=0x0000000900007388, hi=0x001fe80000000800
;           LDSM.16.M88.2 R8,[R0+o] => lo=0x000300000008783b, hi=0x000fe80000000100
;           LDSM.16.M88.4 R4,[R0+o] => lo=0x000100000004783b, hi=0x000e680000000200
%macro S_LDS_U16 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000400 | (%4))
%endmacro

%macro S_LDS 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000800 | (%4))
%endmacro

%macro S_LDS_128 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000c00 | (%4))
%endmacro

%macro S_LDSM_16_M88_2 4-5 PRED_PT
    dq (0x083b | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000100 | (%4))
%endmacro

%macro S_LDSM_16_M88_4 4-5 PRED_PT
    dq (0x083b | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000200 | (%4))
%endmacro

; Transposed LDSM (LDSM.16.MT88.2 / .4): bit 14 (0x4000) in hi!
; Verified against ptxas V12.8.93:
;   LDSM.16.MT88.2 R4,[R0+o] => lo=0x000100000006783b, hi=0x000e280000004100
;   LDSM.16.MT88.4 R8,[R0+o] => lo=0x000200000008783b, hi=0x000e680000004200
%macro S_LDSM_16_MT88_2 4-5 PRED_PT
    dq (0x083b | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000004100 | (%4))
%endmacro

%macro S_LDSM_16_MT88_4 4-5 PRED_PT
    dq (0x083b | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000004200 | (%4))
%endmacro

%macro S_STS_U16 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000400 | (%4))
%endmacro

%macro S_STS 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000800 | (%4))
%endmacro

%macro S_STS_128 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000c00 | (%4))
%endmacro

%ifdef SASS_SM120
; ----------------------------------------------------------------------------
; SM120 L2 cache policies. A pack that defines SASS_SM120_L2POL before including
; this file must run S_INIT_L2_POLICIES at every kernel entry: UR8:UR9 then hold an
; L2::evict_first access-policy descriptor and UR4:UR5 an L2::evict_last one, and
; the plain S_LDG_E_* loads below use desc[UR8] with L1 evict-first (.EF); the
; 128-bit load also fetches whole 256-byte L2 sectors (.LTC256B). Encodings checked
; with nvdisasm -b SM120 (CUDA 13.1). Without SASS_SM120_L2POL nothing changes.
; ----------------------------------------------------------------------------

; S_UMOV_I URd, imm32 [, ctrl]  (UMOV URd, imm32)
%macro S_UMOV_I 2-3 CTRL_ALU(1)
    dq (0x7882 | (((%1) & 255) << 16) | (((%2) & 0xffffffff) << 32))
    dq (%3)
%endmacro


; SM120 Programmatic Dependent Launch (PDL): PREEXIT (launch_dependents) and ACQBULK (wait)
%macro S_PREEXIT 0-1 CTRL_ALU(1)
    dq 0x000000000000782d
    dq (%1)
%endmacro
%macro S_ACQBULK 0-1 CTRL_ALU(1)
    dq 0x000000000000782e
    dq (%1)
%endmacro

%macro S_INIT_L2_POLICIES 0
    S_UMOV_I            8, 0                                ; UR8:UR9 L2::evict_first
    S_UMOV_I            9, 0x12f00000
    S_UMOV_I            4, 0                                ; UR4:UR5 L2::evict_last
    S_UMOV_I            5, 0x14f00000
%endmacro

; LDG.E.EF.128 Rd, desc[UR8][Ra.64+imm]: evict-first without the 256-byte sector fetch
%macro S_LDG_E_128_L2EF_NO256 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (8 << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c0e1d00 | (%4))
%endmacro

; LDG.E.EL.128 Rd, desc[UR4][Ra.64+imm]: L1 and L2 evict-last
%macro S_LDG_E_128_L2EL 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (4 << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c2e1d00 | (%4))
%endmacro

; S_LDG_E_256_EFL2 Rd_lo, Rd_hi, Ra64, imm (multiple of 32), ctrl [, pred]
; LDG.E.EF.EFL2.LTC256B.256 Rd_hi, Rd_lo, desc[URZ][Ra.64+imm] (nvdisasm prints Rd_hi
; first): 32 bytes, words 0..3 to Rd_lo..Rd_lo+3 and 4..7 to Rd_hi..Rd_hi+3.
%macro S_LDG_E_256_EFL2 5-6 PRED_PT
    dq (0xfe0000000000097e | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%3) & 255) << 24) | (S_URZ << 32) | ((((%4) >> 5) & 0xffff) << 40))
    dq (0x0000000008001f00 | ((%2) & 255) | (%5))
%endmacro


; Explicit L2/L1 policy macros for decode kernels (D6)
%macro S_LDG_POL 7
    dq (0x0981 | (((%7) & 15) << 12) | (((%3) & 255) << 16) | (((%4) & 255) << 24) | (((%2) & 255) << 32) | (((%5) & 0xffffff) << 40))
    dq ((%1) | (%6))
%endmacro
%macro S_STG_POL 7
    dq (0x0986 | (((%7) & 15) << 12) | (((%3) & 255) << 24) | (((%5) & 255) << 32) | (((%4) & 0xffffff) << 40))
    dq ((%1) | ((%2) & 255) | (%6))
%endmacro
%macro S_LDG_E_L2EF 4-5 PRED_PT
    S_LDG_POL 0x000000000c1e1900, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_U16_L2EF 4-5 PRED_PT
    S_LDG_POL 0x000000000c1e1500, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_S8_L2EF 4-5 PRED_PT
    S_LDG_POL 0x000000000c1e1300, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_64_L2EF 4-5 PRED_PT
    S_LDG_POL 0x000000000c1e1b00, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_128_L2EF 4-5 PRED_PT
    S_LDG_POL 0x000000000c1e1d00, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_EF256 4-5 PRED_PT
    S_LDG_POL 0x000000000c0e1930, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_U16_EF256 4-5 PRED_PT
    S_LDG_POL 0x000000000c0e1530, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_S8_EF256 4-5 PRED_PT
    S_LDG_POL 0x000000000c0e1330, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_128_EF256 4-5 PRED_PT
    S_LDG_POL 0x000000000c0e1d30, 8, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_L2EL 4-5 PRED_PT
    S_LDG_POL 0x000000000c2e1900, 4, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_64_L2EL 4-5 PRED_PT
    S_LDG_POL 0x000000000c2e1b00, 4, %1, %2, %3, %4, %5
%endmacro
%macro S_LDG_E_128_STRONG_GPU_L2EL 4-5 PRED_PT
    S_LDG_POL 0x000000000c1efd00, 4, %1, %2, %3, %4, %5
%endmacro
%macro S_STG_E_L2EL 4-5 PRED_PT
    S_STG_POL 0x000000000c201900, 4, %1, %2, %3, %4, %5
%endmacro
%macro S_STG_E_64_L2EL 4-5 PRED_PT
    S_STG_POL 0x000000000c201b00, 4, %1, %2, %3, %4, %5
%endmacro
%macro S_STG_E_128_L2EL 4-5 PRED_PT
    S_STG_POL 0x000000000c201d00, 4, %1, %2, %3, %4, %5
%endmacro

%ifdef SASS_SM120_L2POL
%unmacro S_LDG_E_S8 4-5
%unmacro S_LDG_E_U16 4-5
%unmacro S_LDG_E 4-5
%unmacro S_LDG_E_64 4-5
%unmacro S_LDG_E_128 4-5
%macro S_LDG_E_S8 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (8 << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c0e1300 | (%4))
%endmacro
%macro S_LDG_E_U16 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (8 << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c0e1500 | (%4))
%endmacro
%macro S_LDG_E 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (8 << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c0e1900 | (%4))
%endmacro
%macro S_LDG_E_64 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (8 << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c0e1b00 | (%4))
%endmacro
%macro S_LDG_E_128 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (8 << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c0e1d30 | (%4))
%endmacro
%endif
%endif
%endif
