; Grouped Q6_K down projection. Aligned 64-bit gathers span packed 210-byte blocks.
%macro EMIT_HMMA_64x64_BK32_SB 0
    ; k0 LDSM (bar 2) -> 8 HMMAs
    S_LDSM_16_M88_4     R0,  R96, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R96, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R98, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R98, 0x400, CTRL_WR(2, 2)

    S_HMMA_16816_F32    R64, R0, R8,  R64, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R68, R0, R10, R68, CTRL_ALU(4)
    S_HMMA_16816_F32    R72, R0, R12, R72, CTRL_ALU(4)
    S_HMMA_16816_F32    R76, R0, R14, R76, CTRL_ALU(4)
    S_HMMA_16816_F32    R80, R4, R8,  R80, CTRL_ALU(4)
    S_HMMA_16816_F32    R84, R4, R10, R84, CTRL_ALU(4)
    S_HMMA_16816_F32    R88, R4, R12, R88, CTRL_ALU(4)
    S_HMMA_16816_F32    R92, R4, R14, R92, CTRL_ALU(6)

    ; k1 LDSM (bar 2, safe: HMMA sources latched before LDSM writes back!) -> 8 HMMAs
    S_LDSM_16_M88_4     R0,  R97, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8,  R99, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4,  R97, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R12, R99, 0x400, CTRL_WR(2, 2)

    S_HMMA_16816_F32    R64, R0, R8,  R64, CTRL_WAIT(4, 4)
    S_HMMA_16816_F32    R68, R0, R10, R68, CTRL_ALU(4)
    S_HMMA_16816_F32    R72, R0, R12, R72, CTRL_ALU(4)
    S_HMMA_16816_F32    R76, R0, R14, R76, CTRL_ALU(4)
    S_HMMA_16816_F32    R80, R4, R8,  R80, CTRL_ALU(4)
    S_HMMA_16816_F32    R84, R4, R10, R84, CTRL_ALU(4)
    S_HMMA_16816_F32    R88, R4, R12, R88, CTRL_ALU(4)
    S_HMMA_16816_F32    R92, R4, R14, R92, CTRL_ALU(6)
%endmacro

%macro EMIT_Q6K_LD24_U64 4
    S_LDG_E_64          (%3 + 0), %1, (%2 + 0),  CTRL_WR(%4, 1)
    S_LDG_E_64          (%3 + 2), %1, (%2 + 8),  CTRL_WR(%4, 1)
    S_LDG_E_64          (%3 + 4), %1, (%2 + 16), CTRL_WR(%4, 1)
%endmacro

%macro EMIT_Q6K_UNPACK_U64 3
    S_SEL_R             (%1 + 0), (%2 + 1), (%2 + 0), P1, CTRL_WAIT(%3, 1)
    S_SEL_R             (%1 + 1), (%2 + 2), (%2 + 1), P1, CTRL_ALU(1)
    S_SEL_R             (%1 + 2), (%2 + 3), (%2 + 2), P1, CTRL_ALU(1)
    S_SEL_R             (%1 + 3), (%2 + 4), (%2 + 3), P1, CTRL_ALU(1)
    S_SEL_R             R15,      (%2 + 5), (%2 + 4), P1, CTRL_ALU(2)
    S_SHF_R_U32_2R      (%1 + 0), (%1 + 0), 16, (%1 + 1), CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_2R      (%1 + 1), (%1 + 1), 16, (%1 + 2), CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_2R      (%1 + 2), (%1 + 2), 16, (%1 + 3), CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_2R      (%1 + 3), (%1 + 3), 16, R15,      CTRL_ALU(4), PRED_P2
%endmacro

%macro EMIT_Q6K_DEQUANT_16_STORE 3
    ; Assemble 4 words of 4 u6 bytes each into R12..R15 (4-way interleaved, zero bubbles!)
%if %1 == 0
    S_LOP3_I            R8,  R56, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R57, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R58, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R59, 0x03030303, LOP3_AND, CTRL_ALU(2)
    S_SHL_I             R8,  R8,  4, CTRL_ALU(1)
    S_SHL_I             R9,  R9,  4, CTRL_ALU(1)
    S_SHL_I             R10, R10, 4, CTRL_ALU(1)
    S_SHL_I             R11, R11, 4, CTRL_ALU(2)
    S_LOP3_3I           R12, (%2 + 0), 0x0f0f0f0f, R8,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R13, (%2 + 1), 0x0f0f0f0f, R9,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R14, (%2 + 2), 0x0f0f0f0f, R10, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, (%2 + 3), 0x0f0f0f0f, R11, LOP3_AB_OR_C, CTRL_ALU(2)
%elif %1 == 1
    S_LOP3_I            R8,  R56, 0x0c0c0c0c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R57, 0x0c0c0c0c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R58, 0x0c0c0c0c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R59, 0x0c0c0c0c, LOP3_AND, CTRL_ALU(2)
    S_SHL_I             R8,  R8,  2, CTRL_ALU(1)
    S_SHL_I             R9,  R9,  2, CTRL_ALU(1)
    S_SHL_I             R10, R10, 2, CTRL_ALU(1)
    S_SHL_I             R11, R11, 2, CTRL_ALU(2)
    S_LOP3_3I           R12, (%2 + 0), 0x0f0f0f0f, R8,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R13, (%2 + 1), 0x0f0f0f0f, R9,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R14, (%2 + 2), 0x0f0f0f0f, R10, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, (%2 + 3), 0x0f0f0f0f, R11, LOP3_AB_OR_C, CTRL_ALU(2)
%elif %1 == 2
    S_SHF_R_U32_I       R8,  (%2 + 0), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R9,  (%2 + 1), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, (%2 + 2), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, (%2 + 3), 4, CTRL_ALU(1)
    S_LOP3_I            R12, R56, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R57, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R15, R59, 0x30303030, LOP3_AND, CTRL_ALU(2)
    S_LOP3_3I           R12, R8,  0x0f0f0f0f, R12, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R13, R9,  0x0f0f0f0f, R13, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R14, R10, 0x0f0f0f0f, R14, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R11, 0x0f0f0f0f, R15, LOP3_AB_OR_C, CTRL_ALU(2)
%else
    S_SHF_R_U32_I       R8,  (%2 + 0), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R9,  (%2 + 1), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, (%2 + 2), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, (%2 + 3), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R56, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R13, R57, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R14, R58, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R15, R59, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R12, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R14, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R15, R15, 0x30303030, LOP3_AND, CTRL_ALU(2)
    S_LOP3_3I           R12, R8,  0x0f0f0f0f, R12, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R13, R9,  0x0f0f0f0f, R13, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R14, R10, 0x0f0f0f0f, R14, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R15, R11, 0x0f0f0f0f, R15, LOP3_AB_OR_C, CTRL_ALU(2)
%endif

    ; Wave 1: Unpack 16 u6 bytes from R12..R15 -> 8 halfword pairs R0..R7
    S_PRMT_I            R0, R12, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R1, R12, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R2, R13, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R3, R13, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R4, R14, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R5, R14, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R6, R15, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R7, R15, 0x4342, RZ, CTRL_ALU(1)

    ; Wave 2: OR with 0x64006400 (+1024h2) -> {1024 + q1, 1024 + q0} in FP16x2
    S_LOP3_R            R0, R0, R119, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R1, R1, R119, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R2, R2, R119, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R3, R3, R119, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R4, R4, R119, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R5, R5, R119, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R6, R6, R119, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R7, R7, R119, LOP3_OR, CTRL_ALU(1)

    ; Wave 3: HADD2 -1056.0 (0xe420e420) -> exact {q1 - 32, q0 - 32} in FP16x2!
    S_HADD2_R           R0, R0, R120, CTRL_ALU(1)
    S_HADD2_R           R1, R1, R120, CTRL_ALU(1)
    S_HADD2_R           R2, R2, R120, CTRL_ALU(1)
    S_HADD2_R           R3, R3, R120, CTRL_ALU(1)
    S_HADD2_R           R4, R4, R120, CTRL_ALU(1)
    S_HADD2_R           R5, R5, R120, CTRL_ALU(1)
    S_HADD2_R           R6, R6, R120, CTRL_ALU(1)
    S_HADD2_R           R7, R7, R120, CTRL_ALU(1)

    ; Wave 4: HMUL2 by packed {d*sc, d*sc} (%3) -> final FP16x2 weights!
    S_HMUL2_R           R0, R0, %3, CTRL_ALU(1)
    S_HMUL2_R           R1, R1, %3, CTRL_ALU(1)
    S_HMUL2_R           R2, R2, %3, CTRL_ALU(1)
    S_HMUL2_R           R3, R3, %3, CTRL_ALU(1)
    S_HMUL2_R           R4, R4, %3, CTRL_ALU(1)
    S_HMUL2_R           R5, R5, %3, CTRL_ALU(1)
    S_HMUL2_R           R6, R6, %3, CTRL_ALU(1)
    S_HMUL2_R           R7, R7, %3, CTRL_ALU(4)

    S_STS_128           R100, 0, R0, CTRL_RD(5, 1)
    S_STS_128           R101, 0, R4, CTRL_RD(5, 2)
%endmacro

%macro EMIT_Q6K_STAGE_SWAP 0
    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R96,  R96,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R97,  R97,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R98,  R98,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R99,  R99,  0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

KERNEL k_grouped_q6k
    GROUPED_SETUP
    S_MOV_R R14,R63,CTRL_ALU(1)
    S_MOV_R R15,R62,CTRL_ALU(6)

    ; Setup Q6_K pointers for half = R14 (0..1):
    ;   g_ql_ptr (R108:R109) = g_blk_ptr + half * 16
    ;   g_qh_ptr (R114:R115) = g_blk_ptr + 128 + half * 16
    ;   g_sc_ptr (R116:R117) = g_blk_ptr + 192 + half
    ;   n_halves (R111) = K >> 7 (K / 128; 2 halves per 256-weight super-block!)
    ;   h_iter   (R110) = 0
    S_SHL_I             R20, R14, 4, CTRL_ALU(6)            ; half * 16
    S_IADD3_I           R21, R20, 128, RZ, CTRL_ALU(1)      ; 128 + half * 16
    S_IADD3_I           R22, R14, 192, RZ, CTRL_ALU(6)      ; 192 + half
    S_IMAD_WIDE_U32_I   R108, R20, 1, R106, CTRL_ALU(1)     ; g_ql_ptr
    S_IMAD_WIDE_U32_I   R114, R21, 1, R106, CTRL_ALU(1)     ; g_qh_ptr
    S_IMAD_WIDE_U32_I   R116, R22, 1, R106, CTRL_ALU(1)     ; g_sc_ptr
    S_SHF_R_U32_I       R111, R15, 7, CTRL_ALU(1)           ; n_halves = K / 128
    S_MOV_I             R110, 0, CTRL_ALU(1)                ; h_iter = 0
    S_MOV_I             R119, 0x64006400, CTRL_ALU(1)       ; +1024h2
    S_MOV_I             R120, 0xe420e420, CTRL_ALU(6)       ; -1056h2 (fuses -32!)

    ; Compute 8-byte-aligned base pointers (R28:R29 = ql&~7, R30:R31 = qh&~7) & P1/P2!
    S_LOP3_I            R28, R108, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R29, R109, CTRL_ALU(1)
    S_LOP3_I            R30, R114, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R31, R115, CTRL_ALU(1)
    S_LOP3_I            R0,  R108, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1,  R108, 2, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_ALU(1)      ; P1 = (rem & 4) != 0
    S_ISETP_U32_I       CMP_NE, P2, R1, 0, CTRL_YLD(13)     ; P2 = (rem & 2) != 0

    ; --- PROLOGUE: Load half 0 (ql_0, qh_0 via 64-bit vector loads, sc0/2/4/6, d) + X[0..15] ---
    EMIT_Q6K_LD24_U64   R28, 0, R16, 0                      ; ql_0 -> R16..R21 (bar 0)
    EMIT_Q6K_LD24_U64   R30, 0, R22, 1                      ; qh_0 -> R22..R27 (bar 1)
    S_LDG_E_S8          R60, R116, 0, CTRL_WR(5, 1)         ; sc0 (bar 5)
    S_LDG_E_S8          R61, R116, 2, CTRL_WR(5, 1)         ; sc2
    S_LDG_E_S8          R62, R116, 4, CTRL_WR(5, 1)         ; sc4
    S_LDG_E_S8          R63, R116, 6, CTRL_WR(5, 1)         ; sc6
    S_LDG_E_U16         R118, R106, 208, CTRL_WR(5, 1)      ; d_f16 (bar 5)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    ; Unpack aligned ql_0 -> R48..R51 (wait bar 0), qh_0 -> R56..R59 (wait bar 1)
    EMIT_Q6K_UNPACK_U64 R48, R16, 1
    EMIT_Q6K_UNPACK_U64 R56, R22, 2
    ; Convert d & sc0..sc6 (wait bar 5 = mask 32, zero-I2FP Magic-Float -> packed FP16x2!)
    S_F16_TO_F32_H0     R113, R118, CTRL_WAIT(32, 1)        ; d_f32
    S_IADD3_I           R60, R60, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R61, R61, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R62, R62, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R63, R63, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(4)
    S_FADD_I            R60, R60, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R61, R61, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R62, R62, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R63, R63, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(4)
    S_FMUL_R            R60, R60, R113, CTRL_ALU(1)         ; d * sc0
    S_FMUL_R            R61, R61, R113, CTRL_ALU(1)         ; d * sc2
    S_FMUL_R            R62, R62, R113, CTRL_ALU(1)         ; d * sc4
    S_FMUL_R            R63, R63, R113, CTRL_ALU(4)         ; d * sc6
    S_F32_TO_F16_PACK   R60, R60, R60, CTRL_ALU(1)          ; {d*sc0, d*sc0}
    S_F32_TO_F16_PACK   R61, R61, R61, CTRL_ALU(1)          ; {d*sc2, d*sc2}
    S_F32_TO_F16_PACK   R62, R62, R62, CTRL_ALU(1)          ; {d*sc4, d*sc4}
    S_F32_TO_F16_PACK   R63, R63, R63, CTRL_ALU(4)          ; {d*sc6, d*sc6}

    EMIT_Q6K_DEQUANT_16_STORE 0, 48, R60                    ; q_part=0 -> Stage 0 A
    EMIT_PF_PACK_STORE_X16 16                                  ; wait bar 4 (X) -> Stage 0 B

    ; Wait STS rd_bar 5, advance X_ptr += 128, flip write stage -> Stage 1, BAR.SYNC!
    S_IMAD_WIDE_U32_I   R104, R112, 128, R104, CTRL_WAIT(32, 1)
    S_LOP3_I            R100, R100, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R101, R101, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R102, R102, 0x2000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R103, R103, 0x2000, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; MAIN 2-STAGE SOFTWARE-PIPELINED Q6_K HALF LOOP (128 K-cols/iter = 64 HMMAs!)
    ; ========================================================================
.q6g_lp:
    ; --- PHASE 0: Compute q_part=0 (16 HMMAs) while prefetching ql_1 & X[+32..+63] ---
    ; (R28:R29 still holds ql_0 & ~7 -> +32 is already 8-byte aligned!)
    EMIT_Q6K_LD24_U64   R28, 32, R16, 0                     ; ql_1 -> R16..R21 (bar 0)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_HMMA_64x64_BK32_SB

    EMIT_Q6K_UNPACK_U64 R52, R16, 1                         ; wait bar 0 -> R52..R55 = ql_1
    EMIT_Q6K_DEQUANT_16_STORE 1, 52, R61                    ; q_part=1 -> Write A
    EMIT_PF_PACK_STORE_X16 16                                  ; wait bar 4 -> Write B
    EMIT_Q6K_STAGE_SWAP

    ; --- PHASE 1: Compute q_part=1 (16 HMMAs) while prefetching X[+64..+95] ---
    ; (ZERO weight loads: ql_0 & qh_0 already in R48..51, R56..59!)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_HMMA_64x64_BK32_SB

    EMIT_Q6K_DEQUANT_16_STORE 2, 48, R62                    ; q_part=2 -> Write A
    EMIT_PF_PACK_STORE_X16 16                                  ; wait bar 4 -> Write B
    EMIT_Q6K_STAGE_SWAP

    ; --- PHASE 2: Compute q_part=2 (16 HMMAs) while prefetching X[+96..+127] ---
    ; (ZERO weight loads: ql_1 & qh_0 already in R52..55, R56..59!)
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

    EMIT_HMMA_64x64_BK32_SB

    EMIT_Q6K_DEQUANT_16_STORE 3, 52, R63                    ; q_part=3 -> Write A
    EMIT_PF_PACK_STORE_X16 16                                  ; wait bar 4 -> Write B
    EMIT_Q6K_STAGE_SWAP

    ; --- PHASE 3: Compute q_part=3 (16 HMMAs) while prefetching NEXT half! ---
    S_IADD3_I           R110, R110, 1, RZ, CTRL_ALU(6)      ; h_iter++
    S_ISETP_U32_R       CMP_LT, P4, R110, R111, CTRL_YLD(13); P4 = (h_iter < n_halves)
    S_BRA               .q6g_no_pf, PRED_NP4, CTRL_ALU(5)

    ; P5 = ((h_iter & 1) == 0): crossed into next 256-weight super-block!
    S_LOP3_I            R0, R110, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)

    ; Advance pointers:
    ;   new sb (P5): blk += 210, ql += 146 (210-64), qh += 178 (210-32), sc += 202 (210-8)
    ;   half 1 (!P5): ql += 64, qh += 32, sc += 8
    S_IMAD_WIDE_U32_I   R106, R112, Q6K_BLOCK_BYTES, R106, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 146, R108, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R114, R112, 178, R114, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R116, R112, 202, R116, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R108, R112, 64,  R108, CTRL_ALU(1), PRED_NP5
    S_IMAD_WIDE_U32_I   R114, R112, 32,  R114, CTRL_ALU(1), PRED_NP5
    S_IMAD_WIDE_U32_I   R116, R112, 8,   R116, CTRL_ALU(6), PRED_NP5

    ; Recompute 8-byte-aligned base pointers (R28:R29, R30:R31) and P1/P2 for next half!
    S_LOP3_I            R28, R108, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R29, R109, CTRL_ALU(1)
    S_LOP3_I            R30, R114, 0xfffffff8, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R31, R115, CTRL_ALU(1)
    S_LOP3_I            R0,  R108, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1,  R108, 2, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R1, 0, CTRL_YLD(13)

    ; Prefetch next half via 64-bit vector loads into R16..21 (ql_0, bar 0),
    ; R22..27 (qh_0, bar 1), R60..63 & R118 (sc & d, bar 5), and R32..47 (X, bar 4)!
    EMIT_Q6K_LD24_U64   R28, 0, R16, 0
    EMIT_Q6K_LD24_U64   R30, 0, R22, 1
    S_LDG_E_S8          R60, R116, 0, CTRL_WR(5, 1)
    S_LDG_E_S8          R61, R116, 2, CTRL_WR(5, 1)
    S_LDG_E_S8          R62, R116, 4, CTRL_WR(5, 1)
    S_LDG_E_S8          R63, R116, 6, CTRL_WR(5, 1)
    S_LDG_E_U16         R118, R106, 208, CTRL_WR(5, 1), PRED_P5
    S_LDG_E_128         R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R104, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R104, 32, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R44, R104, 48, CTRL_WR(4, 2), PRED_P0

.q6g_no_pf:
    EMIT_HMMA_64x64_BK32_SB

    S_BRA               .q6g_epilogue, PRED_NP4, CTRL_ALU(5)

    EMIT_Q6K_UNPACK_U64 R48, R16, 1                         ; wait bar 0 -> R48..51 = ql_0
    EMIT_Q6K_UNPACK_U64 R56, R22, 2                         ; wait bar 1 -> R56..59 = qh_0
    ; Wait bar 5 (mask=32): convert optional new d (PRED_P5) and new sc0..sc6 -> FP16x2!
    S_NOP               CTRL_WAIT(32, 1)
    S_F16_TO_F32_H0     R113, R118, CTRL_ALU(1), PRED_P5
    S_IADD3_I           R60, R60, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R61, R61, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R62, R62, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R63, R63, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(4)
    S_FADD_I            R60, R60, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R61, R61, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R62, R62, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R63, R63, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(4)
    S_FMUL_R            R60, R60, R113, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R113, CTRL_ALU(1)
    S_FMUL_R            R62, R62, R113, CTRL_ALU(1)
    S_FMUL_R            R63, R63, R113, CTRL_ALU(4)
    S_F32_TO_F16_PACK   R60, R60, R60, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R61, R61, R61, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R62, R62, R62, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R63, R63, R63, CTRL_ALU(4)

    EMIT_Q6K_DEQUANT_16_STORE 0, 48, R60                    ; q_part=0 -> Write A
    EMIT_PF_PACK_STORE_X16 16                                  ; wait bar 4 -> Write B
    EMIT_Q6K_STAGE_SWAP
    S_BRA               .q6g_lp, PRED_PT, CTRL_ALU(5)

.q6g_epilogue:
    GROUPED_EPILOGUE
