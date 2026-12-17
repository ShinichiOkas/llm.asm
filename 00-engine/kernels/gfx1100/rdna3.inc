; ============================================================================
; rdna3.inc - Hand-assembler macros for AMD RDNA3 (gfx11, gfx1100)
;
; Each macro emits the raw machine-code dwords of one instruction. Encodings
; follow the "RDNA3 Instruction Set Architecture" reference guide and are
; checked byte-for-byte against `llvm-mc -mcpu=gfx1100` by verify_isa.sh.
;
; RDNA3 reorganised the SOPP/SOP1/SOP2/SOPC/VOP2/VOP3/VOPC opcode space
; relative to RDNA3; every constant below that differs from rdna3.inc has
; been verified empirically against llvm-mc-18 -mcpu=gfx1100 for the
; instructions actually used by the llm.asm kernels.
;
; Operand conventions (all numeric):
;   SGPR n        -> n            (s0..s105)
;   VCC_LO / EXEC -> 106 / 126    (see R_* below)
;   VGPR n        -> n            (vector-only fields: VDST, VSRC1, ADDR, DATA)
;   VOP SRC0      -> use V(n) for a VGPR, the plain number for an SGPR,
;                    IK(k) for an inline integer 0..64, LIT for a literal.
; ============================================================================

%ifndef RDNA3_INC
%define RDNA3_INC

%define V(n)        (256 + (n))
%define IK(k)       (128 + (k))         ; inline integer constant 0..64
%define LIT         255                 ; 32-bit literal follows the instruction
%define R_VCC_LO    106
%define R_VCC_HI    107
; GFX11 swaps m0 and null relative to GFX10: m0=125, null=124.
; This affects the soffset field in S_LOAD and saddr in GLOBAL.
%define R_NULL      124
%define R_EXEC_LO   126
%define R_M0        125

; ---------------------------------------------------------------- SOPP ------
; RDNA3 SOPP opcodes (bits 16-23 of dword0, base 0xBF800000).
%define SOPP_ENDPGM        0x30
%define SOPP_BRANCH        0x20
%define SOPP_CBRANCH_SCC0  0x21
%define SOPP_CBRANCH_SCC1  0x22
%define SOPP_CBRANCH_VCCNZ 0x24
%define SOPP_CBRANCH_EXECZ      0x25
%define SOPP_BARRIER       0x3D
%define SOPP_WAITCNT       0x09
%define SOPP_CODE_END      0x1F

%macro S_ENDPGM 0
    dd 0xBF800000 | (SOPP_ENDPGM << 16)
%endmacro

; S_CBRANCH op, label   (branch offset in dwords from the next instruction,
;                        same PC-relative convention as RDNA3)
%macro S_CBRANCH 2
    dd 0xBF800000 | ((%1) << 16) | ((((%2) - ($ + 4)) / 4) & 0xFFFF)
%endmacro

%macro S_BARRIER 0
    dd 0xBF800000 | (SOPP_BARRIER << 16)
%endmacro

; S_WAITCNT vmcnt, expcnt, lgkmcnt   (pass 63/7/63 for "don't wait")
; RDNA3 field layout (opcode 0x09):
;   bits[2:0]   = expcnt[2:0]
;   bits[9:4]   = lgkmcnt[5:0]
;   bits[15:10] = vmcnt[5:0]
%macro S_WAITCNT 3
    dd 0xBF800000 | (SOPP_WAITCNT << 16) | (((%1) & 0x3F) << 10) | (((%3) & 0x3F) << 4) | ((%2) & 0x7)
%endmacro
%define WAIT_NONE_VM    63
%define WAIT_NONE_EXP   7
%define WAIT_NONE_LGKM  63

; S_WAIT_LGKM0: wait for all LDS/global-memory counters (lgkmcnt=0),
;               leave vmcnt and expcnt at "don't wait" (63/7).
; S_WAITCNT argument order is (vmcnt, expcnt, lgkmcnt).
%macro S_WAIT_LGKM0 0
    S_WAITCNT WAIT_NONE_VM, WAIT_NONE_EXP, 0
%endmacro
; S_WAIT_VM0: wait for all vector-memory (vmcnt=0), leave others at "don't wait".
%macro S_WAIT_VM0 0
    S_WAITCNT 0, WAIT_NONE_EXP, WAIT_NONE_LGKM
%endmacro

; Pad with s_code_end: the instruction prefetcher may read up to 3 cache lines
; past the last instruction of a kernel.
%macro S_CODE_END_PAD 0
    times 64 dd 0xBF800000 | (SOPP_CODE_END << 16)
%endmacro

; ---------------------------------------------------------------- SOP1 ------
; RDNA3 SOP1 opcodes (bits 8-15 of dword0, base 0xBE800000).
%define SOP1_MOV_B32            0x00
%define SOP1_AND_SAVEEXEC_B32   0x20
%define SOP1_MOV_B64            0x01
%define SOP1_BCNT1_I32_B32      0x18
%define SOP1_BREV_B32           0x04
%define SOP1_SENDMSG_RTN_B64    0x4D

; S_SOP1 op, sdst, ssrc0
%macro S_SOP1 3
    dd 0xBE800000 | ((%2) << 16) | ((%1) << 8) | (%3)
%endmacro
%macro S_MOV_B32_LIT 2              ; sdst, imm32
    S_SOP1 SOP1_MOV_B32, %1, LIT
    dd %2
%endmacro

; ---------------------------------------------------------------- SOP2 ------
; RDNA3 SOP2 opcodes (bits 23-30 of dword0, base 0x80000000).
%define SOP2_ADD_U32     0x00
%define SOP2_SUB_U32     0x01
%define SOP2_ADDC_U32    0x04
%define SOP2_CSELECT_B32 0x30
%define SOP2_CSELECT_B64 0x31
%define SOP2_AND_B32     0x16
%define SOP2_OR_B32      0x18
%define SOP2_LSHL_B32    0x08
%define SOP2_LSHR_B32    0x0A
%define SOP2_MUL_I32     0x2C
%define SOP2_BFE_I32            0x27
%define SOP2_MIN_U32            0x13
%define SOP2_SUBB_U32           0x05
%define SOP2_MUL_HI_U32         0x2D

; S_SOP2 op, sdst, ssrc0, ssrc1
%macro S_SOP2 4
    dd 0x80000000 | ((%1) << 23) | ((%2) << 16) | ((%4) << 8) | (%3)
%endmacro

; ---------------------------------------------------------------- SOPK ------
%define SOPK_MOVK_I32   0x00
%define SOPK_CMPK_LT_U32        0x0D
%define SOPK_WAITCNT_VSCNT      0x18

; S_MOVK sdst, imm16 (sign-extended)
%macro S_MOVK 2
    dd 0xB0000000 | (SOPK_MOVK_I32 << 23) | ((%1) << 16) | ((%2) & 0xFFFF)
%endmacro

; S_SOPK op, sdst, imm16
%macro S_SOPK 3
    dd 0xB0000000 | ((%1) << 23) | ((%2) << 16) | ((%3) & 0xFFFF)
%endmacro

; ---------------------------------------------------------------- SOPC ------
; RDNA3 SOPC opcodes (bits 16-23 of dword0, base 0xBF000000).
%define SOPC_CMP_EQ_U32 0x06
%define SOPC_CMP_LG_U32 0x07
%define SOPC_CMP_GT_U32 0x08
%define SOPC_CMP_LT_U32 0x0A
%define SOPC_CMP_LG_U64 0x11
%define SOPC_CMP_GE_U32         0x09
%define SOPC_CMP_LE_U32         0x0B
%define SOPC_CMP_EQ_U64         0x10
%define SOPC_BITCMP1_B32        0x0D

; S_SOPC op, ssrc0, ssrc1
%macro S_SOPC 3
    dd 0xBF000000 | ((%1) << 16) | ((%3) << 8) | (%2)
%endmacro

; ---------------------------------------------------------------- SMEM ------
; RDNA3 SMEM: mnemonic renamed s_load_dword* -> s_load_b*, but the encoding
; opcode field (bits 18-23 of dword0, base 0xF4000000) is UNCHANGED.
; The offset field in dword1 differs: RDNA3 uses 0xF8 in bits 24-31 (vs 0xFA
; on RDNA3). The offset itself is 21 bits (bits 0-20) with the low bit
; implicit (scaled by 4 for b128/b256, by 1 otherwise).
%define SMEM_LOAD_B32    0x00
%define SMEM_LOAD_B64    0x01
%define SMEM_LOAD_B128   0x02
%define SMEM_LOAD_B256   0x03
; Backward-compatible aliases (old gfx1100 names used by existing .inc files)
%define SMEM_LOAD_DWORD    SMEM_LOAD_B32
%define SMEM_LOAD_DWORDX2  SMEM_LOAD_B64
%define SMEM_LOAD_DWORDX4  SMEM_LOAD_B128
%define SMEM_LOAD_DWORDX8  SMEM_LOAD_B256

; S_LOAD op, sdst, sbase(even), byte_offset
%macro S_LOAD 4
    dd 0xF4000000 | ((%1) << 18) | ((%2) << 6) | ((%3) >> 1)
    dd (0xF8 << 24) | ((%4) & 0x1FFFFF)
%endmacro

; S_LOAD_SO op, sdst, sbase(even), soffset SGPR, byte_offset: address = sbase + soffset + offset
; RDNA3 has no s_memrealtime. S_LOAD_SO SMEM_MEMREALTIME (the tstamp kernel) becomes
; s_sendmsg_rtn_b64 sdst, sendmsg(MSG_RTN_GET_REALTIME), which lgkmcnt tracks as well.
%define SMEM_MEMREALTIME   0x100            ; marker, not an RDNA3 SMEM opcode
%macro S_LOAD_SO 5
    %if (%1) == SMEM_MEMREALTIME
        S_SOP1 SOP1_SENDMSG_RTN_B64, %2, 0x83
    %else
        dd 0xF4000000 | ((%1) << 18) | ((%2) << 6) | ((%3) >> 1)
        dd ((%4) << 25) | ((%5) & 0x1FFFFF)
    %endif
%endmacro

; ---------------------------------------------------------------- VOP1 ------
; VOP1 opcodes unchanged from RDNA3 (base 0x7E000000, opcode bits 9-16).
%define VOP1_MOV_B32    0x01
%define VOP1_READFIRSTLANE_B32 0x02     ; vdst field = SGPR destination
%define VOP1_CVT_F32_I32 0x05
%define VOP1_CVT_F32_U32 0x06
%define VOP1_CVT_F32_F16 0x0B
%define VOP1_EXP_F32    0x25             ; 2^x
%define VOP1_RCP_F32    0x2A
%define VOP1_RSQ_F32    0x2E
%define VOP1_CVT_F32_UBYTE0 0x11
%define VOP1_CVT_F32_UBYTE1 0x12
%define VOP1_CVT_F32_UBYTE2 0x13
%define VOP1_CVT_F32_UBYTE3 0x14
%define VOP1_CVT_F16_F32        0x0A
%define VOP1_CVT_I32_F32        0x08
%define VOP1_RNDNE_F32          0x23
%define VOP1_LOG_F32            0x27
%define VOP1_SQRT_F32           0x33
%define VOP1_MOVRELS_B32        0x43

; V_VOP1 op, vdst, src0
; In the 32-bit form bit 7 of a 16-bit operand selects the high half of v0..v127, so a half in
; v128..v255 needs the VOP3 form (opcode 0x180 + op). llvm-mc picks the same encodings.
%macro V_VOP1 3
    %if ((%1) == VOP1_CVT_F32_F16 && (%3) >= V(128)) || ((%1) == VOP1_CVT_F16_F32 && (%2) >= 128)
        dd 0xD4000000 | ((0x180 + (%1)) << 16) | (%2)
        dd (%3)
    %else
        dd 0x7E000000 | ((%2) << 17) | ((%1) << 9) | (%3)
    %endif
%endmacro

; ---------------------------------------------------------------- VOP2 ------
; RDNA3 VOP2: most opcodes unchanged, but LSHLREV/LSHRREV shifted.
; (base: opcode in bits 25-31 of dword0)
%define VOP2_CNDMASK_B32    0x01             ; vdst = vcc ? vsrc1 : src0
%define VOP2_ADD_F32        0x03
%define VOP2_SUB_F32        0x04
%define VOP2_MUL_F32        0x08
%define VOP2_MUL_U32_U24    0x0B
%define VOP2_MAX_F32        0x10
%define VOP2_MIN_U32        0x13
%define VOP2_LSHRREV_B32    0x19             ; was 0x16 on RDNA3
%define VOP2_AND_B32        0x1B
%define VOP2_FMAC_F32       0x2B
%define VOP2_LSHLREV_B32    0x18             ; was 0x1A on RDNA3
%define VOP2_XOR_B32        0x1D
%define VOP2_ADD_NC_U32     0x25
%define VOP2_SUB_NC_U32     0x26
%define VOP2_MAX_I32            0x12
%define VOP2_MIN_F32            0x0F
%define VOP2_SUBREV_NC_U32      0x27
%define VOP2_ADD_CO_CI_U32      0x20

; V_VOP2 op, vdst, src0, vsrc1
%macro V_VOP2 4
    dd ((%1) << 25) | ((%2) << 17) | ((%4) << 9) | (%3)
%endmacro

; ---------------------------------------------------------------- VOPC ------
; RDNA3 VOPC: ALL compares use base 0x7C000000 for the e32 form (on RDNA3,
; u32 compares used base 0x7D000000). Opcodes also changed.
; e32 form (writes VCC): opcode at bits 17-24 of dword0.
%define VOPC_EQ_F32     0x12            ; was 0x02 on RDNA3
%define VOPC_GT_F32     0x14            ; was 0x04 on RDNA3
%define VOPC_O_F32      0x17            ; was 0x07 on RDNA3
%define VOPC_LT_U32     0x49            ; was 0x41 on RDNA3 (base was 0x7D)
%define VOPC_GT_U32     0x4C            ; was 0x44 on RDNA3 (base was 0x7D)
%define VOPC_LT_F32             0x11
%define VOPC_EQ_U32             0x4A
%define VOPC_LE_U32             0x4B

; V_VOPC op, src0, vsrc1   (writes VCC_LO in wave32)
; On RDNA3 all VOPC e32 use base 0x7C000000.
%macro V_VOPC 3
    dd 0x7C000000 | ((%1) << 17) | ((%3) << 9) | (%2)
%endmacro

; VOP3 opcodes (10-bit, bits 16-25 of dword0, base 0xD4000000).
; RDNA3 reorganised these; several lost bit 25 (MSB of opcode).
%define VOP3_CMP_LT_U32 0x049           ; was 0x0C1 on RDNA3
%define VOP3_CMP_LT_U64 0x059           ; was 0x0E1 on RDNA3
%define VOP3_BFE_I32    0x211           ; was 0x149 on RDNA3
%define VOP3_AND_OR_B32 0x257           ; was 0x371 on RDNA3
%define VOP3_BFI_B32    0x212           ; was 0x14A on RDNA3
%define VOP3_PERM_B32   0x244           ; was 0x344 on RDNA3
%define VOP3_DOT2_F32_F16 0x013         ; UNCHANGED from RDNA3
%define VOP3_CMP_EQ_F32         0x012
%define VOP3_CMP_GT_F32         0x014
%define VOP3_CMP_EQ_U32         0x04A
%define VOP3_CMP_LE_U32         0x04B
%define VOP3_CMP_GT_U32         0x04C
%define VOP3_CNDMASK_B32        0x101
%define VOP3_MUL_F32            0x108
%define VOP3_BFE_U32            0x210
%define VOP3_LSHL_ADD_U32       0x246
%define VOP3_LSHL_OR_B32        0x256
%define VOP3_MED3_I32           0x220
%define VOP3_READLANE_B32       0x360
%define VOP3_MBCNT_LO_U32_B32   0x31F

; V_CMP_E64 op, sdst, src0, src1 - VOPC in VOP3 form, result to an SGPR
; src2 is unused and ignored by the hardware; it is set to inline 0 (0x80) as
; LLVM 23 does. Older llvm-mc writes 0 there; verify_isa.sh masks the field.
%macro V_CMP_E64 4
    dd 0xD4000000 | ((%1) << 16) | (%2)
    dd (%3) | ((%4) << 9) | (IK(0) << 18)
%endmacro

; V_VOP3 op(10-bit), vdst, src0, src1, src2, mods_hi, mods_lo
;   mods_hi = encoding bits 15:8 (clamp, op_sel, abs; or sdst for VOP3b)
;   mods_lo = encoding bits 31:27 (neg, omod)
%macro V_VOP3 7
    dd 0xD4000000 | ((%1) << 16) | ((%6) << 8) | (%2)
    dd (%3) | ((%4) << 9) | ((%5) << 18) | ((%7) << 27)
%endmacro

; ------------------------------------------------------- FLAT / GLOBAL -----
; RDNA3 GLOBAL: mnemonic renamed global_load_dword* -> global_load_b*, etc.
; The opcode field (bits 18-23 of dword0, base 0xDC000000) changed, AND the
; ENCOD field (bits 14-15) was replaced by a different offset-encoding scheme.
; Verified against llvm-mc-18 -mcpu=gfx1100:
;   global_load_b32:   op=0x14, dword0 bits 16-23 = 0x52
;   global_load_b128:  op=0x17, dword0 bits 16-23 = 0x5E
;   global_store_b32:  op=0x1A, dword0 bits 16-23 = 0x6A
;   global_load_u16:   op=0x12, dword0 bits 16-23 = 0x4A
;   global_load_i8:    op=0x11, dword0 bits 16-23 = 0x46
; The ENCOD field (bits 14-15) remains 0b10 (=2) for offsets fitting in 12 bits.
%define GLOBAL_LOAD_I8      0x11            ; was GLOBAL_LOAD_SBYTE 0x09
%define GLOBAL_LOAD_U16     0x12            ; was GLOBAL_LOAD_USHORT 0x0A
%define GLOBAL_LOAD_B32     0x14            ; was GLOBAL_LOAD_DWORD 0x0C
%define GLOBAL_LOAD_B64     0x15            ; was GLOBAL_LOAD_DWORDX2 0x0D
%define GLOBAL_LOAD_B128    0x17            ; was GLOBAL_LOAD_DWORDX4 0x0E
%define GLOBAL_STORE_B32    0x1A            ; was GLOBAL_STORE_DWORD 0x1C
%define GLOBAL_STORE_B64    0x1B            ; was GLOBAL_STORE_DWORDX2 0x1D
%define GLOBAL_STORE_B128   0x1D            ; was GLOBAL_STORE_DWORDX4 0x1E
%define GLOBAL_LOAD_U8          0x10
%define GLOBAL_STORE_B16        0x19
%define GLOBAL_STORE_B8         0x18
%define GLOBAL_ATOMIC_ADD       0x35
; Backward-compatible aliases (old gfx1100 names)
%define GLOBAL_LOAD_SBYTE   GLOBAL_LOAD_I8
%define GLOBAL_LOAD_USHORT  GLOBAL_LOAD_U16
%define GLOBAL_LOAD_DWORD   GLOBAL_LOAD_B32
%define GLOBAL_LOAD_DWORDX2 GLOBAL_LOAD_B64
%define GLOBAL_LOAD_DWORDX4 GLOBAL_LOAD_B128
%define GLOBAL_STORE_DWORD  GLOBAL_STORE_B32
%define GLOBAL_STORE_DWORDX2 GLOBAL_STORE_B64
%define GLOBAL_STORE_DWORDX4 GLOBAL_STORE_B128
%define GLOBAL_LOAD_UBYTE   GLOBAL_LOAD_U8
%define GLOBAL_STORE_SHORT  GLOBAL_STORE_B16
%define GLOBAL_STORE_BYTE   GLOBAL_STORE_B8

; G_LOADX op, vdst, vaddr(32-bit offset), saddr(even sgpr pair), imm_offset (-2048..2047)
; GFX11: ENCOD field moved to bits 16-17 (value 2 = 13-bit signed offset).
; Offset is 13-bit signed (-4096..4095), not 12-bit like GFX10.
%macro G_LOADX 5
    dd 0xDC000000 | ((%1) << 18) | (2 << 16) | ((%5) & 0x1FFF)
    dd ((%2) << 24) | ((%4) << 16) | (%3)
%endmacro

; G_LOAD vdst, vaddr, saddr, imm_offset   (one dword)
%macro G_LOAD 4
    G_LOADX GLOBAL_LOAD_B32, %1, %2, %3, %4
%endmacro

; G_STOREX op, vaddr(32-bit offset), vdata, saddr(even sgpr pair), imm_offset
; GFX11: ENCOD at bits 16-17, 13-bit signed offset.
%macro G_STOREX 5
    dd 0xDC000000 | ((%1) << 18) | (2 << 16) | ((%5) & 0x1FFF)
    dd ((%4) << 16) | ((%3) << 8) | (%2)
%endmacro

; The same with GLC set (bit 14 on GFX11, bit 16 on GFX10)
%macro G_LOADX_GLC 5
    dd 0xDC000000 | ((%1) << 18) | (2 << 16) | (1 << 14) | ((%5) & 0x1FFF)
    dd ((%2) << 24) | ((%4) << 16) | (%3)
%endmacro
%macro G_STOREX_GLC 5
    dd 0xDC000000 | ((%1) << 18) | (2 << 16) | (1 << 14) | ((%5) & 0x1FFF)
    dd ((%4) << 16) | ((%3) << 8) | (%2)
%endmacro
; G_ATOMIC_GLC op, vdst, vaddr, vdata, saddr(even sgpr pair), imm_offset
%macro G_ATOMIC_GLC 6
    dd 0xDC000000 | ((%1) << 18) | (2 << 16) | (1 << 14) | ((%6) & 0x1FFF)
    dd ((%2) << 24) | ((%5) << 16) | ((%4) << 8) | (%3)
%endmacro

; G_STORE vaddr, vdata, saddr, imm_offset   (one dword)
%macro G_STORE 4
    G_STOREX GLOBAL_STORE_B32, %1, %2, %3, %4
%endmacro

; ------------------------------------------------------------------ DS ------
; DS opcodes: RDNA3 renamed ds_read_* -> ds_load_*, ds_write_* -> ds_store_*,
; but the encoding (bits 18-23 of dword0, base 0xD8000000) is UNCHANGED.
%define DS_WRITE_B32        0x0D
%define DS_SWIZZLE_B32      0x35
%define DS_READ_B32         0x36
%define DS_WRITE_B64        0x4D
%define DS_WRITE_B128       0xDF
%define DS_READ_B128        0xFF
%define DS_ADD_U32              0x00
%define DS_READ2_B32            0x37
%define DS_WRITE2_B32           0x0E
%define DS_READ_B64             0x76
; bit-mask swizzle within 32 lanes: lane' = lane ^ xor_mask
%define SWZ_XOR(m)          (0x1F | ((m) << 10))

; DS_SWIZZLE vdst, vsrc, offset16
%macro DS_SWIZZLE 3
    dd 0xD8000000 | (DS_SWIZZLE_B32 << 18) | ((%3) & 0xFFFF)
    dd ((%1) << 24) | (%2)
%endmacro

; DS_WRITE op, addr, data0, offset16
%macro DS_WRITE 4
    dd 0xD8000000 | ((%1) << 18) | ((%4) & 0xFFFF)
    dd ((%3) << 8) | (%2)
%endmacro

; DS_READ op, vdst, addr, offset16
%macro DS_READ 4
    dd 0xD8000000 | ((%1) << 18) | ((%4) & 0xFFFF)
    dd ((%2) << 24) | (%3)
%endmacro

; DS_OP op, vdst, addr, data0, data1, offset16
%macro DS_OP 6
    dd 0xD8000000 | ((%1) << 18) | ((%6) & 0xFFFF)
    dd ((%2) << 24) | ((%5) << 16) | ((%4) << 8) | (%3)
%endmacro

; S_SOPP op, imm16
%macro S_SOPP 2
    dd 0xBF800000 | ((%1) << 16) | ((%2) & 0xFFFF)
%endmacro

; ------------------------------------------------ HSA kernel descriptor -----
; AMD_KD label, code_label, kernarg_bytes, lds_bytes, rsrc1, rsrc2
; 64-byte descriptor consumed by the CP's AQL packet processor.
%define KCP_KERNARG_PTR     (1 << 3)
%define KCP_WAVE32          (1 << 10)

; rsrc1 for gfx11 wave32: VGPR granule = 8 regs, FP denorms on, DX10 clamp,
; IEEE, WGP mode on (bit 29), MEM_ORDERED, FWD_PROGRESS. Same layout as gfx10 wave32.
%define RSRC1_GFX11(vgprs)  (0xE0AC0000 | ((((vgprs) + 7) / 8) - 1))
; Alias for compatibility with kernels that use RSRC1_GFX10.
%define RSRC1_GFX10(vgprs)  RSRC1_GFX11(vgprs)
; rsrc2: USER_SGPR_COUNT=2 (kernarg ptr in s[0:1]), TGID_X_EN (wg id x in s2)
%define RSRC2_KARG_TGIDX    0x00000084

%define AMD_KD RDNA_KD
%macro RDNA_KD 6
align 256
%1:
    dd %4                   ; group_segment_fixed_size (LDS)
    dd 0                    ; private_segment_fixed_size
    dd %3                   ; kernarg_size
    dd 0
    dq %2 - %1              ; kernel_code_entry_byte_offset
    times 20 db 0
    dd 0                    ; compute_pgm_rsrc3
    dd %5                   ; compute_pgm_rsrc1
    dd %6                   ; compute_pgm_rsrc2
    dw KCP_KERNARG_PTR | KCP_WAVE32
    dw 0
    dd 0
align 256
%endmacro

%endif