; test_sass_sm37.asm - every sass_sm37.inc macro, with edge-case operands.
; test_sass_sm37.sass lists the same code in the toolchain's text format;
; test_kernels_sm37.py requires the two to give identical bytes.

bits 64

%include "sass_sm37.inc"

section .rodata align=256

global sass_kernels_start
global sass_kernels_end
global k_test_a
global k_test_b
global k_test_c
global k_test_d

sass_kernels_start:

k_test_a:                                           ; group 0 starts here
    K_MOV_C0             R0, 0x0, 0x20
    K_MOV_C0             R254, 0x7ffc, 0xff, PRED_P0
    K_MOV32I             RZ, 0xffffffff, 0x00, PRED_NP6
    K_MOV32I             R7, -2, 0x01
    K_S2R                R8, SR_LANEID, 0x10
    K_S2R                R9, SR_TID_Z, 0x11, PRED_NP3
    K_S2R                R10, SR_CTAID_Y, 0x12
.mid:                                               ; group 1: a group address
    K_IMAD_C0            R11, R12, 0x140, R13, 0x2c, PRED_P6
    K_IMAD_R_C0          R14, R15, R16, 0x8, 0x2d
.inner:                                             ; mid-group: the instruction itself
    K_IMAD_U32_HI_X_R_C0 R17, R18, R19, 0x14c, 0x2e, PRED_NP0
    K_ISCADD_CC_C0       R20, R21, 0x150, 0, 0x2f
    K_ISCADD_CC_C0       R22, R23, 0x154, 31, 0x30
    K_ST_E               R24, 0x10, R25, 0x31
    K_ST_E               R26, -4, R27, 0x32, PRED_P1
    K_BRA                .mid, 0x33                  ; backward, to a group address
    K_BRA                .inner, 0x34, PRED_NP2       ; backward, mid-group
    K_BRA                .fwd, 0x35, PRED_P4          ; forward, to a later group
    K_NOP                0x36
    K_EXIT               0x37, PRED_NP5
    K_EXIT               0x38
    K_NOP                0x39
.fwd:                                               ; group 3
    K_EXIT               0x3a
    K_END_KERNEL                                    ; slot 1: BRA to itself

    K_ALIGN 256                                     ; already aligned: no padding
k_test_b:
    K_MOV_C0             R1, 0x44, 0x30
    K_EXIT               0x2e
    K_MOV_C0             R2, 0x48, 0x30
    K_MOV_C0             R3, 0x4c, 0x30
    K_MOV_C0             R4, 0x50, 0x30
    K_MOV_C0             R5, 0x54, 0x30
    K_MOV_C0             R6, 0x58, 0x30
    K_END_KERNEL                                    ; slot 0: BRA to the group address

    K_ALIGN 256                                     ; two NOP groups
k_test_c:
    K_EXIT               0x2e
    K_END_KERNEL

    K_ALIGN 256
k_test_d:                                           ; step 4b's macros
    K_SSY                .join, 0x00                 ; forward, to a group address
    K_SSY                .mid, 0xff                  ; forward, mid-group
    K_NOP_S              0x2f
    K_NOP_S              0x01, PRED_NP6
    K_BAR_SYNC           0x20
    K_BAR_SYNC           0x21, PRED_P5
    K_TEXDEPBAR          0x0, 0xc2
.join:                                              ; group 1
    K_TEXDEPBAR          63, 0x92, PRED_NP4
    K_MOV                R0, R254, 0x02
    K_MOV                RZ, RZ, 0x03, PRED_P1
    K_SEL                R1, R2, R3, PRED_P0, 0x04
    K_SEL                R254, RZ, R4, PRED_NPT, 0x05, PRED_NP2
.mid:
    K_IADD               R5, R6, R7, 0x06
    K_IADD_CC            R8, R9, RZ, 0x07, PRED_P3
    K_IADD_X             R10, RZ, R11, 0x08
    K_IADD32I            R12, R13, 0xffffffff, 0x09
    K_IADD32I            R14, R15, -0x80000000, 0x0a, PRED_NP0
    K_IADD32I_CC         R16, R17, 0x10, 0x0b
    K_IMAD_I             R18, R19, 0x7ffff, R20, 0x0c
    K_IMAD_I             R21, R22, -0x80000, R23, 0x0d, PRED_P6
    K_IMAD_U32_CC_I      R24, R25, 0x8, R26, 0x0e
    K_IMAD_U32_HI_X_I    R27, R28, -1, RZ, 0x0f
    K_IMAD_U32_CC_R_C0   R29, R30, R31, 0x7ffc, 0x10
    K_ISCADD_C0          R32, R33, 0x0, 0, 0x11
    K_ISCADD_C0          R34, R35, 0x158, 31, 0x12, PRED_NP1
    K_SHR_U32_I          R36, R37, 0x1f, 0x13
    K_SHR_U32_I          R38, R39, -0x80000, 0x14
    K_SHF_L              R40, RZ, 0, R41, 0x15
    K_SHF_L              R42, R43, 63, R44, 0x16, PRED_P2
    K_SHF_R              R45, R46, 0x5, RZ, 0x17
    K_LOP32I_AND         R47, R48, 0x1f, 0x18
    K_LOP32I_AND         R49, R50, 0xffffffff, 0x19, PRED_NP5
    K_PRMT_I             R51, RZ, 0xfff7, R52, 0x1a
    K_PRMT_I             R53, R54, -0x80000, R55, 0x1b
    K_BFI_I              R56, R57, 0x302, RZ, 0x1c
    K_BFI_I              R58, R59, 0x7ffff, R60, 0x1d, PRED_P4
    K_ISETP_NE_AND       P0, PT, R61, RZ, PRED_PT, 0x1e
    K_ISETP_NE_AND       P6, P5, R62, R63, PRED_NP3, 0x1f, PRED_P0
    K_ISETP_NE_AND_C0    P1, P2, RZ, 0x164, PRED_P4, 0x20
    K_ISETP_GE_U32_AND   P3, PT, R64, R65, PRED_NPT, 0x21
    K_ISETP_GE_U32_AND_C0 PT, P4, R66, 0x7ffc, PRED_PT, 0x22, PRED_NP6
    K_FADD               R67, R68, R69, 0x23
    K_FADD               R70, RZ, R71, 0x24, PRED_P1
    K_FMUL               R72, R73, R74, 0x25
    K_FFMA               R75, R76, R77, R78, 0x26
    K_FFMA               R79, R80, R81, RZ, 0x27, PRED_NP2
    K_FFMA_R_C0          R82, R83, R84, 0x15c, 0x28
    K_FSETP_GT_AND       P5, PT, R85, R86, PRED_PT, 0x29
    K_FSETP_GT_OR        P0, P1, R87, R88, PRED_P0, 0x2a
    K_FSETP_EQ_AND       P2, PT, R89, R90, PRED_NP0, 0x2b, PRED_P3
    K_MUFU_RSQ           R91, R92, 0x2c
    K_MUFU_RSQ           R93, RZ, 0x2d, PRED_NP4
    K_I2F_F32_S32        R94, R95, 0x2e
    K_I2F_F32_S8         R96, R97, 0, 0x2f
    K_I2F_F32_S8         R98, R99, 1, 0x30
    K_I2F_F32_S8         R100, R101, 2, 0x31
    K_I2F_F32_S8         R102, R103, 3, 0x32, PRED_P5
    K_F2F_F32_F16        R104, R105, 0x33
    K_F2F_F32_F16        R106, RZ, 0x34, PRED_NP5
    K_LD_E               R107, R108, 0x0, 0x35
    K_LD_E               R109, R110, -4, 0x36, PRED_P6
    K_ST_E_128           R112, 0x10, R116, 0x37
    K_ST_E_128           R120, 0xfffffff0, R248, 0x38, PRED_NP6   ; the last quad
    K_LDG_E_128_P        R124, R126, 0x39
    K_LDG_E_128_T        R128, R130, 0x3a, PRED_P0
    K_LDG_E_64_T         R132, R134, 0x3b
    K_LDG_E_U16_P        R135, R136, 0x3c
    K_LDG_E_S8_T         R137, R138, 0x3d, PRED_NP1
    K_LDS                R139, R140, 0x0, 0x3e
    K_LDS                R141, RZ, 0xffffff, 0x3f, PRED_P2
    K_LDS                R142, R143, -0x800000, 0x40
    K_STS                R144, 0x20, R145, 0x41
    K_STS                RZ, -4, RZ, 0x42, PRED_NP3
    K_STS_S              R146, 0x7fffff, R147, 0x43
    K_SHFL_BFLY_I        PT, R148, R149, 0x10, 0x1f, 0x44
    K_SHFL_BFLY_I        P3, R150, RZ, 31, 0x1fff, 0x45, PRED_P4
    K_SHFL_BFLY_I        P0, R151, R152, 0, 0, 0x46
    K_FADD_I             R153, R154, 0x3f800000, 0x48          ; step 4c's macros
    K_FADD_I             RZ, RZ, 0x80001000, 0x49, PRED_P5
    K_FMUL32I            R155, R156, 0xbfb8aa3b, 0x4a
    K_FMUL32I            R157, RZ, 0x1, 0x4b, PRED_NP6
    K_FMNMX_I            R158, R159, 0xc2a00000, PRED_NPT, 0x4c
    K_FMNMX_I            R160, R161, 0x42a00000, PRED_PT, 0x4d, PRED_P0
    K_FMNMX_I            R162, R163, 0x80000000, PRED_NP3, 0x4e
    K_MUFU_EX2           R164, R165, 0x4f
    K_MUFU_RCP           R166, RZ, 0x50, PRED_NP1
    K_RRO_EX2            R167, R168, 0x51
    K_RRO_EX2            RZ, R169, 0x52, PRED_P2
    K_LDG_E_U16_T        R170, R172, 0x53
    K_LDG_E_U16_T        R171, R252, 0x54, PRED_NP3
    K_SHL_I              R173, R174, 0x3, 0x55
    K_SHL_I              RZ, R175, 0x7ffff, 0x56, PRED_P6
    K_LDS_128            R176, RZ, 0x0, 0x57
    K_LDS_128            R248, R180, -0x10, 0x58, PRED_NP4     ; the last quad
    K_IADD_NA            R181, R182, R183, 0x59
    K_IADD_NA            RZ, RZ, R184, 0x5a, PRED_P1
    K_IADD_CC_C0         R185, R186, 0x180, 0x5b
    K_IADD_X_C0          R187, RZ, 0x7ffc, 0x5c, PRED_NP2
    K_IMUL_C0            R188, R189, 0x19c, 0x5d
    K_IMUL_C0            R190, RZ, 0x0, 0x5e, PRED_P3
    K_ICMP_EQ            R191, R192, R193, R194, 0x5f
    K_ICMP_EQ            RZ, RZ, R195, RZ, 0x60, PRED_NP4
    K_ICMP_EQ_C0         R196, R197, 0x150, R198, 0x61
    K_IMAD_C0            R199, R200, 0x198, R201, 0x62, PRED_P5
    K_ISETP_GE_U32_AND_I P0, PT, R202, 0x2, PRED_PT, 0x63
    K_ISETP_GE_U32_AND_I P6, P5, R203, -0x80000, PRED_NP3, 0x64, PRED_P6
    K_FSUB               R204, R205, R206, 0x65
    K_FRSUB              R207, R208, RZ, 0x66, PRED_NP5
    K_FADD_S             R209, R210, R211, 0x67
    K_FMUL_C0            R212, R213, 0x1a0, 0x68, PRED_NP0
    K_FMNMX              R214, R215, R216, PRED_NPT, 0x69
    K_FMNMX              R217, RZ, R218, PRED_P2, 0x6a, PRED_P1
    K_ST_E_64            R220, 0x0, R222, 0x6b
    K_ST_E_64_S          R224, -8, R252, 0x6c, PRED_NP6    ; the last pair
    K_LD_E_128           R228, R226, 0x10, 0x6d
    K_LD_E_128           R232, R230, -0x10, 0x6e, PRED_P0
    K_LDG_E_64_P         R234, R236, 0x6f
    K_LDG_E_64_P         R238, R252, 0x70, PRED_NP1
    K_STS_64             R239, 0x2180, R240, 0x71
    K_STS_64             RZ, -8, R242, 0x72, PRED_P2
    K_EXIT               0x47
    K_END_KERNEL

sass_kernels_end:
    K_PACK_END
