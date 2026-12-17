; R4 = block for row (lane/4), R6 = same + byte index within group.
; g is the compile-time index of a contiguous group of 16 weights.
; A second row, if present, starts at the constant byte offset rowoff.
%macro get_bits 4          ; dst, src, right shift, mask
    S_SHF_R_U32_I %1, %2, %3, A
    S_LOP3_I %1, %1, %4, LOP3_AND, A
%endmacro

%macro scales 3            ; format, g, rowoff -> R20=step, R21=minimum
%assign g %2
%assign h (g/2)
%assign rowoff %3
%ifidni %1,Q2_K
    load S_LDG_E_U16,R20,R4,rowoff+80
    load S_LDG_E_U16,R21,R4,rowoff+82
    load S_LDG_E_U8,R22,R4,rowoff+g
    get_bits R23,R22,4,15
    S_LOP3_I R22,R22,15,LOP3_AND,A
%elifidni %1,Q3_K
    load S_LDG_E_U16,R20,R4,rowoff+108
    load S_LDG_E_U8,R22,R4,rowoff+96+(g&7)
    get_bits R22,R22,4*(g/8),15
    load S_LDG_E_U8,R24,R4,rowoff+104+(g&3)
    get_bits R24,R24,2*(g/4),3
    S_IMAD_I R22,R24,16,R22,A
    S_IADD3_I R22,R22,-32,RZ,A
%elifidni %1,Q5_K
    load S_LDG_E_U16,R20,R4,rowoff
    load S_LDG_E_U16,R21,R4,rowoff+2
  %if h < 4
    load S_LDG_E_U8,R22,R4,rowoff+4+h
    load S_LDG_E_U8,R23,R4,rowoff+8+h
    S_LOP3_I R22,R22,63,LOP3_AND,A
    S_LOP3_I R23,R23,63,LOP3_AND,A
  %else
    load S_LDG_E_U8,R24,R4,rowoff+8+h
    get_bits R22,R24,0,15
    get_bits R23,R24,4,15
    load S_LDG_E_U8,R24,R4,rowoff+h
    load S_LDG_E_U8,R25,R4,rowoff+4+h
    get_bits R24,R24,6,3
    get_bits R25,R25,6,3
    S_IMAD_I R22,R24,16,R22,A
    S_IMAD_I R23,R25,16,R23,A
  %endif
%else                       ; IQ4_XS
    load S_LDG_E_U16,R20,R4,rowoff
    load S_LDG_E_U16,R24,R4,rowoff+2
    load S_LDG_E_U8,R22,R4,rowoff+4+(h/2)
    get_bits R22,R22,4*(h&1),15
    get_bits R24,R24,2*h,3
    S_IMAD_I R22,R24,16,R22,A
    S_IADD3_I R22,R22,-32,RZ,A
%endif
    S_F16_TO_F32_H0 R20,R20,A
    to_float R22
    S_FMUL_R R20,R20,R22,A
%ifidni %1,Q2_K
    %define %%affine 1
%elifidni %1,Q5_K
    %define %%affine 1
%endif
%ifdef %%affine
    S_F16_TO_F32_H0 R21,R21,A
    to_float R23
    S_FMUL_R R21,R21,R23,A
%endif
%endmacro

; Register-selector PRMT has SM86 register opcode 0x216, immediate form 0x816.
; LUT entries [0:8] and [8:16] occupy two pairs of registers. Selector 0..7
; picks one byte. PRMT 0x8880 then sign-extends that byte.
%macro iq_lookup 1
    S_ISETP_U32_I CMP_GE,P1,%1,8,CTRL_YLD(13)
    S_LOP3_I %1,%1,7,LOP3_AND,A
    S_SEL_R R26,R54,R52,P1,A
    S_SEL_R R27,R55,R53,P1,A
    dq 0x7216 | (%1 << 16) | (R26 << 24) | (%1 << 32)
    dq R27 | A
    S_PRMT_I %1,%1,0x8880,RZ,A
%endmacro

%macro codes 3              ; format, g, additional constant byte offset
%assign g %2
%assign h (g/2)
%assign off %3
%ifidni %1,Q2_K
    load S_LDG_E_U16,R28,R6,off+16+32*(g/8)+16*(g&1)
    get_bits R28,R28,2*(h&3),0x0303
%elifidni %1,Q3_K
    load S_LDG_E_U16,R28,R6,off+32+32*(g/8)+16*(g&1)
    get_bits R28,R28,2*(h&3),0x0303
    load S_LDG_E_U16,R29,R6,off+16*(g&1)
    get_bits R29,R29,h,0x0101
    S_IMAD_I R28,R29,4,R28,A
%elifidni %1,Q5_K
    load S_LDG_E_U16,R28,R6,off+48+32*(h/2)+16*(g&1)
    get_bits R28,R28,4*(h&1),0x0f0f
    load S_LDG_E_U16,R29,R6,off+16+16*(g&1)
    get_bits R29,R29,h,0x0101
    S_IMAD_I R28,R29,16,R28,A
%else
    load S_LDG_E_U16,R28,R6,off+8+16*h
    get_bits R28,R28,4*(g&1),0x0f0f
%endif
    S_LOP3_I R30,R28,255,LOP3_AND,A
    S_SHF_R_U32_I R31,R28,8,A
%ifidni %1,Q3_K
    S_IADD3_I R30,R30,-4,RZ,A
    S_IADD3_I R31,R31,-4,RZ,A
%elifidni %1,IQ4_XS
    iq_lookup R30
    iq_lookup R31
%endif
%endmacro

%macro tile_base 3          ; format, bytes/block, rows/tile
    special R0,SR_LANEID
    special R1,SR_CTAID_X
    S_SHF_R_U32_I R2,R0,2,A
    S_LOP3_I R3,R0,3,LOP3_AND,A
    pointer R4,0x168         ; packed GGML blocks
    pointer R8,0x170         ; activations
    pointer R10,0x160        ; outputs
    S_IMAD_I R15,R1,%3,R2,A
    S_IMAD_WIDE_U32_I R4,R15,%2,R4,A
%ifidni %1,IQ4_XS
    S_MOV_I R52,0xbfad9881,A
    S_MOV_I R53,0xf6eaddcf,A
    S_MOV_I R54,0x26190d01,A
    S_MOV_I R55,0x71594535,A
%endif
%endmacro

; One warp computes 8 complete 256-wide row dots. Each quartet of lanes owns
; a row and consumes four adjacent s8 activations per lane and 16-weight group.
%macro gemv 2
global gemv_ %+ %1
gemv_ %+ %1:
    tile_base %1,%2,8
    S_IMAD_WIDE_U32_I R6,R3,4,R4,A
    S_IMAD_WIDE_U32_I R8,R1,256,R8,A
    S_IMAD_WIDE_U32_I R8,R3,4,R8,A
    S_IMAD_WIDE_U32_I R10,R15,4,R10,A
    S_MOV_C0 R17,0x178,A             ; FP32 activation scale for this dispatch
    S_MOV_I R46,0,A
%assign gi 0
%rep 16
    scales %1,gi,0
    codes %1,gi,0
    S_PRMT_I R32,R30,0x4440,R31,A    ; low two bytes are q0,q1
    codes %1,gi,2
    S_PRMT_I R33,R30,0x4440,R31,A
    S_PRMT_I R32,R32,0x5410,R33,A    ; q3:q2:q1:q0
    load S_LDG_E,R18,R8,16*gi
    S_IDP4A_S8 R34,R32,R18,RZ,A
    to_float R34
    S_FMUL_R R34,R34,R20,A
%ifidni %1,Q2_K
    %define %%affine 1
%elifidni %1,Q5_K
    %define %%affine 1
%endif
%ifdef %%affine
    S_MOV_I R35,0x01010101,A
    S_IDP4A_S8 R35,R35,R18,RZ,A
    to_float R35
    S_FFMA_NEGA_R R34,R21,R35,R34,A  ; remove minimum * sum(xq)
%endif
    S_FADD_R R46,R46,R34,A
%assign gi gi+1
%endrep
    S_SHFL_BFLY R34,R46,1,WRITE0
    drain
    S_FADD_R R46,R46,R34,A
    S_SHFL_BFLY R34,R46,2,WRITE0
    drain
    S_FADD_R R46,R46,R34,A
    S_FMUL_R R46,R46,R17,A
    S_ISETP_U32_I CMP_EQ,P0,R3,0,CTRL_YLD(13)
    S_STG_E R10,0,R46,READ0,PRED_P0
    drain
    finish
%endmacro

; Construct one pair of A fragments at k offsets 0 and 8 for the given row.
%macro fragments 5          ; fmt, g, extra row bytes, dest k0 pair, dest k8 pair
    scales %1,%2,%3
%assign half_idx 0
%rep 2
    codes %1,%2,(%3+8*half_idx)
    to_float R30
    to_float R31
    S_FMUL_R R30,R30,R20,A
    S_FMUL_R R31,R31,R20,A
%ifidni %1,Q2_K
    %define %%affine 1
%elifidni %1,Q5_K
    %define %%affine 1
%endif
%ifdef %%affine
    S_FSUB_R R30,R30,R21,A
    S_FSUB_R R31,R31,R21,A
%endif
%if half_idx == 0
    S_F32_TO_F16_PACK %4,R31,R30,WRITE0
%else
    S_F32_TO_F16_PACK %5,R31,R30,WRITE0
%endif
    drain
%assign half_idx half_idx+1
%endrep
%endmacro

; HMMA.16816 row.col. Each lane supplies four packed A registers (two rows
; eight apart), two packed B registers for one column, and four FP32 outputs.
%macro gemm 2
global gemm_ %+ %1
gemm_ %+ %1:
    tile_base %1,%2,16
    S_IMAD_WIDE_U32_I R6,R3,2,R4,A
    S_IMAD_WIDE_U32_I R8,R1,4096,R8,A
    S_IMAD_WIDE_U32_I R8,R2,512,R8,A
    S_IMAD_WIDE_U32_I R8,R3,4,R8,A
    S_IMAD_WIDE_U32_I R10,R15,32,R10,A
    S_IMAD_WIDE_U32_I R10,R3,8,R10,A
%assign ci 0
%rep 4
    S_MOV_I (R48+ci),0,A
%assign ci ci+1
%endrep
%assign gi 0
%rep 16
    fragments %1,gi,0,R40,R42
    fragments %1,gi,(8*%2),R41,R43
    load S_LDG_E,R44,R8,32*gi
    load S_LDG_E,R45,R8,32*gi+16
    S_HMMA_16816_F32 R48,R40,R44,R48,A
%assign gi gi+1
%endrep
    S_NOP A
    S_NOP A                       ; >=24 cycles before consuming final D
    store S_STG_E_64,R10,0,R48
    store S_STG_E_64,R10,256,R50
    finish
%endmacro
