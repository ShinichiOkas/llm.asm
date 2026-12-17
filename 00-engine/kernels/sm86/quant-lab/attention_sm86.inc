; FP16 Q/K/V, FP32 dot and softmax state, FP16 output. Four keys per
; online-softmax tile. Warp owns one causal query row and 2 dimensions/lane.
; Decode uses one warp, prefill groups four independent rows in a 128-thread CTA.
%macro exp2 2
    S_MUFU MUFU_EX2,%1,%2,WRITE0
    drain
%endmacro

%macro attention 2
global gqa_ %+ %1
gqa_ %+ %1:
    special R0,SR_LANEID
    special R1,SR_CTAID_X       ; KV head
    special R2,SR_CTAID_Y       ; query tile
    special R3,SR_CTAID_Z       ; query head within group
    special R4,SR_TID_X
    S_SHF_R_U32_I R4,R4,5,A
    S_IMAD_I R4,R2,%2,R4,A     ; query index in current chunk
    S_MOV_C0 R5,0x188,A         ; query_count
    S_ISETP_U32_R CMP_GE,P0,R4,R5,CTRL_YLD(13)
    S_EXIT PRED_P0,A            ; warp-uniform for the final prefill tile
    S_MOV_C0 R16,0x180,A        ; Hkv
    S_MOV_C0 R17,0x184,A        ; Hq / Hkv
    S_MOV_C0 R18,0x18c,A        ; kv_count
    S_MOV_C0 R19,0x190,A        ; absolute position of query 0
    S_IMAD_R R5,R1,R17,R3,A     ; q_head
    S_IMAD_R R3,R16,R17,RZ,A    ; Hq
    S_IMAD_R R5,R4,R3,R5,A      ; query token-head
    S_IADD3_R R19,R19,R4,RZ,A
    S_IADD3_I R19,R19,1,RZ,A
    S_ISETP_U32_R CMP_LT,P0,R18,R19,CTRL_YLD(13)
    S_SEL_R R19,R18,R19,P0,A    ; causal end, exclusive
    pointer R6,0x168            ; Q
    pointer R8,0x170            ; K
    pointer R10,0x178           ; V
    pointer R12,0x160           ; output
    S_IMAD_WIDE_U32_I R6,R5,128,R6,A
    S_IMAD_WIDE_U32_I R12,R5,128,R12,A
    S_IMAD_WIDE_U32_I R8,R1,128,R8,A
    S_IMAD_WIDE_U32_I R10,R1,128,R10,A
    S_IMAD_WIDE_U32_I R6,R0,4,R6,A
    S_IMAD_WIDE_U32_I R8,R0,4,R8,A
    S_IMAD_WIDE_U32_I R10,R0,4,R10,A
    S_IMAD_WIDE_U32_I R12,R0,4,R12,A
    S_SHL_I R16,R16,7,A         ; KV token stride in bytes
    load S_LDG_E,R5,R6,0
    S_F16_TO_F32_H0 R20,R5,A
    S_F16_TO_F32_H1 R21,R5,A
    S_MOV_I R22,0xff800000,A     ; running max (log2 scale)
    S_MOV_I R23,0,A              ; running sum
    S_MOV_I R24,0,A              ; running O_j
    S_MOV_I R25,0,A              ; running O_{j+1}
    S_MOV_I R28,0,A              ; next KV position
    S_ISETP_U32_I CMP_EQ,P0,R19,0,CTRL_YLD(13)
    S_BRA %%output,PRED_P0,A
%%tile:
    S_MOV_R R29,R22,A            ; max across old state and this tile
%assign kk 0
%rep 4
    S_MOV_I (R32+kk),0xff800000,A  ; neutral masked score
    S_MOV_I (R36+kk),0,A           ; zero half2 V
%assign kk kk+1
%endrep
%assign kk 0
%rep 4
    S_ISETP_U32_R CMP_GE,P0,R28,R19,CTRL_YLD(13)
    ; Uniform branches keep masked keys from issuing out-of-bounds loads.
    S_BRA %%tile_ready,PRED_P0,A
    load S_LDG_E,R26,R8,0
    load S_LDG_E,(R36+kk),R10,0
    S_F16_TO_F32_H0 R30,R26,A
    S_F16_TO_F32_H1 R31,R26,A
    S_FMUL_R R30,R20,R30,A
    S_FFMA_R R30,R21,R31,R30,A
%assign dist 16
%rep 5
    S_SHFL_BFLY R31,R30,dist,WRITE0
    drain
    S_FADD_R R30,R30,R31,A
%assign dist dist/2
%endrep
    S_FMUL_I (R32+kk),R30,0x3e38aa3b,A  ; log2(e) / sqrt(64)
    S_FMAX_R R29,R29,(R32+kk),A
    S_IMAD_WIDE_U32_I R8,R16,1,R8,A
    S_IMAD_WIDE_U32_I R10,R16,1,R10,A
    S_IADD3_I R28,R28,1,RZ,A
%assign kk kk+1
%endrep
%%tile_ready:
    S_FSUB_R R26,R22,R29,A
    exp2 R26,R26
    S_FMUL_R R23,R23,R26,A
    S_FMUL_R R24,R24,R26,A
    S_FMUL_R R25,R25,R26,A
    S_MOV_R R22,R29,A
%assign kk 0
%rep 4
    S_FSUB_R R30,(R32+kk),R22,A
    exp2 R30,R30
    S_FADD_R R23,R23,R30,A
    S_F16_TO_F32_H0 R26,(R36+kk),A
    S_F16_TO_F32_H1 R27,(R36+kk),A
    S_FFMA_R R24,R30,R26,R24,A
    S_FFMA_R R25,R30,R27,R25,A
%assign kk kk+1
%endrep
    S_ISETP_U32_R CMP_LT,P0,R28,R19,CTRL_YLD(13)
    S_BRA %%tile,PRED_P0,A
    S_MUFU MUFU_RCP,R26,R23,WRITE0
    drain
    S_FMUL_R R24,R24,R26,A
    S_FMUL_R R25,R25,R26,A
%%output:
    S_F32_TO_F16_PACK R26,R25,R24,WRITE0
    drain
    store S_STG_E,R12,0,R26
    finish
%endmacro
