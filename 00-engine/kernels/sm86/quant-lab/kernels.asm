; Each entry is a separate warp/CTA program in the relocatable .sass section.
bits 64
%include "sass_sm86.inc"
%include "q4k/sass_q4k_ext.inc"
section .sass progbits alloc noexec nowrite align=256

; Conservative lab schedule. Drain every variable producer and store before
; reusing its data, address, or scoreboard slot, including at branch joins.
%define A CTRL_ALU(8)
%define WRITE0 CTRL_WR(0, 2)
%define READ0 CTRL_RD(0, 2)
%macro drain 0
    S_NOP CTRL_WAIT(1, 8)
%endmacro
%macro load 4
    %1 %2, %3, %4, WRITE0
    drain
%endmacro
%macro store 4
    %1 %2, %3, %4, READ0
    drain
%endmacro
%macro special 2
    S_S2R %1, %2, WRITE0
    drain
%endmacro
%macro to_float 1
    S_I2F_S32 %1, %1, WRITE0
    drain
%endmacro
%macro pointer 2
    S_MOV_C0 %1, %2, A
    S_MOV_C0 (%1+1), (%2+4), A
%endmacro
%macro finish 0
    S_EXIT PRED_PT, CTRL_ALU(5)
    times ((256 - (($-$$) & 255)) & 255)/16 dq 0x7918, A  ; SM86 NOP
%endmacro

%include "quant_sm86.inc"
%include "attention_sm86.inc"

gemv Q2_K,84
gemv Q3_K,110
gemv Q5_K,176
gemv IQ4_XS,136
gemm Q2_K,84
gemm Q3_K,110
gemm Q5_K,176
gemm IQ4_XS,136
attention decode,1
attention prefill,4
section .note.GNU-stack noalloc noexec nowrite progbits
