bits 64
default rel

%include "constants.inc"

global g_ctx, bind_bpe, bpe_work_guard, sys_write_all, str_len

section .text
bind_bpe:
    mov     [g_ctx + CTX_B2T_PTR], rdi
    mov     [g_ctx + CTX_HT_PTR], rsi
    mov     [g_ctx + CTX_HT_MASK], rdx
    ret

sys_write_all:
str_len:
    ud2                                 ; only the encoder is under test

section .bss
alignb 16
bpe_work_guard: resb 32                 ; immediately after the OS object's .bss
g_ctx:          resb CTX_SIZE
