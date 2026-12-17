; Run the real pipe protocol and tokenizer. Emit the encoder count and
; prefill IDs on stderr instead of executing a GPU graph.
bits 64
default rel
extern sys_openat_ro,sys_close,sys_fstat,sys_mmap_file,sys_write_all
%include "gguf_qwen35.asm"
%include "host_tokenizer.asm"
section .data
max_seq: dq 65536
section .bss
vocab: resq 1
position: resq 1
temperature: resd 1
sample_history: resd 65536
calls: resq 1

section .text
global _start
_start:
    mov rdi,[rsp+16]
    call gg_open
    call tokenizer_init
    jmp serve_abi_loop

counted_encode:
    inc qword [calls]
    jmp encode_raw
%define encode_raw counted_encode
%include "serve_abi.inc"

clear_state:
    mov qword [position],0
    ret
prefill_ids:
    mov [position],rdx
    mov edi,2
    mov esi,calls
    mov edx,8
    call sys_write_all
    mov edi,2
    mov esi,text_ids
    mov rdx,[position]
    shl rdx,2
    jmp sys_write_all

init_sampling:
    mov dword [sample_history+4],-1
project_head:
flush_graph:
    ret
sample_logits:
    mov eax,[sample_history+4]
    ret
greedy_head:
    mov eax,[text_ids]
    ret
decode_step_and_head:
    inc qword [position]
    mov eax,32
    ret
fail:
fatal:
    mov edi,1
    jmp exit
success:
    xor edi,edi
exit:
    mov eax,231
    syscall
