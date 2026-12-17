; Host test driver for qwen35/json_gate.inc. Reads text on stdin, feeds it to the
; checker in pieces of argv[1] bytes (default: all at once) and exits with
;   0 = a complete JSON object, 1 = valid so far but not complete, 2 = not JSON.
bits 64
default rel
global _start
section .text
%include "qwen35/json_gate.inc"

_start:
    mov r13,1 << 20                     ; piece size
    cmp qword [rsp],2
    jb .read
    mov rsi,[rsp+16]
    xor r13d,r13d
.num:
    movzx eax,byte [rsi]
    test al,al
    jz .read
    imul r13,r13,10
    lea r13,[r13+rax-'0']
    inc rsi
    jmp .num
.read:
    xor r12d,r12d                       ; bytes read
.rd:
    xor eax,eax
    xor edi,edi
    lea rsi,[buf+r12]
    mov edx,BUF_CAP
    sub rdx,r12
    syscall
    test rax,rax
    jle .feed
    add r12,rax
    jmp .rd
.feed:
    lea rdi,[state]
    call jg_reset
    lea rbx,[buf]
.piece:
    test r12,r12
    jz .verdict
    mov rdx,r13
    cmp r12,rdx
    cmovb rdx,r12
    lea rdi,[state]
    mov rsi,rbx
    add rbx,rdx
    sub r12,rdx
    call jg_feed
    test eax,eax
    jnz .piece
    mov edi,2
    jmp .exit
.verdict:
    xor edi,edi
    cmp byte [state+JG_MODE],JG_M_DONE
    je .exit
    mov edi,1
.exit:
    mov eax,60
    syscall

section .bss
BUF_CAP equ 1 << 20
state: resb JG_SIZE
buf:   resb BUF_CAP
