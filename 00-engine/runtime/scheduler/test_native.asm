bits 64
default rel
%include "scheduler_abi.inc"
global _start

section .rodata
ids: times 17 dd 11
delta: dd 99
values: times 17 dq 0x1234567890abcdef
modified: dq 0xfedcba0987654321
ok: db "PASS native page allocation, pinning, COW, rollback and exhaustion",10
ok_len equ $-ok

section .text
_start:
    mov edi,2
    mov esi,3
    mov edx,32
    mov ecx,8
    mov r8d,8
    call sb_create
    test rax,rax
    jz .fail
    mov r12,rax
    mov rdi,rax
    xor esi,esi
    lea rdx,[ids]
    lea rcx,[values]
    mov r8d,15
    call sb_extend
    test eax,eax
    jnz .fail
    mov rdi,r12
    xor esi,esi
    call sb_publish
    cmp eax,15
    jne .fail
    mov rdi,r12
    mov esi,1
    lea rdx,[ids]
    mov ecx,15
    call sb_match
    cmp eax,15
    jne .fail
    mov rdi,r12
    mov esi,1
    mov edx,0
    call sb_kv
    mov r13,rax
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    call sb_kv
    cmp rax,r13
    jne .fail
    mov rdi,r12
    mov esi,1
    lea rdx,[delta]
    lea rcx,[modified]
    mov r8d,1
    call sb_extend
    test eax,eax
    jnz .fail
    mov rdi,r12
    mov esi,1
    xor edx,edx
    call sb_kv
    cmp rax,r13
    je .fail
    mov rdx,[values]
    cmp [rax],rdx
    jne .fail
    mov rdx,[modified]
    cmp [rax+15*8],rdx
    jne .fail
    mov rdi,r12
    mov esi,1
    lea rdx,[ids]
    xor ecx,ecx
    mov r8d,1
    call sb_extend
    cmp eax,SB_FULL
    jne .fail
    mov rdi,r12
    mov esi,1
    call sb_length
    cmp eax,16
    jne .fail
    mov rdi,r12
    xor esi,esi
    call sb_release
    mov rdi,r12
    call sb_evict
    cmp eax,1
    jne .fail
    mov rdi,r12
    mov esi,1
    lea rdx,[ids]
    xor ecx,ecx
    mov r8d,1
    call sb_extend
    test eax,eax
    jnz .fail
    mov rdi,r12
    mov esi,2
    mov edx,1
    mov ecx,17
    call sb_clone
    test eax,eax
    jnz .fail
    mov rdi,r12
    mov esi,1
    mov edx,9
    call sb_truncate
    test eax,eax
    jnz .fail
    mov rdi,r12
    mov esi,2
    call sb_release
    mov rdi,r12
    mov esi,1
    call sb_release
    mov rdi,r12
    call sb_free_blocks
    cmp eax,2
    jne .fail
    mov rdi,r12
    call sb_destroy
    test eax,eax
    jnz .fail
    mov eax,1
    mov edi,1
    lea rsi,[ok]
    mov edx,ok_len
    syscall
    xor edi,edi
    jmp .exit
.fail:
    mov edi,1
.exit:
    mov eax,60
    syscall
section .note.GNU-stack noalloc noexec nowrite progbits
