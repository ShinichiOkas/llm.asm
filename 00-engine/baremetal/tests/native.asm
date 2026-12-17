; Native entry links the same four ELF objects as the independent byte oracle.
bits 64
default rel
extern rpc_wire, rpc_validate, radix3_build, gmmu_init, gmmu_map, gmmu_walk
extern fw_sections, vbios_fwsec
global _start
section .text
_start:
    cmp qword [rsp],2
    jne .failed
    mov rdi,[rsp+16]
    xor esi,esi
    xor edx,edx
    mov eax,2                  ; open firmware read-only
    syscall
    test rax,rax
    js .failed
    mov r8,rax
    mov rdi,rax
    xor esi,esi
    mov edx,2
    mov eax,8                  ; lseek to EOF
    syscall
    cmp rax,84277400
    jne .failed
    mov rsi,rax
    xor edi,edi
    mov edx,1                  ; PROT_READ
    mov r10d,2                 ; MAP_PRIVATE
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .failed
    mov rdi,rax
    mov esi,84277400
    lea rdx,[sections]
    call fw_sections
    test eax,eax
    jz .failed
    cmp qword [sections+8],0x5053000
    jne .failed
    call shared_selftest
    test eax,eax
    jnz .failed
    mov eax,1
    mov edi,1
    lea rsi,[message]
    mov edx,msg_len
    syscall
    xor edi,edi
    jmp .exit
.failed:
    mov edi,1
.exit:
    mov eax,60
    syscall
%include "crc32.inc"
%include "tests/shared.inc"
message: db 'PASS native NASM executable: real R610 ELF, wire XOR, Radix3, GMMU',10
msg_len equ $-message
section .bss
align 4096
guest_workspace: resb 32*4096
sections: resq 6
