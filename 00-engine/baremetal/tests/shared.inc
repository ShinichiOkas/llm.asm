; Ring-zero smoke test uses the same builders linked into the host suite.
shared_selftest:
    push r12
    lea rsi,[crc_check]
    xor ecx,ecx
    call crc32
    test eax,eax
    jnz .bad
    lea rsi,[crc_check]
    mov ecx,9
    call crc32
    cmp eax,0xcbf43926
    jne .bad
    lea r12,[guest_workspace]
    mov rdi,r12
    lea rsi,[test_word]
    mov edx,4
    mov ecx,76
    mov r8d,7
    mov r9d,12
    call rpc_wire
    cmp eax,56
    jne .bad
    mov rdi,r12
    mov esi,eax
    mov edx,7
    mov ecx,76
    mov r8d,12
    call rpc_validate
    test eax,eax
    jz .bad
    lea rdi,[r12+4096]
    mov esi,3*4096
    mov edx,0x200000
    lea rcx,[test_frames]
    mov r8d,2
    call radix3_build
    cmp eax,12288
    jne .bad
    cmp qword [r12+4096],0x201000
    jne .bad
    cmp qword [r12+8192],0x202000
    jne .bad
    cmp qword [r12+12288+8],0x301000
    jne .bad
    lea rax,[r12+8192]
    mov [r12],rax
    mov qword [r12+8],0x400000
    mov qword [r12+16],16
    mov qword [r12+32],1
    mov qword [r12+40],0
    mov rdi,r12
    call gmmu_init
    mov rdi,r12
    mov rsi,0x814500606000
    mov rdx,0x234560000
    mov ecx,12
    mov r8d,2
    mov r9d,1
    call gmmu_map
    test eax,eax
    jz .bad
    mov rdi,r12
    mov rsi,0x814500606ac1
    lea rdx,[r12+64]
    call gmmu_walk
    test eax,eax
    jz .bad
    mov rax,0x234560ac1
    cmp [r12+64],rax
    jne .bad
    mov rdi,r12
    mov rsi,0x814500800000
    mov edx,0x600000
    mov ecx,21
    xor r8d,r8d
    xor r9d,r9d
    call gmmu_map
    test eax,eax
    jz .bad
    mov rdi,r12
    mov rsi,0x8145009fffff
    lea rdx,[r12+64]
    call gmmu_walk
    test eax,eax
    jz .bad
    cmp qword [r12+64],0x7fffff
    jne .bad
    xor eax,eax
    pop r12
    ret
.bad:
    mov eax,1
    pop r12
    ret
test_word: dd 0x12345678
test_frames: dq 0x300000,0x301000
crc_check: db '123456789'
