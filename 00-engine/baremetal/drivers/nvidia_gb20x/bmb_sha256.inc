; SHA-256 (FIPS 180-4), scalar, for the media pins.
; sha256(rdi = data, rsi = byte length, rdx = 32-byte digest out).
; Clobbers rax, rcx, rdx, rsi, rdi, r8-r11. Needs sha256_init, sha256_k (data)
; and sha_state (32 bytes, bss).

sha256:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,216                         ; tail blocks at rsp+64 (128 B), saved args at rsp+192
    mov [rsp+192],rdx
    mov [rsp+200],rsi
    mov r12,rdi                         ; cursor
    lea rsi,[sha256_init]
    lea rdi,[sha_state]
    mov ecx,4
    rep movsq
    mov r13,[rsp+200]                   ; bytes left
.full:
    cmp r13,64
    jb .tail
    mov rdi,r12
    call sha256_block
    add r12,64
    sub r13,64
    jmp .full
.tail:
    ; Copy the remainder, 0x80, zeros, 64-bit big-endian bit length.
    lea rdi,[rsp+64]
    xor eax,eax
    mov ecx,128
    rep stosb
    lea rdi,[rsp+64]
    mov rsi,r12
    mov rcx,r13
    rep movsb
    mov byte [rdi],0x80
    mov rax,[rsp+200]
    shl rax,3
    bswap rax
    lea rdi,[rsp+64]
    cmp r13,56
    jb .one
    mov [rdi+120],rax
    call sha256_block
    lea rdi,[rsp+128]
    call sha256_block
    jmp .out
.one:
    mov [rdi+56],rax
    call sha256_block
.out:
    mov rdi,[rsp+192]
    lea rsi,[sha_state]
    mov ecx,8
.store:
    lodsd
    bswap eax
    stosd
    dec ecx
    jnz .store
    add rsp,216
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; One 64-byte block at rdi into sha_state. Clobbers rax, rcx, rdx, rsi, r8-r11,
; rbx, rbp, r14, r15 (callers above save them).
sha256_block:
    push r12
    push r13
    sub rsp,256+8
    xor ecx,ecx
.load:
    mov eax,[rdi+rcx*4]
    bswap eax
    mov [rsp+rcx*4],eax
    inc ecx
    cmp ecx,16
    jb .load
.expand:
    mov eax,[rsp+rcx*4-15*4]            ; s0 = ror7 ^ ror18 ^ shr3
    mov edx,eax
    mov r8d,eax
    ror eax,7
    ror edx,18
    shr r8d,3
    xor eax,edx
    xor eax,r8d
    mov edx,[rsp+rcx*4-2*4]             ; s1 = ror17 ^ ror19 ^ shr10
    mov r8d,edx
    mov r9d,edx
    ror edx,17
    ror r8d,19
    shr r9d,10
    xor edx,r8d
    xor edx,r9d
    add eax,edx
    add eax,[rsp+rcx*4-16*4]
    add eax,[rsp+rcx*4-7*4]
    mov [rsp+rcx*4],eax
    inc ecx
    cmp ecx,64
    jb .expand
    lea rsi,[sha_state]
    mov r8d,[rsi]                       ; a
    mov r9d,[rsi+4]                     ; b
    mov r10d,[rsi+8]                    ; c
    mov r11d,[rsi+12]                   ; d
    mov r12d,[rsi+16]                   ; e
    mov r13d,[rsi+20]                   ; f
    mov r14d,[rsi+24]                   ; g
    mov r15d,[rsi+28]                   ; h
    lea rbp,[sha256_k]
    xor ecx,ecx
.round:
    mov eax,r12d                        ; S1(e)
    mov edx,r12d
    mov ebx,r12d
    ror eax,6
    ror edx,11
    ror ebx,25
    xor eax,edx
    xor eax,ebx
    mov edx,r12d                        ; ch(e,f,g)
    and edx,r13d
    mov ebx,r12d
    not ebx
    and ebx,r14d
    xor edx,ebx
    add eax,edx
    add eax,r15d
    add eax,[rbp+rcx*4]
    add eax,[rsp+rcx*4]                 ; eax = t1
    mov edx,r8d                         ; S0(a)
    mov ebx,r8d
    mov edi,r8d
    ror edx,2
    ror ebx,13
    ror edi,22
    xor edx,ebx
    xor edx,edi
    mov ebx,r8d                         ; maj(a,b,c)
    and ebx,r9d
    mov edi,r8d
    and edi,r10d
    xor ebx,edi
    mov edi,r9d
    and edi,r10d
    xor ebx,edi
    add edx,ebx                         ; edx = t2
    mov r15d,r14d
    mov r14d,r13d
    mov r13d,r12d
    lea r12d,[r11+rax]
    mov r11d,r10d
    mov r10d,r9d
    mov r9d,r8d
    lea r8d,[rax+rdx]
    inc ecx
    cmp ecx,64
    jb .round
    add [rsi],r8d
    add [rsi+4],r9d
    add [rsi+8],r10d
    add [rsi+12],r11d
    add [rsi+16],r12d
    add [rsi+20],r13d
    add [rsi+24],r14d
    add [rsi+28],r15d
    add rsp,256+8
    pop r13
    pop r12
    ret
