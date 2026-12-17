; ============================================================================
; load/sha256.inc - SHA-256 (FIPS 180-4) over a buffer in memory.
;
; sha256_init(rdi = ctx)                        ctx = 8 dwords H0..H7
; sha256_blocks(rdi = ctx, rsi = data, rdx = n) n whole 64-byte blocks
; sha256_final(rdi = ctx, rsi = tail, rdx = tail_len < 64, rcx = total_len,
;              r8 = out32)                      big-endian digest
; [sha256_use_ni] = 1 selects the SHA-NI path (sha256_detect sets it from
; CPUID.(7,0).EBX[29] with SSSE3 + SSE4.1); 0 runs the scalar path.
; SysV: clobbers rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm10.
; ============================================================================

sha256_detect:
    push rbx
    mov byte [sha256_use_ni],0
%ifndef SHA256_FORCE_SCALAR
    xor ecx,ecx
    xor eax,eax
    cpuid
    cmp eax,7
    jb .done
    mov eax,1
    xor ecx,ecx
    cpuid
    test ecx,1 << 9                     ; SSSE3 (pshufb)
    jz .done
    test ecx,1 << 19                    ; SSE4.1 (pblendw)
    jz .done
    mov eax,7
    xor ecx,ecx
    cpuid
    test ebx,1 << 29                    ; SHA extensions
    jz .done
    mov byte [sha256_use_ni],1
%endif
.done:
    pop rbx
    ret

sha256_init:
    lea rsi,[sha256_h0]
    mov ecx,8
.cp:
    mov eax,[rsi]
    mov [rdi],eax
    add rsi,4
    add rdi,4
    dec ecx
    jnz .cp
    ret

sha256_blocks:
    test rdx,rdx
    jz .ret
    cmp byte [sha256_use_ni],0
    jne sha256_blocks_ni
    jmp sha256_blocks_scalar
.ret:
    ret

; sha256_final: pad the tail into one or two blocks and emit the digest.
sha256_final:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rcx
    mov r13,r8
    lea rdi,[sha256_pad]
    xor eax,eax
    mov ecx,128/8
    push rdi
    rep stosq
    pop rdi
    mov rcx,rdx
    push rdx
    rep movsb
    pop rdx
    lea rdi,[sha256_pad]
    mov byte [rdi+rdx],0x80
    mov rax,r12
    shl rax,3                           ; bit length
    bswap rax
    mov ecx,1
    cmp rdx,56
    jb .one
    mov ecx,2
.one:
    mov r8,rcx
    shl r8,6
    mov [rdi+r8-8],rax
    mov rdx,rcx
    mov rsi,rdi
    mov rdi,rbx
    call sha256_blocks
    xor ecx,ecx
.out:
    mov eax,[rbx+rcx*4]
    bswap eax
    mov [r13+rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .out
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; SHA-NI path (the Intel SHA extensions reference schedule).
; State: xmm1 = ABEF, xmm2 = CDGH. xmm3-xmm6 rotate the message schedule.
; ----------------------------------------------------------------------------
%macro ni_rounds 1                      ; xmm0 = W + K for 4 rounds
    sha256rnds2 xmm2,xmm1
    pshufd xmm0,xmm0,0x0e
    sha256rnds2 xmm1,xmm2
%endmacro
; one 4-round group g >= 3 on the schedule: cur, prev, next, msg1?, msg2?
%macro ni_group 6
    movdqa xmm0,%2
    paddd xmm0,[sha256_k+16*%1]
    sha256rnds2 xmm2,xmm1
%if %6
    movdqa xmm7,%2
    palignr xmm7,%3,4
    paddd %4,xmm7
    sha256msg2 %4,%2
%endif
    pshufd xmm0,xmm0,0x0e
    sha256rnds2 xmm1,xmm2
%if %5
    sha256msg1 %3,%2
%endif
%endmacro

sha256_blocks_ni:
    movdqu xmm1,[rdi]                   ; DCBA
    movdqu xmm2,[rdi+16]                ; HGFE
    pshufd xmm1,xmm1,0xb1               ; CDAB
    pshufd xmm2,xmm2,0x1b               ; EFGH
    movdqa xmm7,xmm1
    palignr xmm1,xmm2,8                 ; ABEF
    pblendw xmm2,xmm7,0xf0              ; CDGH
    movdqa xmm8,[sha256_bswap]
.block:
    movdqa xmm9,xmm1
    movdqa xmm10,xmm2
    movdqu xmm0,[rsi]
    pshufb xmm0,xmm8
    movdqa xmm3,xmm0
    paddd xmm0,[sha256_k+0]
    ni_rounds 0
    movdqu xmm0,[rsi+16]
    pshufb xmm0,xmm8
    movdqa xmm4,xmm0
    paddd xmm0,[sha256_k+16]
    ni_rounds 0
    sha256msg1 xmm3,xmm4
    movdqu xmm0,[rsi+32]
    pshufb xmm0,xmm8
    movdqa xmm5,xmm0
    paddd xmm0,[sha256_k+32]
    ni_rounds 0
    sha256msg1 xmm4,xmm5
    movdqu xmm6,[rsi+48]
    pshufb xmm6,xmm8
    ni_group 3, xmm6,xmm5,xmm3, 1,1
    ni_group 4, xmm3,xmm6,xmm4, 1,1
    ni_group 5, xmm4,xmm3,xmm5, 1,1
    ni_group 6, xmm5,xmm4,xmm6, 1,1
    ni_group 7, xmm6,xmm5,xmm3, 1,1
    ni_group 8, xmm3,xmm6,xmm4, 1,1
    ni_group 9, xmm4,xmm3,xmm5, 1,1
    ni_group 10, xmm5,xmm4,xmm6, 1,1
    ni_group 11, xmm6,xmm5,xmm3, 1,1
    ni_group 12, xmm3,xmm6,xmm4, 1,1
    ni_group 13, xmm4,xmm3,xmm5, 0,1
    ni_group 14, xmm5,xmm4,xmm6, 0,1
    ni_group 15, xmm6,xmm5,xmm3, 0,0
    paddd xmm1,xmm9
    paddd xmm2,xmm10
    add rsi,64
    dec rdx
    jnz .block
    pshufd xmm1,xmm1,0x1b               ; FEBA
    pshufd xmm2,xmm2,0xb1               ; DCHG
    movdqa xmm7,xmm1
    pblendw xmm1,xmm2,0xf0              ; DCBA
    palignr xmm2,xmm7,8                 ; HGFE
    movdqu [rdi],xmm1
    movdqu [rdi+16],xmm2
    ret

; ----------------------------------------------------------------------------
; Scalar path. W[0..63] on the stack; a..h in r8d-r15d.
; ----------------------------------------------------------------------------
sha256_blocks_scalar:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64*4+24
    mov [rsp+256],rdi
    mov [rsp+264],rdx
.block:
    xor ecx,ecx
.load:
    mov eax,[rsi+rcx*4]
    bswap eax
    mov [rsp+rcx*4],eax
    inc ecx
    cmp ecx,16
    jb .load
.expand:
    mov eax,[rsp+rcx*4-15*4]            ; s0 = ror7 ^ ror18 ^ shr3
    mov ebx,eax
    mov edx,eax
    ror eax,7
    ror ebx,18
    shr edx,3
    xor eax,ebx
    xor eax,edx
    mov ebx,[rsp+rcx*4-2*4]             ; s1 = ror17 ^ ror19 ^ shr10
    mov edx,ebx
    mov ebp,ebx
    ror ebx,17
    ror edx,19
    shr ebp,10
    xor ebx,edx
    xor ebx,ebp
    add eax,ebx
    add eax,[rsp+rcx*4-16*4]
    add eax,[rsp+rcx*4-7*4]
    mov [rsp+rcx*4],eax
    inc ecx
    cmp ecx,64
    jb .expand
    mov rdi,[rsp+256]
    mov r8d,[rdi]
    mov r9d,[rdi+4]
    mov r10d,[rdi+8]
    mov r11d,[rdi+12]
    mov r12d,[rdi+16]
    mov r13d,[rdi+20]
    mov r14d,[rdi+24]
    mov r15d,[rdi+28]
    lea rdi,[sha256_k]
    xor ecx,ecx
.round:
    mov eax,r12d                        ; S1(e)
    mov ebx,r12d
    mov edx,r12d
    ror eax,6
    ror ebx,11
    ror edx,25
    xor eax,ebx
    xor eax,edx
    mov ebx,r12d                        ; ch(e,f,g)
    and ebx,r13d
    mov edx,r12d
    not edx
    and edx,r14d
    xor ebx,edx
    add eax,ebx
    add eax,r15d
    add eax,[rdi+rcx*4]
    add eax,[rsp+rcx*4]                 ; eax = t1
    mov ebx,r8d                         ; S0(a)
    mov edx,r8d
    mov ebp,r8d
    ror ebx,2
    ror edx,13
    ror ebp,22
    xor ebx,edx
    xor ebx,ebp
    mov edx,r8d                         ; maj(a,b,c)
    and edx,r9d
    mov ebp,r8d
    and ebp,r10d
    xor edx,ebp
    mov ebp,r9d
    and ebp,r10d
    xor edx,ebp
    add ebx,edx                         ; ebx = t2
    mov r15d,r14d
    mov r14d,r13d
    mov r13d,r12d
    lea r12d,[r11d+eax]
    mov r11d,r10d
    mov r10d,r9d
    mov r9d,r8d
    lea r8d,[eax+ebx]
    inc ecx
    cmp ecx,64
    jb .round
    mov rdi,[rsp+256]
    add [rdi],r8d
    add [rdi+4],r9d
    add [rdi+8],r10d
    add [rdi+12],r11d
    add [rdi+16],r12d
    add [rdi+20],r13d
    add [rdi+24],r14d
    add [rdi+28],r15d
    add rsi,64
    dec qword [rsp+264]
    jnz .block
    add rsp,64*4+24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
