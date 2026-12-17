%include "drivers/nvidia_ga10x/r610_structs.inc"

; (ELF byte span, length, out[3] of {offset,length}). Names and target version
; are mandatory; every file-backed section and every referenced name is bounded.
api fw_sections
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    cmp rsi,64
    jb .bad
    mov rax,0x00010102464c457f
    cmp [rdi],rax
    jne .bad
    cmp dword [rdi+16],0x00f30001
    jne .bad
    cmp dword [rdi+20],1
    jne .bad
    cmp word [rdi+52],64
    jne .bad
    cmp word [rdi+58],64
    jne .bad
    movzx ebp,word [rdi+60]
    movzx eax,word [rdi+62]
    cmp eax,ebp
    jae .bad
    mov rbx,[rdi+40]
    mov ecx,ebp
    shl rcx,6
    call .bounds
    jc .bad
    lea r15,[r12+rbx]
    shl eax,6
    add rax,r15
    cmp dword [rax+4],3
    jne .bad
    mov rbx,[rax+24]
    mov rcx,[rax+32]
    call .bounds
    jc .bad
    lea r9,[r12+rbx]
    mov r10,rcx
    xor r11d,r11d
.section:
    mov rbx,[r15+24]
    mov rcx,[r15+32]
    cmp dword [r15+4],8
    je .name
    call .bounds
    jc .bad
.name:
    mov eax,[r15]
    cmp rax,r10
    jae .bad
    lea rsi,[r9+rax]
    mov rcx,r10
    sub rcx,rax
    mov rdi,rsi
    xor eax,eax
    repne scasb
    jne .bad
    sub rdi,rsi
    lea rdx,[fw_names]
    xor r8d,r8d
.match:
    movzx ecx,byte [rdx]
    cmp rdi,rcx
    jne .next_name
    push rsi
    push rdi
    lea rdi,[rdx+1]
    repe cmpsb
    pop rdi
    pop rsi
    je .found
.next_name:
    movzx ecx,byte [rdx]
    lea rdx,[rdx+rcx+1]
    inc r8d
    cmp r8d,3
    jb .match
    jmp .advance
.found:
    cmp dword [r15+4],1
    jne .bad
    bts r11d,r8d
    jc .bad
    mov rcx,[r15+32]
    test rcx,rcx
    jz .bad
    cmp r8d,1
    jne .save
    cmp rcx,10
    jne .bad
    mov rax,'610.43.0'
    cmp [r12+rbx],rax
    jne .bad
    cmp word [r12+rbx+8],'2'
    jne .bad
.save:
    shl r8d,4
    mov [r14+r8],rbx
    mov [r14+r8+8],rcx
.advance:
    add r15,64
    dec ebp
    jnz .section
    cmp r11d,7
    sete al
    movzx eax,al
    jmp .out
.bounds:
    mov rdx,r13
    sub rdx,rbx
    jc .bounds_end
    cmp rdx,rcx
.bounds_end:
    ret
.bad:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
fw_names:
%ifdef GPU_TARGET_AD10X
    db 9,'.fwimage',0,11,'.fwversion',0,19,'.fwsignature_ad10x',0
%else
    db 9,'.fwimage',0,11,'.fwversion',0,19,'.fwsignature_ga10x',0
%endif

; (CPU table arena, capacity bytes, arena DMA, frame DMA list, frame count).
; Root, middle and leaf pages in that order. Returns bytes occupied or zero.
api radix3_build
    test r8,r8
    jz .bad
    cmp r8,512*512*512
    ja .bad
    test edx,4095
    jnz .bad
    lea r9,[r8+511]
    shr r9,9
    lea r10,[r9+511]
    shr r10,9
    lea r11,[r9+r10+1]
    shl r11,12
    cmp rsi,r11
    jb .bad
    mov rax,rdx
    add rax,r11
    jc .bad
    xor eax,eax
.validate:
    test word [rcx+rax*8],4095
    jnz .bad
    inc rax
    cmp rax,r8
    jb .validate
    push rcx
    push rdi
    mov rcx,r11
    shr rcx,3
    xor eax,eax
    rep stosq
    pop rdi
    lea rax,[rdx+4096]
    xor ecx,ecx
.mid:
    mov [rdi+rcx*8],rax
    add rax,4096
    inc ecx
    cmp rcx,r10
    jb .mid
    add rdi,4096
    xor ecx,ecx
.leaf:
    mov [rdi+rcx*8],rax
    add rax,4096
    inc ecx
    cmp rcx,r9
    jb .leaf
    shl r10,12
    add rdi,r10
    pop rsi
    mov rcx,r8
    rep movsq
    mov rax,r11
    ret
.bad:
    xor eax,eax
    ret
