%include "drivers/nvidia_ga10x/r610_structs.inc"

; Arena descriptor (six qwords): CPU address, table DMA/FB base, page capacity,
; allocated pages, table aperture (1 FB, 2 coherent system), pointer policy
; (0 raw NO_ATS, 1 UVM volatile). Page zero is PD3.
api gmmu_init
    cmp qword [rdi+40],1
    ja .bad
    mov r8,[rdi+16]
    test r8,r8
    jz .bad
    mov rax,r8
    shr rax,40
    jnz .bad
    mov rdx,[rdi+8]
    test edx,4095
    jnz .bad
    shl r8,12
    add rdx,r8
    jc .bad
    dec rdx
    mov ecx,37
    cmp qword [rdi+32],1
    je .width
    cmp qword [rdi+32],2
    jne .bad
    mov cl,58
.width:
    shr rdx,cl
    jnz .bad
    mov qword [rdi+24],1
    mov rdi,[rdi]
    xor eax,eax
    mov ecx,512
    rep stosq
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; map(ctx, VA, PA, leaf shift 12/21, aperture 0/2, volatile 0/1).
api gmmu_map
    mov rax,rsi
    shr rax,48
    jnz gmmu_bad
    cmp ecx,12
    je .size
    cmp ecx,21
    jne gmmu_bad
.size:
    mov eax,1
    shl eax,cl
    dec eax
    mov r10,rsi
    or r10,rdx
    test r10,rax
    jnz gmmu_bad
    cmp r9d,1
    ja gmmu_bad
    mov rax,rdx
    test r8d,r8d
    jnz .sys
    shr rax,37
    jmp .width
.sys:
    cmp r8d,2
    jne gmmu_bad
    shr rax,58
.width:
    test rax,rax
    jnz gmmu_bad
    shl r8d,1
    lea r8,[r8+r9*8+1]
    shr rdx,4
    or r8,rdx
    mov rax,6<<56
    or r8,rax
    mov r9d,ecx
    mov r10,[rdi]
    mov ecx,47
.level:
    mov rax,rsi
    shr rax,cl
    and eax,511
    cmp ecx,21
    je .dual
    lea r11,[r10+rax*8]
    jmp .pointer
.dual:
    and eax,255
    shl eax,4
    lea r11,[r10+rax]
    test byte [r11],1
    jnz gmmu_bad
    cmp r9d,21
    jne .small
    cmp qword [r11+8],0
    jne gmmu_bad
    mov [r11],r8
    jmp .ok
.small:
    add r11,8
.pointer:
    mov rax,[r11]
    test rax,rax
    jnz .existing
    ; Preflight space for the entire missing suffix before adding any pointer.
    mov edx,4
    cmp ecx,47
    je .count
    dec edx
    cmp ecx,38
    je .count
    dec edx
    cmp ecx,29
    je .count
    dec edx
.count:
    cmp r9d,21
    jne .capacity
    dec edx
.capacity:
    add rdx,[rdi+24]
    cmp rdx,[rdi+16]
    ja gmmu_bad
    mov r10,[rdi+24]
    inc qword [rdi+24]
    shl r10,12
    mov rax,[rdi+8]
    add rax,r10
    add r10,[rdi]
    push rcx
    push rdi
    push rax
    mov rdi,r10
    xor eax,eax
    mov ecx,512
    rep stosq
    pop rax
    pop rdi
    pop rcx
    shr rax,4
    mov rdx,[rdi+32]
    lea rax,[rax+rdx*2]
    cmp qword [rdi+40],1
    jne .raw_policy
    or al,8
    jmp .link
.raw_policy:
    cmp ecx,21
    jne .ats
    or qword [r11-8],32
    jmp .link
.ats:
    or al,32
.link:
    mov [r11],rax
    jmp .descend
.existing:
    call gmmu_table
    jc gmmu_bad
.descend:
    cmp ecx,21
    je .pte
    sub ecx,9
    cmp ecx,20
    jne .level
    inc ecx
    jmp .level
.pte:
    mov rax,rsi
    shr rax,12
    and eax,511
    cmp qword [r10+rax*8],0
    jne gmmu_bad
    mov [r10+rax*8],r8
.ok:
    mov eax,1
    ret
gmmu_bad:
    xor eax,eax
    ret

; Decode and bound a child table address against this arena.
gmmu_table:
    test al,1
    jnz .bad
    mov edx,eax
    shr edx,1
    and edx,3
    cmp rdx,[rdi+32]
    jne .bad
    shr rax,8
    shl rax,12
    sub rax,[rdi+8]
    jc .bad
    mov rdx,rax
    shr rdx,12
    cmp rdx,[rdi+24]
    jae .bad
    mov r10,[rdi]
    add r10,rax
    clc
    ret
.bad:
    stc
    ret

; walk(ctx, VA, out[3]={PA, aperture, leaf bytes}) -> bool.
api gmmu_walk
    mov rax,rsi
    shr rax,48
    jnz gmmu_bad
    mov r9,rdx
    mov r10,[rdi]
    mov ecx,47
.dir:
    mov rax,rsi
    shr rax,cl
    and eax,511
    mov rax,[r10+rax*8]
    call gmmu_table
    jc gmmu_bad
    sub ecx,9
    cmp ecx,20
    jne .dir
    mov rax,rsi
    shr rax,21
    and eax,255
    shl eax,4
    add r10,rax
    mov rax,[r10]
    mov ecx,21
    test al,1
    jnz .leaf
    mov rax,[r10+8]
    call gmmu_table
    jc gmmu_bad
    mov rax,rsi
    shr rax,12
    and eax,511
    mov rax,[r10+rax*8]
    mov ecx,12
    test al,1
    jz gmmu_bad
.leaf:
    mov edx,eax
    shr edx,1
    and edx,3
    mov [r9+8],rdx
    mov rdx,0x003fffffffffff00
    and rax,rdx
    shl rax,4
    mov edx,1
    shl edx,cl
    mov [r9+16],rdx
    dec edx
    and rsi,rdx
    or rax,rsi
    mov [r9],rax
    mov eax,1
    ret
