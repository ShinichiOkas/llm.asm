%include "drivers/nvidia_ga10x/r610_structs.inc"

; wpr_layout(out[8], inputs[8]) -> bool. Inputs in bytes: usable FB,
; VGA workspace or zero, MMU lock low or zero, end margin, BL/image/heap/non-WPR.
api wpr_layout
    mov rax,[rsi]
    sub rax,0x100000
    jc .bad
    mov rdx,[rsi+8]
    test rdx,rdx
    jz .workspace
    cmp rdx,[rsi]
    jae .bad
    cmp rdx,rax
    jae .given
    mov rdx,[rsi]
    sub rdx,0x20000
.given:
    mov rax,rdx
.workspace:
    mov [rdi],rax
    mov rdx,[rsi+16]
    test rdx,rdx
    jz .end
    cmp rdx,rax
    cmovb rax,rdx
.end:
    sub rax,[rsi+24]
    jc .bad
    and rax,-0x20000
    mov [rdi+8],rax
    sub rax,0x100000
    jc .bad
    mov [rdi+16],rax
    sub rax,[rsi+32]
    jc .bad
    and rax,-4096
    mov [rdi+24],rax
    sub rax,[rsi+40]
    jc .bad
    and rax,-65536
    mov [rdi+32],rax
    sub rax,[rsi+48]
    jc .bad
    and rax,-0x100000
    mov [rdi+40],rax
    sub rax,0x100000
    jc .bad
    mov [rdi+48],rax
    mov rdx,[rsi+56]
    add rdx,0xfffff
    jc .bad
    and rdx,-0x100000
    sub rax,rdx
    jc .bad
    mov [rdi+56],rax
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; gsp_fw_heap_size(usable FB bytes) -> GSP WPR heap bytes, as R610
; _kgspCalculateFwHeapSize sizes it for GA10x baremetal: 22 MiB LIBOS3 carveout
; + 8 MiB base + 96 MiB client allocs + ALIGN(96 KiB * ceil(FB / 1 GiB), 1 MiB).
; 12 GiB: 128, 24: 129, 48: 131 MiB. R610's 88 MiB floor never applies:
; the result is always >= 126 MiB.
api gsp_fw_heap_size
    mov rax,rdi
    add rax,(1<<30)-1
    shr rax,30
    imul rax,rax,96<<10
    add rax,0xfffff
    and rax,-0x100000
    add rax,(22+8+96)<<20
    ret

; Patch a v3 DMEM mapper in a mutable firmware image copy: DMEM, length,
; interface offset and FB-relative FRTS byte offset. All validation precedes writes.
api fwsec_frts
    test ecx,4095
    jnz .bad
    shr rcx,12
    mov rax,rcx
    shr rax,32
    jnz .bad
    mov r8,rsi
    sub r8,rdx
    jc .bad
    cmp r8,4
    jb .bad
    add rdx,rdi
    cmp byte [rdx],1
    jne .bad
    movzx eax,byte [rdx+1]
    cmp eax,4
    jb .bad
    movzx r9d,byte [rdx+2]
    cmp r9d,8
    jb .bad
    movzx r10d,byte [rdx+3]
    cmp r10d,2
    jb .bad
    sub r8,rax
    jc .bad
    add rdx,rax
    mov rax,r9
    imul rax,r10
    cmp rax,r8
    ja .bad
.find:
    cmp dword [rdx],4
    je .mapper
    add rdx,r9
    dec r10d
    jnz .find
    jmp .bad
.mapper:
    mov eax,[rdx+4]
    lea r8,[rax+64]
    cmp r8,rsi
    ja .bad
    lea rdx,[rdi+rax]
    cmp word [rdx+4],3
    jne .bad
    cmp word [rdx+6],64
    jb .bad
    cmp dword [rdx+12],48
    jb .bad
    mov eax,[rdx+8]
    lea r8,[rax+48]
    cmp r8,rsi
    ja .bad
    add rdi,rax
    lea r8,[rdi+48]
    cmp r8,rdx
    jbe .patch
    lea r8,[rdx+64]
    cmp rdi,r8
    jb .bad
.patch:
    mov dword [rdx+44],0x15
    mov dword [rdi],1
    mov dword [rdi+4],24
    mov qword [rdi+8],0
    mov dword [rdi+16],0
    mov dword [rdi+20],2
    mov dword [rdi+24],1
    mov dword [rdi+28],20
    mov [rdi+32],ecx
    mov dword [rdi+36],0x100
    mov dword [rdi+40],2
    mov dword [rdi+44],0
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; Parse a complete PCI ROM buffer starting at its 55 aa image (not a PROM
; register window). Output five qwords: BIT, descriptor, stored image, DMEM,
; interface within DMEM. Offsets refer to the original buffer.
api vbios_fwsec
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov rax,rsi
    shr rax,32
    jnz .bad
    xor ebx,ebx
    xor ebp,ebp                 ; Length of base code image
    xor r15d,r15d               ; Offset of first extension
.image:
    lea rax,[rbx+26]
    cmp rax,r13
    ja .bad
    mov ax,[r12+rbx]
    cmp ax,0xaa55
    je .sig_ok
    test rbx,rbx
    jz .bad
    cmp ax,0x4e56               ; 'VN' NVIDIA expansion subimage
    jne .bad
.sig_ok:
    movzx edx,word [r12+rbx+24]
    add rdx,rbx
    lea rax,[rdx+24]
    cmp rax,r13
    ja .bad
    mov eax,[r12+rdx]
    cmp eax,'PCIR'
    je .pcir_ok
    cmp eax,'NPDS'              ; NVIDIA PCI Data Structure
    jne .bad
.pcir_ok:
    movzx esi,word [r12+rdx+16]
    movzx r8d,byte [r12+rdx+21]
    movzx ecx,word [r12+rdx+10]
    cmp ecx,24
    jb .bad
    lea rdi,[rdx+rcx+15]
    and rdi,-16
    lea rax,[rdi+12]
    cmp rax,r13
    ja .image_len
    cmp dword [r12+rdi],'NPDE'
    jne .image_len
    movzx eax,word [r12+rdi+4]
    sub eax,0x100
    cmp eax,1
    ja .bad
    movzx eax,word [r12+rdi+6]
    cmp eax,10
    jb .bad
    movzx ecx,word [r12+rdi+8]
    cmp eax,11
    jb .short_ext
    movzx r8d,byte [r12+rdi+10]
    jmp .use_ext
.short_ext:
    cmp ecx,esi
    jae .use_ext
    xor r8d,r8d
.use_ext:
    mov esi,ecx
.image_len:
    test esi,esi
    jz .bad
    shl rsi,9
    lea rdi,[rbx+rsi]
    cmp rdi,r13
    ja .bad
    lea rax,[rdx+24]
    cmp rax,rdi
    ja .bad
    cmp byte [r12+rdx+20],0
    jne .ext
    test rbp,rbp
    cmovz rbp,rsi
.ext:
    cmp byte [r12+rdx+20],0xe0
    jne .next
    test r15,r15
    cmovz r15,rbx
.next:
    mov rbx,rdi
    test r8b,128
    jz .image
    mov r13,rdi                 ; Disregard trailing bytes beyond final image.
    test rbp,rbp
    jz .no_ext
    test r15,r15
    jz .no_ext
    sub r15,rbp
    jc .bad
    jmp .scan_start
.no_ext:
    xor r15d,r15d
.scan_start:
    xor ebx,ebx
.scan:
    lea rax,[rbx+12]
    cmp rax,r13
    ja .bad
    cmp word [r12+rbx],0xb8ff
    jne .skip
    cmp dword [r12+rbx+2],'BIT'
    jne .skip
    cmp word [r12+rbx+6],0x100
    jne .skip
    movzx ecx,byte [r12+rbx+8]
    cmp ecx,12
    jb .skip
    lea rdx,[rbx+rcx]
    cmp rdx,r13
    ja .bad
    lea rsi,[r12+rbx]
    xor eax,eax
.sum:
    add al,[rsi]
    inc rsi
    loop .sum
    test al,al
    jz .tokens
.skip:
    inc rbx
    jmp .scan
.tokens:
    mov [r14],rbx
    movzx r9d,byte [r12+rbx+9]
    cmp r9d,6
    jb .bad
    movzx r10d,byte [r12+rbx+10]
    mov eax,r9d
    imul eax,r10d
    add rax,rdx
    cmp rax,r13
    ja .bad
.token:
    test r10d,r10d
    jz .bad
    cmp word [r12+rdx],0x0270
    jne .next_token
    cmp word [r12+rdx+2],4
    jb .next_token
    movzx eax,word [r12+rdx+4]
    cmp r9d,8
    jb .data
    mov eax,[r12+rdx+4]
.data:
    lea rsi,[rax+4]
    cmp rsi,r13
    ja .bad
    mov eax,[r12+rax]
    add rax,r15
    lea rsi,[rax+6]
    cmp rsi,r13
    ja .bad
    cmp byte [r12+rax],1
    jne .next_token
    movzx edi,byte [r12+rax+1]
    cmp edi,6
    jb .bad
    movzx ecx,byte [r12+rax+2]
    cmp ecx,6
    jb .bad
    movzx r8d,byte [r12+rax+3]
    add rdi,rax
    mov eax,ecx
    imul eax,r8d
    add rax,rdi
    cmp rax,r13
    ja .bad
.row:
    test r8d,r8d
    jz .next_token
    mov al,[r12+rdi]
    and al,0x7f
    cmp al,5
    je .descriptor
    add rdi,rcx
    dec r8d
    jmp .row
.next_token:
    add rdx,r9
    dec r10d
    jmp .token
.descriptor:
    mov ebx,[r12+rdi+2]
    add rbx,r15
    lea rax,[rbx+44]
    cmp rax,r13
    ja .bad
    lea rdx,[r12+rbx]
    test byte [rdx],1
    jz .bad
    test byte [rdx],4
    jnz .bad
    cmp byte [rdx+1],3
    jne .bad
    movzx ecx,word [rdx+2]
    movzx eax,byte [rdx+39]
    test eax,eax
    jz .bad
    imul eax,384
    add eax,44
    cmp ecx,eax
    jb .bad
    lea rsi,[rbx+rcx]
    mov eax,[rdx+4]
    add rax,255
    and rax,-256
    lea rdi,[rsi+rax]
    cmp rdi,r13
    ja .bad
    mov r8d,[rdx+20]
    mov r9d,[rdx+32]
    lea rdi,[r8+r9]
    cmp rdi,rax
    ja .bad
    mov edi,[rdx+8]
    add rdi,384
    cmp rdi,r9
    ja .bad
    mov edi,[rdx+12]
    cmp rdi,r9
    jae .bad
    mov [r14+8],rbx
    mov [r14+16],rsi
    add rsi,r8
    mov [r14+24],rsi
    mov [r14+32],rdi
    mov eax,1
    jmp .out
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
