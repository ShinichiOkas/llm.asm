bits 64
default rel
%include "fb_abi.inc"

section .text
global fb_validate, fb_rect, fb_badge, fb_meter, fb_glyph, fb_text

; Validate once after mapping. Last scanline need not have trailing padding.
fb_validate:
    mov eax, -1
    cmp qword [rdi+Surface.pixels], 0
    je .end
    cmp dword [rdi+Surface.format], FB_RGBX
    ja .end
    mov ecx, [rdi+Surface.width]
    mov edx, [rdi+Surface.height]
    lea r8d, [rcx-1]
    cmp r8d, 32766
    ja .end
    dec edx
    cmp edx, 32766
    ja .end
    shl ecx, 2
    mov r8d, [rdi+Surface.pitch]
    cmp r8d, ecx
    jb .end
    imul rdx, r8
    add rdx, rcx
    cmp [rdi+Surface.bytes], rdx
    jb .end
    add rdx, [rdi+Surface.pixels]
    jc .end
    xor eax, eax
.end:
    ret

; Convert 0xRRGGBB in eax to native byte order.
native_color:
    and eax, 0xffffff
    cmp dword [rdi+Surface.format], FB_BGRX
    je .end
    bswap eax
    shr eax, 8
.end:
    ret

; fb_rect(surface,x,y,w,h,rgb). Signed origins and extents, clipped in 64 bits.
fb_rect:
    test ecx, ecx
    jle .end
    test r8d, r8d
    jle .end
    movsxd rsi, esi
    movsxd rdx, edx
    mov ecx, ecx
    mov r8d, r8d
    add rcx, rsi
    add r8, rdx
    xor eax, eax
    test rsi, rsi
    cmovs rsi, rax
    test rdx, rdx
    cmovs rdx, rax
    mov eax, [rdi+Surface.width]
    cmp rcx, rax
    cmovg rcx, rax
    mov eax, [rdi+Surface.height]
    cmp r8, rax
    cmovg r8, rax
    sub rcx, rsi
    jle .end
    sub r8, rdx
    jle .end
    mov r10, rcx
    mov eax, r9d
    call native_color
    mov r11d, [rdi+Surface.pitch]
    imul rdx, r11
    lea rdx, [rdx+rsi*4]
    add rdx, [rdi+Surface.pixels]
.row:
    mov rdi, rdx
    mov rcx, r10
    rep stosd
    add rdx, r11
    dec r8d
    jnz .row
.end:
    ret

; fb_glyph(surface,x,y,atlas index,scale,rgb). Transparent ink.
fb_glyph:
    mov edx, edx
    mov r8d, r8d
    cmp ecx, 98
    jbe .valid
    mov ecx, 98
.valid:
    mov eax, r9d
    call native_color
    mov r9d, eax
    lea r10, [small_font]
    mov eax, 16
    cmp r8d, 1
    je .small
    cmp r8d, 2
    jne .end
    lea r10, [large_font]
    shl ecx, 2
    mov eax, 32
.small:
    shl ecx, 4
    add r10, rcx
    push rbx
    push rbp
    mov ebp, eax
.row:
    cmp edx, [rdi+Surface.height]
    jae .next_row
    mov ebx, [rdi+Surface.pitch]
    imul rbx, rdx
    add rbx, [rdi+Surface.pixels]
    movzx eax, byte [r10]
    shl eax, 8
    cmp r8d, 1
    je .bits
    mov al, [r10+1]
.bits:
    mov ecx, esi
    lea r11d, [rsi+r8*8]
.pixel:
    shl ax, 1
    jnc .skip
    cmp ecx, [rdi+Surface.width]
    jae .skip
    mov [rbx+rcx*4], r9d
.skip:
    inc ecx
    cmp ecx, r11d
    jne .pixel
.next_row:
    add r10, r8
    inc edx
    dec ebp
    jnz .row
    pop rbp
    pop rbx
.end:
    ret

; fb_meter(surface,x,y,w,h,Meter*). Saturate value; zero capacity is empty.
fb_meter:
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    push r9
    sub rsp, 8
    mov r9d, [r9+Meter.track]
    call fb_rect
    add rsp, 8
    pop r9
    pop r8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    test ecx, ecx
    jle .end
    mov r10d, [r9+Meter.max]
    test r10d, r10d
    jz .end
    mov eax, [r9+Meter.value]
    cmp eax, r10d
    cmova eax, r10d
    mov ecx, ecx
    imul rax, rcx
    mov r11d, edx
    xor edx, edx
    div r10
    mov edx, r11d
    mov ecx, eax
    mov r9d, [r9+Meter.fill]
    jmp fb_rect
.end:
    ret

; fb_badge(surface,x,y,w,h,rgb). Radius 8, sampled at 4x4 subpixels.
; Use ordinary rectangles for narrower badges. Walk only the visible scanlines.
fb_badge:
    cmp ecx, 16
    jl fb_rect
    cmp r8d, 16
    jl fb_rect
    mov eax, r9d
    call native_color
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d, eax
    movsxd r13, esi
    movsxd r14, edx
    mov ebp, r8d
    mov ebx, ecx
    ; r14 = current screen y; r8d = local y
    xor r8d, r8d
    test r14, r14
    jns .row
    mov r8, r14
    neg r8
    xor r14d, r14d
.row:
    cmp r8d, ebp
    jae .done
    cmp r14d, [rdi+Surface.height]
    jae .done
    mov edx, [rdi+Surface.pitch]
    imul rdx, r14
    add rdx, [rdi+Surface.pixels]
    mov r10d, ebp
    sub r10d, r8d
    dec r10d
    cmp r10d, r8d
    cmova r10d, r8d
    mov rsi, r13
    xor ecx, ecx
    test rsi, rsi
    jns .pixel
    mov rcx, rsi
    neg rcx
    xor esi, esi
.pixel:
    cmp ecx, ebx
    jae .next
    cmp esi, [rdi+Surface.width]
    jae .next
    mov eax, ebx
    dec eax
    sub eax, ecx
    cmp eax, ecx
    cmova eax, ecx
    cmp eax, 8
    jae .solid
    cmp r10d, 8
    jae .solid
    lea r11, [corner_coverage]
    lea eax, [rax+r10*8]
    movzx r11d, byte [r11+rax]
    test r11d, r11d
    jz .skip
    ; Two packed independent channels, then the green channel.
    mov eax, [rdx+rsi*4]
    mov r15d, 16
    sub r15d, r11d
    mov r9d, eax
    and r9d, 0xff00ff
    imul r9d, r15d
    and eax, 0xff00
    imul eax, r15d
    mov r15d, r12d
    and r15d, 0xff00ff
    imul r15d, r11d
    add r9d, r15d
    shr r9d, 4
    and r9d, 0xff00ff
    mov r15d, r12d
    and r15d, 0xff00
    imul r15d, r11d
    add eax, r15d
    shr eax, 4
    and eax, 0xff00
    or eax, r9d
    mov [rdx+rsi*4], eax
    jmp .skip
.solid:
    mov [rdx+rsi*4], r12d
.skip:
    inc ecx
    inc esi
    jmp .pixel
.next:
    inc r14
    inc r8d
    jmp .row
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%include "text.inc"

section .rodata
small_font: incbin "fonts/8x16.fnt"
large_font: incbin "fonts/16x32.fnt"
corner_coverage:
%assign cy 0
%rep 8
    %assign cx 0
    %rep 8
        %assign coverage 0
        %assign sy 0
        %rep 4
            %assign sx 0
            %rep 4
                %assign dx (cx*8+sx*2+1-64)
                %assign dy (cy*8+sy*2+1-64)
                %if dx*dx + dy*dy <= 64*64
                    %assign coverage coverage+1
                %endif
                %assign sx sx+1
            %endrep
            %assign sy sy+1
        %endrep
        db coverage
        %assign cx cx+1
    %endrep
    %assign cy cy+1
%endrep

%ifidn __OUTPUT_FORMAT__,elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
