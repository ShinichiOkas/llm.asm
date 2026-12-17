; fb_text(surface, TextBox*, utf8, byte_count) -> bytes consumed.
; Complete control sequences and UTF-8 scalars are atomic. No read past length.
fb_text:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov [rsp], rdx
    mov rbp, rdi
    mov rbx, rsi
    mov r12, rdx
    lea r13, [rdx+rcx]
    mov r14d, [rbx+TextBox.ink]
    cmp dword [rbx+TextBox.active], 0
    je .settings
    mov r14d, [rbx+TextBox.active]
.settings:
    mov eax, [rbx+TextBox.scale]
    dec eax
    cmp eax, 1
    ja .done
    mov eax, [rbx+TextBox.cols]
    dec eax
    cmp eax, 4095
    ja .done
    mov eax, [rbx+TextBox.rows]
    dec eax
    cmp eax, 4095
    ja .done
.next:
    cmp r12, r13
    jae .done
    movzx eax, byte [r12]
    cmp eax, 27
    je .escape
    cmp eax, 13
    je .cr
    cmp eax, 10
    je .lf
    cmp eax, 9
    je .tab
    cmp eax, 32
    jb .skip
    cmp eax, 127
    je .skip
    ; Determine scalar completeness before changing the cursor or scrolling.
    mov r15, r12
    call decode_glyph
    test eax, eax
    js .done
    mov [rsp+8], eax
    mov edx, [rbx+TextBox.col]
    cmp edx, [rbx+TextBox.cols]
    jb .fits
    inc dword [rbx+TextBox.row]
    mov dword [rbx+TextBox.col], 0
.fits:
    mov ecx, [rbx+TextBox.row]
    cmp ecx, [rbx+TextBox.rows]
    jb .draw
    cmp dword [rbx+TextBox.scroll], 1
    jne .full
    call scroll_text
    test eax, eax
    jnz .full
.draw:
    mov r8d, [rbx+TextBox.scale]
    mov esi, [rbx+TextBox.col]
    imul esi, r8d
    shl esi, 3
    add esi, [rbx+TextBox.x]
    mov edx, [rbx+TextBox.row]
    imul edx, r8d
    shl edx, 4
    add edx, [rbx+TextBox.y]
    mov ecx, [rsp+8]
    mov rdi, rbp
    mov r9d, r14d
    call fb_glyph
    inc dword [rbx+TextBox.col]
    jmp .next
.full:
    mov r12, r15
    jmp .done
.tab:
    mov eax, [rbx+TextBox.col]
    and eax, -4
    add eax, 4
    mov [rbx+TextBox.col], eax
    jmp .skip
.lf:
    inc dword [rbx+TextBox.row]
.cr:
    mov dword [rbx+TextBox.col], 0
.skip:
    inc r12
    jmp .next
.escape:
    mov r10, r12
    inc r12
    cmp r12, r13
    jae .unfinished_escape
    cmp byte [r12], '['
    jne .next
    inc r12
    mov r15, r12
.scan:
    cmp r12, r13
    jae .unfinished_escape
    mov al, [r12]
    inc r12
    cmp al, 0x40
    jb .scan
    cmp al, 'm'
    jne .next
    ; Parse standard SGR parameters. Unknown parameters leave ink unchanged.
    xor ecx, ecx
.param:
    movzx eax, byte [r15]
    inc r15
    cmp eax, ';'
    je .apply
    cmp eax, 'm'
    je .apply
    sub eax, '0'
    cmp eax, 9
    ja .next
    cmp ecx, 1000
    ja .param
    imul ecx, ecx, 10
    add ecx, eax
    jmp .param
.apply:
    test ecx, ecx
    jz .reset
    cmp ecx, 39
    je .reset
    cmp ecx, 90
    jb .normal
    sub ecx, 60
.normal:
    sub ecx, 30
    cmp ecx, 7
    ja .applied
    lea rdx, [ansi_ink]
    mov r14d, [rdx+rcx*4]
    mov [rbx+TextBox.active], r14d
    jmp .applied
.reset:
    mov r14d, [rbx+TextBox.ink]
    mov dword [rbx+TextBox.active], 0
.applied:
    xor ecx, ecx
    cmp r15, r12
    jb .param
    jmp .next
.unfinished_escape:
    mov r12, r10
.done:
    mov rax, r12
    sub rax, [rsp]
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; r12 advances over one scalar or one malformed leading byte; r13 is the end.
decode_glyph:
    movzx eax, byte [r12]
    inc r12
    cmp eax, 0x80
    jae .utf8
    sub eax, 32
    ret
.utf8:
    cmp eax, 0xc2
    jb .missing
    mov ecx, 1
    mov edx, 0x1f
    mov r8d, 0x80
    cmp eax, 0xe0
    jb .decode
    inc ecx
    mov edx, 0x0f
    mov r8d, 0x800
    cmp eax, 0xf0
    jb .decode
    cmp eax, 0xf4
    ja .missing
    inc ecx
    mov edx, 7
    mov r8d, 0x10000
.decode:
    and eax, edx
    lea rsi, [r12+rcx]
    mov rdi, r12
.tail:
    cmp rdi, r13
    jae .unfinished
    movzx edx, byte [rdi]
    sub edx, 0x80
    cmp edx, 63
    ja .missing
    shl eax, 6
    or eax, edx
    inc rdi
    cmp rdi, rsi
    jb .tail
    cmp eax, r8d
    jb .missing
    cmp eax, 0x10ffff
    ja .missing
    lea edx, [rax-0xd800]
    cmp edx, 0x7ff
    jbe .missing
    mov r12, rsi
    cmp eax, 0x2192
    je .arrow
    cmp eax, 0x2014
    je .dash
    cmp eax, 0x2022
    je .bullet
.missing:
    mov eax, 98
    ret
.unfinished:
    dec r12
    mov eax, -1
    ret
.arrow:
    mov eax, 95
    ret
.dash:
    mov eax, 96
    ret
.bullet:
    mov eax, 97
    ret

; rbp = surface, rbx = TextBox. Scroll only the fully visible viewport so
; clipping never imports pixels from a neighboring panel or row padding.
scroll_text:
    mov eax, [rbx+TextBox.scale]
    shl eax, 3
    mov r8d, [rbx+TextBox.cols]
    imul r8d, eax                   ; pixels per row
    mov esi, [rbx+TextBox.x]
    cmp esi, [rbp+Surface.width]
    jae .outside
    lea ecx, [rsi+r8]
    cmp ecx, [rbp+Surface.width]
    ja .outside
    shl eax, 1                      ; glyph height
    mov r9d, [rbx+TextBox.rows]
    imul r9d, eax                   ; viewport height
    mov edx, [rbx+TextBox.y]
    cmp edx, [rbp+Surface.height]
    jae .outside
    lea ecx, [rdx+r9]
    cmp ecx, [rbp+Surface.height]
    ja .outside
    mov ecx, [rbx+TextBox.row]
    sub ecx, [rbx+TextBox.rows]
    inc ecx
    cmp ecx, [rbx+TextBox.rows]
    cmova ecx, [rbx+TextBox.rows]
    imul ecx, eax
    mov eax, ecx                    ; rows of pixels to clear
    sub r9d, eax                    ; rows to copy upwards
    mov r11d, [rbp+Surface.pitch]
    imul rdx, r11
    lea rdx, [rdx+rsi*4]
    add rdx, [rbp+Surface.pixels]
    mov rsi, rax
    imul rsi, r11
    add rsi, rdx
    mov rdi, rdx
    mov edx, r8d
    shl edx, 2
    mov r10, r11
    sub r10, rdx                    ; end of selected row to next row's start
    test r9d, r9d
    jz .clear
.row:
    mov ecx, r8d
    rep movsd
    add rsi, r10
    add rdi, r10
    dec r9d
    jnz .row
.clear:
    mov ecx, r8d
    mov r8d, eax
    mov edx, [rbx+TextBox.rows]
    lea eax, [rdx-1]
    mov [rbx+TextBox.row], eax
    imul edx, [rbx+TextBox.scale]
    shl edx, 4
    add edx, [rbx+TextBox.y]
    sub edx, r8d
    mov r9d, [rbx+TextBox.paper]
    mov esi, [rbx+TextBox.x]
    mov rdi, rbp
    sub rsp, 8
    call fb_rect
    add rsp, 8
    xor eax, eax
    ret
.outside:
    mov eax, -1
    ret

section .rodata
ansi_ink: dd 0x161d19, 0xde815e, 0x8adca4, 0xeac676
          dd 0x82afdc, 0xc89ad8, 0x8ad4c8, 0xe7ecdf
