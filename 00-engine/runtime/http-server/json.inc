; Bounded JSON tree. Each node points past its subtree, so a field lookup can
; skip a nested value in O(1). Strings decode in-place in the request slot.
%define J_TYPE 0
%define J_NEXT 8
%define J_DATA 16
%define J_LEN  24
%define J_SIZE 32
section .bss
alignb 8
json_stack: resq 1
nodes: resb 8192 * J_SIZE
nodes_end:

section .text
; UTF-8 scalar width at rsi, up to (exclusive) rdx. 0 = incomplete,
; -1 = malformed, including surrogate encodings, overlongs and > U+10FFFF.
utf8_width:
    movzx eax, byte [rsi]
    cmp eax, 128
    jb .one
    cmp eax, 0xc2
    jb .bad
    mov ecx, 2
    cmp eax, 0xdf
    jbe .check
    inc ecx
    cmp eax, 0xef
    jbe .check
    inc ecx
    cmp eax, 0xf4
    ja .bad
.check:
    mov r8d, 1
.loop:
    lea r9, [rsi+r8]
    cmp r9, rdx
    jae .partial
    movzx r9d, byte [r9]
    sub r9d, 0x80
    cmp r9d, 63
    ja .bad
    cmp r8d, 1
    jne .next
    cmp al, 0xe0
    jne .surrogate
    cmp r9d, 32
    jb .bad
.surrogate:
    cmp al, 0xed
    jne .four
    cmp r9d, 32
    jae .bad
.four:
    cmp al, 0xf0
    jne .upper
    cmp r9d, 16
    jb .bad
.upper:
    cmp al, 0xf4
    jne .next
    cmp r9d, 16
    jae .bad
.next:
    inc r8d
    cmp r8d, ecx
    jb .loop
    mov eax, ecx
    ret
.one:
    mov eax, 1
    ret
.partial:
    xor eax, eax
    ret
.bad:
    mov eax, -1
    ret

; rdi=start, rsi=size. r12 cursor, r13 limit, r14 free node, r15 depth.
json_parse:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [json_stack], rsp
    mov r12, rdi
    lea r13, [rdi+rsi]
    lea r14, [nodes]
    xor r15d, r15d
    call json_value
    call json_ws
    cmp r12, r13
    jne json_bad
    mov eax, nodes
    jmp json_exit
json_bad:
    mov rsp, [json_stack]
    xor eax, eax
json_exit:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

json_ws:
    cmp r12, r13
    jae .ret
    mov al, [r12]
    cmp al, ' '
    je .take
    cmp al, 9
    je .take
    cmp al, 10
    je .take
    cmp al, 13
    jne .ret
.take:
    inc r12
    jmp json_ws
.ret:
    ret

json_value:
    call json_ws
    cmp r12, r13
    jae json_bad
    cmp r14, nodes_end
    jae json_bad
    push rbx
    mov rbx, r14
    add r14, J_SIZE
    mov al, [r12]
    mov [rbx+J_TYPE], al
    cmp al, '"'
    je .string
    cmp al, '{'
    je .container
    cmp al, '['
    je .container
    mov [rbx+J_DATA], r12
    cmp al, 't'
    je .true
    cmp al, 'f'
    je .false
    cmp al, 'n'
    je .null
    mov byte [rbx+J_TYPE], '#'
    call json_number
    jmp .scalar
.true:
    mov esi, lit_true
    jmp .literal
.false:
    mov esi, lit_false
    jmp .literal
.null:
    mov esi, lit_null
.literal:
    lodsb
    test al, al
    jz .scalar
    cmp r12, r13
    jae json_bad
    cmp [r12], al
    jne json_bad
    inc r12
    jmp .literal
.scalar:
    mov rax, r12
    sub rax, [rbx+J_DATA]
    mov [rbx+J_LEN], rax
    jmp .done
.string:
    call json_string
    jmp .done
.container:
    inc r15d
    cmp r15d, 24
    ja json_bad
    inc r12
    call json_ws
    mov al, [rbx+J_TYPE]
    add al, 2                    ; { -> }, [ -> ]
    cmp r12, r13
    jae json_bad
    cmp al, [r12]
    je .close
.child:
    cmp byte [rbx+J_TYPE], '{'
    jne .value
    cmp byte [r12], '"'
    jne json_bad
    call json_value
    call json_ws
    cmp r12, r13
    jae json_bad
    cmp byte [r12], ':'
    jne json_bad
    inc r12
.value:
    call json_value
    call json_ws
    cmp r12, r13
    jae json_bad
    mov al, [rbx+J_TYPE]
    add al, 2
    cmp al, [r12]
    je .close
    cmp byte [r12], ','
    jne json_bad
    inc r12
    call json_ws
    cmp r12, r13
    jae json_bad
    jmp .child
.close:
    dec r15d
    inc r12
.done:
    mov [rbx+J_NEXT], r14
    pop rbx
    ret

json_number:
    cmp byte [r12], '-'
    jne .int
    inc r12
.int:
    cmp r12, r13
    jae json_bad
    cmp byte [r12], '0'
    jne .digits
    inc r12
    jmp .fraction
.digits:
    call json_digits
.fraction:
    cmp r12, r13
    jae .ret
    cmp byte [r12], '.'
    jne .exponent
    inc r12
    call json_digits
.exponent:
    cmp r12, r13
    jae .ret
    mov al, [r12]
    or al, 32
    cmp al, 'e'
    jne .ret
    inc r12
    cmp r12, r13
    jae json_bad
    mov al, [r12]
    cmp al, '+'
    je .sign
    cmp al, '-'
    jne json_digits
.sign:
    inc r12
    jmp json_digits
.ret:
    ret
json_digits:
    mov rdx, r12
.loop:
    cmp r12, r13
    jae .done
    movzx eax, byte [r12]
    sub eax, '0'
    cmp eax, 9
    ja .done
    inc r12
    jmp .loop
.done:
    cmp r12, rdx
    je json_bad
    ret

json_string:
    inc r12
    mov rdi, r12
    mov [rbx+J_DATA], rdi
.loop:
    cmp r12, r13
    jae json_bad
    mov al, [r12]
    inc r12
    cmp al, '"'
    je .done
    cmp al, 32
    jb json_bad
    cmp al, 92
    je .escape
    test al, 128
    jz .byte
    lea rsi, [r12-1]
    mov rdx, r13
    call utf8_width
    test eax, eax
    jle json_bad
    mov ecx, eax
    rep movsb
    mov r12, rsi
    jmp .loop
.escape:
    cmp r12, r13
    jae json_bad
    mov al, [r12]
    inc r12
    cmp al, 'u'
    je .unicode
    mov esi, escape_codes
    mov ecx, 8
.lookup:
    cmp al, [rsi]
    je .found
    add rsi, 2
    loop .lookup
    jmp json_bad
.found:
    mov al, [rsi+1]
.byte:
    stosb
    jmp .loop
.unicode:
    call json_hex4
    cmp eax, 0xd800
    jb .encode
    cmp eax, 0xdfff
    ja .encode
    cmp eax, 0xdbff
    ja json_bad
    lea rdx, [r12+2]
    cmp rdx, r13
    ja json_bad
    cmp word [r12], 0x755c
    jne json_bad
    mov r12, rdx
    mov r10d, eax
    call json_hex4
    sub eax, 0xdc00
    cmp eax, 1023
    ja json_bad
    sub r10d, 0xd800
    shl r10d, 10
    lea eax, [rax+r10+0x10000]
.encode:
    cmp eax, 127
    jbe .byte
    mov edx, eax
    cmp eax, 0x800
    jb .two
    cmp eax, 0x10000
    jb .three
    shr eax, 18
    or al, 0xf0
    stosb
    mov eax, edx
    shr eax, 12
    and al, 63
    or al, 128
    stosb
    jmp .middle
.three:
    shr eax, 12
    or al, 0xe0
    stosb
.middle:
    mov eax, edx
    shr eax, 6
    and al, 63
    or al, 128
    jmp .last
.two:
    shr eax, 6
    or al, 0xc0
.last:
    stosb
    mov eax, edx
    and al, 63
    or al, 128
    jmp .byte
.done:
    mov rax, rdi
    sub rax, [rbx+J_DATA]
    mov [rbx+J_LEN], rax
    ret
json_hex4:
    lea rax, [r12+4]
    cmp rax, r13
    ja json_bad
    xor eax, eax
    mov ecx, 4
.digit:
    movzx edx, byte [r12]
    inc r12
    sub edx, '0'
    cmp edx, 9
    jbe .ok
    or edx, 32
    sub edx, 'a'-'0'
    cmp edx, 5
    ja json_bad
    add edx, 10
.ok:
    shl eax, 4
    or eax, edx
    loop .digit
    ret

; rdi object, rsi NUL-terminated key -> value node or zero.
field:
    mov r8, [rdi+J_NEXT]
    lea r9, [rdi+J_SIZE]
    mov r10, rsi
.field:
    cmp r9, r8
    jae .missing
    mov rdi, [r9+J_DATA]
    mov rcx, [r9+J_LEN]
    mov rsi, r10
.match:
    test rcx, rcx
    jz .end
    lodsb
    test al, al
    jz .skip
    scasb
    jne .skip
    dec rcx
    jmp .match
.end:
    cmp byte [rsi], 0
    jne .skip
    lea rax, [r9+J_SIZE]
    ret
.skip:
    mov r9, [r9+J_SIZE+J_NEXT]
    jmp .field
.missing:
    xor eax, eax
    ret
section .rodata
lit_true: db 'true',0
lit_false: db 'false',0
lit_null: db 'null',0
escape_codes: db '"','"',92,92,'/','/','b',8,'f',12,'n',10,'r',13,'t',9
