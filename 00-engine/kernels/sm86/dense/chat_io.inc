; Line input preserves unread bytes between turns, including piped commands.
; Return 1 for a line, 0 for EOF and -1 for an oversized or invalid line.
read_chat_line:
    xor     r8d,r8d
    xor     r9d,r9d
.next:
    mov     rcx,[input_pos]
    cmp     rcx,[input_end]
    jb      .byte
    xor     eax,eax
    xor     edi,edi
    lea     rsi,[input_buf]
    mov     edx,4096
    syscall
    cmp     rax,-4
    je      .next
    test    rax,rax
    jle     .eof
    mov     [input_end],rax
    xor     ecx,ecx
.byte:
    movzx   edx,byte [input_buf+rcx]
    inc     rcx
    mov     [input_pos],rcx
    cmp     dl,10
    je      .line
    test    dl,dl
    jz      .bad
    cmp     r8,CHAT_LINE_BYTES-1
    jae     .bad
    mov     [chat_line+r8],dl
    inc     r8
    jmp     .next
.bad:
    mov     r9d,1
    jmp     .next
.eof:
    mov     rax,r8
    or      rax,r9
    jz      .return
.line:
    test    r9,r9
    jnz     .overflow
    test    r8,r8
    jz      .terminate
    cmp     byte [chat_line+r8-1],13
    jne     .terminate
    dec     r8
.terminate:
    mov     byte [chat_line+r8],0
    mov     eax,1
.return:
    ret
.overflow:
    mov     eax,-1
    ret
