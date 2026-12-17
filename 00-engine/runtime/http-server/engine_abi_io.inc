; Reusable Linux x86-64 NASM Engine ABI v1 pipe helpers (stdin=0, stdout=1).
; Include after engine_abi.inc inside a backend's .asm file.
; Zero libc; raw Linux read(0)/write(1) syscalls with EINTR and short-I/O loops.

section .bss
alignb 8
abi_hdr_rx:     resb ABI_HEADER
abi_hdr_tx:     resb ABI_HEADER
abi_ready_pay:  resd 2

section .text
; abi_read_exact(rdi = buf, rsi = len) -> rax: 1 = ok, 0 = clean EOF at byte 0, -1 = error/short EOF
abi_read_exact:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; cursor
    mov     r13, rsi                    ; remaining
    xor     ebx, ebx                    ; total read
.lp:
    test    r13, r13
    jz      .ok
    xor     eax, eax                    ; SYS_read = 0
    xor     edi, edi                    ; fd = 0 (stdin)
    mov     rsi, r12
    mov     rdx, r13
    syscall
    cmp     rax, -4                     ; EINTR
    je      .lp
    test    rax, rax
    js      .err
    jz      .eof
    add     r12, rax
    sub     r13, rax
    add     rbx, rax
    jmp     .lp
.eof:
    test    rbx, rbx
    jz      .clean_eof
.err:
    mov     rax, -1
    jmp     .ret
.clean_eof:
    xor     eax, eax
    jmp     .ret
.ok:
    mov     eax, 1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; abi_write_exact(rdi = buf, rsi = len) -> rax: 0 = ok, -1 = error
abi_write_exact:
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
.lp:
    test    r13, r13
    jz      .ok
    mov     eax, 1                      ; SYS_write = 1
    mov     edi, 1                      ; fd = 1 (stdout)
    mov     rsi, r12
    mov     rdx, r13
    syscall
    cmp     rax, -4                     ; EINTR
    je      .lp
    test    rax, rax
    jle     .err
    add     r12, rax
    sub     r13, rax
    jmp     .lp
.err:
    mov     rax, -1
    jmp     .ret
.ok:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    ret

; abi_send_frame(edi = kind, rsi = payload_ptr, edx = payload_len, rcx = req_id) -> rax: 0 ok, -1 err
abi_send_frame:
    push    r12
    push    r13
    mov     [rel abi_hdr_tx + 0], edi
    mov     [rel abi_hdr_tx + 4], edx
    mov     [rel abi_hdr_tx + 8], rcx
    mov     r12, rsi
    mov     r13d, edx
    lea     rdi, [rel abi_hdr_tx]
    mov     esi, ABI_HEADER
    call    abi_write_exact
    test    rax, rax
    js      .done
    test    r13, r13
    jz      .ok
    mov     rdi, r12
    mov     rsi, r13
    call    abi_write_exact
    jmp     .done
.ok:
    xor     eax, eax
.done:
    pop     r13
    pop     r12
    ret
