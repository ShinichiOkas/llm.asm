; ============================================================================
; prompt_file.inc - Bounded regular-file prompt loader (-f FILE)
; Included by main.asm and test_prompt_file.asm (pure GPR x86-64, SSE2-safe)
; ============================================================================

%define PF_O_NONBLOCK   0x800
%define PF_S_IFMT       0xF000
%define PF_S_IFREG      0x8000
%define PF_EINTR        -4
%define PF_MAX_BYTES    (256 << 20)     ; 256 MiB cap (prevents st_size + 1 overflow)

; load_text_file(rdi = path) -> rax = NUL-terminated mmap'd copy of the file, or 0
; Opens with O_NONBLOCK so FIFOs do not block before S_IFREG validation.
; Rejects non-regular files, read errors, and short reads (unmapping on failure).
load_text_file:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 160                    ; struct stat (144 B, 16-byte aligned)
    mov     rsi, rdi                    ; path
    mov     rdi, AT_FDCWD
    mov     edx, O_RDONLY | PF_O_NONBLOCK
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .fail
    mov     rbx, rax                    ; fd
    mov     rdi, rbx
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .failc
    mov     eax, [rsp + 24]             ; st_mode: regular files only
    and     eax, PF_S_IFMT
    cmp     eax, PF_S_IFREG
    jne     .failc
    mov     r12, [rsp + STAT_ST_SIZE]   ; st_size
    test    r12, r12
    js      .failc
    mov     rax, PF_MAX_BYTES
    cmp     r12, rax
    ja      .failc
    lea     rdi, [r12 + 1]
    call    sys_mmap_anon
    test    rax, rax
    js      .failc
    jz      .failc
    mov     r13, rax                    ; buffer
    xor     r9d, r9d                    ; bytes read
.rd:
    cmp     r9, r12
    jae     .done
    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [r13 + r9]
    mov     rdx, r12
    sub     rdx, r9
    syscall
    cmp     rax, PF_EINTR
    je      .rd
    test    rax, rax
    jle     .failm                      ; read error (< 0) or short read / EOF (== 0)
    add     r9, rax
    jmp     .rd
.done:
    mov     byte [r13 + r9], 0
    mov     rdi, rbx
    call    sys_close
    mov     rax, r13
    jmp     .out
.failm:
    mov     rdi, r13
    lea     rsi, [r12 + 1]
    call    sys_munmap
.failc:
    mov     rdi, rbx
    call    sys_close
.fail:
    xor     eax, eax
.out:
    add     rsp, 160
    pop     r13
    pop     r12
    pop     rbx
    ret
