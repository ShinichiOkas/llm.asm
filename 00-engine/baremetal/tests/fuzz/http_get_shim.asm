; tests/fuzz/http_get_shim.asm -- host fuzz shim for load/http_get.inc::hg_consume.
bits 64
default rel
global hg_fuzz_run, hg_phase, hg_off, hg_expect, hg_hdr_len

%define TCPC_RANGES 16
%macro say 1
%endmacro
%include "net/tcp_layout.inc"
%define LOAD_FILES 1
%define LOAD_NO_GGUF_CHECK 1
%include "load/bm_model.inc"

section .text
%include "load/http_get.inc"

; void hg_fuzz_run(const void *buf /rdi/, unsigned long len /rsi/, void *dst /rdx/, unsigned long expect /rcx/)
hg_fuzz_run:
    mov [hg_dst],rdx
    mov [hg_expect],rcx
    mov qword [hg_off],0
    mov dword [hg_hdr_len],0
    mov dword [hg_status],0
    mov qword [hg_clen],-1
    mov byte [hg_phase],HG_HEADER
    mov byte [hg_err],0
    ; Feed in two chunks if len > 1 to exercise header-split and body-continuation paths
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    cmp r13,1
    jbe .one
    mov rbx,r13
    shr rbx,1
    mov rdi,r12
    mov esi,ebx
    call hg_consume
    test eax,eax
    jz .done
    lea rdi,[r12+rbx]
    mov rsi,r13
    sub rsi,rbx
    call hg_consume
    jmp .done
.one:
    mov rdi,r12
    mov esi,r13d
    call hg_consume
.done:
    pop r13
    pop r12
    pop rbx
    ret

tcpc_connect:
tcpc_send:
net_fmt_ip:
    xor eax,eax
    ret

section .rodata
k_hg_get: db 'GET /',0
k_hg_host: db ' HTTP/1.1',13,10,'Host: ',0
k_hg_tail: db 13,10,'Connection: close',13,10,13,10,0
k_hg_clen: db 'content-length:',0

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "load/load_bss.inc"
