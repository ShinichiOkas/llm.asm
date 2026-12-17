; CPU-only fixture driver. Write the canonical GPU weight image to stdout.
bits 64
default rel
%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"      ; x86-64 baseline build: VEX scalar forms -> SSE2
%endif
%include "constants.inc"
extern init_rope_freqs, compute_rope_cs
extern gg_parse, gg_upload, gg_weights_size
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_mmap_anon, sys_write_all
global _start, g_ctx, gpu_dma_copy
section .bss align=4096
g_ctx: resb CTX_SIZE
stat_buf: resb STAT_SIZE
freqs: resq 64
cosines: resd 64
sines: resd 64
section .text
_start:
    cmp     qword [rsp],3
    jne     .fail
    mov     r15,[rsp+24]
    mov     rdi,[rsp+16]
    call    sys_openat_ro
    test    rax,rax
    js      .fail
    mov     rbx,rax
    mov     rdi,rax
    lea     rsi,[stat_buf]
    call    sys_fstat
    test    rax,rax
    js      .fail
    mov     rbp,[stat_buf+STAT_ST_SIZE]
    mov     rdi,rbp
    mov     rsi,rbx
    call    sys_mmap_file
    test    rax,rax
    js      .fail
    mov     rdi,rax
    mov     rsi,rbp
    call    gg_parse
    test    eax,eax
    jnz     .fail
    cmp     byte [r15],'s'
    je      .size
    cmp     byte [r15],'r'
    je      .rope
    mov     rdi,[gg_weights_size]
    call    sys_mmap_anon
    mov     r12,rax
    mov     edi,16<<20
    call    sys_mmap_anon
    mov     rdi,r12
    mov     rsi,rax
    xor     edx,edx
    cmp     byte [r15],'1'
    sete    dl
    call    gg_upload
    mov     edi,1
    mov     rsi,r12
    mov     rdx,[gg_weights_size]
    call    sys_write_all
.success:
    xor     edi,edi
    jmp     .exit
.size:
    mov     edi,1
    lea     rsi,[gg_weights_size]
    mov     edx,8
    call    sys_write_all
    jmp     .success
.rope:
    lea     rdi,[freqs]
    mov     rsi,[g_ctx+CTX_HEAD_DIM]
    vmovss  xmm0,[g_ctx+CTX_ROPE_THETA]
    call    init_rope_freqs
    mov     r12d,4096
.rope_next:
    lea     rdi,[cosines]
    lea     rsi,[sines]
    lea     rdx,[freqs]
    mov     ecx,64
    lea     r8,[r12-1]
    call    compute_rope_cs
    mov     edi,1
    lea     rsi,[cosines]
    mov     edx,512
    call    sys_write_all
    add     r12,r12
    cmp     r12,32768
    jbe     .rope_next
    jmp     .success
.fail:
    mov     edi,1
.exit:
    mov     eax,SYS_exit_group
    syscall

gpu_dma_copy:
    mov     rcx,rdx
    rep     movsb
    ret
