; ============================================================================
; test_bw.asm - GPU read bandwidth by memory placement (RX 6600 / gfx1032)
;
; Streams a ~235 MB buffer with the hand-assembled bw_kernel from:
;   VRAM     - device memory (where llama.cpp-style "offloaded" tensors live)
;   GTT      - kernel-allocated pinned system memory, GPU reads over PCIe
;   USERPTR  - ordinary process memory (e.g. an mmapped GGUF) pinned and
;              mapped into the GPU VA: zero-copy weights straight from RAM
; Prints best-of-5 GB/s for each. Usage: ./test_bw [gpu_index]
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "rdna_target.inc"

extern g_kfd
extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_wait
extern kfd_puts
extern kfd_putu
extern kfd_now_ns

%ifdef GFX1201
  %define GRID        (64 * 4 * 256)          ; R9700: 64 CUs, 4 WG/CU
  %define LOADS       8
%elifndef GFX1100
  %define GRID        (28 * 1024)             ; work-items (RX 6600: 32 CU)
  %define LOADS       4                       ; loads per iteration
%else
  %define GRID        (96 * 4 * 256)          ; work-items (RX 7900 XTX: 96 CU, 4 WG/CU)
  %define LOADS       8                       ; loads per iteration (higher MLP)
%endif
%define STRIDE      (GRID * 16)             ; bytes per load step across the grid
%define ITERS       128
%define BUF_BYTES   (ITERS * LOADS * STRIDE)
%define REPS        5

section .rodata
msg_banner: db "=== llm.asm ", RDNA_NAME, " bandwidth: VRAM vs GTT vs USERPTR (hand-assembled bw_kernel) ===", 10, 0
msg_fail:   db "[FAIL] step ", 0
msg_vram:   db "VRAM     ", 0
msg_gtt:    db "GTT      ", 0
msg_user:   db "USERPTR  ", 0
msg_gbs:    db " GB/s  (", 0
msg_bytes:  db " MB per pass, best of 5)", 10, 0
msg_dot:    db ".", 0
msg_nl:     db 10, 0

section .text
%include "bw_kernel.inc"

global _start
_start:
    lea     rdi, [msg_banner]
    call    kfd_puts
    KFD_TEST_GPU
    call    kfd_init
    mov     ebx, 1
    test    rax, rax
    js      fail

    mov     edi, 0x2000
    mov     esi, KA_HOST | KA_EXEC
    call    kfd_alloc
    mov     ebx, 2
    test    rax, rax
    js      fail
    mov     r12, rax
    mov     rdi, r12
    lea     rsi, [amd_bw_kd]
    mov     ecx, AMD_BW_SIZE
    rep     movsb

    mov     edi, 4096
    mov     esi, KA_HOST
    call    kfd_alloc
    mov     ebx, 3
    test    rax, rax
    js      fail
    mov     r13, rax                    ; kernargs

    mov     edi, GRID * 4
    mov     esi, KA_HOST
    call    kfd_alloc
    mov     ebx, 4
    test    rax, rax
    js      fail
    mov     r14, rax                    ; dst

    mov     esi, KA_VRAM
    lea     rbp, [msg_vram]
    call    bench
    mov     esi, KA_HOST
    lea     rbp, [msg_gtt]
    call    bench
    mov     esi, KA_USERPTR
    lea     rbp, [msg_user]
    call    bench

    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; bench(esi = KA_* flags, rbp = label)
bench:
    push    r15
    mov     edi, BUF_BYTES
    call    kfd_alloc
    mov     ebx, 5
    test    rax, rax
    js      fail
    mov     [r13 + 0], rax
    mov     [r13 + 8], r14
    mov     dword [r13 + 16], ITERS
    mov     dword [r13 + 20], STRIDE
    mov     r15, -1                     ; best ns
    mov     ecx, REPS
.rep:
    push    rcx
    call    kfd_now_ns
    push    rax
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, GRID
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    mov     ebx, 6
    test    rax, rax
    js      fail
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 6
    test    rax, rax
    js      fail
    call    kfd_now_ns
    pop     rcx
    sub     rax, rcx
    cmp     rax, r15
    cmovb   r15, rax
    pop     rcx
    dec     ecx
    jnz     .rep

    mov     rdi, rbp
    call    kfd_puts
    ; GB/s with one decimal: bytes * 10 / ns
    mov     rax, BUF_BYTES * 10
    xor     edx, edx
    div     r15
    xor     edx, edx
    mov     ecx, 10
    div     rcx
    push    rdx
    mov     rdi, rax
    call    kfd_putu
    lea     rdi, [msg_dot]
    call    kfd_puts
    pop     rdi
    call    kfd_putu
    lea     rdi, [msg_gbs]
    call    kfd_puts
    mov     edi, BUF_BYTES >> 20
    call    kfd_putu
    lea     rdi, [msg_bytes]
    call    kfd_puts
    pop     r15
    ret

fail:
    lea     rdi, [msg_fail]
    call    kfd_puts
    mov     edi, ebx
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall
