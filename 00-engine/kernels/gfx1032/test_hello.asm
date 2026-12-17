; ============================================================================
; test_hello.asm - Proof-of-life: pure x86-64 NASM -> AMD RDNA2 GPU (gfx1032)
;                  Zero libc, zero libhsakmt, zero ROCr, zero clang.
;
; Launches the hand-assembled RDNA2 kernel from hello_kernel.inc over raw
; amdkfd ioctls + an AQL queue:   out[gid] = gid * 3 + 0x1000
;   M1: 256 work-items, one workgroup, output in GTT (host) memory
;   M2: 64 Ki work-items in 256 workgroups write VRAM; a second hand-assembled
;       kernel (copy_kernel.inc) copies VRAM -> GTT for host verification.
; Usage: ./test_hello [gpu_index]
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
extern kfd_puthex

%define ADD_CONST   0x1000
%define M1_N        256
%define M2_N        65536
%define COPY_OFF    0x1000          ; copy kernel inside the code BO
%define CODE_BYTES  0x2000

section .rodata
msg_banner:  db "=== llm.asm: Pure NASM + Hand-Assembled ", RDNA_NAME, " (", RDNA_GFX, ") over raw amdkfd ===", 10, 0
msg_initfl:  db "[FAIL] kfd_init failed at step=", 0
msg_errno:   db " errno=", 0
msg_nl:      db 10, 0
msg_init1:   db "[OK] KFD gpu_id=", 0
msg_init2:   db " gfx_target_version=", 0
msg_init3:   db " CUs=", 0
msg_init4:   db " VRAM MiB=", 0
msg_init5:   db " AQL queue id=", 0
msg_allocfl: db "[FAIL] kfd_alloc errno=", 0
msg_m1:      db "[..] M1: dispatching 256 work-items, output in GTT...", 10, 0
msg_m2:      db "[..] M2: dispatching 65536 work-items (256 WGs), output in VRAM + GPU copy-back...", 10, 0
msg_tmo:     db "[FAIL] completion signal timeout; rptr=", 0
msg_wptr:    db " wptr=", 0
msg_pass1:   db "[PASS] M1: 256/256 work-items exact. out[0]=", 0
msg_pass2:   db "[PASS] M2: 65536/65536 work-items exact via VRAM. out[65535]=", 0
msg_last:    db " out[last]=", 0
msg_fail:    db "[FAIL] mismatch at gid=", 0
msg_got:     db " got=", 0
msg_exp:     db " exp=", 0

section .text
%include "hello_kernel.inc"
%include "copy_kernel.inc"

global _start
_start:
    lea     rdi, [msg_banner]
    call    kfd_puts

%ifdef GFX1201
    KFD_TEST_GPU
%else
    xor     edi, edi
    cmp     qword [rsp], 2
    jb      .idx
    mov     rsi, [rsp + 16]
.p: movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .idx
    imul    edi, edi, 10
    add     edi, ecx
    inc     rsi
    jmp     .p
.idx:
%endif
    call    kfd_init
    test    rax, rax
    jns     .init_ok
    neg     rax
    push    rax
    lea     rdi, [msg_initfl]
    call    kfd_puts
    pop     rdi
    call    kfd_putu
    lea     rdi, [msg_errno]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_LAST_ERR]
    neg     edi
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    jmp     fail_exit

.init_ok:
    lea     rdi, [msg_init1]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_GPU_ID]
    call    kfd_putu
    lea     rdi, [msg_init2]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_GFXV]
    call    kfd_putu
    lea     rdi, [msg_init3]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_CU_NUM]
    call    kfd_putu
    lea     rdi, [msg_init4]
    call    kfd_puts
    mov     rdi, [g_kfd + KFD_VRAM_SIZE]
    shr     rdi, 20
    call    kfd_putu
    lea     rdi, [msg_init5]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_QUEUE_ID]
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts

    ; code object: both kernels, copied into one executable GTT BO
    mov     edi, CODE_BYTES
    mov     esi, KA_HOST | KA_EXEC
    call    alloc_or_die
    mov     r12, rax
    mov     rdi, r12
    lea     rsi, [amd_hello_kd]
    mov     ecx, AMD_HELLO_SIZE
    rep     movsb
    lea     rdi, [r12 + COPY_OFF]
    lea     rsi, [amd_copy_kd]
    mov     ecx, AMD_COPY_SIZE
    rep     movsb

    mov     edi, 4096                   ; kernargs
    mov     esi, KA_HOST
    call    alloc_or_die
    mov     r13, rax

    mov     edi, M2_N * 4               ; host-visible output
    mov     esi, KA_HOST
    call    alloc_or_die
    mov     r14, rax

    ; ------------------------------------------------------------- M1 ----
    lea     rdi, [msg_m1]
    call    kfd_puts
    mov     rdi, r14
    mov     eax, 0xDEADBEEF
    mov     ecx, M2_N
    rep     stosd
    mov     [r13 + 0], r14
    mov     dword [r13 + 8], ADD_CONST
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, M1_N
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    call    wait_or_die
    mov     ecx, M1_N
    call    verify
    lea     rdi, [msg_pass1]
    call    kfd_puts
    mov     edi, [r14]
    call    kfd_puthex
    lea     rdi, [msg_last]
    call    kfd_puts
    mov     edi, [r14 + (M1_N - 1) * 4]
    call    kfd_puthex
    lea     rdi, [msg_nl]
    call    kfd_puts

    ; ------------------------------------------------------------- M2 ----
    lea     rdi, [msg_m2]
    call    kfd_puts
    mov     edi, M2_N * 4
    mov     esi, KA_VRAM
    call    alloc_or_die
    mov     r15, rax
    mov     rdi, r14
    mov     eax, 0xDEADBEEF
    mov     ecx, M2_N
    rep     stosd
    ; hello -> VRAM
    mov     [r13 + 0], r15
    mov     dword [r13 + 8], ADD_CONST
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, M2_N
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    call    wait_or_die
    ; copy VRAM -> GTT
    mov     [r13 + 64], r15             ; src
    mov     [r13 + 72], r14             ; dst
    lea     rdi, [r12 + COPY_OFF]
    lea     rsi, [r13 + 64]
    mov     edx, M2_N
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    call    wait_or_die
    mov     ecx, M2_N
    call    verify
    lea     rdi, [msg_pass2]
    call    kfd_puts
    mov     edi, [r14 + (M2_N - 1) * 4]
    call    kfd_puthex
    lea     rdi, [msg_nl]
    call    kfd_puts

    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; verify(ecx = n) against r14
verify:
    xor     ebx, ebx
.l: lea     eax, [rbx + rbx * 2 + ADD_CONST]
    cmp     [r14 + rbx * 4], eax
    jne     .bad
    inc     ebx
    cmp     ebx, ecx
    jb      .l
    ret
.bad:
    push    rax
    lea     rdi, [msg_fail]
    call    kfd_puts
    mov     edi, ebx
    call    kfd_putu
    lea     rdi, [msg_got]
    call    kfd_puts
    mov     edi, [r14 + rbx * 4]
    call    kfd_puthex
    lea     rdi, [msg_exp]
    call    kfd_puts
    pop     rdi
    call    kfd_puthex
    lea     rdi, [msg_nl]
    call    kfd_puts
    jmp     fail_exit

alloc_or_die:
    call    kfd_alloc
    test    rax, rax
    js      .die
    ret
.die:
    neg     rax
    push    rax
    lea     rdi, [msg_allocfl]
    call    kfd_puts
    pop     rdi
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    jmp     fail_exit

; rax = kfd_dispatch's result: on error nothing was queued, so do not wait
wait_or_die:
    test    rax, rax
    js      .tmo
    mov     edi, 2000
    call    kfd_wait
    test    rax, rax
    jns     .ok
.tmo:
    lea     rdi, [msg_tmo]
    call    kfd_puts
    mov     rax, [g_kfd + KFD_PTRS]
    mov     rdi, [rax + AQLQ_RPTR]
    call    kfd_putu
    lea     rdi, [msg_wptr]
    call    kfd_puts
    mov     rax, [g_kfd + KFD_PTRS]
    mov     rdi, [rax + AQLQ_WPTR]
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    jmp     fail_exit
.ok:
    ret

fail_exit:
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall
