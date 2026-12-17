; ============================================================================
; test_gemv.asm - Q8_0 GEMV on RDNA2 (gfx1032): exactness vs CPU + bandwidth
;
;   A: N=4096,   K=2048  - every row checked against a scalar CPU reference
;   B: N=151936, K=1024  - Qwen3-0.6B lm_head shape (165 MB, Q8_0-SoA): first/last
;      256 rows checked, then timed from VRAM and from system RAM (GTT)
; Weights and x are generated in GTT and copied to VRAM with copy_kernel.
; Usage: ./test_gemv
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

%define REPS        20
%define CHECK_EDGE  256

section .rodata
msg_banner: db "=== llm.asm ", RDNA_NAME, " GEMV Q8_0 (hand-assembled gemv_q8_kernel) ===", 10, 0
msg_fail:   db "[FAIL] step ", 0
msg_bad:    db "[FAIL] mismatch row=", 0
msg_got:    db " gpu*1e3=", 0
msg_exp:    db " ref*1e3=", 0
msg_passA:   db "[PASS] A: 4096 x 2048, all 4096 rows match the CPU reference", 10, 0
msg_passA2:  db "[PASS] A (ksplit=1, S=2): 4096 x 2048, all 4096 rows match the CPU reference", 10, 0
msg_passAcc: db "[PASS] A (ksplit=1, acc=1): 4096 x 2048, all 4096 rows accumulate onto y", 10, 0
msg_passA3:  db "[PASS] C (ksplit=2,3, S=4,8): 256 x 8192, all 256 rows match the CPU reference", 10, 0
msg_passK5:  db "[PASS] D (K=512, ksplit=0): 256 x 512, all 256 rows match the CPU reference", 10, 0
msg_passSG:  db "[PASS] E (fused SwiGLU, ksplit=0,1): 256 x 2048, all 256 rows match the CPU reference", 10, 0
msg_passB:   db "[PASS] B: 151936 x 1024, first/last 256 rows match the CPU reference", 10, 0
msg_vram:   db "  B from VRAM : ", 0
msg_gtt:    db "  B from RAM  : ", 0
msg_us:     db " us/GEMV  ", 0
msg_gbs:    db " GB/s", 10, 0
msg_dot:    db ".", 0
msg_nl:     db 10, 0
align 4
tol_abs:    dd 1.0e-3
tol_rel:    dd 1.0e-4
f_1e3:      dd 1000.0
f_inv32k:   dd 3.0517578125e-05           ; 1/32768
f_one:      dd 1.0
f_bias:     dd 1.25
align 16
abs_mask:   dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
sign_mask:  dd 0x80000000, 0x80000000, 0x80000000, 0x80000000

section .bss
alignb 8
rng:        resq 1
cur_N:      resq 1
cur_K:      resq 1
cur_ksplit: resd 1
cur_acc:    resd 1
cur_bias:   resd 1
fpu_tmp:    resd 1
alignb 8
cur_rowb:   resq 1
cur_W:      resq 1                        ; GTT copy (CPU-visible)
cur_Wv:     resq 1                        ; VRAM copy
cur_x:      resq 1
cur_y:      resq 1
code_va:    resq 1
karg_va:    resq 1
cur_xv:     resq 1                        ; x copy in VRAM (read by every wave)
ref_tmp:    resd 1

section .text
%include "gemv_q8_kernel.inc"
%include "copy_kernel.inc"

%define COPY_OFF    0x1000
%define CODE_BYTES  0x3000

xorshift:                                   ; -> eax random, clobbers rdx
    mov     rax, [rng]
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    mov     [rng], rax
    ret

die:                                        ; ebx = step
    lea     rdi, [msg_fail]
    call    kfd_puts
    mov     edi, ebx
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

alloc_or_die:                               ; edi bytes, esi flags, ebx step
    call    kfd_alloc
    test    rax, rax
    js      die
    ret

; setup(rdi = N, rsi = K): allocate + fill W (GTT), copy to VRAM, fill x
setup:
    push    r12
    push    r13
    mov     [cur_N], rdi
    mov     [cur_K], rsi
    mov     rax, rsi
    shr     rax, 4
    add     rax, rsi                        ; row bytes = K + K/16 (q + scales)
    mov     [cur_rowb], rax
    imul    rax, rdi                        ; total W bytes
    mov     r12, rax
    mov     rdi, rax
    mov     esi, KA_HOST
    mov     ebx, 10
    call    alloc_or_die
    mov     [cur_W], rax
    mov     rdi, r12
    mov     esi, KA_VRAM
    mov     ebx, 11
    call    alloc_or_die
    mov     [cur_Wv], rax
    ; Q8_0-SoA: N*K random int8 quants, then N*K/32 f16 scales in [2^-7, 2^-6)
    mov     r13, [cur_W]
    mov     r8, [cur_N]
    imul    r8, [cur_K]                     ; scale area offset
    xor     r9, r9
.fillq:
    call    xorshift
    mov     [r13 + r9], eax
    add     r9, 4
    cmp     r9, r8
    jb      .fillq
.filld:
    call    xorshift
    and     eax, 0x3FF
    or      eax, 0x2000
    mov     [r13 + r9], ax
    add     r9, 2
    cmp     r9, r12
    jb      .filld
    ; copy GTT -> VRAM with copy_kernel (dword count is a multiple of 256)
    mov     rax, [karg_va]
    mov     rdx, [cur_W]
    mov     [rax + 64], rdx
    mov     rdx, [cur_Wv]
    mov     [rax + 72], rdx
    mov     rdi, [code_va]
    add     rdi, COPY_OFF
    lea     rsi, [rax + 64]
    mov     rdx, r12
    shr     rdx, 2
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    mov     ebx, 12
    test    rax, rax
    js      die
    mov     edi, 10000
    call    kfd_wait
    mov     ebx, 12
    test    rax, rax
    js      die
    ; x in [-1, 1)
    mov     rdi, [cur_K]
    shl     rdi, 2
    mov     esi, KA_HOST
    mov     ebx, 13
    call    alloc_or_die
    mov     [cur_x], rax
    mov     r13, rax
    xor     r8, r8
.fillx:
    call    xorshift
    and     eax, 0xFFFF
    cvtsi2ss xmm0, eax
    mulss   xmm0, [f_inv32k]
    subss   xmm0, [f_one]
    movss   [r13 + r8*4], xmm0
    inc     r8
    cmp     r8, [cur_K]
    jb      .fillx
    mov     rdi, [cur_K]
    shl     rdi, 2
    mov     esi, KA_VRAM
    mov     ebx, 15
    call    alloc_or_die
    mov     [cur_xv], rax
    mov     rax, [karg_va]
    mov     rdx, [cur_x]
    mov     [rax + 64], rdx
    mov     rdx, [cur_xv]
    mov     [rax + 72], rdx
    mov     rdi, [code_va]
    add     rdi, COPY_OFF
    lea     rsi, [rax + 64]
    mov     rdx, [cur_K]
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    mov     ebx, 16
    test    rax, rax
    js      die
    mov     edi, 10000
    call    kfd_wait
    mov     ebx, 16
    test    rax, rax
    js      die
    mov     rdi, [cur_N]
    shl     rdi, 2
    mov     esi, KA_HOST
    mov     ebx, 14
    call    alloc_or_die
    mov     [cur_y], rax
    pop     r13
    pop     r12
    ret

; run(rdi = W VA) -> one GEMV, waits
run:
    mov     rax, [karg_va]
    mov     [rax + 0], rdi                  ; Wq
    mov     rdx, [cur_N]
    imul    rdx, [cur_K]
    add     rdx, rdi
    mov     [rax + 8], rdx                  ; Wd = Wq + N*K
    mov     rdx, [cur_xv]
    mov     [rax + 16], rdx
    mov     rdx, [cur_y]
    mov     [rax + 24], rdx
    mov     rdx, [cur_K]
    mov     [rax + 36], edx
    shr     rdx, 10
    mov     [rax + 32], edx
    mov     ecx, [cur_acc]
    mov     [rax + 40], ecx                 ; acc: 0 = overwrite, 1 = accumulate, >1 = fused SwiGLU (N_out)
    mov     ecx, [cur_ksplit]
    mov     [rax + 44], ecx                 ; ksplit (S = 1 << ksplit waves per 4 rows)
    mov     rdi, [code_va]
    mov     rsi, rax
    mov     rdx, [cur_N]
    shl     rdx, 3                          ; 8 work-items per row
    shl     rdx, cl                         ; * S for split-K
    xor     r8d, r8d
    test    ecx, ecx
    jz      .nolds
    mov     r8d, 128                        ; 8 waves * 16 bytes LDS reduction
.nolds:
    mov     ecx, 256
    call    kfd_dispatch
    mov     ebx, 20
    test    rax, rax
    js      die
    mov     edi, 10000
    call    kfd_wait
    mov     ebx, 20
    test    rax, rax
    js      die
    ret

; row_dot(r12 = row index) -> xmm3 = W[r12] . x (clobbers rax, rcx, rdx, r10, r14, r15, xmm0..xmm2)
row_dot:
    mov     r14, [cur_K]
    imul    r14, r12
    add     r14, [cur_W]                    ; q row
    mov     r10, [cur_N]
    imul    r10, [cur_K]
    mov     rax, [cur_K]
    shr     rax, 4
    imul    rax, r12
    add     r10, rax
    add     r10, [cur_W]                    ; scale row
    mov     r15, [cur_x]
    xorps   xmm3, xmm3                      ; row sum
    mov     rcx, [cur_K]
    shr     rcx, 5                          ; blocks
.blk:
    movzx   eax, word [r10]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0                    ; d
    xorps   xmm1, xmm1                      ; block dot
    xor     edx, edx
.q:
    movsx   eax, byte [r14 + rdx]
    cvtsi2ss xmm2, eax
    mulss   xmm2, [r15 + rdx*4]
    addss   xmm1, xmm2
    inc     edx
    cmp     edx, 32
    jb      .q
    mulss   xmm1, xmm0
    addss   xmm3, xmm1
    add     r14, 32
    add     r10, 2
    add     r15, 128
    dec     rcx
    jnz     .blk
    ret

; check_rows(rdi = first row, rsi = row count)
check_rows:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    lea     r13, [rdi + rsi]
.row:
    call    row_dot
    addss   xmm3, [cur_bias]
    ; |gpu - ref| <= tol_abs + tol_rel * |ref|
    mov     rax, [cur_y]
    movss   xmm4, [rax + r12*4]
    movss   xmm5, xmm4
    subss   xmm5, xmm3
    andps   xmm5, [abs_mask]
    movss   xmm6, xmm3
    andps   xmm6, [abs_mask]
    mulss   xmm6, [tol_rel]
    addss   xmm6, [tol_abs]
    comiss  xmm5, xmm6
%ifdef GFX1201
    jp      check_bad                  ; unordered (NaN)
%endif
    ja      check_bad
    inc     r12
    cmp     r12, r13
    jb      .row
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; check_swiglu(rdi = N_out): verify y[r] == silu(W[r].x) * (W[r + N_out].x) for r = 0..N_out-1
check_swiglu:
    push    r12
    push    r13
    push    r14
    push    r15
    xor     r12, r12
    mov     r13, rdi
.row:
    call    row_dot                         ; xmm3 = gate = W[r] . x
    movss   xmm7, xmm3
    add     r12, r13
    call    row_dot                         ; xmm3 = up = W[r + N_out] . x
    sub     r12, r13
    ; exp(-gate) via x87: 2^(-gate * log2(e))
    movss   xmm0, xmm7
    xorps   xmm0, [sign_mask]
    movss   [fpu_tmp], xmm0
    fld     dword [fpu_tmp]
    fldl2e
    fmulp   st1, st0
    fld     st0
    frndint
    fxch    st1
    fsub    st0, st1
    f2xm1
    fld1
    faddp   st1, st0
    fscale
    fstp    st1
    fstp    dword [fpu_tmp]
    movss   xmm0, [fpu_tmp]                 ; exp(-gate)
    addss   xmm0, [f_one]                   ; 1 + exp(-gate)
    movss   xmm1, xmm7
    divss   xmm1, xmm0                      ; silu(gate) = gate / (1 + exp(-gate))
    mulss   xmm3, xmm1                      ; silu(gate) * up
    ; |gpu - ref| <= tol_abs + tol_rel * |ref|
    mov     rax, [cur_y]
    movss   xmm4, [rax + r12*4]
    movss   xmm5, xmm4
    subss   xmm5, xmm3
    andps   xmm5, [abs_mask]
    movss   xmm6, xmm3
    andps   xmm6, [abs_mask]
    mulss   xmm6, [tol_rel]
    addss   xmm6, [tol_abs]
    comiss  xmm5, xmm6
    ja      check_bad
    inc     r12
    cmp     r12, r13
    jb      .row
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret
check_bad:
    movss   [ref_tmp], xmm3
    lea     rdi, [msg_bad]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_got]
    call    kfd_puts
    mov     rax, [cur_y]
    movss   xmm0, [rax + r12*4]
    mulss   xmm0, [f_1e3]
    cvtss2si rdi, xmm0
    call    print_signed
    lea     rdi, [msg_exp]
    call    kfd_puts
    movss   xmm0, [ref_tmp]
    mulss   xmm0, [f_1e3]
    cvtss2si rdi, xmm0
    call    print_signed
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

print_signed:
    test    rdi, rdi
    jns     .p
    push    rdi
    lea     rdi, [msg_minus]
    call    kfd_puts
    pop     rdi
    neg     rdi
.p: jmp     kfd_putu

_start:
    lea     rdi, [msg_banner]
    call    kfd_puts
    mov     rax, 0x9E3779B97F4A7C15
    mov     [rng], rax
    KFD_TEST_GPU
    call    kfd_init
    mov     ebx, 1
    test    rax, rax
    js      die
    mov     edi, CODE_BYTES
    mov     esi, KA_HOST | KA_EXEC
    mov     ebx, 2
    call    alloc_or_die
    mov     [code_va], rax
    mov     rdi, rax
    lea     rsi, [amd_gemv_q8_kd]
    mov     ecx, AMD_GEMV_Q8_SIZE
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, COPY_OFF
    lea     rsi, [amd_copy_kd]
    mov     ecx, AMD_COPY_SIZE
    rep     movsb
    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 3
    call    alloc_or_die
    mov     [karg_va], rax

    ; ---- A: exact check, all rows (S = 1, split-K S = 2, and split-K S = 2 with acc = 1)
    mov     dword [cur_ksplit], 0
    mov     dword [cur_acc], 0
    mov     dword [cur_bias], 0
    mov     edi, 4096
    mov     esi, 2048
    call    setup
    mov     rdi, [cur_Wv]
    call    run
    xor     edi, edi
    mov     esi, 4096
    call    check_rows
    lea     rdi, [msg_passA]
    call    kfd_puts

    mov     dword [cur_ksplit], 1
    mov     rdi, [cur_Wv]
    call    run
    xor     edi, edi
    mov     esi, 4096
    call    check_rows
    lea     rdi, [msg_passA2]
    call    kfd_puts

    ; pre-fill y with 1.25f and verify acc=1 with split-K S=2 adds W x onto y once
    mov     rax, [cur_y]
    mov     edx, [f_bias]
    xor     ecx, ecx
.fill_y:
    mov     [rax + rcx*4], edx
    inc     ecx
    cmp     ecx, 4096
    jb      .fill_y
    mov     dword [cur_ksplit], 1
    mov     dword [cur_acc], 1
    mov     [cur_bias], edx
    mov     rdi, [cur_Wv]
    call    run
    xor     edi, edi
    mov     esi, 4096
    call    check_rows
    mov     dword [cur_acc], 0
    mov     dword [cur_bias], 0
    lea     rdi, [msg_passAcc]
    call    kfd_puts

    ; ---- C: split-K S = 4 (ksplit=2) and S = 8 (ksplit=3)
    mov     edi, 256
    mov     esi, 8192
    call    setup
    mov     dword [cur_ksplit], 2
    mov     rdi, [cur_Wv]
    call    run
    xor     edi, edi
    mov     esi, 256
    call    check_rows
    mov     dword [cur_ksplit], 3
    mov     rdi, [cur_Wv]
    call    run
    xor     edi, edi
    mov     esi, 256
    call    check_rows
    lea     rdi, [msg_passA3]
    call    kfd_puts

    ; ---- D: K = 512 half-wave path (requires ksplit = 0)
    mov     dword [cur_ksplit], 0
    mov     edi, 256
    mov     esi, 512
    call    setup
    mov     rdi, [cur_Wv]
    call    run
    xor     edi, edi
    mov     esi, 256
    call    check_rows
    lea     rdi, [msg_passK5]
    call    kfd_puts

    ; ---- E: fused SwiGLU (acc = N_out = 256, W has 512 rows: gate then up), ksplit = 0 and 1
    mov     edi, 512
    mov     esi, 2048
    call    setup
    mov     dword [cur_acc], 256
    mov     dword [cur_ksplit], 0
    mov     rdi, [cur_Wv]
    call    run
    mov     edi, 256
    call    check_swiglu
    mov     dword [cur_ksplit], 1
    mov     rdi, [cur_Wv]
    call    run
    mov     edi, 256
    call    check_swiglu
    mov     dword [cur_acc], 0
    lea     rdi, [msg_passSG]
    call    kfd_puts

    ; ---- B: lm_head shape
    mov     dword [cur_ksplit], 0
    mov     edi, 151936
    mov     esi, 1024
    call    setup
    mov     rdi, [cur_Wv]
    call    run
    xor     edi, edi
    mov     esi, CHECK_EDGE
    call    check_rows
    mov     edi, 151936 - CHECK_EDGE
    mov     esi, CHECK_EDGE
    call    check_rows
    lea     rdi, [msg_passB]
    call    kfd_puts

    lea     rdi, [msg_vram]
    call    kfd_puts
    mov     rdi, [cur_Wv]
    call    timeit
    lea     rdi, [msg_gtt]
    call    kfd_puts
    mov     rdi, [cur_W]
    call    timeit

    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; timeit(rdi = W VA): best-of-REPS time, prints "<us>.<frac> us/GEMV  <GB/s> GB/s"
timeit:
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, -1
    mov     r14d, REPS
.r: call    kfd_now_ns
    push    rax
    mov     rdi, r12
    call    run
    call    kfd_now_ns
    pop     rcx
    sub     rax, rcx
    cmp     rax, r13
    cmovb   r13, rax
    dec     r14d
    jnz     .r
    mov     rax, r13
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    kfd_putu
    lea     rdi, [msg_us]
    call    kfd_puts
    ; GB/s x10 = W bytes * 10 / ns
    mov     rax, [cur_rowb]
    imul    rax, [cur_N]
    imul    rax, rax, 10
    xor     edx, edx
    div     r13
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
    pop     r14
    pop     r13
    pop     r12
    ret

section .rodata
msg_minus: db "-", 0

global _start
