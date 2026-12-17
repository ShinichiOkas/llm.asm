; ============================================================================
; test_gemv_k.asm - Q4_K / Q6_K / Q5_K / IQ4_XS GEMV on RDNA2 (gfx1032): exactness + bandwidth
;
; For each kernel (gemv_q4k, gemv_q6k, gemv_q5k, gemv_iq4xs), random weights in the repacked layout
; (see tools/gen_gemv_k.py) are checked against a scalar CPU dequantization:
;   A: N=4096,  K=4096   every row
;   B: N=32768, K=4096   first/last 256 rows, then timed from VRAM (77-110 MB,
;      larger than the 32 MB Infinity Cache)
; Usage: ./test_gemv_k
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "rdna_target.inc"

extern g_kfd, kfd_init, kfd_alloc, kfd_dispatch, kfd_wait, kfd_puts, kfd_putu, kfd_now_ns

%define REPS        20
%define CHECK_EDGE  256
%define Q6K_OFF     0x1000
%define Q5K_OFF     0x2000
%define IQ4_OFF     0x3000
; IQ4_XS plus its descriptor and prefetch pad exceeds 4 KiB on gfx1201.
%ifdef GFX1201
%define COPY_OFF    0x5000
%else
%define COPY_OFF    0x4000
%endif
%define CODE_BYTES  (COPY_OFF + 0x1000)

section .rodata
msg_banner: db "=== llm.asm ", RDNA_NAME, " GEMV Q4_K / Q6_K / Q5_K / IQ4_XS (hand-assembled) ===", 10, 0
msg_fail:   db "[FAIL] step ", 0
msg_bad:    db "[FAIL] mismatch row=", 0
msg_got:    db " gpu*1e3=", 0
msg_exp:    db " ref*1e3=", 0
msg_q4k:    db "Q4_K", 0
msg_q6k:    db "Q6_K", 0
msg_q5k:    db "Q5_K", 0
msg_iq4:    db "IQ4_XS", 0
kvalues:    db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
msg_passA:  db " A: 4096 x 4096, all rows match the CPU reference", 10, 0
msg_passB:  db " B: 32768 x 4096, first/last 256 rows match", 10, 0
msg_pass:   db "[PASS] ", 0
msg_time:   db "  ", 0
msg_from:   db " B from VRAM: ", 0
msg_us:     db " us/GEMV  ", 0
msg_gbs:    db " GB/s", 10, 0
msg_dot:    db ".", 0
msg_nl:     db 10, 0
msg_minus:  db "-", 0
align 4
tol_abs:    dd 1.0e-3
tol_rel:    dd 2.0e-6                     ; of sum |w x|
f_1e3:      dd 1000.0
f_inv32k:   dd 3.0517578125e-05
f_one:      dd 1.0
align 16
abs_mask:   dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF

section .bss
alignb 8
rng:        resq 1
kind:       resq 1                        ; 0 = Q4_K, 1 = Q6_K, 2 = Q5_K, 3 = IQ4_XS
cur_N:      resq 1
cur_K:      resq 1
cur_bytes:  resq 1
cur_W:      resq 1                        ; GTT copy
cur_Wv:     resq 1                        ; VRAM copy
cur_x:      resq 1
cur_xv:     resq 1
cur_y:      resq 1
code_va:    resq 1
karg_va:    resq 1
reg_off:    resq 4                        ; region offsets inside W
ref_tmp:    resd 1

section .text
%include "gemv_q4k_kernel.inc"
%include "gemv_q6k_kernel.inc"
%include "gemv_q5k_kernel.inc"
%include "gemv_iq4xs_kernel.inc"
%include "copy_kernel.inc"

xorshift:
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

die:
    lea     rdi, [msg_fail]
    call    kfd_puts
    mov     edi, ebx
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

alloc_or_die:
    call    kfd_alloc
    test    rax, rax
    js      die
    ret

; copy_to(rdi = dst, rsi = src, rdx = bytes, multiple of 1024)
copy_to:
    mov     rax, [karg_va]
    mov     [rax + 64], rsi
    mov     [rax + 72], rdi
    mov     rdi, [code_va]
    add     rdi, COPY_OFF
    lea     rsi, [rax + 64]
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
    ret

; fill(rdi = ptr, rsi = bytes, edx = and-mask, ecx = or-mask, r8d = 2 or 4 byte units)
fill:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbx
    mov     r12, rdi
    lea     r13, [rdi + rsi]
    mov     r14d, edx
    mov     r15d, ecx
    mov     ebx, r8d
.l: call    xorshift
    and     eax, r14d
    or      eax, r15d
    cmp     ebx, 2
    je      .w
    mov     [r12], eax
    add     r12, 4
    jmp     .n
.w: mov     [r12], ax
    add     r12, 2
.n: cmp     r12, r13
    jb      .l
    pop     rbx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; setup(rdi = N, rsi = K): random weights in the [kind] layout, x, y
setup:
    push    r12
    push    r13
    mov     [cur_N], rdi
    mov     [cur_K], rsi
    imul    rdi, rsi                        ; N*K
    mov     r12, rdi
    ; region offsets
    mov     qword [reg_off], 0
    mov     rax, r12
    shr     rax, 1
    mov     [reg_off + 8], rax              ; after Q / QL (N*K/2)
    cmp     qword [kind], 3
    je      .iq
    cmp     qword [kind], 2
    je      .q5
    cmp     qword [kind], 0
    jne     .q6
    mov     rcx, r12
    shr     rcx, 4
    add     rax, rcx
    mov     [reg_off + 16], rax             ; D after S (N*K/16)
    mov     rcx, r12
    shr     rcx, 6
    add     rax, rcx                        ; + N*K/64
    jmp     .sized
.iq:
    mov     rcx, r12
    shr     rcx, 5
    add     rax, rcx
    mov     [reg_off + 16], rax             ; D after SC (N*K/32)
    mov     rcx, r12
    shr     rcx, 7
    add     rax, rcx                        ; + N*K/128
    jmp     .sized
.q5:
    mov     rcx, r12
    shr     rcx, 3
    add     rax, rcx
    mov     [reg_off + 16], rax             ; S after QH (N*K/8)
    mov     rcx, r12
    shr     rcx, 4
    add     rax, rcx
    mov     [reg_off + 24], rax             ; D after S (N*K/16)
    mov     rcx, r12
    shr     rcx, 6
    add     rax, rcx                        ; + N*K/64
    jmp     .sized
.q6:
    mov     rcx, r12
    shr     rcx, 2
    add     rax, rcx
    mov     [reg_off + 16], rax             ; SC after QH (N*K/4)
    mov     rcx, r12
    shr     rcx, 4
    add     rax, rcx
    mov     [reg_off + 24], rax             ; D after SC (N*K/16)
    mov     rcx, r12
    shr     rcx, 7
    add     rax, rcx                        ; + N*K/128
.sized:
    mov     [cur_bytes], rax
    add     rax, 4095
    and     rax, -4096
    mov     r13, rax
    mov     rdi, rax
    mov     esi, KA_HOST
    mov     ebx, 10
    call    alloc_or_die
    mov     [cur_W], rax
    mov     rdi, r13
    mov     esi, KA_VRAM
    mov     ebx, 11
    call    alloc_or_die
    mov     [cur_Wv], rax
    ; fill regions
    mov     rdi, [cur_W]
    mov     rsi, [reg_off + 8]
    mov     edx, -1
    xor     ecx, ecx
    mov     r8d, 4
    call    fill                            ; Q / QL: any nibbles
    cmp     qword [kind], 3
    je      .fi
    cmp     qword [kind], 2
    je      .f5
    cmp     qword [kind], 0
    jne     .f6
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 8]
    mov     rsi, [reg_off + 16]
    sub     rsi, [reg_off + 8]
    mov     edx, 0x3F3F3F3F                 ; 6-bit sc, m
    xor     ecx, ecx
    mov     r8d, 4
    call    fill
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 16]
    mov     rsi, [cur_bytes]
    sub     rsi, [reg_off + 16]
    mov     edx, 0x03FF03FF                 ; d, dmin in [2^-7, 2^-6)
    mov     ecx, 0x20002000
    mov     r8d, 4
    call    fill
    jmp     .fx
.fi:
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 8]
    mov     rsi, [reg_off + 16]
    sub     rsi, [reg_off + 8]
    mov     edx, 0x9F9F9F9F                 ; i8 sc, both signs
    xor     ecx, ecx
    mov     r8d, 4
    call    fill
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 16]
    mov     rsi, [cur_bytes]
    sub     rsi, [reg_off + 16]
    mov     edx, 0x03FF                     ; d in [2^-7, 2^-6)
    mov     ecx, 0x2000
    mov     r8d, 2
    call    fill
    jmp     .fx
.f5:
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 8]
    mov     rsi, [reg_off + 16]
    sub     rsi, [reg_off + 8]
    mov     edx, -1                         ; QH: any bits
    xor     ecx, ecx
    mov     r8d, 4
    call    fill
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 16]
    mov     rsi, [reg_off + 24]
    sub     rsi, [reg_off + 16]
    mov     edx, 0x3F3F3F3F
    xor     ecx, ecx
    mov     r8d, 4
    call    fill
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 24]
    mov     rsi, [cur_bytes]
    sub     rsi, [reg_off + 24]
    mov     edx, 0x03FF03FF
    mov     ecx, 0x20002000
    mov     r8d, 4
    call    fill
    jmp     .fx
.f6:
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 8]
    mov     rsi, [reg_off + 24]
    sub     rsi, [reg_off + 8]
    mov     edx, -1                         ; QH bits and i8 scales: anything
    xor     ecx, ecx
    mov     r8d, 4
    call    fill
    mov     rdi, [cur_W]
    add     rdi, [reg_off + 24]
    mov     rsi, [cur_bytes]
    sub     rsi, [reg_off + 24]
    mov     edx, 0x03FF                     ; d in [2^-9, 2^-8)
    mov     ecx, 0x1C00
    mov     r8d, 2
    call    fill
.fx:
    mov     rdi, [cur_Wv]
    mov     rsi, [cur_W]
    mov     rdx, r13
    call    copy_to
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
    mov     rdi, rax
    mov     rsi, [cur_x]
    mov     rdx, [cur_K]
    shl     rdx, 2
    call    copy_to
    mov     rdi, [cur_N]
    shl     rdi, 2
    mov     esi, KA_HOST
    mov     ebx, 14
    call    alloc_or_die
    mov     [cur_y], rax
    pop     r13
    pop     r12
    ret

; run(): one GEMV from VRAM, waits
run:
    mov     rax, [karg_va]
    mov     rdi, [cur_Wv]
    mov     [rax + 0], rdi
    mov     rdx, rdi
    add     rdx, [reg_off + 8]
    mov     [rax + 8], rdx                  ; S / QH
    mov     rdx, [cur_xv]
    mov     [rax + 16], rdx
    mov     rdx, [cur_y]
    mov     [rax + 24], rdx
    mov     rdx, [cur_K]
    mov     [rax + 36], edx
    shr     rdx, 10
    mov     [rax + 32], edx
    mov     dword [rax + 40], 0
    mov     rdx, rdi
    add     rdx, [reg_off + 16]
    mov     [rax + 48], rdx                 ; D (Q4_K) / SC (Q6_K)
    mov     rdx, rdi
    add     rdx, [reg_off + 24]
    mov     [rax + 56], rdx                 ; D (Q6_K)
    mov     rdi, [code_va]
    cmp     qword [kind], 0
    je      .k
    add     rdi, Q6K_OFF
    cmp     qword [kind], 1
    je      .k
    add     rdi, Q5K_OFF - Q6K_OFF
    cmp     qword [kind], 2
    je      .k
    add     rdi, IQ4_OFF - Q5K_OFF
.k: mov     rsi, rax
    mov     rdx, [cur_N]
    shl     rdx, 3
    mov     ecx, 256
    xor     r8d, r8d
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

; weight(r12 = row, r9 = column) -> xmm0 = dequantized W[row][col]; clobbers rax, rcx, rdx, r10, r11, xmm1
weight:
    mov     rcx, r9
    shr     rcx, 5                          ; sub-block s
    mov     r10d, r9d
    and     r10d, 31                        ; j
    mov     r11, [cur_K]
    shr     r11, 1
    imul    r11, r12
    add     r11, [cur_W]                    ; Q / QL row
    mov     rax, rcx
    shl     rax, 4
    add     r11, rax
    mov     edx, r10d
    and     edx, 15
    movzx   eax, byte [r11 + rdx]
    cmp     r10d, 16
    jb      .lo
    shr     eax, 4
.lo:
    and     eax, 15                         ; low 4 bits of q
    cmp     qword [kind], 3
    je      .iq
    cmp     qword [kind], 2
    je      .q5
    cmp     qword [kind], 0
    jne     .q6
    ; Q4_K: d * sc * q - dmin * m
    cvtsi2ss xmm0, eax
    mov     r11, [cur_K]
    shr     r11, 4
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 8]
    movzx   eax, byte [r11 + rcx*2]         ; sc
    cvtsi2ss xmm1, eax
    mulss   xmm0, xmm1
    mov     r11, [cur_K]
    shr     r11, 6
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 16]
    mov     rax, rcx
    shr     rax, 3
    movzx   edx, word [r11 + rax*4]         ; d
    vmovd   xmm1, edx
    vcvtph2ps xmm1, xmm1
    mulss   xmm0, xmm1
    movzx   edx, word [r11 + rax*4 + 2]     ; dmin
    vmovd   xmm1, edx
    vcvtph2ps xmm1, xmm1
    push    rdx
    mov     r11, [cur_K]
    shr     r11, 4
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 8]
    movzx   edx, byte [r11 + rcx*2 + 1]     ; m
    cvtsi2ss xmm2, edx
    pop     rdx
    mulss   xmm1, xmm2
    subss   xmm0, xmm1
    ret
.iq:
    ; IQ4_XS: d * sc * kvalues[q]
    lea     r11, [kvalues]
    movsx   eax, byte [r11 + rax]
    cvtsi2ss xmm0, eax
    mov     r11, [cur_K]
    shr     r11, 5
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 8]
    movsx   eax, byte [r11 + rcx]           ; sc
    cvtsi2ss xmm1, eax
    mulss   xmm0, xmm1
    mov     r11, [cur_K]
    shr     r11, 7
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 16]
    mov     rax, rcx
    shr     rax, 3
    movzx   edx, word [r11 + rax * 2]       ; d
    vmovd   xmm1, edx
    vcvtph2ps xmm1, xmm1
    mulss   xmm0, xmm1
    ret
.q5:
    ; bit 4 from QH dword of sub-block s: value i at 8*(i&3) + (i>>2) (+4 if j >= 16)
    push    rbx
    mov     ebx, eax
    mov     r11, [cur_K]
    shr     r11, 3
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 8]
    mov     eax, [r11 + rcx * 4]
    mov     edx, r10d
    and     edx, 15
    push    rcx
    mov     ecx, edx
    and     ecx, 3
    shl     ecx, 3
    shr     edx, 2
    add     ecx, edx
    cmp     r10d, 16
    jb      .h5
    add     ecx, 4
.h5:
    shr     eax, cl
    pop     rcx
    and     eax, 1
    shl     eax, 4
    or      eax, ebx
    pop     rbx
    cvtsi2ss xmm0, eax
    mov     r11, [cur_K]
    shr     r11, 4
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 16]
    movzx   eax, byte [r11 + rcx * 2]       ; sc
    cvtsi2ss xmm1, eax
    mulss   xmm0, xmm1
    movzx   edx, byte [r11 + rcx * 2 + 1]   ; m
    cvtsi2ss xmm2, edx
    mov     r11, [cur_K]
    shr     r11, 6
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 24]
    mov     rax, rcx
    shr     rax, 3
    movzx   edx, word [r11 + rax * 4]       ; d
    vmovd   xmm1, edx
    vcvtph2ps xmm1, xmm1
    mulss   xmm0, xmm1
    movzx   edx, word [r11 + rax * 4 + 2]   ; dmin
    vmovd   xmm1, edx
    vcvtph2ps xmm1, xmm1
    mulss   xmm1, xmm2
    subss   xmm0, xmm1
    ret
.q6:
    ; top 2 bits: h0 (j < 16) or h1, value i = j & 15 at bit 8*(i&3) + 2*(i>>2)
    push    rbx
    mov     ebx, eax
    mov     r11, [cur_K]
    shr     r11, 2
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 8]
    mov     rax, rcx
    shl     rax, 3
    add     r11, rax
    xor     eax, eax
    cmp     r10d, 16
    jb      .h0
    mov     eax, 4
.h0:
    mov     eax, [r11 + rax]
    mov     edx, r10d
    and     edx, 15
    push    rcx
    mov     ecx, edx
    and     ecx, 3
    shl     ecx, 3
    shr     edx, 2
    lea     ecx, [ecx + edx*2]
    shr     eax, cl
    pop     rcx
    and     eax, 3
    shl     eax, 4
    or      eax, ebx
    sub     eax, 32
    cvtsi2ss xmm0, eax
    mov     r11, [cur_K]
    shr     r11, 4
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 16]
    xor     edx, edx
    cmp     r10d, 16
    jb      .s0
    mov     edx, 1
.s0:
    lea     rax, [rcx*2 + rdx]
    movsx   eax, byte [r11 + rax]
    cvtsi2ss xmm1, eax
    mulss   xmm0, xmm1
    mov     r11, [cur_K]
    shr     r11, 7
    imul    r11, r12
    add     r11, [cur_W]
    add     r11, [reg_off + 24]
    mov     rax, rcx
    shr     rax, 3
    movzx   edx, word [r11 + rax*2]
    vmovd   xmm1, edx
    vcvtph2ps xmm1, xmm1
    mulss   xmm0, xmm1
    pop     rbx
    ret

; check_rows(rdi = first row, rsi = count)
check_rows:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    lea     r13, [rdi + rsi]
.row:
    xorps   xmm3, xmm3                      ; sum w x
    xorps   xmm4, xmm4                      ; sum |w x|
    xor     r9d, r9d
    mov     r15, [cur_x]
.col:
    call    weight
    mulss   xmm0, [r15 + r9*4]
    addss   xmm3, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm4, xmm0
    inc     r9
    cmp     r9, [cur_K]
    jb      .col
    mov     rax, [cur_y]
    movss   xmm5, [rax + r12*4]
    subss   xmm5, xmm3
    andps   xmm5, [abs_mask]
    mulss   xmm4, [tol_rel]
    addss   xmm4, [tol_abs]
    comiss  xmm5, xmm4
%ifdef GFX1201
    jp      .bad                       ; unordered (NaN)
%endif
    ja      .bad
    inc     r12
    cmp     r12, r13
    jb      .row
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret
.bad:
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

put_kind:
    lea     rdi, [msg_q4k]
    cmp     qword [kind], 0
    je      .p
    lea     rdi, [msg_q6k]
    cmp     qword [kind], 1
    je      .p
    lea     rdi, [msg_q5k]
    cmp     qword [kind], 2
    je      .p
    lea     rdi, [msg_iq4]
.p: jmp     kfd_puts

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
    lea     rsi, [amd_gemv_q4k_kd]
    mov     ecx, AMD_GEMV_Q4K_SIZE
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, Q6K_OFF
    lea     rsi, [amd_gemv_q6k_kd]
    mov     ecx, AMD_GEMV_Q6K_SIZE
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, Q5K_OFF
    lea     rsi, [amd_gemv_q5k_kd]
    mov     ecx, AMD_GEMV_Q5K_SIZE
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, IQ4_OFF
    lea     rsi, [amd_gemv_iq4xs_kd]
    mov     ecx, AMD_GEMV_IQ4XS_SIZE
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

    mov     qword [kind], 0
.kind:
    mov     edi, 4096
    mov     esi, 4096
    call    setup
    call    run
    xor     edi, edi
    mov     esi, 4096
    call    check_rows
    lea     rdi, [msg_pass]
    call    kfd_puts
    call    put_kind
    lea     rdi, [msg_passA]
    call    kfd_puts

    mov     edi, 32768
    mov     esi, 4096
    call    setup
    call    run
    xor     edi, edi
    mov     esi, CHECK_EDGE
    call    check_rows
    mov     edi, 32768 - CHECK_EDGE
    mov     esi, CHECK_EDGE
    call    check_rows
    lea     rdi, [msg_pass]
    call    kfd_puts
    call    put_kind
    lea     rdi, [msg_passB]
    call    kfd_puts
    lea     rdi, [msg_time]
    call    kfd_puts
    call    put_kind
    lea     rdi, [msg_from]
    call    kfd_puts
    call    timeit
    inc     qword [kind]
    cmp     qword [kind], 4
    jb      .kind

    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; timeit(): best of REPS, prints "<us> us/GEMV  <GB/s> GB/s"
timeit:
    push    r13
    push    r14
    mov     r13, -1
    mov     r14d, REPS
.r: call    kfd_now_ns
    push    rax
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
    mov     rax, [cur_bytes]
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
    ret

global _start
