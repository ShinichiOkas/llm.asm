; ============================================================================
; cpu_moe.asm - routed MoE experts on the CPU (llama.cpp --n-cpu-moe style)
;
; Qwen4-35B-A3B expert shapes: gate/up IQ4_XS [512][2048] per expert, down Q4_K
; [2048][512] per expert, read in place from the mmapped GGUF. One thread per
; picked expert (8 threads: the caller + 7 workers): gate|up rows -> SiLU(g)*u
; -> down rows. Math in f32 with AVX2/FMA (weights dequantized in registers,
; activations not quantized), so results match the GPU kernels to rounding.
;
;   cm_init()                       spawn the workers (call once)
;   cm_layer(rdi = in, rsi = out, rdx = desc)
;       in   (host, may be uncached): x f32[2048] | ids u32[8] at +8192 | wts f32[8] at +8448
;       out  f32[2048] = sum_k wts[k] * expert_{ids[k]}(x)
;       desc qwords: gate base, up base, down base (GGUF tensor data)
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern sys_mmap_anon
extern silu_mul_avx2

global cm_init, cm_check_isa, cm_layer, cm_prof, cm_batch, cb_prof, cb_nue, cb_ue, cb_ucnt, cm_run_parallel

%ifndef CM_T
%define CM_T        8                   ; threads (caller + workers)
%endif
%define CM_STACK    (256 << 10)
%define CM_SPIN     400000              ; pause iterations before a worker sleeps
%define GU_ROW      1088                ; IQ4_XS row of 2048
%define DN_ROW      288                 ; Q4_K row of 512
%ifndef PF_DIST
%define PF_DIST     4096                ; software prefetch distance (bytes ahead)
%endif
%define PRIV        20480               ; per-thread buffer
%define HSUM        16384               ; hsum offset in it
%ifndef PF_T
%define PF_T        512                 ; tokens per cm_batch call (as in qwen4_model.asm)
%endif
%define CB_HX       16384               ; cm_batch slot strides
%define CB_HY       8192
%define CB_Q        (PF_T * 8)          ; (token, pick) pairs
%define Q_NE_CB     256                 ; experts per layer
%define FUTEX_WAIT_PRIVATE 128
%define FUTEX_WAKE_PRIVATE 129

section .rodata
align 16
iq4_lut:    db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
nib_mask:   times 16 db 0x0f
align 32
nib_mask32: times 32 db 0x0f
pack_perm:  dd 0, 4, 1, 5, 2, 6, 3, 7
abs_mask:   dd 0x7fffffff
f_127:      dd 127.0
f_tiny:     dd 1.0e-30
msg_no_avx2: db "[qwen4] error: CPU lacks AVX2/FMA/OSXSAVE support required for CPU MoE", 10
msg_no_avx2_len equ $ - msg_no_avx2

section .bss nobits alloc noexec write align=4096
alignb 64
cm_gen:     resd 16                     ; job generation (own cache line)
cm_waiters: resd 16
cm_done:    resb 64 * CM_T
cm_desc:    resq 8
cm_prof:    resq 4                      ; rdtsc: copy, own expert, join, sum
cm_t:       resq 1
alignb 32
cm_x:       resd 2048
cm_ids:     resd 8
cm_nk:      resd 1                      ; experts this call (misses of the VRAM cache)
cm_nu:      resd 1                      ; their units: 16 per expert
cm_wts:     resd 8
alignb 64
cm_next1:   resd 16                     ; next phase-1 unit (64 gate|up rows)
cm_next2:   resd 16                     ; next phase-2 unit (128 down rows)
cm_bar1:    resd 16                     ; threads done with phase 1
cm_bar2:    resd 16                     ; threads done with phase H
alignb 32
cm_G:       resd 8 * 1024               ; gate | up outputs per slot (gate becomes h in-place)
cm_Y:       resd 8 * 2048               ; down outputs per slot
alignb 64
cm_hsum:    resd 8 * 16                 ; per-32 sums of h per slot
; cm_batch state. Pairs q are sorted by expert; G/H/HS/Y are indexed by q.
alignb 64
cm_job:     resd 16                     ; 0: cm_layer, 1: cm_batch, 2: cm_run_parallel
cm_pfn:     resq 1                      ; function ptr for cm_run_parallel
cb_n:       resd 1
cb_nue:     resd 1
cb_next:    resd 16 * 4                 ; work counters: gate|up, h, down, sum
cb_bar:     resd 16 * 3
cb_cnt:     resd Q_NE_CB
cb_ue:      resd Q_NE_CB                ; used experts
cb_uoff:    resd Q_NE_CB                ; their first pair
cb_ucnt:    resd Q_NE_CB
cb_q:       resd CB_Q                   ; pair id (t * 8 + k) by sorted position
cb_qof:     resd CB_Q                   ; sorted position by pair id
cb_w:       resd CB_Q
cb_ids:     resd CB_Q
alignb 64
cb_G:       resd CB_Q * 1024
cb_H:       resd CB_Q * 512
cb_Y:       resd CB_Q * 2048
cb_hy:      resq 1
; int8 activations (Q8_K style: one f32 scale per 256 values)
alignb 64
cb_xtmp:    resd 2048                   ; one token's x, cached
cb_xq:      resb PF_T * 2048
cb_xd:      resd PF_T * 8
cb_hq:      resb CB_Q * 512
cb_hd:      resd CB_Q * 2
cb_hbs:     resw CB_Q * 16              ; per-32 sums of hq (Q4_K min term)
cb_prof:    resq 8                      ; thread 0 rdtsc per phase: gate|up, h, down, sum
cb_t:       resq 1

section .text

; ------------------------------------------------------- CPU ISA guard ---
; cm_check_isa() -> eax = 0 if OSXSAVE + AVX + AVX2 + FMA are usable, else -1
; (prints a diagnostic to stderr on failure).
cm_check_isa:
    push    rbx
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .no_isa
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    and     ecx, 0x18001000                 ; FMA (12) | OSXSAVE (27) | AVX (28)
    cmp     ecx, 0x18001000
    jne     .no_isa
    xor     ecx, ecx
    xgetbv
    and     eax, 6                          ; XCR0: XMM (1) | YMM (2)
    cmp     eax, 6
    jne     .no_isa
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 0x20                       ; AVX2 (bit 5)
    jz      .no_isa
    xor     eax, eax
    pop     rbx
    ret
.no_isa:
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [msg_no_avx2]
    mov     edx, msg_no_avx2_len
    syscall
    mov     rax, -1
    pop     rbx
    ret

; ------------------------------------------------------------ thread pool ---
cm_init:
    push    rbx
    call    cm_check_isa
    test    eax, eax
    js      .fail
    mov     ebx, 1
.spawn:
    cmp     ebx, CM_T
    jae     .done
    mov     rdi, CM_STACK
    call    sys_mmap_anon
    test    rax, rax
    js      .fail
    lea     rsi, [rax + CM_STACK - 16]
    mov     [rsi], rbx
    mov     edi, CLONE_THREAD_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall
    test    rax, rax
    jz      cm_worker
    js      .fail
    inc     ebx
    jmp     .spawn
.done:
    xor     eax, eax
    pop     rbx
    ret
.fail:
    mov     rax, -1
    pop     rbx
    ret

cm_worker:
    pop     r12                             ; tid
    and     rsp, -16
    xor     r13d, r13d                      ; last generation seen
.wait:
    mov     ecx, CM_SPIN
.spin:
    mov     eax, [cm_gen]
    cmp     eax, r13d
    jne     .go
    pause
    dec     ecx
    jnz     .spin
    lock inc dword [cm_waiters]
    mov     eax, [cm_gen]
    cmp     eax, r13d
    jne     .unwait
    lea     rdi, [cm_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    mov     eax, SYS_futex
    syscall
.unwait:
    lock dec dword [cm_waiters]
    jmp     .wait
.go:
    mov     r13d, eax
    mov     edi, r12d
    mov     eax, [cm_job]
    test    eax, eax
    jz      .dec
    cmp     eax, 1
    je      .batch
    call    [cm_pfn]
    jmp     .fin
.dec:
    call    cm_work
    jmp     .fin
.batch:
    call    cb_work
.fin:
    mov     rax, r12
    shl     rax, 6
    lea     rcx, [cm_done]
    mov     [rcx + rax], r13d
    jmp     .wait

; cm_layer(rdi = in, rsi = out, rdx = desc, ecx = mask of the picks the GPU
; serves from its VRAM expert cache): out = sum of the other picks' wts * Y
cm_layer:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    ; the picks left to the CPU, packed
    xor     r8d, r8d
    xor     r9d, r9d
.pk:
    bt      ecx, r9d
    jc      .pkn
    mov     eax, [rdi + 8192 + r9 * 4]
    and     eax, 255
    lea     r10, [cm_ids]
    mov     [r10 + r8 * 4], eax
    mov     eax, [rdi + 8448 + r9 * 4]
    lea     r10, [cm_wts]
    mov     [r10 + r8 * 4], eax
    inc     r8d
.pkn:
    inc     r9d
    cmp     r9d, 8
    jb      .pk
    mov     [cm_nk], r8d
    mov     eax, r8d
    shl     eax, 4
    mov     [cm_nu], eax
    lea     r10, [cm_wts]
.wz:
    cmp     r8d, 8
    jae     .wzd
    mov     dword [r10 + r8 * 4], 0         ; the unrolled sum skips them
    inc     r8d
    jmp     .wz
.wzd:
    cmp     dword [cm_nk], 0
    jne     .work
    mov     dword [r12 + 8192], 0           ; signal GPU EW_MOECOMB to skip m_hy PCIe read
    sfence
    pop     r13
    pop     r12
    pop     rbx
    ret
.work:
    push    rdx
    push    rdi
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [cm_t], rax
    pop     rdi
    pop     rdx
    mov     rax, [rdx]
    mov     [cm_desc], rax
    mov     rax, [rdx + 8]
    mov     [cm_desc + 8], rax
    mov     rax, [rdx + 16]
    mov     [cm_desc + 16], rax
    ; x, ids, wts out of (uncached) host memory with streaming loads
    lea     rsi, [cm_x]
    xor     ecx, ecx
.cp:
    vmovntdqa ymm0, [rdi + rcx]
    vmovntdqa ymm1, [rdi + rcx + 32]
    vmovdqa [rsi + rcx], ymm0
    vmovdqa [rsi + rcx + 32], ymm1
    add     ecx, 64
    cmp     ecx, 8192
    jb      .cp
    ; start the workers
    mov     dword [cm_next1], 0
    mov     dword [cm_next2], 0
    mov     dword [cm_bar1], 0
    mov     dword [cm_bar2], 0
    mov     ebx, [cm_gen]
    inc     ebx
    mov     [cm_gen], ebx
    mfence
    cmp     dword [cm_waiters], 0
    je      .run
    lea     rdi, [cm_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, 0x7fffffff
    mov     eax, SYS_futex
    syscall
.run:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cm_t]
    add     [cm_prof + 0], rax
    mov     [cm_t], rcx
    xor     edi, edi
    call    cm_work
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cm_t]
    add     [cm_prof + 8], rax
    mov     [cm_t], rcx

    mov     r13d, 1
.join:
    cmp     r13d, CM_T
    jae     .sum
    mov     rax, r13
    shl     rax, 6
    lea     rcx, [cm_done]
.jw:
    cmp     [rcx + rax], ebx
    je      .jn
    pause
    jmp     .jw
.jn:
    inc     r13d
    jmp     .join
.sum:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cm_t]
    add     [cm_prof + 16], rax
    mov     [cm_t], rcx
    ; out = sum_{k < cm_nk} wts[k] * Y[k]
    mov     eax, [cm_nk]
    xor     ecx, ecx
    cmp     eax, 1
    jne     .sum2
    vbroadcastss ymm1, [cm_wts]
.sl1:
    vmulps  ymm0, ymm1, [cm_Y + rcx]
    vmovups [r12 + rcx], ymm0
    add     ecx, 32
    cmp     ecx, 8192
    jb      .sl1
    jmp     .sum_done
.sum2:
    cmp     eax, 2
    jne     .sumN
    vbroadcastss ymm1, [cm_wts]
    vbroadcastss ymm2, [cm_wts + 4]
.sl2:
    vmulps  ymm0, ymm1, [cm_Y + rcx]
    vfmadd231ps ymm0, ymm2, [cm_Y + 8192 + rcx]
    vmovups [r12 + rcx], ymm0
    add     ecx, 32
    cmp     ecx, 8192
    jb      .sl2
    jmp     .sum_done
.sumN:
    lea     r8, [cm_Y]
    lea     r9, [cm_wts]
.slN:
    vbroadcastss ymm1, [r9]
    vmulps  ymm0, ymm1, [r8 + rcx]
    mov     edx, 1
    lea     r10, [r8 + 8192]
.slNk:
    vbroadcastss ymm1, [r9 + rdx * 4]
    vfmadd231ps ymm0, ymm1, [r10 + rcx]
    add     r10, 8192
    inc     edx
    cmp     edx, eax
    jb      .slNk
    vmovups [r12 + rcx], ymm0
    add     ecx, 32
    cmp     ecx, 8192
    jb      .slN
.sum_done:
    mov     dword [r12 + 8192], 1           ; signal GPU EW_MOECOMB that m_hy is valid
    sfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cm_t]
    add     [cm_prof + 24], rax
    mov     [cm_t], rcx
    vzeroupper
    pop     r13
    pop     r12
    pop     rbx
    ret

; ------------------------------------------------------------- the work ---
; cm_work(edi = tid). Phase 1: units of 64 gate|up rows over the 8 slots,
; taken with an atomic counter; barrier; each thread computes h = silu(g) * u
; and its per-32 sums for all 8 slots; phase 2: units of 128 down rows.
cm_work:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r15d, edi                       ; tid
.p1:
    mov     eax, 1
    lock xadd [cm_next1], eax
    cmp     eax, [cm_nu]
    jae     .p1_done
    mov     ebx, eax
    shr     ebx, 4                          ; slot
    and     eax, 15                         ; part: 0..7 gate, 8..15 up
    mov     ecx, [cm_ids + rbx * 4]
    imul    r14, rcx, 512 * GU_ROW
    mov     rdx, [cm_desc]
    cmp     eax, 8
    jb      .gate
    mov     rdx, [cm_desc + 8]
.gate:
    add     r14, rdx
    mov     ecx, eax
    and     ecx, 7
    imul    ecx, ecx, 64 * GU_ROW
    add     r14, rcx                        ; first row
    mov     r12d, ebx
    shl     r12, 12
    lea     rcx, [cm_G]
    add     r12, rcx
    shl     eax, 8                          ; part * 64 floats
    add     r12, rax                        ; first output
    mov     ebp, 64
.r1:
    mov     rsi, r14
    call    iq4_row
    vmovss  [r12], xmm0
    add     r12, 4
    add     r14, GU_ROW
    dec     ebp
    jnz     .r1
    jmp     .p1
.p1_done:
    lock inc dword [cm_bar1]
.b1:
    cmp     dword [cm_bar1], CM_T
    je      .h
    pause
    jmp     .b1
.h:
    mov     ebp, r15d
.h_loop:
    cmp     ebp, [cm_nk]
    jae     .h_done
    mov     r12, rbp
    shl     r12, 12
    lea     rax, [cm_G]
    add     r12, rax                        ; G[slot] (gate at +0 -> h in-place, up at +2048)
    mov     rdi, r12
    lea     rsi, [r12 + 2048]
    mov     edx, 512
    call    silu_mul_avx2
    mov     rax, rbp
    shl     rax, 6
    lea     r14, [cm_hsum]
    add     r14, rax                        ; cm_hsum[slot]
    xor     ecx, ecx
.hs:
    mov     rax, rcx
    shl     rax, 7
    vmovaps ymm0, [r12 + rax]
    vaddps  ymm0, ymm0, [r12 + rax + 32]
    vaddps  ymm0, ymm0, [r12 + rax + 64]
    vaddps  ymm0, ymm0, [r12 + rax + 96]
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [r14 + rcx * 4], xmm0
    inc     ecx
    cmp     ecx, 16
    jb      .hs
    add     ebp, CM_T
    jmp     .h_loop
.h_done:
    lock inc dword [cm_bar2]
.b2:
    cmp     dword [cm_bar2], CM_T
    je      .p2
    pause
    jmp     .b2
.p2:
    mov     eax, 1
    lock xadd [cm_next2], eax
    cmp     eax, [cm_nu]
    jae     .p2_done
    mov     ebx, eax
    shr     ebx, 4                          ; slot
    and     eax, 15                         ; part
    mov     ecx, [cm_ids + rbx * 4]
    imul    r14, rcx, 2048 * DN_ROW
    add     r14, [cm_desc + 16]
    imul    ecx, eax, 128 * DN_ROW
    add     r14, rcx
    mov     r12d, ebx
    shl     r12, 13
    lea     rcx, [cm_Y]
    add     r12, rcx
    shl     eax, 9                          ; part * 128 floats
    add     r12, rax
    mov     r13d, ebx
    shl     r13, 12
    lea     rcx, [cm_G]
    add     r13, rcx                        ; h[slot] in-place at cm_G[slot]
    shl     ebx, 6
    lea     rcx, [cm_hsum]
    add     rbx, rcx                        ; hsum[slot]
    mov     ebp, 128
.r2:
    mov     rsi, r14
    mov     rdi, r13
    mov     r11, rbx
    call    q4k_row
    vmovss  [r12], xmm0
    add     r12, 4
    add     r14, DN_ROW
    dec     ebp
    jnz     .r2
    jmp     .p2
.p2_done:
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; --------------------------------------------------------------- row dots ---
; iq4_row(rsi = IQ4_XS row of 2048) -> xmm0 = row . cm_x
; block (136 B): f16 d, u16 scales_h, u8 scales_l[4], qs[128]; sub-block ib of 32:
; scale d * (ls - 32), ls = (scales_l nibble ib) | ((scales_h >> 2 ib) & 3) << 4,
; qs[16 ib + j]: low nibble -> element j, high nibble -> element j + 16
iq4_row:
    vxorps  ymm15, ymm15, ymm15
    vmovdqa xmm13, [iq4_lut]
    vmovdqa xmm12, [nib_mask]
    lea     rdi, [cm_x]
    mov     r8d, 8
.blk:
    movzx   eax, word [rsi]
    vmovd   xmm0, eax
    vcvtph2ps xmm11, xmm0                   ; d
    prefetcht0 [rsi + PF_DIST]
    prefetcht0 [rsi + PF_DIST + 64]
    prefetcht0 [rsi + PF_DIST + 128]
    movzx   r9d, word [rsi + 2]             ; scales_h
    mov     r10d, [rsi + 4]                 ; scales_l
%assign ib 0
%rep 8
    mov     eax, r10d
    shr     eax, 4 * ib
    and     eax, 15
    mov     edx, r9d
    shr     edx, 2 * ib
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    vcvtsi2ss xmm14, xmm14, eax
    vmulss  xmm14, xmm14, xmm11
    vbroadcastss ymm14, xmm14
    vmovdqu xmm0, [rsi + 8 + 16 * ib]
    vpsrlw  xmm1, xmm0, 4
    vpand   xmm0, xmm0, xmm12
    vpand   xmm1, xmm1, xmm12
    vpshufb xmm0, xmm13, xmm0               ; elements 0..15
    vpshufb xmm1, xmm13, xmm1               ; elements 16..31
    vpmovsxbd ymm2, xmm0
    vpsrldq xmm0, xmm0, 8
    vpmovsxbd ymm3, xmm0
    vpmovsxbd ymm4, xmm1
    vpsrldq xmm1, xmm1, 8
    vpmovsxbd ymm5, xmm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps  ymm6, ymm2, [rdi + 128 * ib]
    vfmadd231ps ymm6, ymm3, [rdi + 128 * ib + 32]
    vfmadd231ps ymm6, ymm4, [rdi + 128 * ib + 64]
    vfmadd231ps ymm6, ymm5, [rdi + 128 * ib + 96]
    vfmadd231ps ymm15, ymm6, ymm14
%assign ib ib + 1
%endrep
    add     rsi, 136
    add     rdi, 1024
    dec     r8d
    jnz     .blk
    vextractf128 xmm0, ymm15, 1
    vaddps  xmm0, xmm0, xmm15
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; q4k_row(rsi = Q4_K row of 512, rdi = h[512], r11 = per-32 sums of h)
; -> xmm0 = row . h. Block (144 B): f16 d, f16 dmin, scales[12], qs[128];
; sub-block j: d * sc_j * q - dmin * m_j, qs[32 (j/2) + l]: low nibble for even
; j, high nibble for odd j.
q4k_row:
    vxorps  ymm15, ymm15, ymm15
    vxorps  xmm10, xmm10, xmm10             ; sum of dmin * m_j * hsum_j
    vmovdqa xmm12, [nib_mask]
    mov     r8d, 2
.blk:
    movzx   eax, word [rsi]
    vmovd   xmm0, eax
    vcvtph2ps xmm11, xmm0                   ; d
    movzx   eax, word [rsi + 2]
    vmovd   xmm0, eax
    vcvtph2ps xmm9, xmm0                    ; dmin
    prefetcht0 [rsi + PF_DIST]
    prefetcht0 [rsi + PF_DIST + 64]
    prefetcht0 [rsi + PF_DIST + 128]
%assign j 0
%rep 8
  %if j < 4
    movzx   eax, byte [rsi + 4 + j]
    and     eax, 63                         ; sc
    movzx   edx, byte [rsi + 4 + j + 4]
    and     edx, 63                         ; m
  %else
    movzx   eax, byte [rsi + 4 + j + 4]
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    movzx   ecx, byte [rsi + 4 + j - 4]
    shr     ecx, 6
    shl     ecx, 4
    or      eax, ecx                        ; sc
    movzx   ecx, byte [rsi + 4 + j]
    shr     ecx, 6
    shl     ecx, 4
    or      edx, ecx                        ; m
  %endif
    vcvtsi2ss xmm14, xmm14, eax
    vmulss  xmm14, xmm14, xmm11
    vbroadcastss ymm14, xmm14               ; d * sc
    vcvtsi2ss xmm13, xmm13, edx
    vmulss  xmm13, xmm13, xmm9
    vfmadd231ss xmm10, xmm13, [r11 + 4 * j] ; dmin * m * hsum
  %assign qo 16 + 32 * (j / 2)
    vmovdqu xmm0, [rsi + qo]
    vmovdqu xmm1, [rsi + qo + 16]
  %if j % 2
    vpsrlw  xmm0, xmm0, 4
    vpsrlw  xmm1, xmm1, 4
  %endif
    vpand   xmm0, xmm0, xmm12
    vpand   xmm1, xmm1, xmm12
    vpmovzxbd ymm2, xmm0
    vpsrldq xmm0, xmm0, 8
    vpmovzxbd ymm3, xmm0
    vpmovzxbd ymm4, xmm1
    vpsrldq xmm1, xmm1, 8
    vpmovzxbd ymm5, xmm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps  ymm6, ymm2, [rdi + 128 * j]
    vfmadd231ps ymm6, ymm3, [rdi + 128 * j + 32]
    vfmadd231ps ymm6, ymm4, [rdi + 128 * j + 64]
    vfmadd231ps ymm6, ymm5, [rdi + 128 * j + 96]
    vfmadd231ps ymm15, ymm6, ymm14
%assign j j + 1
%endrep
    add     rsi, 144
    add     rdi, 1024
    add     r11, 32
    dec     r8d
    jnz     .blk
    vextractf128 xmm0, ymm15, 1
    vaddps  xmm0, xmm0, xmm15
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vsubss  xmm0, xmm0, xmm10
    ret


; ================================================================ batched ===
; cm_batch(rdi = in slots, rsi = out slots, rdx = desc, ecx = n <= PF_T)
;   in slot t (stride CB_HX): x f32[2048] | ids u32[8] at +8192 | wts f32[8] at +8448
;   out slot t (stride CB_HY): f32[2048] = sum_k wts[k] * expert_{ids[k]}(x_t)
; Each picked expert's rows are read once for all the tokens that picked it.
cm_batch:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     [cb_hy], rsi
    mov     [cb_n], ecx
    mov     r13d, ecx
    mov     rax, [rdx]
    mov     [cm_desc], rax
    mov     rax, [rdx + 8]
    mov     [cm_desc + 8], rax
    mov     rax, [rdx + 16]
    mov     [cm_desc + 16], rax
    ; x, ids, wts of every token into cached memory
    xor     r14d, r14d
.cpt:
    cmp     r14d, r13d
    jae     .cpd
    mov     rsi, r14
    shl     rsi, 14                         ; * CB_HX
    add     rsi, r12
    lea     rdi, [cb_xtmp]
    xor     ecx, ecx
.cpx:
    vmovntdqa ymm0, [rsi + rcx]
    vmovntdqa ymm1, [rsi + rcx + 32]
    vmovdqa [rdi + rcx], ymm0
    vmovdqa [rdi + rcx + 32], ymm1
    add     ecx, 64
    cmp     ecx, 8192
    jb      .cpx
    vmovntdqa ymm0, [rsi + 8192]
    vmovntdqa ymm1, [rsi + 8448]
    mov     rax, r14
    shl     rax, 5
    lea     rcx, [cb_ids]
    vmovdqu [rcx + rax], ymm0
    lea     rcx, [cb_w]
    vmovdqu [rcx + rax], ymm1
    lea     rdi, [cb_xtmp]
    mov     rsi, r14
    shl     rsi, 11
    lea     rax, [cb_xq]
    add     rsi, rax
    mov     rdx, r14
    shl     rdx, 5
    lea     rax, [cb_xd]
    add     rdx, rax
    xor     ecx, ecx
    mov     r8d, 2048
    call    q8k_quant
    inc     r14d
    jmp     .cpt
.cpd:
    ; counting sort of the pairs by expert
    lea     rdi, [cb_cnt]
    xor     eax, eax
    mov     ecx, Q_NE_CB
    rep stosd
    lea     r8, [cb_ids]
    lea     r9, [cb_cnt]
    mov     r10d, r13d
    shl     r10d, 3                         ; pairs
    xor     ecx, ecx
.cnt:
    cmp     ecx, r10d
    jae     .cntd
    mov     eax, [r8 + rcx * 4]
    and     eax, Q_NE_CB - 1
    mov     [r8 + rcx * 4], eax
    inc     dword [r9 + rax * 4]
    inc     ecx
    jmp     .cnt
.cntd:
    ; used experts, their offsets; cb_cnt becomes the running fill offset
    xor     ecx, ecx                        ; expert
    xor     edx, edx                        ; offset
    xor     r11d, r11d                      ; used count
    lea     rsi, [cb_ue]
    lea     rdi, [cb_uoff]
    lea     rbx, [cb_ucnt]
.ue:
    mov     eax, [r9 + rcx * 4]
    mov     [r9 + rcx * 4], edx
    test    eax, eax
    jz      .uen
    mov     [rsi + r11 * 4], ecx
    mov     [rdi + r11 * 4], edx
    mov     [rbx + r11 * 4], eax
    add     edx, eax
    inc     r11d
.uen:
    inc     ecx
    cmp     ecx, Q_NE_CB
    jb      .ue
    mov     [cb_nue], r11d
%ifdef CBPROF
    add     [cb_prof + 32], r11
    inc     qword [cb_prof + 40]
%endif
    lea     rsi, [cb_q]
    lea     rdi, [cb_qof]
    xor     ecx, ecx
.fill:
    cmp     ecx, r10d
    jae     .filld
    mov     eax, [r8 + rcx * 4]
    mov     edx, [r9 + rax * 4]
    inc     dword [r9 + rax * 4]
    mov     [rsi + rdx * 4], ecx
    mov     [rdi + rcx * 4], edx
    inc     ecx
    jmp     .fill
.filld:
    lea     rdi, [cb_next]
    xor     eax, eax
    mov     ecx, 16 * 7
    rep stosd
    mov     dword [cm_job], 1
    mov     ebx, [cm_gen]
    inc     ebx
    mov     [cm_gen], ebx
    mfence
    cmp     dword [cm_waiters], 0
    je      .run
    lea     rdi, [cm_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, 0x7fffffff
    mov     eax, SYS_futex
    syscall
.run:
    xor     edi, edi
    call    cb_work
    mov     r13d, 1
.join:
    cmp     r13d, CM_T
    jae     .joined
    mov     rax, r13
    shl     rax, 6
    lea     rcx, [cm_done]
.jw:
    cmp     [rcx + rax], ebx
    je      .jn
    pause
    jmp     .jw
.jn:
    inc     r13d
    jmp     .join
.joined:
    mov     dword [cm_job], 0
    sfence
    vzeroupper
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cm_run_parallel(rdi = void fn(edi = tid)): run fn on all CM_T threads and join
cm_run_parallel:
    push    rbx
    push    r12
    push    r13
    mov     [cm_pfn], rdi
    mov     dword [cm_job], 2
    mov     ebx, [cm_gen]
    inc     ebx
    mov     [cm_gen], ebx
    mfence
    cmp     dword [cm_waiters], 0
    je      .run
    lea     rdi, [cm_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, 0x7fffffff
    mov     eax, SYS_futex
    syscall
.run:
    xor     edi, edi
    call    [cm_pfn]
    mov     r13d, 1
.join:
    cmp     r13d, CM_T
    jae     .done
    mov     rax, r13
    shl     rax, 6
    lea     rcx, [cm_done]
.jw:
    cmp     [rcx + rax], ebx
    je      .jn
    pause
    jmp     .jw
.jn:
    inc     r13d
    jmp     .join
.done:
    mov     dword [cm_job], 0
    sfence
    vzeroupper
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_sync(rdi = barrier counter): wait for all CM_T threads
cb_sync:
    lock inc dword [rdi]
.w:
    cmp     dword [rdi], CM_T
    je      .r
    pause
    jmp     .w
.r:
    ret


cb_work:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120
    mov     [rsp + 112], edi                ; tid
%ifdef CBPROF
    test    edi, edi
    jnz     .nopt
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [cb_t], rax
.nopt:
%endif
    ; ---- phase 1: gate | up rows, 64 per unit, for all tokens of the expert
.p1:
    mov     eax, 1
    lock xadd [cb_next], eax
    mov     ecx, [cb_nue]
    shl     ecx, 4
    cmp     eax, ecx
    jae     .p1d
    mov     ebx, eax
    shr     ebx, 4                          ; used expert index
    and     eax, 15                         ; part
    lea     rcx, [cb_ue]
    mov     ecx, [rcx + rbx * 4]
    imul    r14, rcx, 512 * GU_ROW
    mov     rdx, [cm_desc]
    cmp     eax, 8
    jb      .g1
    mov     rdx, [cm_desc + 8]
.g1:
    add     r14, rdx
    mov     ecx, eax
    and     ecx, 7
    imul    edx, ecx, 64 * GU_ROW
    add     r14, rdx                        ; first row
    shl     ecx, 6                          ; column of the first row
    cmp     eax, 8
    jb      .g2
    add     ecx, 512
.g2:
    mov     [rsp + 0], ecx                  ; column
    lea     rcx, [cb_uoff]
    mov     ecx, [rcx + rbx * 4]
    mov     [rsp + 4], ecx                  ; q0
    lea     rcx, [cb_ucnt]
    mov     ecx, [rcx + rbx * 4]
    mov     [rsp + 8], ecx                  ; nq
    mov     dword [rsp + 12], 0             ; row
.r1:
    xor     r13d, r13d                      ; group start
.g1l:
    mov     ebp, [rsp + 8]
    sub     ebp, r13d                       ; left in this expert
    cmp     ebp, 4
    jbe     .g1n
    mov     ebp, 4
.g1n:
    mov     r12d, [rsp + 4]
    add     r12d, r13d                      ; first sorted pair of the group
    ; xq and xd of the 4 lanes' tokens (repeat the last valid one)
    xor     ecx, ecx
    mov     r8, r12
.xp:
    lea     rax, [cb_q]
    mov     eax, [rax + r8 * 4]
    shr     eax, 3                          ; token
    mov     rdx, rax
    shl     rdx, 11
    lea     r9, [cb_xq]
    add     rdx, r9
    mov     [rsp + 16 + rcx * 8], rdx
    shl     rax, 5
    lea     r9, [cb_xd]
    add     rax, r9
    mov     [rsp + 48 + rcx * 8], rax
    inc     ecx
    lea     eax, [rcx + 1]
    cmp     eax, ebp
    ja      .xpk
    inc     r8
.xpk:
    cmp     ecx, 4
    jb      .xp
    lea     r9, [rsp + 16]
    mov     rsi, r14
    lea     rax, [iq4_tab]
    call    [rax + rbp * 8 - 8]             ; the variant for the group's tokens
    ; G[q][column + row] for the valid lanes
    mov     eax, [rsp + 0]
    add     eax, [rsp + 12]
    shl     eax, 2
    mov     rcx, r12
    shl     rcx, 12
    lea     rdx, [cb_G]
    add     rcx, rdx
    add     rcx, rax
    vmovss  [rcx], xmm0
    cmp     ebp, 2
    jb      .s1d
    vmovss  [rcx + 4096], xmm1
    cmp     ebp, 3
    jb      .s1d
    vmovss  [rcx + 8192], xmm2
    cmp     ebp, 4
    jb      .s1d
    vmovss  [rcx + 12288], xmm3
.s1d:
    add     r13d, 4
    cmp     r13d, [rsp + 8]
    jb      .g1l
    add     r14, GU_ROW
    inc     dword [rsp + 12]
    cmp     dword [rsp + 12], 64
    jb      .r1
    jmp     .p1
.p1d:
    lea     rdi, [cb_bar]
    call    cb_sync
%ifdef CBPROF
    cmp     dword [rsp + 112], 0
    jne     .np0
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cb_t]
    add     [cb_prof + 0], rax
    mov     [cb_t], rcx
.np0:
%endif
    ; ---- phase h: h = silu(gate) * up and its per-32 sums, per pair
.ph:
    mov     eax, 1
    lock xadd [cb_next + 64], eax
    mov     ecx, [cb_n]
    shl     ecx, 3
    cmp     eax, ecx
    jae     .phd
    mov     r12d, eax
    mov     r13, r12
    shl     r13, 11
    lea     rax, [cb_H]
    add     r13, rax                        ; H[q]
    mov     r14, r12
    shl     r14, 12
    lea     rax, [cb_G]
    add     r14, rax                        ; G[q]
    xor     ecx, ecx
.hc:
    vmovaps ymm0, [r14 + rcx]
    vmovaps [r13 + rcx], ymm0
    add     ecx, 32
    cmp     ecx, 2048
    jb      .hc
    mov     rdi, r13
    lea     rsi, [r14 + 2048]
    mov     edx, 512
    call    silu_mul_avx2
    mov     rdi, r13                        ; h -> int8 | scale per 256 | sums per 32
    mov     rsi, r12
    shl     rsi, 9
    lea     rax, [cb_hq]
    add     rsi, rax
    mov     rdx, r12
    shl     rdx, 3
    lea     rax, [cb_hd]
    add     rdx, rax
    mov     rcx, r12
    shl     rcx, 5
    lea     rax, [cb_hbs]
    add     rcx, rax
    mov     r8d, 512
    call    q8k_quant
    jmp     .ph
.phd:
    lea     rdi, [cb_bar + 64]
    call    cb_sync
%ifdef CBPROF
    cmp     dword [rsp + 112], 0
    jne     .np1
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cb_t]
    add     [cb_prof + 8], rax
    mov     [cb_t], rcx
.np1:
%endif
    ; ---- phase 2: down rows, 128 per unit
.p2:
    mov     eax, 1
    lock xadd [cb_next + 128], eax
    mov     ecx, [cb_nue]
    shl     ecx, 4
    cmp     eax, ecx
    jae     .p2d
    mov     ebx, eax
    shr     ebx, 4
    and     eax, 15
    lea     rcx, [cb_ue]
    mov     ecx, [rcx + rbx * 4]
    imul    r14, rcx, 2048 * DN_ROW
    add     r14, [cm_desc + 16]
    imul    ecx, eax, 128 * DN_ROW
    add     r14, rcx
    shl     eax, 7
    mov     [rsp + 0], eax                  ; first output row
    lea     rcx, [cb_uoff]
    mov     ecx, [rcx + rbx * 4]
    mov     [rsp + 4], ecx
    lea     rcx, [cb_ucnt]
    mov     ecx, [rcx + rbx * 4]
    mov     [rsp + 8], ecx
    mov     dword [rsp + 12], 0
.r2:
    xor     r13d, r13d
.g2l:
    mov     ebp, [rsp + 8]
    sub     ebp, r13d
    cmp     ebp, 4
    jbe     .g2n
    mov     ebp, 4
.g2n:
    mov     r12d, [rsp + 4]
    add     r12d, r13d
    ; hq, hd and hsum pointers of the 4 lanes (repeat the last valid one)
    xor     ecx, ecx
    mov     r8, r12
.hp:
    mov     rax, r8
    shl     rax, 9
    lea     rdx, [cb_hq]
    add     rax, rdx
    mov     [rsp + 16 + rcx * 8], rax
    mov     rax, r8
    shl     rax, 3
    lea     rdx, [cb_hd]
    add     rax, rdx
    mov     [rsp + 48 + rcx * 8], rax
    mov     rax, r8
    shl     rax, 5
    lea     rdx, [cb_hbs]
    add     rax, rdx
    mov     [rsp + 80 + rcx * 8], rax
    inc     ecx
    lea     eax, [rcx + 1]
    cmp     eax, ebp
    ja      .hpk
    inc     r8
.hpk:
    cmp     ecx, 4
    jb      .hp
    lea     r9, [rsp + 16]
    mov     rsi, r14
    lea     rax, [q4k_tab]
    call    [rax + rbp * 8 - 8]
    mov     eax, [rsp + 0]
    add     eax, [rsp + 12]
    shl     eax, 2
    mov     rcx, r12
    shl     rcx, 13
    lea     rdx, [cb_Y]
    add     rcx, rdx
    add     rcx, rax
    vmovss  [rcx], xmm0
    cmp     ebp, 2
    jb      .s2d
    vmovss  [rcx + 8192], xmm1
    cmp     ebp, 3
    jb      .s2d
    vmovss  [rcx + 16384], xmm2
    cmp     ebp, 4
    jb      .s2d
    vmovss  [rcx + 24576], xmm3
.s2d:
    add     r13d, 4
    cmp     r13d, [rsp + 8]
    jb      .g2l
    add     r14, DN_ROW
    inc     dword [rsp + 12]
    cmp     dword [rsp + 12], 128
    jb      .r2
    jmp     .p2
.p2d:
    lea     rdi, [cb_bar + 128]
    call    cb_sync
%ifdef CBPROF
    cmp     dword [rsp + 112], 0
    jne     .np2
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cb_t]
    add     [cb_prof + 16], rax
    mov     [cb_t], rcx
.np2:
%endif
    ; ---- phase 4: out_t = sum_k wts * Y[q(t, k)]
.p4:
    mov     eax, 1
    lock xadd [cb_next + 192], eax
    cmp     eax, [cb_n]
    jae     .p4d
    mov     r12d, eax
    mov     rdi, r12
    shl     rdi, 13
    add     rdi, [cb_hy]
    mov     rax, r12
    shl     rax, 5
    lea     r8, [cb_qof]
    add     r8, rax
    lea     r9, [cb_w]
    add     r9, rax
    xor     ecx, ecx
.sl:
    vxorps  ymm0, ymm0, ymm0
%assign k 0
%rep 8
    mov     eax, [r8 + 4 * k]
    shl     rax, 13
    lea     rdx, [cb_Y]
    add     rax, rdx
    vbroadcastss ymm1, [r9 + 4 * k]
    vfmadd231ps ymm0, ymm1, [rax + rcx]
%assign k k + 1
%endrep
    vmovups [rdi + rcx], ymm0
    add     ecx, 32
    cmp     ecx, 8192
    jb      .sl
    jmp     .p4
.p4d:
%ifdef CBPROF
    cmp     dword [rsp + 112], 0
    jne     .np3
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cb_t]
    add     [cb_prof + 24], rax
    mov     [cb_t], rcx
.np3:
%endif
    vzeroupper
    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; iq4_row4(rsi = IQ4_XS row of 2048, rdi / rdx / rcx / rax = x of 4 tokens)
; -> xmm0..xmm3 = row . x_j
iq4_row4:
    push    r12
    sub     rsp, 48
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    vxorps  ymm8, ymm8, ymm8
    vxorps  ymm9, ymm9, ymm9
    vmovdqa xmm13, [iq4_lut]
    vmovdqa xmm12, [nib_mask]
    mov     r8d, 8
.blk:
    prefetcht0 [rsi + PF_DIST]
    prefetcht0 [rsi + PF_DIST + 64]
    prefetcht0 [rsi + PF_DIST + 128]
    movzx   r9d, word [rsi + 2]             ; scales_h
    mov     r10d, [rsi + 4]                 ; scales_l
%assign ib 0
%rep 8
    mov     r11d, r10d
    shr     r11d, 4 * ib
    and     r11d, 15
    mov     r12d, r9d
    shr     r12d, 2 * ib
    and     r12d, 3
    shl     r12d, 4
    or      r11d, r12d
    sub     r11d, 32
    mov     [rsp + 4 * ib], r11d
%assign ib ib + 1
%endrep
    movzx   r11d, word [rsi]
    vmovd   xmm0, r11d
    vcvtph2ps xmm0, xmm0
    vbroadcastss ymm0, xmm0
    vcvtdq2ps ymm10, [rsp]
    vmulps  ymm10, ymm10, ymm0
    vmovups [rsp], ymm10
%assign ib 0
%rep 8
    vbroadcastss ymm14, [rsp + 4 * ib]
    vmovdqu xmm0, [rsi + 8 + 16 * ib]
    vpsrlw  xmm1, xmm0, 4
    vpand   xmm0, xmm0, xmm12
    vpand   xmm1, xmm1, xmm12
    vpshufb xmm0, xmm13, xmm0
    vpshufb xmm1, xmm13, xmm1
    vpmovsxbd ymm2, xmm0
    vpsrldq xmm0, xmm0, 8
    vpmovsxbd ymm3, xmm0
    vpmovsxbd ymm4, xmm1
    vpsrldq xmm1, xmm1, 8
    vpmovsxbd ymm5, xmm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps  ymm2, ymm2, ymm14
    vmulps  ymm3, ymm3, ymm14
    vmulps  ymm4, ymm4, ymm14
    vmulps  ymm5, ymm5, ymm14
%assign o 128 * ib
    vfmadd231ps ymm6, ymm2, [rdi + o]
    vfmadd231ps ymm6, ymm3, [rdi + o + 32]
    vfmadd231ps ymm6, ymm4, [rdi + o + 64]
    vfmadd231ps ymm6, ymm5, [rdi + o + 96]
    vfmadd231ps ymm7, ymm2, [rdx + o]
    vfmadd231ps ymm7, ymm3, [rdx + o + 32]
    vfmadd231ps ymm7, ymm4, [rdx + o + 64]
    vfmadd231ps ymm7, ymm5, [rdx + o + 96]
    vfmadd231ps ymm8, ymm2, [rcx + o]
    vfmadd231ps ymm8, ymm3, [rcx + o + 32]
    vfmadd231ps ymm8, ymm4, [rcx + o + 64]
    vfmadd231ps ymm8, ymm5, [rcx + o + 96]
    vfmadd231ps ymm9, ymm2, [rax + o]
    vfmadd231ps ymm9, ymm3, [rax + o + 32]
    vfmadd231ps ymm9, ymm4, [rax + o + 64]
    vfmadd231ps ymm9, ymm5, [rax + o + 96]
%assign ib ib + 1
%endrep
    add     rsi, 136
    add     rdi, 1024
    add     rdx, 1024
    add     rcx, 1024
    add     rax, 1024
    dec     r8d
    jnz     .blk
    add     rsp, 48
    pop     r12
    jmp     cb_red4

; q8k_quant(rdi = f32 src, rsi = int8 dst, rdx = f32 scale per 256 dst,
; rcx = int16 sum per 32 dst or 0, r8d = n, a multiple of 256)
q8k_quant:
    vbroadcastss ymm5, [abs_mask]
    vmovdqu ymm6, [pack_perm]
.blk:
    vxorps  ymm0, ymm0, ymm0
    vandps  ymm1, ymm5, [rdi + 0]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 32]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 64]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 96]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 128]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 160]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 192]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 224]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 256]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 288]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 320]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 352]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 384]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 416]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 448]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 480]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 512]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 544]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 576]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 608]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 640]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 672]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 704]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 736]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 768]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 800]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 832]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 864]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 896]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 928]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 960]
    vmaxps  ymm0, ymm0, ymm1
    vandps  ymm1, ymm5, [rdi + 992]
    vmaxps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vmaxps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4e
    vmaxps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xb1
    vmaxps  xmm0, xmm0, xmm1
    vmaxss  xmm0, xmm0, [f_tiny]
    vdivss  xmm1, xmm0, [f_127]
    vmovss  [rdx], xmm1                     ; d = amax / 127
    vmovss  xmm1, [f_127]
    vdivss  xmm1, xmm1, xmm0
    vbroadcastss ymm7, xmm1                 ; 1 / d
    vmulps  ymm1, ymm7, [rdi + 0]
    vmulps  ymm2, ymm7, [rdi + 32]
    vmulps  ymm3, ymm7, [rdi + 64]
    vmulps  ymm4, ymm7, [rdi + 96]
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vcvtps2dq ymm4, ymm4
    test    rcx, rcx
    jz      .ns0
    vpaddd  ymm8, ymm1, ymm2
    vpaddd  ymm9, ymm3, ymm4
    vpaddd  ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd  xmm8, xmm8, xmm9
    vphaddd xmm8, xmm8, xmm8
    vphaddd xmm8, xmm8, xmm8
    vmovd   eax, xmm8
    mov     [rcx + 0], ax
.ns0:
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpermd  ymm1, ymm6, ymm1
    vmovdqu [rsi + 0], ymm1
    vmulps  ymm1, ymm7, [rdi + 128]
    vmulps  ymm2, ymm7, [rdi + 160]
    vmulps  ymm3, ymm7, [rdi + 192]
    vmulps  ymm4, ymm7, [rdi + 224]
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vcvtps2dq ymm4, ymm4
    test    rcx, rcx
    jz      .ns1
    vpaddd  ymm8, ymm1, ymm2
    vpaddd  ymm9, ymm3, ymm4
    vpaddd  ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd  xmm8, xmm8, xmm9
    vphaddd xmm8, xmm8, xmm8
    vphaddd xmm8, xmm8, xmm8
    vmovd   eax, xmm8
    mov     [rcx + 2], ax
.ns1:
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpermd  ymm1, ymm6, ymm1
    vmovdqu [rsi + 32], ymm1
    vmulps  ymm1, ymm7, [rdi + 256]
    vmulps  ymm2, ymm7, [rdi + 288]
    vmulps  ymm3, ymm7, [rdi + 320]
    vmulps  ymm4, ymm7, [rdi + 352]
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vcvtps2dq ymm4, ymm4
    test    rcx, rcx
    jz      .ns2
    vpaddd  ymm8, ymm1, ymm2
    vpaddd  ymm9, ymm3, ymm4
    vpaddd  ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd  xmm8, xmm8, xmm9
    vphaddd xmm8, xmm8, xmm8
    vphaddd xmm8, xmm8, xmm8
    vmovd   eax, xmm8
    mov     [rcx + 4], ax
.ns2:
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpermd  ymm1, ymm6, ymm1
    vmovdqu [rsi + 64], ymm1
    vmulps  ymm1, ymm7, [rdi + 384]
    vmulps  ymm2, ymm7, [rdi + 416]
    vmulps  ymm3, ymm7, [rdi + 448]
    vmulps  ymm4, ymm7, [rdi + 480]
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vcvtps2dq ymm4, ymm4
    test    rcx, rcx
    jz      .ns3
    vpaddd  ymm8, ymm1, ymm2
    vpaddd  ymm9, ymm3, ymm4
    vpaddd  ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd  xmm8, xmm8, xmm9
    vphaddd xmm8, xmm8, xmm8
    vphaddd xmm8, xmm8, xmm8
    vmovd   eax, xmm8
    mov     [rcx + 6], ax
.ns3:
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpermd  ymm1, ymm6, ymm1
    vmovdqu [rsi + 96], ymm1
    vmulps  ymm1, ymm7, [rdi + 512]
    vmulps  ymm2, ymm7, [rdi + 544]
    vmulps  ymm3, ymm7, [rdi + 576]
    vmulps  ymm4, ymm7, [rdi + 608]
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vcvtps2dq ymm4, ymm4
    test    rcx, rcx
    jz      .ns4
    vpaddd  ymm8, ymm1, ymm2
    vpaddd  ymm9, ymm3, ymm4
    vpaddd  ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd  xmm8, xmm8, xmm9
    vphaddd xmm8, xmm8, xmm8
    vphaddd xmm8, xmm8, xmm8
    vmovd   eax, xmm8
    mov     [rcx + 8], ax
.ns4:
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpermd  ymm1, ymm6, ymm1
    vmovdqu [rsi + 128], ymm1
    vmulps  ymm1, ymm7, [rdi + 640]
    vmulps  ymm2, ymm7, [rdi + 672]
    vmulps  ymm3, ymm7, [rdi + 704]
    vmulps  ymm4, ymm7, [rdi + 736]
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vcvtps2dq ymm4, ymm4
    test    rcx, rcx
    jz      .ns5
    vpaddd  ymm8, ymm1, ymm2
    vpaddd  ymm9, ymm3, ymm4
    vpaddd  ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd  xmm8, xmm8, xmm9
    vphaddd xmm8, xmm8, xmm8
    vphaddd xmm8, xmm8, xmm8
    vmovd   eax, xmm8
    mov     [rcx + 10], ax
.ns5:
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpermd  ymm1, ymm6, ymm1
    vmovdqu [rsi + 160], ymm1
    vmulps  ymm1, ymm7, [rdi + 768]
    vmulps  ymm2, ymm7, [rdi + 800]
    vmulps  ymm3, ymm7, [rdi + 832]
    vmulps  ymm4, ymm7, [rdi + 864]
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vcvtps2dq ymm4, ymm4
    test    rcx, rcx
    jz      .ns6
    vpaddd  ymm8, ymm1, ymm2
    vpaddd  ymm9, ymm3, ymm4
    vpaddd  ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd  xmm8, xmm8, xmm9
    vphaddd xmm8, xmm8, xmm8
    vphaddd xmm8, xmm8, xmm8
    vmovd   eax, xmm8
    mov     [rcx + 12], ax
.ns6:
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpermd  ymm1, ymm6, ymm1
    vmovdqu [rsi + 192], ymm1
    vmulps  ymm1, ymm7, [rdi + 896]
    vmulps  ymm2, ymm7, [rdi + 928]
    vmulps  ymm3, ymm7, [rdi + 960]
    vmulps  ymm4, ymm7, [rdi + 992]
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vcvtps2dq ymm4, ymm4
    test    rcx, rcx
    jz      .ns7
    vpaddd  ymm8, ymm1, ymm2
    vpaddd  ymm9, ymm3, ymm4
    vpaddd  ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd  xmm8, xmm8, xmm9
    vphaddd xmm8, xmm8, xmm8
    vphaddd xmm8, xmm8, xmm8
    vmovd   eax, xmm8
    mov     [rcx + 14], ax
.ns7:
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpermd  ymm1, ymm6, ymm1
    vmovdqu [rsi + 224], ymm1
    add     rdi, 1024
    add     rsi, 256
    add     rdx, 4
    test    rcx, rcx
    jz      .nc
    add     rcx, 16
.nc:
    sub     r8d, 256
    jnz     .blk
    ret

%include "cpu_q8_kernels.inc"

; cb_red4: xmm0..xmm3 = horizontal sums of ymm6..ymm9
cb_red4:
    vextractf128 xmm10, ymm6, 1
    vaddps  xmm0, xmm6, xmm10
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vextractf128 xmm10, ymm7, 1
    vaddps  xmm1, xmm7, xmm10
    vhaddps xmm1, xmm1, xmm1
    vhaddps xmm1, xmm1, xmm1
    vextractf128 xmm10, ymm8, 1
    vaddps  xmm2, xmm8, xmm10
    vhaddps xmm2, xmm2, xmm2
    vhaddps xmm2, xmm2, xmm2
    vextractf128 xmm10, ymm9, 1
    vaddps  xmm3, xmm9, xmm10
    vhaddps xmm3, xmm3, xmm3
    vhaddps xmm3, xmm3, xmm3
    ret

; q4k_row4(rsi = Q4_K row of 512, rdi / rdx / rcx / rax = h of 4 tokens,
; r9 = their 4 per-32 sums pointers) -> xmm0..xmm3 = row . h_j. The min term
; (dmin * m_j * hsum_j) is folded into the vector sums.
q4k_row4:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    mov     r12, [r9]
    mov     r13, [r9 + 8]
    mov     r14, [r9 + 16]
    mov     r15, [r9 + 24]
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    vxorps  ymm8, ymm8, ymm8
    vxorps  ymm9, ymm9, ymm9
    vmovdqa xmm12, [nib_mask]
    mov     r8d, 2
.blk:
    prefetcht0 [rsi + PF_DIST]
    prefetcht0 [rsi + PF_DIST + 64]
    prefetcht0 [rsi + PF_DIST + 128]
%assign j 0
%rep 8
  %if j < 4
    movzx   r10d, byte [rsi + 4 + j]
    and     r10d, 63                        ; sc
    movzx   r11d, byte [rsi + 4 + j + 4]
    and     r11d, 63                        ; m
  %else
    movzx   r10d, byte [rsi + 4 + j + 4]
    mov     r11d, r10d
    and     r10d, 15
    shr     r11d, 4
    movzx   ebx, byte [rsi + 4 + j - 4]
    shr     ebx, 6
    shl     ebx, 4
    or      r10d, ebx                       ; sc
    movzx   ebx, byte [rsi + 4 + j]
    shr     ebx, 6
    shl     ebx, 4
    or      r11d, ebx                       ; m
  %endif
    mov     [rsp + 4 * j], r10d
    mov     [rsp + 32 + 4 * j], r11d
%assign j j + 1
%endrep
    movzx   r10d, word [rsi]
    vmovd   xmm0, r10d
    vcvtph2ps xmm0, xmm0
    vbroadcastss ymm0, xmm0                 ; d
    movzx   r10d, word [rsi + 2]
    vmovd   xmm1, r10d
    vcvtph2ps xmm1, xmm1
    vbroadcastss ymm1, xmm1                 ; dmin
    vcvtdq2ps ymm10, [rsp]
    vmulps  ymm10, ymm10, ymm0
    vmovups [rsp], ymm10                    ; d * sc_j
    vcvtdq2ps ymm11, [rsp + 32]
    vmulps  ymm11, ymm11, ymm1              ; dmin * m_j
    vfnmadd231ps ymm6, ymm11, [r12]
    vfnmadd231ps ymm7, ymm11, [r13]
    vfnmadd231ps ymm8, ymm11, [r14]
    vfnmadd231ps ymm9, ymm11, [r15]
%assign j 0
%rep 8
    vbroadcastss ymm14, [rsp + 4 * j]
  %assign qo 16 + 32 * (j / 2)
    vmovdqu xmm0, [rsi + qo]
    vmovdqu xmm1, [rsi + qo + 16]
  %if j % 2
    vpsrlw  xmm0, xmm0, 4
    vpsrlw  xmm1, xmm1, 4
  %endif
    vpand   xmm0, xmm0, xmm12
    vpand   xmm1, xmm1, xmm12
    vpmovzxbd ymm2, xmm0
    vpsrldq xmm0, xmm0, 8
    vpmovzxbd ymm3, xmm0
    vpmovzxbd ymm4, xmm1
    vpsrldq xmm1, xmm1, 8
    vpmovzxbd ymm5, xmm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps  ymm2, ymm2, ymm14
    vmulps  ymm3, ymm3, ymm14
    vmulps  ymm4, ymm4, ymm14
    vmulps  ymm5, ymm5, ymm14
  %assign o 128 * j
    vfmadd231ps ymm6, ymm2, [rdi + o]
    vfmadd231ps ymm6, ymm3, [rdi + o + 32]
    vfmadd231ps ymm6, ymm4, [rdi + o + 64]
    vfmadd231ps ymm6, ymm5, [rdi + o + 96]
    vfmadd231ps ymm7, ymm2, [rdx + o]
    vfmadd231ps ymm7, ymm3, [rdx + o + 32]
    vfmadd231ps ymm7, ymm4, [rdx + o + 64]
    vfmadd231ps ymm7, ymm5, [rdx + o + 96]
    vfmadd231ps ymm8, ymm2, [rcx + o]
    vfmadd231ps ymm8, ymm3, [rcx + o + 32]
    vfmadd231ps ymm8, ymm4, [rcx + o + 64]
    vfmadd231ps ymm8, ymm5, [rcx + o + 96]
    vfmadd231ps ymm9, ymm2, [rax + o]
    vfmadd231ps ymm9, ymm3, [rax + o + 32]
    vfmadd231ps ymm9, ymm4, [rax + o + 64]
    vfmadd231ps ymm9, ymm5, [rax + o + 96]
%assign j j + 1
%endrep
    add     rsi, 144
    add     rdi, 1024
    add     rdx, 1024
    add     rcx, 1024
    add     rax, 1024
    add     r12, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    dec     r8d
    jnz     .blk
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    jmp     cb_red4
