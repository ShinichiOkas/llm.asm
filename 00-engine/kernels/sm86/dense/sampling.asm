bits 64
default rel
%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"      ; x86-64 baseline build: VEX scalar forms -> SSE2
%endif

extern sys_mmap_anon, exp_f64
global sample_temp, sample_k, sample_p, sample_penalty, sample_seed
global sample_scores, sample_masks, sample_init, sample_next
global sample_remember, sample_clear, sample_rng_next

section .data
sample_seed:    dq 42
sample_k:       dq 40
sample_temp:    dd 0.0
sample_p:       dd 0.9
sample_penalty: dd 1.0

section .rodata
unit53:         dq 1.11022302462515654042e-16
min_exp:        dq -700.0

section .bss
alignb 8
sample_scores:  resq 1
sample_masks:   resq 1
vocab:          resq 1
capacity:       resq 1
heap:           resq 1
weights:        resq 1
seen:           resq 1
rng:            resq 4
history:        resd 64
history_count:  resd 1
history_head:   resd 1

section .text
; rdi = vocabulary size. One allocation for the heap, CDF and repeat markers.
sample_init:
    mov     [vocab], rdi
    mov     rdx, [sample_k]
    test    rdx, rdx
    cmovz   rdx, rdi
    cmp     rdx, rdi
    cmova   rdx, rdi
    mov     [capacity], rdx
    shl     rdx, 4
    add     rdi, rdx
    call    sys_mmap_anon
    test    rax, rax
    js      .done
    mov     [heap], rax
    mov     rcx, [capacity]
    lea     rax, [rax + rcx*8]
    mov     [weights], rax
    lea     rax, [rax + rcx*8]
    mov     [seen], rax
    ; SplitMix64 expands any 64-bit seed to the four-word xoshiro state.
    mov     r8, [sample_seed]
    mov     r9, 0x9e3779b97f4a7c15
    mov     r10, 0xbf58476d1ce4e5b9
    mov     r11, 0x94d049bb133111eb
    lea     rdi, [rng]
    mov     ecx, 4
.seed_word:
    add     r8, r9
    mov     rax, r8
    shr     rax, 30
    xor     rax, r8
    imul    rax, r10
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    imul    rax, r11
    mov     rdx, rax
    shr     rdx, 31
    xor     rax, rdx
    stosq
    dec     ecx
    jnz     .seed_word
    xor     eax, eax
.done:
    ret

sample_rng_next:
    mov     rcx, [rng + 8]
    lea     rax, [rcx + rcx*4]
    rol     rax, 7
    lea     rax, [rax + rax*8]
    mov     rdx, rcx
    shl     rdx, 17
    mov     r8, [rng]
    mov     r9, [rng + 16]
    mov     r10, [rng + 24]
    xor     r9, r8
    xor     r10, rcx
    xor     rcx, r9
    xor     r8, r10
    xor     r9, rdx
    rol     r10, 45
    mov     [rng], r8
    mov     [rng + 8], rcx
    mov     [rng + 16], r9
    mov     [rng + 24], r10
    ret

sample_clear:
    mov     dword [history_count], 0
    mov     dword [history_head], 0
    ret

sample_remember:
    mov     eax, [history_head]
    lea     rcx, [history]
    mov     [rcx + rax*4], edi
    inc     eax
    and     eax, 63
    mov     [history_head], eax
    cmp     dword [history_count], 64
    jae     .done
    inc     dword [history_count]
.done:
    ret

; Adjust each distinct ID in the last 64 prompt and generated positions once.
apply_penalty:
    mov     rdi, [sample_scores]
    mov     rsi, [seen]
    lea     r9, [history]
    mov     ecx, [history_count]
    vmovss  xmm1, [sample_penalty]
    vxorps  xmm2, xmm2, xmm2
.loop:
    test    ecx, ecx
    jz      .clear
    dec     ecx
    mov     eax, [r9 + rcx*4]
    cmp     byte [rsi + rax], 0
    jne     .loop
    mov     byte [rsi + rax], 1
    vmovss  xmm0, [rdi + rax*4]
    vucomiss xmm0, xmm2
    jb      .negative
    vdivss  xmm0, xmm0, xmm1
    jmp     .store
.negative:
    vmulss  xmm0, xmm0, xmm1
.store:
    vmovss  [rdi + rax*4], xmm0
    jmp     .loop
.clear:
    mov     ecx, [history_count]
.reset:
    test    ecx, ecx
    jz      .done
    dec     ecx
    mov     eax, [r9 + rcx*4]
    mov     byte [rsi + rax], 0
    jmp     .reset
.done:
    ret

; rax = replacement, rcx = hole, r13 = heap size, r12 = heap base.
sift_down:
    lea     rdx, [rcx*2 + 1]
    cmp     rdx, r13
    jae     .store
    mov     rdi, [r12 + rdx*8]
    lea     rsi, [rdx + 1]
    cmp     rsi, r13
    jae     .chosen
    cmp     rdi, [r12 + rsi*8]
    jbe     .chosen
    mov     rdx, rsi
    mov     rdi, [r12 + rdx*8]
.chosen:
    cmp     rax, rdi
    jbe     .store
    mov     [r12 + rcx*8], rdi
    mov     rcx, rdx
    jmp     sift_down
.store:
    mov     [r12 + rcx*8], rax
    ret

; Walk GPU masks, keeping the K largest keys in an unsigned min-heap.
; The key sorts by IEEE score first, then by ascending token ID on ties.
sample_next:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cmp     dword [sample_penalty], __float32__(1.0)
    je      .ready
    call    apply_penalty
.ready:
    mov     r12, [heap]
    xor     r13d, r13d
    mov     r14, [sample_masks]
    mov     r15, [sample_scores]
    mov     r10, [vocab]
    xor     ebp, ebp
.group:
    cmp     rbp, r10
    jae     .sort
    mov     ebx, [r14]
    add     r14, 4
.bit:
    test    ebx, ebx
    jz      .next_group
    bsf     esi, ebx
    lea     eax, [rbx - 1]
    and     ebx, eax
    add     esi, ebp
    mov     eax, [r15 + rsi*4]
    mov     edx, eax                    ; Both zero encodings tie by token ID.
    add     edx, edx
    cmovz   eax, edx
    mov     edx, eax
    sar     edx, 31
    or      edx, 0x80000000
    xor     eax, edx
    shl     rax, 32
    not     esi
    or      rax, rsi
    cmp     r13, [capacity]
    jb      .insert
    cmp     rax, [r12]
    jbe     .bit
    xor     ecx, ecx
    call    sift_down
    jmp     .bit
.insert:
    mov     rcx, r13
    inc     r13
.bubble:
    test    rcx, rcx
    jz      .placed
    lea     rdx, [rcx - 1]
    shr     rdx, 1
    mov     rdi, [r12 + rdx*8]
    cmp     rdi, rax
    jbe     .placed
    mov     [r12 + rcx*8], rdi
    mov     rcx, rdx
    jmp     .bubble
.placed:
    mov     [r12 + rcx*8], rax
    jmp     .bit
.next_group:
    add     rbp, 32
    jmp     .group
.sort:
    mov     rbp, r13
    test    rbp, rbp
    jz      .empty
.pop:
    dec     r13
    jz      .probabilities
    mov     rax, [r12 + r13*8]
    mov     rcx, [r12]
    mov     [r12 + r13*8], rcx
    xor     ecx, ecx
    call    sift_down
    jmp     .pop
.probabilities:
    mov     eax, [r12]
    not     eax
    vcvtss2sd xmm7, xmm7, [r15 + rax*4]
    vcvtss2sd xmm8, xmm8, [sample_temp]
    vxorpd  xmm6, xmm6, xmm6
    mov     r14, [weights]
    xor     ebx, ebx
.weight:
    mov     eax, [r12 + rbx*8]
    not     eax
    vcvtss2sd xmm0, xmm0, [r15 + rax*4]
    vsubsd  xmm0, xmm0, xmm7
    vdivsd  xmm0, xmm0, xmm8
    vucomisd xmm0, [min_exp]
    jb      .zero
    call    exp_f64
    jmp     .sum
.zero:
    vxorpd  xmm0, xmm0, xmm0
.sum:
    vaddsd  xmm6, xmm6, xmm0
    vmovsd  [r14 + rbx*8], xmm6
    inc     rbx
    cmp     rbx, rbp
    jb      .weight
    vcvtss2sd xmm0, xmm0, [sample_p]
    vmulsd  xmm0, xmm0, xmm6
    xor     ebx, ebx
.nucleus:
    vmovsd  xmm6, [r14 + rbx*8]
    vucomisd xmm6, xmm0
    jae     .draw
    inc     rbx
    jmp     .nucleus
.draw:
    call    sample_rng_next
    shr     rax, 11
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm0, xmm0, [unit53]
    vmulsd  xmm0, xmm0, xmm6
    xor     edx, edx
.select:
    vucomisd xmm0, [r14 + rdx*8]
    jb      .selected
    cmp     edx, ebx
    jae     .selected
    inc     edx
    jmp     .select
.selected:
    mov     eax, [r12 + rdx*8]
    not     eax
    jmp     .done
.empty:
    mov     eax, -1
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Returns 1 for a consumed option, 0 for an unrelated name, -1 on invalid input.
extern str_eq, parse_f32
global sample_parse_arg
section .rodata
opt_temp: db "--temp", 0
opt_k: db "--top-k", 0
opt_p: db "--top-p", 0
opt_seed: db "--seed", 0
opt_rep: db "--repeat-penalty", 0
section .data.rel.ro
align 8
option_names: dq opt_temp, opt_k, opt_p, opt_seed, opt_rep
option_vars: dq sample_temp, sample_k, sample_p, sample_seed, sample_penalty

section .text
sample_parse_arg:
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    xor     r14d, r14d
.name:
    lea     rax, [option_names]
    mov     rdi, r12
    mov     rsi, [rax + r14*8]
    call    str_eq
    test    eax, eax
    jnz     .value
    inc     r14d
    cmp     r14d, 5
    jb      .name
    xor     eax, eax
    jmp     .done
.value:
    test    r13, r13
    jz      .bad
    lea     rax, [option_vars]
    mov     r12, [rax + r14*8]
    test    r14b, 1
    jz      .decimal
    mov     rdi, r13
    xor     eax, eax
    mov     ecx, 10
.integer:
    movzx   esi, byte [rdi]
    sub     esi, '0'
    cmp     esi, 9
    ja      .bad
    mul     rcx
    test    rdx, rdx
    jnz     .bad
    add     rax, rsi
    jc      .bad
    inc     rdi
    cmp     byte [rdi], 0
    jne     .integer
    mov     [r12], rax
    jmp     .ok
.decimal:
    mov     rdi, r13
    xor     ecx, ecx                    ; digit count
    xor     edx, edx                    ; decimal point count
.char:
    movzx   eax, byte [rdi]
    inc     rdi
    test    eax, eax
    jz      .convert
    cmp     al, '.'
    jne     .digit
    inc     edx
    cmp     edx, 1
    ja      .bad
    jmp     .char
.digit:
    sub     eax, '0'
    cmp     eax, 9
    ja      .bad
    inc     ecx
    jmp     .char
.convert:
    test    ecx, ecx
    jz      .bad
    mov     rdi, r13
    call    parse_f32
    vmovd   eax, xmm0
    cmp     eax, 0x7f800000
    jae     .bad
    cmp     r14d, 2
    jne     .range
    cmp     eax, __float32__(1.0)
    ja      .bad
.range:
    cmp     r14d, 4
    jne     .store
    test    eax, eax
    jz      .bad
.store:
    mov     [r12], eax
.ok:
    mov     eax, 1
    jmp     .done
.bad:
    mov     eax, -1
.done:
    pop     r14
    pop     r13
    pop     r12
    ret
