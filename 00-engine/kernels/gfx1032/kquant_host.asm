; ============================================================================
; kquant_host.asm - host-side K-quant helpers for the RDNA2 backend
;
; Repacks GGUF Q4_K / Q5_K / Q6_K / IQ4_XS super-blocks into the layouts the gemv_q4k and
; gemv_q6k kernels read (see tools/gen_gemv_k.py), and dequantizes one row on
; the CPU (the token embedding). In both layouts every 32-value sub-block s
; keeps its low 4 bits in 16 bytes: byte j = value j | value (16 + j) << 4.
;
;   kq_mat_bytes(edi = type, rsi = N, rdx = K) -> rax = bytes on the GPU, or -1
;   kq_repack_q4k(rsi = block, rdi = Q[128], rdx = S[16], rcx = D[4])
;   kq_repack_q5k(rsi = block, rdi = Q[128], rdx = QH[32], rcx = S[16], r8 = D[4])
;   kq_repack_iq4xs(rsi = block, rdi = Q[128], rdx = SC[8], rcx = D[2])
;   kq_repack_q6k(rsi = block, rdi = QL[128], rdx = QH[64], rcx = SC[16], r8 = D[2])
;   kq_dequant_row(edi = type, rsi = row, rdx = f32 out, rcx = K) -> rax = 0 | -1
; Types: GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ4_XS.
; ============================================================================

bits 64
default rel

%include "gguf_consts.inc"

global kq_mat_bytes, kq_repack_q4k, kq_repack_q5k, kq_repack_q6k, kq_repack_iq4xs, kq_dequant_row
%define GGML_Q5_K 13
%define GGML_IQ4_XS 23

section .rodata
align 16
mask0f:     times 16 db 0x0F
kvalues_iq4nl: db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113

section .text

kq_mat_bytes:
    mov     rax, rsi
    imul    rax, rdx                        ; N * K
    cmp     edi, GGML_Q8_0
    je      .q8
    cmp     edi, GGML_Q4_K
    je      .q4
    cmp     edi, GGML_Q5_K
    je      .q5
    cmp     edi, GGML_Q6_K
    je      .q6
    cmp     edi, GGML_IQ4_XS
    je      .iq4
    mov     rax, -1
    ret
.iq4:
    imul    rax, rax, 69
    shr     rax, 7                          ; 1/2 + 1/32 + 1/128
    ret
.q5:
    imul    rax, rax, 45
    shr     rax, 6                          ; 1/2 + 1/8 + 1/16 + 1/64
    ret
.q8:
    mov     rdx, rax
    shr     rdx, 4
    add     rax, rdx                        ; 17/16
    ret
.q4:
    imul    rax, rax, 37
    shr     rax, 6                          ; 1/2 + 1/16 + 1/64
    ret
.q6:
    imul    rax, rax, 105
    shr     rax, 7                          ; 1/2 + 1/4 + 1/16 + 1/128
    ret

; Q4_K block: f16 d, f16 dmin, u8 scales[12], u8 qs[128]
kq_repack_q4k:
    mov     eax, [rsi]
    mov     [rcx], eax                      ; d | dmin << 16
    xor     r8d, r8d
.s03:                                       ; j < 4: sc = q[j] & 63, m = q[j+4] & 63
    movzx   eax, byte [rsi + 4 + r8]
    and     eax, 63
    mov     [rdx + r8 * 2], al
    movzx   eax, byte [rsi + 8 + r8]
    and     eax, 63
    mov     [rdx + r8 * 2 + 1], al
    inc     r8d
    cmp     r8d, 4
    jb      .s03
.s47:                                       ; j >= 4: high bits come from q[j-4], q[j]
    movzx   eax, byte [rsi + 8 + r8]        ; q[j+4]
    mov     r9d, eax
    and     eax, 15
    movzx   r10d, byte [rsi + r8]           ; q[j-4]
    shr     r10d, 6
    shl     r10d, 4
    or      eax, r10d
    mov     [rdx + r8 * 2], al
    shr     r9d, 4
    movzx   r10d, byte [rsi + 4 + r8]       ; q[j]
    shr     r10d, 6
    shl     r10d, 4
    or      r9d, r10d
    mov     [rdx + r8 * 2 + 1], r9b
    inc     r8d
    cmp     r8d, 8
    jb      .s47
    ; qs: 4 chunks of 32 bytes; chunk c holds sub-block 2c (low nibbles) and 2c+1 (high)
    movdqa  xmm7, [mask0f]
    lea     r9, [rsi + 16]
    mov     r10d, 4
.nib:
    movdqu  xmm0, [r9]                      ; A = values 0..15
    movdqu  xmm1, [r9 + 16]                 ; B = values 16..31
    movdqa  xmm2, xmm0
    pand    xmm2, xmm7
    movdqa  xmm3, xmm1
    pand    xmm3, xmm7
    psllw   xmm3, 4
    por     xmm2, xmm3
    movdqu  [rdi], xmm2
    psrlw   xmm0, 4
    pand    xmm0, xmm7
    movdqa  xmm3, xmm7
    pandn   xmm3, xmm1                      ; B & 0xF0
    por     xmm0, xmm3
    movdqu  [rdi + 16], xmm0
    add     r9, 32
    add     rdi, 32
    dec     r10d
    jnz     .nib
    ret

; Q5_K block: f16 d, f16 dmin, u8 scales[12], u8 qh[32], u8 qs[128]
; Element 64c + l takes bit 4 from qh[l] bit 2c, element 64c + 32 + l from bit
; 2c + 1: sub-block s value l -> (qh[l] >> s) & 1.
kq_repack_q5k:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 152
    mov     r12, rsi
    mov     r13, rdx                        ; QH out
    ; d, dmin, scales and qs as a Q4_K block -> Q, S, D
    movdqu  xmm0, [rsi]
    movdqu  [rsp], xmm0
    xor     eax, eax
.cp:
    movdqu  xmm0, [rsi + 48 + rax]
    movdqu  [rsp + 16 + rax], xmm0
    add     eax, 16
    cmp     eax, 128
    jb      .cp
    mov     rsi, rsp
    mov     rdx, rcx                        ; S
    mov     rcx, r8                         ; D
    call    kq_repack_q4k
    ; QH: per sub-block one dword; value i < 16 at bit 8*(i&3) + (i>>2),
    ; value 16 + i at bit 8*(i&3) + 4 + (i>>2)
    xor     r14d, r14d                      ; s
.sub:
    xor     eax, eax
    xor     ecx, ecx                        ; value 0..31
.v:
    movzx   edx, byte [r12 + 16 + rcx]      ; qh[l], l = value
    shrx    edx, edx, r14d
    and     edx, 1
    mov     r9d, ecx
    and     r9d, 15
    mov     r10d, r9d
    and     r10d, 3
    shl     r10d, 3
    shr     r9d, 2
    add     r10d, r9d
    cmp     ecx, 16
    jb      .lo
    add     r10d, 4
.lo:
    shlx    edx, edx, r10d
    or      eax, edx
    inc     ecx
    cmp     ecx, 32
    jb      .v
    mov     [r13 + r14 * 4], eax
    inc     r14d
    cmp     r14d, 8
    jb      .sub
    add     rsp, 152
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; IQ4_XS block: f16 d, u16 scales_h, u8 scales_l[4], u8 qs[128]. Sub-block
; ib: sc = (scales_l[ib/2] >> 4*(ib&1) & 15 | (scales_h >> 2*ib & 3) << 4) - 32;
; its 16 qs bytes already hold value j | value 16+j << 4.
kq_repack_iq4xs:
    movzx   eax, word [rsi]
    mov     [rcx], ax                       ; d
    movzx   r8d, word [rsi + 2]             ; scales_h
    xor     r9d, r9d
.sc:
    mov     eax, r9d
    shr     eax, 1
    movzx   eax, byte [rsi + 4 + rax]
    mov     r10d, r9d
    and     r10d, 1
    shl     r10d, 2
    shrx    eax, eax, r10d
    and     eax, 15
    lea     r10d, [r9 * 2]
    shrx    r11d, r8d, r10d
    and     r11d, 3
    shl     r11d, 4
    or      eax, r11d
    sub     eax, 32
    mov     [rdx + r9], al
    inc     r9d
    cmp     r9d, 8
    jb      .sc
    xor     eax, eax
.cp:
    movdqu  xmm0, [rsi + 8 + rax]
    movdqu  [rdi + rax], xmm0
    add     eax, 16
    cmp     eax, 128
    jb      .cp
    ret

; q6_unpack(rsi = Q6_K block, rdi = u8 q[256], 0..63) - ggml's element order
q6_unpack:
    push    rbx
    push    r12
    push    r13
    xor     r11d, r11d
.half:
    mov     r8, r11
    shl     r8, 6
    add     r8, rsi                         ; ql + 64n
    mov     r9, r11
    shl     r9, 5
    lea     r9, [rsi + 128 + r9]            ; qh + 32n
    mov     r10, r11
    shl     r10, 7
    add     r10, rdi                        ; y + 128n
    xor     ecx, ecx
.l:
    movzx   eax, byte [r8 + rcx]            ; ql[l]
    movzx   ebx, byte [r8 + rcx + 32]       ; ql[l+32]
    movzx   edx, byte [r9 + rcx]            ; qh[l]
    mov     r12d, eax
    and     r12d, 15
    mov     r13d, edx
    shl     r13d, 4
    and     r13d, 0x30
    or      r12d, r13d
    mov     [r10 + rcx], r12b
    mov     r12d, ebx
    and     r12d, 15
    mov     r13d, edx
    shl     r13d, 2
    and     r13d, 0x30
    or      r12d, r13d
    mov     [r10 + rcx + 32], r12b
    shr     eax, 4
    mov     r13d, edx
    and     r13d, 0x30
    or      eax, r13d
    mov     [r10 + rcx + 64], al
    shr     ebx, 4
    shr     edx, 2
    and     edx, 0x30
    or      ebx, edx
    mov     [r10 + rcx + 96], bl
    inc     ecx
    cmp     ecx, 32
    jb      .l
    inc     r11d
    cmp     r11d, 2
    jb      .half
    pop     r13
    pop     r12
    pop     rbx
    ret

; Q6_K block: u8 ql[128], u8 qh[64], i8 scales[16], f16 d
kq_repack_q6k:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 264
    mov     r14, rdi                        ; QL out
    mov     r15, rdx                        ; QH out
    mov     rbp, rcx                        ; SC out
    mov     [rsp + 256], r8                 ; D out
    mov     rdi, rsp
    call    q6_unpack
    movdqu  xmm0, [rsi + 192]
    movdqu  [rbp], xmm0                     ; scales of values 32s..+15, 32s+16..+31 = scales[2s], [2s+1]
    movzx   eax, word [rsi + 208]
    mov     r8, [rsp + 256]
    mov     [r8], ax
    movdqa  xmm7, [mask0f]
    xor     r11d, r11d
.sub:
    mov     r10, r11
    shl     r10, 5
    add     r10, rsp                        ; q of sub-block s
    movdqu  xmm0, [r10]
    movdqu  xmm1, [r10 + 16]
    pand    xmm0, xmm7
    pand    xmm1, xmm7
    psllw   xmm1, 4
    por     xmm0, xmm1
    movdqu  [r14], xmm0
    add     r14, 16
    ; h0 (values 0..15), h1 (16..31): value i keeps bits 5:4 at bit 8*(i&3) + 2*(i>>2)
    xor     r13d, r13d
.hw:
    xor     eax, eax
    xor     ecx, ecx
.hb:
    mov     rdx, r13
    shl     rdx, 4
    add     rdx, r10                        ; values 16*half ..
    movzx   edx, byte [rdx + rcx]
    shr     edx, 4
    mov     r9d, ecx
    and     r9d, 3
    shl     r9d, 3
    mov     r12d, ecx
    shr     r12d, 2
    lea     r9d, [r9 + r12 * 2]
    shlx    edx, edx, r9d
    or      eax, edx
    inc     ecx
    cmp     ecx, 16
    jb      .hb
    mov     [r15 + r13 * 4], eax
    inc     r13d
    cmp     r13d, 2
    jb      .hw
    add     r15, 8
    inc     r11d
    cmp     r11d, 8
    jb      .sub
    add     rsp, 264
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; f16 at [%2] -> %1 (xmm) as f32
%macro F16 2
    movzx   eax, word %2
    vmovd   %1, eax
    vcvtph2ps %1, %1
%endmacro

kq_dequant_row:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 296
    mov     r12, rsi                        ; src
    mov     r13, rdx                        ; dst
    mov     r14, rcx                        ; K
    cmp     edi, GGML_Q8_0
    je      .q8
    cmp     edi, GGML_Q4_K
    je      .q4
    cmp     edi, GGML_Q6_K
    je      .q6
    cmp     edi, GGML_Q5_K
    je      .q5
    cmp     edi, GGML_IQ4_XS
    je      .iq4
    mov     rax, -1
    jmp     .ret
.iq4:                                       ; repack to [Q 128 | SC 8 | D 2] then expand
    shr     r14, 8
.iq4b:
    mov     rsi, r12
    lea     rdi, [rsp]
    lea     rdx, [rsp + 128]
    lea     rcx, [rsp + 136]
    call    kq_repack_iq4xs
    F16     xmm4, [rsp + 136]
    xor     ebx, ebx
.iq4s:
    movsx   eax, byte [rsp + 128 + rbx]
    cvtsi2ss xmm2, eax
    mulss   xmm2, xmm4                      ; d * sc
    xor     ecx, ecx
.iq4v:
    mov     edx, ecx
    and     edx, 15
    mov     r8, rbx
    shl     r8, 4
    add     r8, rdx
    movzx   eax, byte [rsp + r8]
    cmp     ecx, 16
    jb      .iq4lo
    shr     eax, 4
.iq4lo:
    and     eax, 15
    lea     r9, [kvalues_iq4nl]
    movsx   eax, byte [r9 + rax]
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm2
    movss   [r13 + rcx * 4], xmm1
    inc     ecx
    cmp     ecx, 32
    jb      .iq4v
    add     r13, 128
    inc     ebx
    cmp     ebx, 8
    jb      .iq4s
    add     r12, 136
    dec     r14
    jnz     .iq4b
    jmp     .ok
.q5:                                        ; repack to [Q 128 | S 16 | D 4 | QH 32] then expand
    shr     r14, 8
.q5b:
    mov     rsi, r12
    lea     rdi, [rsp]
    lea     rdx, [rsp + 152]
    lea     rcx, [rsp + 128]
    lea     r8, [rsp + 144]
    call    kq_repack_q5k
    F16     xmm4, [rsp + 144]
    F16     xmm5, [rsp + 146]
    xor     ebx, ebx
.q5s:
    movzx   eax, byte [rsp + 128 + rbx * 2]
    cvtsi2ss xmm2, eax
    mulss   xmm2, xmm4
    movzx   eax, byte [rsp + 129 + rbx * 2]
    cvtsi2ss xmm3, eax
    mulss   xmm3, xmm5
    mov     r15d, [rsp + 152 + rbx * 4]     ; QH dword of this sub-block
    xor     ecx, ecx
.q5v:
    mov     edx, ecx
    and     edx, 15
    mov     r8, rbx
    shl     r8, 4
    add     r8, rdx
    movzx   eax, byte [rsp + r8]
    cmp     ecx, 16
    jb      .q5lo
    shr     eax, 4
.q5lo:
    and     eax, 15
    ; bit 4: value i at 8*(i&3) + (i>>2) (+4 for i >= 16)
    mov     r9d, edx
    and     r9d, 3
    shl     r9d, 3
    shr     edx, 2
    add     r9d, edx
    cmp     ecx, 16
    jb      .q5h
    add     r9d, 4
.q5h:
    shrx    r10d, r15d, r9d
    and     r10d, 1
    shl     r10d, 4
    or      eax, r10d
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm2
    subss   xmm1, xmm3
    movss   [r13 + rcx * 4], xmm1
    inc     ecx
    cmp     ecx, 32
    jb      .q5v
    add     r13, 128
    inc     ebx
    cmp     ebx, 8
    jb      .q5s
    add     r12, 176
    dec     r14
    jnz     .q5b
    jmp     .ok
.q8:
    shr     r14, 5
.q8b:
    F16     xmm0, [r12]
    xor     ecx, ecx
.q8v:
    movsx   eax, byte [r12 + 2 + rcx]
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm0
    movss   [r13 + rcx * 4], xmm1
    inc     ecx
    cmp     ecx, 32
    jb      .q8v
    add     r12, 34
    add     r13, 128
    dec     r14
    jnz     .q8b
    jmp     .ok
.q4:                                        ; repack to [Q 128 | S 16 | D 4] then expand
    shr     r14, 8
.q4b:
    mov     rsi, r12
    lea     rdi, [rsp]
    lea     rdx, [rsp + 128]
    lea     rcx, [rsp + 144]
    call    kq_repack_q4k
    F16     xmm4, [rsp + 144]               ; d
    F16     xmm5, [rsp + 146]               ; dmin
    xor     ebx, ebx                        ; sub-block
.q4s:
    movzx   eax, byte [rsp + 128 + rbx * 2]
    cvtsi2ss xmm2, eax
    mulss   xmm2, xmm4                      ; d * sc
    movzx   eax, byte [rsp + 129 + rbx * 2]
    cvtsi2ss xmm3, eax
    mulss   xmm3, xmm5                      ; dmin * m
    xor     ecx, ecx
.q4v:
    mov     edx, ecx
    and     edx, 15
    mov     r8, rbx
    shl     r8, 4
    add     r8, rdx
    movzx   eax, byte [rsp + r8]
    cmp     ecx, 16
    jb      .q4lo
    shr     eax, 4
.q4lo:
    and     eax, 15
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm2
    subss   xmm1, xmm3
    movss   [r13 + rcx * 4], xmm1
    inc     ecx
    cmp     ecx, 32
    jb      .q4v
    add     r13, 128
    inc     ebx
    cmp     ebx, 8
    jb      .q4s
    add     r12, 144
    dec     r14
    jnz     .q4b
    jmp     .ok
.q6:
    shr     r14, 8
.q6b:
    mov     rsi, r12
    lea     rdi, [rsp]
    call    q6_unpack
    F16     xmm4, [r12 + 208]               ; d
    xor     ecx, ecx
.q6v:
    mov     edx, ecx
    shr     edx, 4
    movsx   eax, byte [r12 + 192 + rdx]
    cvtsi2ss xmm2, eax
    mulss   xmm2, xmm4
    movzx   eax, byte [rsp + rcx]
    sub     eax, 32
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm2
    movss   [r13 + rcx * 4], xmm1
    inc     ecx
    cmp     ecx, 256
    jb      .q6v
    add     r12, 210
    add     r13, 1024
    dec     r14
    jnz     .q6b
.ok:
    xor     eax, eax
.ret:
    add     rsp, 296
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
