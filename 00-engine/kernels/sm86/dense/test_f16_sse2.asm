; Test wrappers for shared/f16_sse2.inc, linked as a shared object for
; test_f16_sse2.py. The f16c_sweep_* entry points use F16C as the reference
; and are only called when the CPU has it; the rest is SSE2.
bits 64
default rel
%include "f16_sse2.inc"
global f16_sse2_from_f32_abi, f16_sse2_to_f32x4_abi
global f16c_sweep_from_f32, f16c_sweep_to_f32, f16c_usable

section .rodata
F16_SSE2_DATA

section .text
F16_SSE2_TEXT

; uint32_t f16_sse2_from_f32_abi(uint32_t bits)
f16_sse2_from_f32_abi:
    mov eax, edi
    jmp f16_sse2_from_f32

; int f16c_usable(void): CPUID reports F16C and AVX, and the OS saves YMM state.
f16c_usable:
    push rbx
    mov eax, 1
    cpuid
    xor eax, eax
    and ecx, (1 << 29) | (1 << 28) | (1 << 27)     ; F16C, AVX, OSXSAVE
    cmp ecx, (1 << 29) | (1 << 28) | (1 << 27)
    jne .done
    xor ecx, ecx
    xgetbv
    and eax, 6                                     ; XMM and YMM state enabled
    cmp eax, 6
    sete al
    movzx eax, al
.done:
    pop rbx
    ret

; void f16_sse2_to_f32x4_abi(const uint16_t src[4], uint32_t dst[4])
f16_sse2_to_f32x4_abi:
    movq xmm0, [rdi]
    pxor xmm1, xmm1
    punpcklwd xmm0, xmm1
    CVTPH2PS_SSE2 xmm0, xmm1, xmm2, xmm3
    movdqu [rsi], xmm0
    ret

; uint64_t f16c_sweep_from_f32(uint32_t start, uint64_t count, uint32_t step)
; Compares f16_sse2_from_f32 with vcvtps2ph imm8 = 0 on count inputs
; start, start + step, ... (mod 2^32). Returns the first mismatching input, or -1.
f16c_sweep_from_f32:
.loop:
    test rsi, rsi
    jz .pass
    mov eax, edi
    call f16_sse2_from_f32
    vmovd xmm0, edi
    vcvtps2ph xmm1, xmm0, 0
    vmovd ecx, xmm1
    movzx ecx, cx
    cmp eax, ecx
    jne .fail
    add edi, edx
    dec rsi
    jmp .loop
.fail:
    mov eax, edi
    ret
.pass:
    mov rax, -1
    ret

; uint64_t f16c_sweep_to_f32(void)
; Compares CVTPH2PS_SSE2 with vcvtph2ps on all 65536 inputs, four at a time.
; Returns the first input of a mismatching group of four, or -1.
f16c_sweep_to_f32:
    sub rsp, 24
    xor edi, edi
.loop:
    mov [rsp], di
    lea eax, [rdi+1]
    mov [rsp+2], ax
    lea eax, [rdi+2]
    mov [rsp+4], ax
    lea eax, [rdi+3]
    mov [rsp+6], ax
    vcvtph2ps xmm4, [rsp]
    movq xmm0, [rsp]
    pxor xmm1, xmm1
    punpcklwd xmm0, xmm1
    CVTPH2PS_SSE2 xmm0, xmm1, xmm2, xmm3
    pcmpeqd xmm0, xmm4
    pmovmskb eax, xmm0
    cmp eax, 0xffff
    jne .fail
    add edi, 4
    cmp edi, 0x10000
    jb .loop
    mov rax, -1
    add rsp, 24
    ret
.fail:
    mov eax, edi
    add rsp, 24
    ret
