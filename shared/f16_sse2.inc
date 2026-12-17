; ============================================================================
; f16_sse2.inc — IEEE binary16 <-> binary32 without F16C (SSE2 + integer only)
;
; Replacements for vcvtph2ps / vcvtps2ph (imm8 = 0, round to nearest even) in
; SSE2=1 builds. Both match the F16C instructions bit for bit on every input,
; including subnormals, infinities and NaN payloads, and neither depends on
; MXCSR (DAZ, FTZ or the rounding mode). test_f16_sse2.py in
; 00-engine/kernels/sm86/dense checks them against F16C exhaustively.
;
; Use:
;   F16_SSE2_DATA                in a data section: the aligned constants
;   F16_SSE2_TEXT                in .text: emits f16_sse2_from_f32
;   CVTPH2PS_SSE2 x, t1, t2, t3  x holds four binary16 values, zero-extended to
;                                dwords; converts them to binary32 in place.
;                                t1..t3 are scratch xmm registers.
;
; Credits: both directions follow Fabian "ryg" Giesen's public-domain
; conversion code. CVTPH2PS_SSE2 has the shape of half_to_float4b_SSE2 in
; https://gist.github.com/rygorous/2144712 (rebias, Inf/NaN exponent fix-up,
; subnormal select); here subnormals come from cvtdq2ps * 2^-24 instead of a
; float subtraction, and NaNs are quieted to match F16C. The normal-range
; rounding in f16_sse2_from_f32 is float_to_half_fast3_rtne's
; (+ (15-127)<<23 + 0xfff + odd bit, then >> 13) from
; https://gist.github.com/rygorous/2156668 (CC0); its subnormal path is an
; integer round-half-even shift instead of an FP add, so MXCSR does not matter.
; The NaN results were measured on F16C hardware.
; ============================================================================

%macro F16_SSE2_DATA 0
align 16
f16_sse2_nosign:   times 4 dd 0x00007fff   ; |h| mask
f16_sse2_inf:      times 4 dd 0x00007c00   ; |h| of Inf; larger is NaN
f16_sse2_quiet:    times 4 dd 0x00000200   ; binary16 quiet-NaN bit
f16_sse2_maxfin:   times 4 dd 0x00007bff   ; largest finite |h|
f16_sse2_maxsub:   times 4 dd 0x000003ff   ; largest subnormal |h|
f16_sse2_rebias:   times 4 dd 0x38000000   ; (127 - 15) << 23
f16_sse2_subscale: times 4 dd 0x33800000   ; 2^-24, the binary16 subnormal step
%endmacro

; binary16 -> binary32, four lanes:
;   normal      bits = (|h| << 13) + rebias
;   Inf / NaN   bits = (|h| << 13) + 2*rebias, quiet bit set (F16C quiets sNaN)
;   zero / sub  value = float(|h|) * 2^-24: exact, since |h| < 2^10 and the
;               product is a binary32 normal or zero
; then the sign is added into bit 31.
%macro CVTPH2PS_SSE2 4
    movdqa %2, %1
    pand %1, [f16_sse2_nosign]        ; a = |h|
    pxor %2, %1                       ; sign, bit 15
    pslld %2, 16                      ; sign, bit 31
    movdqa %3, %1
    pcmpgtd %3, [f16_sse2_inf]        ; NaN
    pand %3, [f16_sse2_quiet]
    por %1, %3                        ; quiet it
    movdqa %3, %1
    pcmpgtd %3, [f16_sse2_maxfin]     ; Inf or NaN
    pand %3, [f16_sse2_rebias]
    por %2, %3                        ; sign | extra exponent bias (disjoint bits)
    cvtdq2ps %4, %1
    mulps %4, [f16_sse2_subscale]     ; subnormal / zero value
    movdqa %3, %1
    pcmpgtd %3, [f16_sse2_maxsub]     ; normal, Inf or NaN
    pslld %1, 13
    paddd %1, [f16_sse2_rebias]
    pand %1, %3
    pandn %3, %4
    por %1, %3
    paddd %1, %2                      ; bit 31 of %1 is clear, so this sets the sign
%endmacro

; binary32 -> binary16, round to nearest even, as vcvtps2ph imm8 = 0.
;   in: eax = binary32 bits    out: eax = binary16 bits (zero-extended)
;   all other registers preserved; flags clobbered
%macro F16_SSE2_TEXT 0
f16_sse2_from_f32:
    push rcx
    push rdx
    push r8
    mov edx, eax
    shr edx, 16
    and edx, 0x8000                   ; sign
    and eax, 0x7fffffff
    cmp eax, 0x7f800000
    ja .nan
    cmp eax, 0x477ff000               ; 65520 and above round to Inf
    jae .inf
    cmp eax, 0x38800000               ; 2^-14, the smallest binary16 normal
    jae .normal
    cmp eax, 0x33000000               ; 2^-25 and below round to zero
    jbe .zero
    ; binary16 subnormal: m * 2^(e-150) in units of 2^-24 is m >> (126 - e)
    mov ecx, eax
    shr ecx, 23                       ; e = 102..112
    and eax, 0x007fffff
    or eax, 0x00800000                ; m
    neg ecx
    add ecx, 126                      ; s = 14..24
    mov r8d, eax
    shr r8d, cl
    and r8d, 1                        ; ties to even: the kept low bit ...
    add eax, r8d
    mov r8d, 1
    shl r8d, cl
    shr r8d, 1
    dec r8d                           ; ... plus 2^(s-1) - 1
    add eax, r8d
    shr eax, cl                       ; 0x400 here is the smallest normal, correctly
    jmp .done
.normal:
    sub eax, 0x38000000               ; exponent bias 127 -> 15
    mov ecx, eax
    shr ecx, 13
    and ecx, 1
    lea eax, [rax + rcx + 0xfff]
    shr eax, 13                       ; a carry into the exponent is the right result
    jmp .done
.nan:
    shr eax, 13
    and eax, 0x03ff
    or eax, 0x7e00                    ; quiet NaN keeping the top payload bits
    jmp .done
.inf:
    mov eax, 0x7c00
    jmp .done
.zero:
    xor eax, eax
.done:
    or eax, edx
    pop r8
    pop rdx
    pop rcx
    ret
%endmacro
