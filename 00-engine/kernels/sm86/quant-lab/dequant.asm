; System V AMD64 + F16C. Each entry takes (src, dst_f32, nblocks).
; Each expansion covers 16 contiguous weights. No read extends past its block.
bits 64
default rel
section .rodata
iq_values: db -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113

section .text
%macro half 2
    movzx eax, word [rdi + %2]
    vmovd %1, eax
    vcvtph2ps %1, %1
%endmacro

; xmm4 = super scale, xmm5 = super min, xmm2 = scaled group step,
; xmm3 = scaled group minimum, r8 = remaining blocks, ecx = element.
%macro group16 2
%assign G %2
%assign H (G / 2)
%ifidni %1,Q2_K
    movzx eax, byte [rdi+G]
    mov edx, eax
    shr edx, 4
    and eax, 15
%elifidni %1,Q3_K
    movzx eax, byte [rdi+96+(G&7)]
    shr eax, 4*(G/8)
    and eax, 15
    movzx edx, byte [rdi+104+(G&3)]
    shr edx, 2*(G/4)
    and edx, 3
    shl edx, 4
    or eax, edx
    sub eax, 32
%elifidni %1,Q5_K
  %if H < 4
    movzx eax, byte [rdi+4+H]
    movzx edx, byte [rdi+8+H]
    and eax, 63
    and edx, 63
  %else
    movzx eax, byte [rdi+8+H]
    mov edx, eax
    and eax, 15
    shr edx, 4
    movzx r10d, byte [rdi+H]
    shr r10d, 6
    shl r10d, 4
    or eax, r10d
    movzx r10d, byte [rdi+4+H]
    shr r10d, 6
    shl r10d, 4
    or edx, r10d
  %endif
%elifidni %1,IQ4_XS
    movzx eax, byte [rdi+4+(H/2)]
    shr eax, 4*(H&1)
    and eax, 15
    movzx edx, word [rdi+2]
    shr edx, 2*H
    and edx, 3
    shl edx, 4
    or eax, edx
    sub eax, 32
%endif
%ifidni %1,IQ4_NL
    vmovaps xmm2, xmm4
%else
    vcvtsi2ss xmm2, xmm2, eax
    vmulss xmm2, xmm2, xmm4
%endif
%ifidni %1,Q2_K
    vcvtsi2ss xmm3, xmm3, edx
    vmulss xmm3, xmm3, xmm5
%elifidni %1,Q5_K
    vcvtsi2ss xmm3, xmm3, edx
    vmulss xmm3, xmm3, xmm5
%endif
    xor ecx, ecx
%%loop:
%ifidni %1,Q2_K
    movzx eax, byte [rdi+rcx+16+32*(G/8)+16*(G&1)]
    shr eax, 2*(H&3)
    and eax, 3
%elifidni %1,Q3_K
    movzx eax, byte [rdi+rcx+32+32*(G/8)+16*(G&1)]
    shr eax, 2*(H&3)
    and eax, 3
    movzx edx, byte [rdi+rcx+16*(G&1)]
    bt edx, H
    jc %%positive
    sub eax, 4
%%positive:
%elifidni %1,Q5_K
    movzx eax, byte [rdi+rcx+48+32*(H/2)+16*(G&1)]
    shr eax, 4*(H&1)
    and eax, 15
    movzx edx, byte [rdi+rcx+16+16*(G&1)]
    shr edx, H
    and edx, 1
    shl edx, 4
    or eax, edx
%else
  %ifidni %1,IQ4_NL
    movzx eax, byte [rdi+rcx+2]
  %else
    movzx eax, byte [rdi+rcx+8+16*H]
  %endif
    shr eax, 4*(G&1)
    and eax, 15
    movsx eax, byte [r9+rax]
%endif
    vcvtsi2ss xmm0, xmm0, eax
    vmulss xmm0, xmm0, xmm2
%ifidni %1,Q2_K
    vsubss xmm0, xmm0, xmm3
%elifidni %1,Q5_K
    vsubss xmm0, xmm0, xmm3
%endif
    vmovss [rsi+4*rcx+64*G], xmm0
    inc ecx
    cmp ecx, 16
    jb %%loop
%endmacro

%macro decoder 5
global dq_ %+ %1
dq_ %+ %1:
    mov r8, rdx
    test r8, r8
    jz %%done
    lea r9, [rel iq_values]
%%block:
    half xmm4, %4
%if %5 >= 0
    half xmm5, %5
%endif
%assign i 0
%rep %2/16
    group16 %1, i
%assign i i+1
%endrep
    add rdi, %3
    add rsi, %2*4
    dec r8
    jnz %%block
%%done:
    ret
%endmacro

decoder Q2_K,   256,  84,  80, 82
decoder Q3_K,   256, 110, 108, -1
decoder Q5_K,   256, 176,   0,  2
decoder IQ4_NL,  32,  18,   0, -1
decoder IQ4_XS, 256, 136,   0, -1
section .note.GNU-stack noalloc noexec nowrite progbits
