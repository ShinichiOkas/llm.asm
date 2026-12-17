; Heap entries are ordered by logit, then by lowest vocabulary ID. Extract
; the largest K entries, compute their exact nucleus, and draw one sample.
section .data
opt_seed_value: dq 1
opt_topk_value: dq 40
opt_topp_value: dd 1.0
opt_tmp_value: dd 0.0
section .bss
alignb 8
logit_buffer: resd 262144
rank_heap: resq 262144
rank_ids: resd 262144
rank_mass: resq 262144
section .text
sample_logits:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    lea rdi,[logit_buffer]
    call gpu_read_logits
    lea rbx,[rank_heap]
    mov r12,[g_ctx+CTX_VOCAB_SIZE]
    xor ecx,ecx
.keys:
    mov eax,[logit_buffer+rcx*4]
    mov edx,eax
    sar edx,31
    or edx,0x80000000
    xor eax,edx
    shl rax,32
    mov edx,ecx
    not edx
    or rax,rdx
    mov [rbx+rcx*8],rax
    inc ecx
    cmp rcx,r12
    jb .keys
    mov r13,r12
    shr r13,1
.heapify:
    dec r13
    mov rdi,r13
    call .sift
    test r13,r13
    jnz .heapify
    mov r14,[opt_topk_value]
    test r14,r14
    cmovz r14,r12
    cmp r14,r12
    cmova r14,r12
    xor r13d,r13d
    mov eax,[rbx]
    not eax
    cvtss2sd xmm0,[logit_buffer+rax*4]
    movsd [rsp],xmm0
    xorpd xmm0,xmm0
    movsd [rsp+8],xmm0
.extract:
    mov eax,[rbx]
    not eax
    mov [rank_ids+r13*4],eax
    cvtss2sd xmm0,[logit_buffer+rax*4]
    subsd xmm0,[rsp]
    cvtss2sd xmm1,[opt_tmp_value]
    divsd xmm0,xmm1
    ; Smaller terms round away even in a double-precision cumulative sum.
    mov eax,0xc2a00000
    movd xmm1,eax
    cvtss2sd xmm1,xmm1
    maxsd xmm0,xmm1
    call exp_f64
    addsd xmm0,[rsp+8]
    movsd [rsp+8],xmm0
    movsd [rank_mass+r13*8],xmm0
    inc r13
    cmp r13,r14
    jae .nucleus
    dec r12
    mov rax,[rbx+r12*8]
    mov [rbx],rax
    xor edi,edi
    call .sift
    jmp .extract
.nucleus:
    cvtss2sd xmm1,[opt_topp_value]
    mulsd xmm1,xmm0
    xor ecx,ecx
.cut:
    movsd xmm2,[rank_mass+rcx*8]
    inc ecx
    ucomisd xmm2,xmm1
    jb .cut
    ; SplitMix64 accepts every 64-bit seed, including zero.
    mov rax,0x9e3779b97f4a7c15
    add rax,[opt_seed_value]
    mov [opt_seed_value],rax
    mov rdx,rax
    shr rdx,30
    xor rax,rdx
    mov rdx,0xbf58476d1ce4e5b9
    imul rax,rdx
    mov rdx,rax
    shr rdx,27
    xor rax,rdx
    mov rdx,0x94d049bb133111eb
    imul rax,rdx
    mov rdx,rax
    shr rdx,31
    xor rax,rdx
    shr rax,11
    cvtsi2sd xmm0,rax
    mov rax,0x3ca0000000000000
    movq xmm1,rax
    mulsd xmm0,xmm1
    mulsd xmm0,xmm2
    xor eax,eax
.draw:
    ucomisd xmm0,[rank_mass+rax*8]
    jb .picked
    inc eax
    cmp eax,ecx
    jb .draw
    dec eax
.picked:
    mov eax,[rank_ids+rax*4]
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.sift:
    mov rax,[rbx+rdi*8]
.descend:
    lea rcx,[rdi*2+1]
    cmp rcx,r12
    jae .place
    lea rdx,[rcx+1]
    cmp rdx,r12
    jae .child
    mov r8,[rbx+rdx*8]
    cmp r8,[rbx+rcx*8]
    cmova rcx,rdx
.child:
    mov r8,[rbx+rcx*8]
    cmp r8,rax
    jbe .place
    mov [rbx+rdi*8],r8
    mov rdi,rcx
    jmp .descend
.place:
    mov [rbx+rdi*8],rax
    ret
