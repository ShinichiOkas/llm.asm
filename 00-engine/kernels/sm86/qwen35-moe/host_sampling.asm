section .data
temperature:    dd 0.0
sample_p:       dd 1.0
sample_k:       dd 40
repeat_penalty: dd 1.0
; Optional veto over what may be sampled (0 = none): eax = token id -> eax = 0 to rule
; the token out. Asked in order of likelihood, so it sees few tokens when most pass.
; It must preserve every register but rax.
sample_gate:    dq 0
section .rodata
uniform_scale:  dq 0x3ca0000000000000  ; 2^-53
exp_floor:      dq -708.0
section .bss
alignb 8
rng_state:      resq 1
sample_heap:    resq 262144
sample_mass:    resq 262144
sample_ids:     resd 262144
sample_history: resd 65536
sample_seen:    resd 8192
alignb 64
sample_logit_buf: resd 262144           ; host-RAM copy of the logits (see sample_logits)
section .text

sampling_decimal:
    call next_option
    mov rsi,rdi
    cmp byte [rsi],'.'
    jne .first
    inc rsi
.first:
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja usage_error
    call parse_f32
    cmp byte [rdi],0
    jne usage_error
    movd eax,xmm0
    cmp eax,0x7f800000
    jae usage_error
    ret

init_sampling:
    cmp dword [temperature],0
    je .done
    cmp qword [rng_state],0
    jne .done
    mov eax,318                     ; getrandom
    mov edi,rng_state
    mov esi,8
    xor edx,edx
    syscall
    cmp eax,-4
    je init_sampling
    cmp eax,8
    jne usage_error
    cmp qword [rng_state],0
    je init_sampling
.done:
    ret

sample_numbers:
    mov r15,[gen_count]
.loop:
    test r15,r15
    jz success
    mov edi,[first_id]
    mov rcx,[position]
    cmp rcx,[max_seq]
    jae decode_step_and_head.capacity
    mov [sample_history+rcx*4],edi
    call decode_step_and_head
    call sample_logits
    mov [first_id],eax
    mov edi,eax
    call sys_print_u64
    mov edi,newline
    call sys_write_str
    dec r15
    jmp .loop

; A max heap orders finite FP32 logits and breaks ties by ascending token ID.
; EAX is the hole, RDX the entry to insert, R8D the current heap size.
sample_sift:
    lea ecx,[rax*2+1]
    cmp ecx,r8d
    jae .store
    mov rsi,[sample_heap+rcx*8]
    lea edi,[rcx+1]
    cmp edi,r8d
    jae .child
    cmp rsi,[sample_heap+rdi*8]
    cmovb ecx,edi
    mov rsi,[sample_heap+rcx*8]
.child:
    cmp rdx,rsi
    jae .store
    mov [sample_heap+rax*8],rsi
    mov eax,ecx
    jmp sample_sift
.store:
    mov [sample_heap+rax*8],rdx
    ret

sample_logits:
    push r12
    push r13
    push r14
    push r15
    mov rdi,[stage]
    mov rsi,[logits]
    mov rdx,[vocab]
    shl rdx,2
    call gpu_dma_copy
    ; [stage] is GPU memory seen through the PCIe BAR: every CPU load is a slow,
    ; uncached bus read (dword loads made sampling ~10x slower than decoding).
    ; Copy it once to RAM with 64-byte streaming loads, then work on the copy.
    mov rsi,[stage]
    lea rdi,[sample_logit_buf]
    mov rcx,[vocab]
    add rcx,15
    shr rcx,4                           ; 64-byte blocks (vocab <= 262144)
    jz .copy_done
.copy:
    movntdqa xmm0,[rsi]
    movntdqa xmm1,[rsi+16]
    movntdqa xmm2,[rsi+32]
    movntdqa xmm3,[rsi+48]
    movdqa [rdi],xmm0
    movdqa [rdi+16],xmm1
    movdqa [rdi+32],xmm2
    movdqa [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .copy
.copy_done:
    lea r12,[sample_logit_buf]
    mov r13d,[vocab]
    cmp dword [repeat_penalty],0x3f800000
    je .heap
    mov r9,[position]
    mov ecx,64
    cmp r9,rcx
    cmovb ecx,r9d
    sub r9,rcx
    mov r10,r9
    movss xmm1,[repeat_penalty]
.penalty:
    cmp r9,[position]
    jae .clear
    mov eax,[sample_history+r9*4]
    inc r9
    bts [sample_seen],eax
    jc .penalty
    movss xmm0,[r12+rax*4]
    test dword [r12+rax*4],0x80000000
    jnz .negative
    divss xmm0,xmm1
    jmp .save
.negative:
    mulss xmm0,xmm1
.save:
    movss [r12+rax*4],xmm0
    jmp .penalty
.clear:
    cmp r10,[position]
    jae .heap
    mov eax,[sample_history+r10*4]
    btr [sample_seen],eax
    inc r10
    jmp .clear
.heap:
    xor ecx,ecx
.key:
    mov eax,[r12+rcx*4]
    cdq
    or edx,0x80000000
    xor eax,edx
    shl rax,32
    mov edx,ecx
    not edx
    or rax,rdx
    mov [sample_heap+rcx*8],rax
    inc ecx
    cmp ecx,r13d
    jb .key
    mov r8d,r13d
    mov r9d,r13d
    shr r9d,1
.heapify:
    test r9d,r9d
    jz .ready
    dec r9d
    mov eax,r9d
    mov rdx,[sample_heap+rax*8]
    call sample_sift
    jmp .heapify
.ready:
    mov r14d,[sample_k]
    test r14d,r14d
    cmovz r14d,r13d
    cmp r14d,r13d
    cmova r14d,r13d
    cvtss2sd xmm9,[temperature]
    xorpd xmm10,xmm10
    xor r15d,r15d
.pop:
    mov eax,[sample_heap]
    not eax
    cmp qword [sample_gate],0
    je .take
    call [sample_gate]
    test eax,eax
    mov eax,[sample_heap]
    not eax
    jz .drop
.take:
    test r15d,r15d
    jnz .scaled
    cvtss2sd xmm8,[r12+rax*4]       ; maximum before temperature scaling
.scaled:
    mov [sample_ids+r15*4],eax
    cvtss2sd xmm0,[r12+rax*4]
    subsd xmm0,xmm8
    divsd xmm0,xmm9
    maxsd xmm0,[exp_floor]
    call exp_f64
    addsd xmm10,xmm0
    movsd [sample_mass+r15*8],xmm10
    inc r15d
    cmp r15d,r14d
    jae .nucleus
.drop:
    dec r8d
    jz .spent
    mov rdx,[sample_heap+r8*8]
    xor eax,eax
    call sample_sift
    jmp .pop
.spent:                             ; the gate passed fewer than k tokens
    test r15d,r15d
    jnz .nucleus
    jmp .ret                        ; it passed none: eax = the last one it refused
.nucleus:
    cvtss2sd xmm0,[sample_p]
    mulsd xmm0,xmm10
    xor ecx,ecx
.cut:
    movsd xmm1,[sample_mass+rcx*8]
    inc ecx
    ucomisd xmm1,xmm0
    jb .cut
    lea r9d,[rcx-1]
    mov rax,[rng_state]
    mov rdx,rax
    shr rdx,12
    xor rax,rdx
    mov rdx,rax
    shl rdx,25
    xor rax,rdx
    mov rdx,rax
    shr rdx,27
    xor rax,rdx
    mov [rng_state],rax
    mov rdx,0x2545f4914f6cdd1d
    imul rax,rdx
    shr rax,11
    cvtsi2sd xmm0,rax
    mulsd xmm0,[uniform_scale]
    mulsd xmm0,xmm1
    xor ecx,ecx
.pick:
    cmp ecx,r9d
    je .found
    ucomisd xmm0,[sample_mass+rcx*8]
    jb .found
    inc ecx
    jmp .pick
.found:
    mov eax,[sample_ids+rcx*4]
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    ret
