; Single resident Qwen4 checkpoint. Only BEGIN can replace the prefix KV;
; decode and speculative KV writes start strictly after the saved rows.
section .bss
alignb 8
prefix_vram:    resq 1
prefix_count:   resq 1
prefix_prev:    resq 1
prefix_head:    resq 1
prefix_ids:     resd 65536             ; graph_init caps max_seq

section .text
prefix_init:
    cmp byte [is_qwen4],0
    je .done
    mov rdi,[conv_bytes]
    add rdi,[ssm_bytes]
    imul rdi,[nlinear]
    imul rax,[hc_dim],40               ; nine PLE rows and final HC residual
    add rdi,rax
    xor esi,esi
    call gpu_alloc                     ; optional; fall back to cold prefill
    mov [prefix_vram],rax
.done:
    ret

prefix_prefill:
    mov dword [abi_ready_pay+4],0
    cmp qword [prefix_vram],0
    je .cold
    mov rcx,[prefix_count]
    test rcx,rcx
    jz .cold
    cmp rcx,[abi_prompt_toks]
    ja .cold
    je .match
    ; Never change the original prefill chunking (different reduction order).
    mov rax,rcx
    xor edx,edx
    div qword [prefill_limit]
    test rdx,rdx
    jnz .cold
.match:
    mov esi,prefix_ids
    mov edi,text_ids
    repe cmpsd
    jne .cold
    mov rax,[prefix_count]
    mov [abi_ready_pay+4],eax
    mov [position],rax
    mov rdx,[prefix_prev]
    mov [ple_prev],rdx
    mov rdx,[prefix_head]
    mov [head_in],rdx
    cmp byte [mtp_ready],0
    je .restore
    ; mtp_after_forward keeps the last residual in s_mtp_R_last (head_in)
    ; and has committed exactly N-1 KV pairs. Discard speculative lookahead.
    dec rax
    mov [mtp_pos],rax
    mov byte [mtp_has_R],1
    mov byte [mtp_verify_snap],0
    mov dword [mtp_q_head],0
    mov dword [mtp_q_tail],0
    mov qword [mtp_draft_rounds],0
    mov qword [mtp_draft_acc],0
.restore:
    mov ebx,1
    call prefix_transfer
    mov rax,[prefix_count]
    cmp rax,[abi_prompt_toks]
    je .done
    jmp .suffix
.cold:
    call clear_state
    xor eax,eax
.suffix:
    lea rsi,[text_ids+rax*4]
    mov rdx,[abi_prompt_toks]
    sub rdx,rax
    call prefill_ids
    cmp qword [prefix_vram],0
    je .done
    mov rcx,[abi_prompt_toks]
    mov [prefix_count],rcx
    mov esi,text_ids
    mov edi,prefix_ids
    rep movsd
    mov rax,[ple_prev]
    mov [prefix_prev],rax
    mov rax,[head_in]
    mov [prefix_head],rax
    xor ebx,ebx
    jmp prefix_transfer
.done:
    ret

; EBX = 0 save, 1 restore. Batch all bitwise copies in one graph.
prefix_transfer:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov r15,[prefix_vram]
    xor r12d,r12d
    mov r13,layers
    mov r14,state_ptrs
.layer:
    cmp qword [r13+QKV],0
    je .next
    mov rsi,[r14]
    mov rdx,[conv_bytes]
    call .copy
    mov rsi,[r14+8]
    mov rdx,[ssm_bytes]
    call .copy
.next:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer
    mov rsi,[s_ple_hist]
    imul rdx,[hc_dim],36
    call .copy
    mov rsi,[head_in]
    imul rdx,[hc_dim],4
    call .copy
    jmp flush_graph
.copy:
    mov rdi,r15
    add r15,rdx
    shr rdx,2
    test ebx,ebx
    jz emit_vram_copy
    xchg rdi,rsi
    jmp emit_vram_copy
