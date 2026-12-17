; sb_admit(arena, slot, prompt_length, decode_steps). A restored prefix may
; already occupy this slot. Budgets are absolute after admission.
sb_admit:
    cmp esi,[rdi+arena.slots]
    jae invalid
    call row_addr
    cmp dword [rax+seq.active],0
    jne invalid
    cmp edx,[rax+seq.len]
    jb invalid
    add ecx,edx
    jc invalid
    cmp ecx,[rdi+arena.limit]
    ja invalid
    mov [rax+seq.prompt],edx
    mov [rax+seq.end],ecx
    cmp ecx,[rax+seq.len]
    setne byte [rax+seq.active]
    inc qword [rax+seq.version]
    xor eax,eax
    ret

; sb_plan(arena, out_work, row_capacity, token_budget, prefill_chunk)
; -> number of rows. Each visited slot appears at most once. Advance the
; scan cursor past the last emitted slot so a large prefill cannot starve
; other slots when budget is smaller than the active set.
sb_plan:
    test r8d,r8d
    jz invalid
    test edx,edx
    jz .empty
    test ecx,ecx
    jz .empty
    test rsi,rsi
    jz invalid
    push rbx
    push rbp
    push r12
    push r13
    mov rbx,rsi
    mov ebp,edx
    mov r12d,ecx
    mov r13d,[rdi+arena.slots]
    mov r9d,[rdi+arena.cursor]
    xor r11d,r11d
.scan:
    mov esi,r9d
    inc r9d
    cmp r9d,[rdi+arena.slots]
    jb .position
    xor r9d,r9d
.position:
    call row_addr
    cmp dword [rax+seq.active],0
    je .next
    mov ecx,[rax+seq.len]
    cmp ecx,[rax+seq.end]
    jae .next
    mov edx,[rax+seq.prompt]
    sub edx,ecx
    jbe .decode
    cmp edx,r8d
    cmova edx,r8d
    cmp edx,r12d
    cmova edx,r12d
    mov dword [rbx+work.kind],SB_PREFILL
    jmp .emit
.decode:
    mov edx,1
    mov dword [rbx+work.kind],SB_DECODE
.emit:
    mov [rbx+work.slot],esi
    mov [rbx+work.pos],ecx
    mov [rbx+work.count],edx
    mov rax,[rax+seq.version]
    mov [rbx+work.version],rax
    mov [rdi+arena.cursor],r9d
    add rbx,work_size
    inc r11d
    sub r12d,edx
    jz .done
    cmp r11d,ebp
    je .done
.next:
    dec r13d
    jnz .scan
.done:
    mov eax,r11d
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.empty:
    xor eax,eax
    ret

; sb_complete(arena, work*, token_ids, kv_or_null) -> 0 or a negative error.
; A failed reservation leaves work retryable. A stale completion changes nothing.
sb_complete:
    test rsi,rsi
    jz invalid
    mov r11,rsi
    mov esi,[r11+work.slot]
    cmp esi,[rdi+arena.slots]
    jae invalid
    call row_addr
    cmp dword [rax+seq.active],0
    je invalid
    mov r9,[r11+work.version]
    cmp [rax+seq.version],r9
    jne invalid
    mov r9d,[rax+seq.len]
    cmp [r11+work.pos],r9d
    jne invalid
    mov r8d,[r11+work.count]
    test r8d,r8d
    jz invalid
    cmp r9d,[rax+seq.prompt]
    jae .decode
    cmp dword [r11+work.kind],SB_PREFILL
    jne invalid
    add r9d,r8d
    jc invalid
    cmp r9d,[rax+seq.prompt]
    ja invalid
    jmp .append
.decode:
    cmp dword [r11+work.kind],SB_DECODE
    jne invalid
    cmp r8d,1
    jne invalid
    cmp r9d,[rax+seq.end]
    jae invalid
.append:
    push rax
    call sb_extend
    pop rdx
    test rax,rax
    jnz .done
    mov ecx,[rdx+seq.len]
    cmp ecx,[rdx+seq.end]
    jb .done
    mov dword [rdx+seq.active],0
.done:
    ret

; sb_release(arena, slot) cancels/finishes a request and releases all KV.
sb_release:
    cmp esi,[rdi+arena.slots]
    jae invalid
    call row_addr
    mov dword [rax+seq.active],0
    inc qword [rax+seq.version]
    xor edx,edx
    jmp sb_truncate
