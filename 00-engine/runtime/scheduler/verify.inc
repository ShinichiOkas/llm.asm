; A verifier may stage KV beyond the committed cursor. Check the accepted
; range before publishing it for a scheduled slot. EDX=base, ECX=end.
verify_window:
    call row_addr
    cmp dword [rax+seq.active],0
    je .ok
    cmp edx,[rax+seq.prompt]
    jb .invalid
    cmp ecx,[rax+seq.end]
    ja .invalid
.ok:
    clc
    ret
.invalid:
    stc
    ret

; RDI=arena, ESI=slot. Unscheduled rows have no admission to retire.
retire_verified:
    call row_addr
    mov ecx,[rax+seq.len]
    cmp ecx,[rax+seq.end]
    jb .done
    mov dword [rax+seq.active],0
.done:
    ret

; sb_verify_tree(arena, dst, base, tree_draft*, verdict*) -> 0 or SB_INVALID.
; Target model has evaluated every candidate branch. Its KV lives in branch
; slots; dst may already contain an optimistic suffix. Adopt only a path
; whose proposals equal the target argmax at every preceding node.
sb_verify_tree:
    cmp esi,[rdi+arena.slots]
    jae invalid
    test rcx,rcx
    jz invalid
    test r8,r8
    jz invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov rbx,rdi
    mov ebp,esi
    mov r12d,edx
    mov [rsp],r8
    mov r13,[rcx+tree_draft.nodes]
    mov r14d,[rcx+tree_draft.count]
    mov r15d,[rcx+tree_draft.root_next]
    test r14d,r14d
    jz .source
    test r13,r13
    jz .bad
.source:
    call sb_length
    cmp r12d,eax
    ja .bad
    mov r9d,NO_PARENT
    mov dword [rsp+8],0           ; accepted count
    mov [rsp+12],ebp              ; source selected by latest accepted child
    xor ecx,ecx
.scan:
    cmp ecx,r14d
    jae .validate_path
    mov eax,ecx
    shl rax,4
    add rax,r13
    mov edx,[rax+candidate.parent]
    cmp edx,NO_PARENT
    je .topological
    cmp edx,ecx
    jae .bad
.topological:
    mov esi,[rax+candidate.slot]
    cmp esi,[rbx+arena.slots]
    jae .bad
    cmp edx,r9d
    jne .next
    cmp [rax+candidate.token],r15d
    jne .next
    mov r9d,ecx
    inc dword [rsp+8]
    mov [rsp+12],esi
    mov r15d,[rax+candidate.next_id]
.next:
    inc ecx
    jmp .scan
.validate_path:
    mov [rsp+16],r9d
    mov esi,[rsp+12]
    mov rdi,rbx
    call sb_length
    mov edx,[rsp+8]
    add rdx,r12
    cmp rax,rdx
    jb .bad
    mov [rsp+20],edx
    ; Independent slots must represent the same committed token history.
    cmp ebp,[rsp+12]
    je .ancestors
    xor r14d,r14d
.prefix:
    cmp r14d,r12d
    jae .ancestors
    mov rdi,rbx
    mov esi,ebp
    mov edx,r14d
    call sb_token
    mov [rsp+24],eax
    mov esi,[rsp+12]
    mov edx,r14d
    call sb_token
    cmp eax,[rsp+24]
    jne .bad
    inc r14d
    jmp .prefix
.ancestors:
    mov r14d,[rsp+20]
.path:
    mov eax,[rsp+16]
    cmp eax,NO_PARENT
    je .commit
    shl rax,4
    add rax,r13
    mov ecx,[rax+candidate.parent]
    mov [rsp+16],ecx
    mov ecx,[rax+candidate.token]
    mov [rsp+24],ecx
    dec r14d
    mov esi,[rsp+12]
    mov edx,r14d
    call sb_token
    cmp eax,[rsp+24]
    jne .bad
    jmp .path
.commit:
    mov esi,ebp
    mov edx,r12d
    mov ecx,[rsp+20]
    call verify_window
    jc .bad
    mov edx,[rsp+12]
    call sb_clone
    mov esi,ebp
    call retire_verified
    mov r8,[rsp]
    mov edx,[rsp+8]
    mov [r8+verdict.accepted],edx
    mov [r8+verdict.next_id],r15d
    mov dword [r8+verdict.draws],0
    xor eax,eax
    jmp .out
.bad:
    mov rax,SB_INVALID
.out:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Internal unbiased uniform integer in [0, ECX). RBX = sample_draft,
; R15D = consumed random words. Carries only on stream exhaustion.
bounded_draw:
    mov eax,ecx
    neg eax
    xor edx,edx
    div ecx                       ; threshold = 2^32 mod bound
    mov r8d,edx
    mov r9,[rbx+sample_draft.random]
.retry:
    cmp r15d,[rbx+sample_draft.nrandom]
    jae .exhausted
    mov eax,[r9+r15*4]
    inc r15d
    cmp eax,r8d
    jb .retry
    xor edx,edx
    div ecx
    mov eax,edx
    clc
    ret
.exhausted:
    stc
    ret

; sb_verify_sample(arena, dst, base, sample_draft*, verdict*).
; Draws min(1,p[x]/q[x]) exactly with integer masses. On rejection, draw
; from normalized max(p-q,0); on full acceptance, draw the target bonus.
; The count draft IDs & their KV are already staged in dst[base:].
; No state or verdict mutation on invalid inputs or exhausted randomness.
sb_verify_sample:
    cmp esi,[rdi+arena.slots]
    jae invalid
    test rcx,rcx
    jz invalid
    test r8,r8
    jz invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    mov [rsp],rdi
    mov [rsp+8],esi
    mov [rsp+12],edx
    mov [rsp+16],r8
    mov rbx,rcx
    mov ebp,[rbx+sample_draft.vocab]
    test ebp,ebp
    jz .bad
    cmp ebp,1<<20
    ja .bad
    mov r12,[rbx+sample_draft.p]
    mov r13,[rbx+sample_draft.q]
    test r12,r12
    jz .bad
    cmp dword [rbx+sample_draft.nrandom],0
    je .shape
    cmp qword [rbx+sample_draft.random],0
    je .bad
.shape:
    call sb_length
    mov edx,[rsp+12]
    mov ecx,[rbx+sample_draft.count]
    add rdx,rcx
    cmp rax,rdx
    jne .bad
    test ecx,ecx
    jz .start
    test r13,r13
    jz .bad
.start:
    xor r14d,r14d                  ; accepted
    xor r15d,r15d                  ; consumed words
.step:
    xor eax,eax
    xor edx,edx
    xor r8d,r8d                    ; target mass
    xor r9d,r9d                    ; draft mass
    xor r10d,r10d                  ; positive residual mass
    cmp r14d,[rbx+sample_draft.count]
    je .bonus_total
.mass:
    mov ecx,[r12+rax*4]
    mov edx,[r13+rax*4]
    add r8,rcx
    add r9,rdx
    sub ecx,edx
    jbe .next_mass
    add r10,rcx
.next_mass:
    inc eax
    cmp eax,ebp
    jb .mass
    cmp r8,r9
    jne .bad
    mov eax,0xffffffff
    cmp r8,rax
    ja .bad
    mov [rsp+24],r10d
    mov rdi,[rsp]
    mov esi,[rsp+8]
    mov edx,[rsp+12]
    add edx,r14d
    call sb_token
    cmp rax,rbp
    jae .bad
    mov ecx,[r13+rax*4]
    test ecx,ecx
    jz .bad
    mov edx,[r12+rax*4]
    cmp edx,ecx
    jae .accept
    mov [rsp+28],edx
    call bounded_draw
    jc .random_fail
    cmp eax,[rsp+28]
    jae .residual
.accept:
    inc r14d
    lea r12,[r12+rbp*4]
    lea r13,[r13+rbp*4]
    jmp .step
.bonus_total:
    mov ecx,[r12+rax*4]
    add r8,rcx
    inc eax
    cmp eax,ebp
    jb .bonus_total
    test r8,r8
    jz .bad
    mov eax,0xffffffff
    cmp r8,rax
    ja .bad
    mov ecx,r8d
    xor r13d,r13d                  ; sample target only
    jmp .sample
.residual:
    mov ecx,[rsp+24]
.sample:
    call bounded_draw
    jc .random_fail
    xor ecx,ecx
.pick:
    mov edx,[r12+rcx*4]
    test r13,r13
    jz .bucket
    sub edx,[r13+rcx*4]
    jbe .skip
.bucket:
    cmp eax,edx
    jb .commit
    sub eax,edx
.skip:
    inc ecx
    jmp .pick
.commit:
    mov [rsp+32],ecx
    mov rdi,[rsp]
    mov esi,[rsp+8]
    mov edx,[rsp+12]
    lea ecx,[rdx+r14]
    call verify_window
    jc .bad
    mov edx,ecx
    call sb_truncate
    call retire_verified
    mov r8,[rsp+16]
    mov [r8+verdict.accepted],r14d
    mov eax,[rsp+32]
    mov [r8+verdict.next_id],eax
    mov [r8+verdict.draws],r15d
    xor eax,eax
    jmp .out
.bad:
    mov rax,SB_INVALID
    jmp .out
.random_fail:
    mov rax,SB_RANDOM
.out:
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
