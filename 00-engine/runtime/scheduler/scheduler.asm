bits 64
default rel
%define SB_IMPLEMENTATION
%include "scheduler_abi.inc"

section .text

; sb_create(blocks, slots, max_tokens, bytes_per_kv, cache_nodes) -> arena* or NULL
sb_create:
    test edi,edi
    jz .bad
    cmp edi,1<<20
    ja .bad
    test esi,esi
    jz .bad
    cmp esi,65536
    ja .bad
    test edx,edx
    jz .bad
    cmp edx,1<<20
    ja .bad
    test ecx,ecx
    jz .bad
    cmp ecx,1<<20
    ja .bad
    cmp r8d,1<<20
    ja .bad
    mov edi,edi
    mov esi,esi
    mov edx,edx
    mov ecx,ecx
    mov r8d,r8d
    sub rsp,arena_size
    mov [rsp+arena.blocks],edi
    mov [rsp+arena.nfree],edi
    mov [rsp+arena.slots],esi
    mov [rsp+arena.limit],edx
    mov [rsp+arena.stride],ecx
    mov [rsp+arena.nodes],r8d
    mov [rsp+arena.node_free],r8d
    add edx,15
    shr edx,4
    mov [rsp+arena.pitch],edx
    mov eax,arena_size
%macro REGION 3
    mov [rsp+%1],rax
    imul r9,%2,%3
    add rax,r9
%endmacro
    REGION arena.last_used,rdi,8
    REGION arena.rows,rsi,seq_size
    lea r10,[r8+1]
    REGION arena.tree,r10,radix_size
    imul rdx,rsi
    REGION arena.tables,rdx,4
    REGION arena.stack,rdi,4
    REGION arena.refs,rdi,4
    REGION arena.cache_refs,rdi,4
    REGION arena.tokens,rdi,64
    shl rdi,4
    imul rdi,rcx
    mov [rsp+arena.kv],rax
    add rax,rdi
    mov [rsp+arena.bytes],rax
    mov rsi,rax
    xor edi,edi
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .map_fail
    mov r10,rax
    mov rdi,rax
    mov rsi,rsp
    mov ecx,arena_size/8
    rep movsq
    add rsp,arena_size
    mov dword [r10+arena.cursor],0
    mov qword [r10+arena.clock],0
    mov dword [r10+arena.node_top],0
    mov ecx,arena.stack
.reloc:
    add [r10+rcx],r10
    add ecx,8
    cmp ecx,arena_size
    jb .reloc
    mov rcx,[r10+arena.stack]
    mov edx,[r10+arena.blocks]
.free:
    dec edx
    mov [rcx+rdx*4],edx
    jnz .free
    mov rcx,[r10+arena.tree]
    mov edx,[r10+arena.nodes]
    test edx,edx
    jz .ok
    mov dword [r10+arena.node_top],1
.nodes:
    mov eax,edx
    shl rax,5
    lea esi,[rdx+1]
    cmp edx,[r10+arena.nodes]
    jne .link
    xor esi,esi
.link:
    mov [rcx+rax+radix.next],esi
    dec edx
    jnz .nodes
.ok:
    mov rax,r10
    ret
.map_fail:
    add rsp,arena_size
.bad:
    xor eax,eax
    ret

sb_destroy:
    mov rsi,[rdi+arena.bytes]
    mov eax,11
    syscall
    ret

; Internal address helpers. ESI = slot. EAX = block ID for node_addr only.
row_addr:
    imul eax,esi,seq_size
    add rax,[rdi+arena.rows]
    ret
table_addr:
    mov esi,esi
    mov eax,[rdi+arena.pitch]
    imul rax,rsi
    mov r10,[rdi+arena.tables]
    lea rax,[r10+rax*4]
    ret
node_addr:
    shl rax,5
    add rax,[rdi+arena.tree]
    ret
; Internal: EDX = valid position. Return physical token index in RAX.
physical_token:
    call table_addr
    mov ecx,edx
    shr ecx,4
    mov eax,[rax+rcx*4]
    shl eax,4
    and edx,15
    add eax,edx
    ret
sb_length:
    cmp esi,[rdi+arena.slots]
    jae invalid
    call row_addr
    mov eax,[rax+seq.len]
    ret
sb_free_blocks:
    mov eax,[rdi+arena.nfree]
    ret
sb_token:
    call sb_length
    cmp edx,eax
    jae invalid
    cmp esi,[rdi+arena.slots]
    jae invalid
    call physical_token
    mov r10,[rdi+arena.tokens]
    mov eax,[r10+rax*4]
    ret
sb_kv:
    call sb_length
    cmp edx,eax
    jae .bad
    cmp esi,[rdi+arena.slots]
    jae .bad
    call physical_token
    mov ecx,[rdi+arena.stride]
    imul rax,rcx
    add rax,[rdi+arena.kv]
    ret
.bad:
    xor eax,eax
    ret
invalid:
    mov rax,SB_INVALID
    ret

; Internal: take/drop an owning reference to physical page EAX.
retain:
    mov r10,[rdi+arena.refs]
    inc dword [r10+rax*4]
    ret
drop:
    mov r10,[rdi+arena.refs]
    dec dword [r10+rax*4]
    jnz .done
    mov r10,[rdi+arena.stack]
    mov ecx,[rdi+arena.nfree]
    mov [r10+rcx*4],eax
    inc dword [rdi+arena.nfree]
.done:
    ret
take:
    dec dword [rdi+arena.nfree]
    mov eax,[rdi+arena.nfree]
    mov r10,[rdi+arena.stack]
    mov eax,[r10+rax*4]
    jmp retain

; sb_extend(arena, slot, u32 *ids, byte *kv_or_null, count).
; Reserve capacity for the entire append before modifying the slot.
sb_extend:
    cmp esi,[rdi+arena.slots]
    jae invalid
    test r8d,r8d
    jz .empty
    test rdx,rdx
    jz invalid
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov rbx,rdi
    mov r12,rdx
    mov r13,rcx
    mov r14d,r8d
    call row_addr
    mov rbp,rax
    mov r15d,[rax+seq.len]
    call table_addr
    mov [rsp],rax
    lea rax,[r15+r14]
    mov ecx,[rbx+arena.limit]
    cmp rax,rcx
    ja .bad
    add eax,15
    shr eax,4
    lea ecx,[r15+15]
    shr ecx,4
    sub eax,ecx
    mov [rsp+8],eax
    mov dword [rsp+12],0
    test r15b,15
    jz .space
    mov ecx,r15d
    shr ecx,4
    mov r10,[rsp]
    mov eax,[r10+rcx*4]
    mov r10,[rdi+arena.refs]
    cmp dword [r10+rax*4],1
    je .space
    mov [rsp+16],eax
    inc dword [rsp+8]
    mov dword [rsp+12],1
.space:
    mov eax,[rsp+8]
    cmp [rbx+arena.nfree],eax
    jae .reserved
    mov rdi,rbx
    xor esi,esi
    call evict_leaf
    test eax,eax
    jnz .space
    mov rax,SB_FULL
    jmp .out
.reserved:
    cmp dword [rsp+12],0
    je .loop
    mov rdi,rbx
    call take
    mov edx,r15d
    shr edx,4
    mov r10,[rsp]
    mov [r10+rdx*4],eax
    shl eax,4
    mov edx,[rsp+16]
    shl edx,4
    mov r10,[rbx+arena.tokens]
    lea rdi,[r10+rax*4]
    lea rsi,[r10+rdx*4]
    mov ecx,r15d
    and ecx,15
    mov r8d,ecx
    rep movsd
    mov ecx,[rbx+arena.stride]
    imul rax,rcx
    imul rdx,rcx
    imul rcx,r8
    mov r10,[rbx+arena.kv]
    lea rdi,[r10+rax]
    lea rsi,[r10+rdx]
    rep movsb
    mov rdi,rbx
    mov eax,[rsp+16]
    call drop
.loop:
    mov edx,r15d
    shr edx,4
    mov r9,[rsp]
    test r15b,15
    jnz .exists
    mov rdi,rbx
    call take
    mov [r9+rdx*4],eax
.exists:
    mov eax,[r9+rdx*4]
    shl eax,4
    mov edx,r15d
    and edx,15
    add eax,edx
    mov r10,[rbx+arena.tokens]
    mov edx,[r12]
    mov [r10+rax*4],edx
    add r12,4
    mov ecx,[rbx+arena.stride]
    imul rax,rcx
    mov rdi,[rbx+arena.kv]
    add rdi,rax
    test r13,r13
    jz .zero
    mov rsi,r13
    add r13,rcx
    rep movsb
    jmp .advance
.zero:
    xor eax,eax
    rep stosb
.advance:
    inc r15d
    dec r14d
    jnz .loop
    mov [rbp+seq.len],r15d
    inc qword [rbp+seq.version]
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
    pop rbx
    pop rbp
    ret
.empty:
    xor eax,eax
    ret

; sb_truncate(arena, slot, length). Partial tails are fenced by seq.len.
sb_truncate:
    cmp esi,[rdi+arena.slots]
    jae invalid
    call row_addr
    cmp edx,[rax+seq.len]
    ja invalid
    je .ok
    mov r8d,[rax+seq.len]
    mov [rax+seq.len],edx
    inc qword [rax+seq.version]
    add r8d,15
    shr r8d,4
    lea r9d,[rdx+15]
    shr r9d,4
    call table_addr
    mov r11,rax
.loop:
    cmp r8d,r9d
    jbe .ok
    dec r8d
    mov eax,[r11+r8*4]
    call drop
    jmp .loop
.ok:
    xor eax,eax
    ret

; sb_clone(arena, dst, src, count) replaces dst with a pinned prefix of src.
; Validating the source before releasing dst makes replacement atomic.
sb_clone:
    cmp esi,[rdi+arena.slots]
    jae invalid
    cmp edx,[rdi+arena.slots]
    jae invalid
    push rbx
    push rbp
    push r12
    push r13
    mov ebx,esi
    mov ebp,edx
    mov r12d,ecx
    mov esi,ebp
    call sb_length
    cmp r12d,eax
    ja .bad
    mov esi,ebx
    mov edx,r12d
    cmp ebx,ebp
    je .trunc
    xor edx,edx
.trunc:
    call sb_truncate
    cmp ebx,ebp
    je .done
    mov esi,ebp
    call table_addr
    mov r13,rax
    mov esi,ebx
    call table_addr
    mov r11,rax
    lea r9d,[r12+15]
    shr r9d,4
    xor edx,edx
.copy:
    cmp edx,r9d
    jae .length
    mov eax,[r13+rdx*4]
    call retain
    mov [r11+rdx*4],eax
    inc edx
    jmp .copy
.length:
    call row_addr
    mov [rax+seq.len],r12d
    inc qword [rax+seq.version]
    xor eax,eax
    jmp .done
.bad:
    mov rax,SB_INVALID
.done:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%include "radix.inc"
%include "batch.inc"
%include "verify.inc"
section .note.GNU-stack noalloc noexec nowrite progbits
