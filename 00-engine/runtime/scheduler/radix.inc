; Each radix edge spans 1..16 tokens and ends at or before a page boundary.
; The backing physical page contains the entire prefix within that page.
; Multiple sibling suffixes can therefore diverge inside the same logical page.

; edge_compare(arena, parent, ids at parent.depth, remaining)
; -> EAX child (0 for miss), EDX matching token count on that edge.
edge_compare:
    mov eax,esi
    call node_addr
    mov r8d,[rax+radix.depth]
    mov r9d,[rax+radix.child]
    mov r11,rdx
.sibling:
    test r9d,r9d
    jz .miss
    mov eax,r9d
    call node_addr
    mov edx,[rax+radix.phys]
    shl edx,4
    mov esi,r8d
    and esi,15
    add edx,esi
    mov r10,[rdi+arena.tokens]
    lea r10,[r10+rdx*4]
    mov edx,[r11]
    cmp edx,[r10]
    je .found
    mov r9d,[rax+radix.next]
    jmp .sibling
.found:
    mov esi,[rax+radix.depth]
    sub esi,r8d
    cmp esi,ecx
    cmova esi,ecx
    mov edx,1
.compare:
    cmp edx,esi
    jae .hit
    mov eax,[r11+rdx*4]
    cmp eax,[r10+rdx*4]
    jne .hit
    inc edx
    jmp .compare
.hit:
    mov eax,r9d
    call node_addr
    call touch_node
    mov eax,r9d
    ret
.miss:
    xor eax,eax
    xor edx,edx
    ret

; A physical page may back several compressed edges after a split. Touch
; the page on any edge hit so trimming a cold suffix cannot evict a hot page.
touch_node:
    inc qword [rdi+arena.clock]
    mov r10,[rdi+arena.clock]
    mov [rax+radix.touched],r10
    mov r11d,[rax+radix.phys]
    mov r8,[rdi+arena.last_used]
    mov [r8+r11*8],r10
    ret

; new_node(arena, parent, depth, physical page) -> node ID. Requires capacity.
new_node:
    mov eax,[rdi+arena.node_top]
    mov r9d,eax
    call node_addr
    mov r8d,[rax+radix.next]
    mov [rdi+arena.node_top],r8d
    dec dword [rdi+arena.node_free]
    mov [rax+radix.parent],esi
    mov dword [rax+radix.child],0
    mov [rax+radix.depth],edx
    mov [rax+radix.phys],ecx
    mov dword [rax+radix.used],1
    call touch_node
    mov r11,rax
    mov eax,esi
    call node_addr
    mov r8d,[rax+radix.child]
    mov [r11+radix.next],r8d
    mov [rax+radix.child],r9d
    mov eax,ecx
    call retain
    mov r10,[rdi+arena.cache_refs]
    inc dword [r10+rax*4]
    mov eax,r9d
    ret

; Remove node ESI from parent's linked child list, preserving its subtree.
unlink_node:
    mov eax,esi
    call node_addr
    mov r8d,[rax+radix.next]
    mov eax,[rax+radix.parent]
    call node_addr
    lea r10,[rax+radix.child]
.search:
    mov eax,[r10]
    cmp eax,esi
    je .unlink
    call node_addr
    lea r10,[rax+radix.next]
    jmp .search
.unlink:
    mov [r10],r8d
    ret

; evict_leaf(arena, protected_node) -> 1 if one edge was removed.
; Never detach live slots' physical pages or ancestors of retained paths.
evict_leaf:
    push rbx
    push rbp
    mov ebp,esi
    mov r11,-1                    ; oldest physical page
    mov r9,-1                     ; oldest edge within that page
    xor ebx,ebx
    mov edx,[rdi+arena.nodes]
.scan:
    test edx,edx
    jz .selected
    cmp edx,ebp
    je .next
    mov eax,edx
    call node_addr
    cmp dword [rax+radix.used],0
    je .next
    cmp dword [rax+radix.child],0
    jne .next
    mov ecx,[rax+radix.phys]
    mov r10,[rdi+arena.refs]
    mov esi,[r10+rcx*4]
    mov r10,[rdi+arena.cache_refs]
    cmp esi,[r10+rcx*4]
    jne .next
    mov r10,[rdi+arena.last_used]
    mov r10,[r10+rcx*8]
    cmp r10,r11
    ja .next
    jb .older
    cmp r9,[rax+radix.touched]
    jbe .next
.older:
    mov r11,r10
    mov r9,[rax+radix.touched]
    mov ebx,edx
.next:
    dec edx
    jmp .scan
.selected:
    test ebx,ebx
    jz .done
    mov esi,ebx
    call unlink_node
    mov eax,ebx
    call node_addr
    mov dword [rax+radix.used],0
    mov ecx,[rdi+arena.node_top]
    mov [rax+radix.next],ecx
    mov [rdi+arena.node_top],ebx
    inc dword [rdi+arena.node_free]
    mov eax,[rax+radix.phys]
    mov r10,[rdi+arena.cache_refs]
    dec dword [r10+rax*4]
    call drop
.done:
    xor eax,eax
    test ebx,ebx
    setnz al
    pop rbp
    pop rbx
    ret

; sb_evict(arena) -> 1 physical page reclaimed, 0 when no eligible leaf remains.
sb_evict:
    push rbx
    mov ebx,[rdi+arena.nfree]
.loop:
    xor esi,esi
    call evict_leaf
    test eax,eax
    jz .done
    cmp ebx,[rdi+arena.nfree]
    je .loop
.done:
    pop rbx
    ret

; sb_publish(arena, slot) -> cached prefix length. A full pinned tree may
; retain only a prefix. Insertion never disturbs that slot.
sb_publish:
    cmp esi,[rdi+arena.slots]
    jae invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov rbx,rdi
    call row_addr
    mov r15d,[rax+seq.len]
    call table_addr
    mov r12,rax
    xor r13d,r13d                 ; current parent
    xor r14d,r14d                 ; matched prefix length
.walk:
    cmp r14d,r15d
    jae .done
    mov eax,r14d
    shr eax,4
    mov ebp,[r12+rax*4]           ; input physical page
    mov eax,ebp
    shl eax,4
    mov ecx,r14d
    and ecx,15
    add eax,ecx
    mov rdx,[rbx+arena.tokens]
    lea rdx,[rdx+rax*4]
    mov ecx,r15d
    sub ecx,r14d
    mov rdi,rbx
    mov esi,r13d
    call edge_compare
    test eax,eax
    jz .insert
    mov [rsp],eax                 ; matched child
    add r14d,edx
    call node_addr
    cmp r14d,r15d                 ; may end in the middle of an existing edge
    je .done
    cmp r14d,[rax+radix.depth]
    jne .split
    mov r13d,[rsp]
    jmp .walk
.split:
    ; The existing child needs a new parent at the point of divergence.
    cmp dword [rbx+arena.node_free],0
    jne .split_room
    mov esi,[rsp]
    call evict_leaf
    test eax,eax
    jz .done
.split_room:
    mov esi,[rsp]
    call unlink_node
    mov eax,[rsp]
    call node_addr
    mov ecx,[rax+radix.phys]
    mov edx,r14d
    mov esi,r13d
    call new_node
    mov r13d,eax
    call node_addr
    mov edx,[rsp]
    mov [rax+radix.child],edx
    mov eax,edx
    call node_addr
    mov [rax+radix.parent],r13d
    mov dword [rax+radix.next],0
.insert:
    cmp dword [rbx+arena.node_free],0
    jne .room
    mov esi,r13d
    call evict_leaf
    test eax,eax
    jz .done
.room:
    ; A mismatch stays inside the current physical page.
    mov edx,r14d
    or edx,15
    inc edx
    cmp edx,r15d
    cmova edx,r15d
    mov r14d,edx
    mov ecx,ebp
    mov esi,r13d
    call new_node
    mov r13d,eax
    jmp .walk
.done:
    mov eax,r14d
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; sb_match(arena, empty_dst, ids, count) -> longest cached prefix length.
; Take exactly one reference per logical page, even across split edges.
sb_match:
    cmp esi,[rdi+arena.slots]
    jae invalid
    cmp ecx,[rdi+arena.limit]
    ja invalid
    test ecx,ecx
    jz .valid
    test rdx,rdx
    jz invalid
.valid:
    call row_addr
    cmp dword [rax+seq.len],0
    jne invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [rsp],rax
    mov rbx,rdi
    mov rbp,rdx
    mov r15d,ecx
    call table_addr
    mov r12,rax
    xor r13d,r13d
    xor r14d,r14d
.walk:
    cmp r14d,r15d
    jae .done
    mov ecx,r15d
    sub ecx,r14d
    lea rdx,[rbp+r14*4]
    mov esi,r13d
    call edge_compare
    test eax,eax
    jz .done
    mov r13d,eax
    call node_addr
    mov r11d,[rax+radix.phys]
    mov r9d,r14d
    shr r9d,4
    test r14b,15
    jz .pin
    mov eax,[r12+r9*4]
    cmp eax,r11d
    je .advance
    call drop
.pin:
    mov eax,r11d
    call retain
    mov [r12+r9*4],eax
.advance:
    add r14d,edx
    mov eax,r13d
    call node_addr
    cmp r14d,[rax+radix.depth]
    je .walk
.done:
    mov rax,[rsp]
    mov [rax+seq.len],r14d
    inc qword [rax+seq.version]
    mov eax,r14d
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
