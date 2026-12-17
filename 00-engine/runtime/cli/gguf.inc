; Checked cursor reader. Only header and directory pages of the read-only map
; are touched. Metadata strings are slices, never assumed to be NUL terminated.
section .rodata
value_width: db 1,1,2,2,4,4,4,1,0,0,8,8,8
; Elements and on-disk bytes per GGML block. Retired/reserved IDs have no codec.
quant: dw 1,4, 1,2, 32,18, 32,20, 0,0, 0,0, 32,22, 32,24, 32,34, 32,36
       dw 256,84, 256,110, 256,144, 256,176, 256,210, 256,292
       dw 256,66, 256,74, 256,98, 256,50, 32,18, 256,110, 256,82, 256,136
       dw 1,1, 1,2, 1,4, 1,8, 1,8, 256,56, 1,2, 0,0, 0,0, 0,0
       dw 256,54, 256,66, 0,0, 0,0, 0,0, 32,17, 64,36, 128,18, 64,18
quant_count equ ($-quant)/4
k_arch: db 'general.architecture',0
k_align: db 'general.alignment',0
k_split: db 'split.count',0
p_layers: db 'block_count',0
p_train: db 'context_length',0
p_embed: db 'embedding_length',0
p_heads: db 'attention.head_count',0
p_kv: db 'attention.head_count_kv',0
p_key: db 'attention.key_length',0
p_val: db 'attention.value_length',0
p_interval: db 'full_attention_interval',0
p_recur: db 'attention.recurrent_layers',0
p_state: db 'ssm.state_size',0
p_group: db 'ssm.group_count',0
p_rank: db 'ssm.time_step_rank',0
p_conv: db 'ssm.conv_kernel',0
param_keys: dq p_layers,p_train,p_embed,p_heads,p_kv,p_key,p_val,p_interval,p_recur,p_state,p_group,p_rank,p_conv
param_count equ ($-param_keys)/8
unknown: db 'unknown',0
section .data
alignment: dq 32
shards: dq 1
section .bss
file_base: resq 1
file_size: resq 1
file_end: resq 1
version: resq 1
ntensor: resq 1
nmeta: resq 1
meta_index: resq 1
records: resq 1                    ; 32-byte records {offset,length,layer,reserved}
arch_ptr: resq 1
arch_len: resq 1
params: resq param_count
tensor_bytes: resq 1
payload: resq 1
data_offset: resq 1
dims: resq 4
big_endian: resb 1
unknown_type: resb 1
statbuf: resb STAT_SIZE

section .text
; take(rax bytes), cursor r12 -> rsi at start. rax retained.
gg_take:
    mov rsi,[file_end]
    sub rsi,r12
    cmp rax,rsi
    ja gguf_error
    mov rsi,r12
    add r12,rax
    ret
gg_u32:
    mov eax,4
    call gg_take
load32:
    mov eax,[rsi]
    cmp byte [big_endian],0
    je .ret
    bswap eax
.ret:
    ret
gg_u64:
    mov eax,8
    call gg_take
load64:
    mov rax,[rsi]
    cmp byte [big_endian],0
    je .ret
    bswap rax
.ret:
    ret
gg_string:
    call gg_u64
    jmp gg_take

; edi = type, r8d = remaining nesting depth.
skip_value:
    cmp edi,12
    ja gguf_error
    cmp edi,8
    je gg_string
    cmp edi,9
    je .array
    movzx eax,byte [value_width+rdi]
    jmp gg_take
.array:
    test r8d,r8d
    jz gguf_error
    call gg_u32
    cmp eax,12
    ja gguf_error
    push rax
    call gg_u64
    pop rdi
    cmp edi,8
    je .iter
    cmp edi,9
    je .iter
    movzx ecx,byte [value_width+rdi]
    mul rcx
    jc gguf_error
    jmp gg_take
.iter:
    test rax,rax
    jz .done
    push rbx
    push rbp
    mov rbx,rax
    mov ebp,edi
    dec r8d
.next:
    mov edi,ebp
    call skip_value
    dec rbx
    jnz .next
    inc r8d
    pop rbp
    pop rbx
.done:
    ret

; Read integer payload at rsi of type edi. Values above INT64_MAX and
; negative geometry values cannot describe a usable size.
meta_integer:
    cmp edi,1
    jbe .byte
    cmp edi,3
    jbe .word
    cmp edi,5
    jbe .dword
    cmp edi,7
    je .byte
    cmp edi,10
    je .qword
    cmp edi,11
    jne plan_error
.qword:
    call load64
    test rax,rax
    js plan_error
    ret
.dword:
    call load32
    cmp edi,5
    jne .ready
    test eax,eax
    js plan_error
.ready:
    ret
.word:
    movzx eax,word [rsi]
    cmp byte [big_endian],0
    je .word_order
    xchg al,ah
.word_order:
    cmp edi,3
    jne .ready
    test ax,ax
    js plan_error
    ret
.byte:
    movzx eax,byte [rsi]
    cmp edi,1
    jne .ready
    test al,al
    js plan_error
    ret

read_gguf:
    mov rdi,[model]
    call sys_openat_ro
    test rax,rax
    js file_error
    mov rbx,rax
    mov rdi,rax
    mov esi,statbuf
    call sys_fstat
    test rax,rax
    js file_error
    mov rdi,[statbuf+STAT_ST_SIZE]
    mov [file_size],rdi
    cmp rdi,24
    jb gguf_error
    mov rsi,rbx
    call sys_mmap_file
    test rax,rax
    js file_error
    mov [file_base],rax
    mov r12,rax
    add rax,[file_size]
    jc gguf_error
    mov [file_end],rax
    mov rdi,rbx
    call sys_close
    mov eax,4
    call gg_take
    cmp dword [rsi],'GGUF'
    jne gguf_error
    call gg_u32
    cmp eax,0x02000000
    je .swap_version
    cmp eax,0x03000000
    jne .version
.swap_version:
    mov byte [big_endian],1
    bswap eax
.version:
    cmp eax,2
    jb gguf_error
    cmp eax,3
    ja gguf_error
    mov [version],rax
    call gg_u64
    mov [ntensor],rax
    call gg_u64
    mov [nmeta],rax
    ; Bound index allocations by the minimum number of bytes each record needs.
    mov rcx,13
    mul rcx
    jc gguf_error
    cmp rax,[file_size]
    ja gguf_error
    imul rdi,[nmeta],24
    jo gguf_error
    test rdi,rdi
    jz .no_meta
    call sys_mmap_anon
    test rax,rax
    js file_error
    mov [meta_index],rax
    mov r14,rax
    mov r15,[nmeta]
.meta:
    call gg_string
    mov [r14],rsi
    mov [r14+8],rax
    mov [r14+16],r12
    call gg_u32
    mov edi,eax
    mov r8d,64
    call skip_value
    mov rdi,[r14]
    mov rcx,[r14+8]
    mov rsi,k_arch
    call slice_eq
    je .arch
    mov rsi,k_align
    call slice_eq
    je .alignment
    mov rsi,k_split
    call slice_eq
    jne .advance
    mov rsi,[r14+16]
    call load32
    mov edi,eax
    add rsi,4
    call meta_integer
    mov [shards],rax
    jmp .advance
.alignment:
    mov rsi,[r14+16]
    call load32
    cmp eax,4
    jne gguf_error
    add rsi,4
    call load32
    test eax,eax
    jz gguf_error
    lea ecx,[rax-1]
    test eax,ecx
    jnz gguf_error
    mov [alignment],rax
    jmp .advance
.arch:
    cmp qword [arch_ptr],0
    jne gguf_error
    mov rsi,[r14+16]
    call load32
    cmp eax,8
    jne gguf_error
    add rsi,4
    call load64
    mov [arch_len],rax
    add rsi,8
    mov [arch_ptr],rsi
.advance:
    add r14,24
    dec r15
    jnz .meta
    call index_parameters
.no_meta:
    imul rdi,[ntensor],32
    jo gguf_error
    cmp rdi,[file_size]
    ja gguf_error
    test rdi,rdi
    jz .end_header
    call sys_mmap_anon
    test rax,rax
    js file_error
    mov [records],rax
    mov r14,rax
    mov r15,[ntensor]
.tensor:
    call gg_string
    call tensor_layer
    mov [r14+16],rax
    call gg_u32
    test eax,eax
    jz gguf_error
    cmp eax,4
    ja gguf_error
    mov ebp,eax
    xor ebx,ebx
.dim:
    call gg_u64
    test rax,rax
    jle gguf_error
    mov [dims+rbx*8],rax
    inc ebx
    cmp ebx,ebp
    jb .dim
    call gg_u32
    cmp eax,quant_count
    jae .unknown
    movzx ecx,word [quant+rax*4]
    test ecx,ecx
    jz .unknown
    movzx ebx,word [quant+rax*4+2]
    mov rax,[dims]
    xor edx,edx
    div rcx
    test rdx,rdx
    jnz gguf_error
    mul rbx
    jc gguf_error
    mov ebx,1
.size:
    cmp ebx,ebp
    jae .got_size
    mul qword [dims+rbx*8]
    jc gguf_error
    inc ebx
    jmp .size
.got_size:
    mov [r14+8],rax
    add [tensor_bytes],rax
    jc gguf_error
    jmp .offset
.unknown:
    mov byte [unknown_type],1
.offset:
    call gg_u64
    mov [r14],rax
    mov rcx,[alignment]
    dec rcx
    test rax,rcx
    jnz gguf_error
    add r14,32
    dec r15
    jnz .tensor
.end_header:
    mov rax,r12
    sub rax,[file_base]
    mov rdx,[alignment]
    lea rcx,[rdx-1]
    add rax,rcx
    jc gguf_error
    neg rdx
    and rax,rdx
    cmp qword [ntensor],0
    jne .data
    cmp rax,[file_size]
    cmova rax,[file_size]
.data:
    mov [data_offset],rax
    mov rcx,[file_size]
    sub rcx,rax
    jc gguf_error
    mov [payload],rcx
    call sort_records
    xor edx,edx
    mov rdi,[records]
    mov rcx,[ntensor]
.validate:
    test rcx,rcx
    jz .done
    mov rax,[rdi]
    cmp rax,rdx
    jb gguf_error
    add rax,[rdi+8]
    jc gguf_error
    cmp rax,[payload]
    ja gguf_error
    mov rdx,rax
    add rdi,32
    dec rcx
    jmp .validate
.done:
    ret

; Parse blk.<decimal>.<name> in the bounded tensor-name slice. Other
; tensors, including token embeddings and output heads, reside on device 0.
tensor_layer:
    cmp rax,6
    jb .global
    cmp dword [rsi],'blk.'
    jne .global
    lea rcx,[rsi+rax]
    add rsi,4
    xor eax,eax
    cmp byte [rsi],'.'
    je .global
.loop:
    cmp rsi,rcx
    jae .global
    movzx edx,byte [rsi]
    cmp dl,'.'
    je .done
    sub edx,'0'
    cmp edx,9
    ja .global
    imul rax,10
    jo gguf_error
    add rax,rdx
    js gguf_error
    inc rsi
    jmp .loop
.global:
    mov rax,-1
.done:
    ret

index_parameters:
    mov r14,[meta_index]
    mov r15,[nmeta]
.each:
    mov rdi,[r14]
    mov rsi,[arch_ptr]
    mov rcx,[arch_len]
    cmp [r14+8],rcx
    jbe .next
    test rcx,rcx
    jz .next
    repe cmpsb
    jne .next
    cmp byte [rdi],'.'
    jne .next
    inc rdi
    mov rcx,[r14+8]
    sub rcx,[arch_len]
    dec rcx
    xor ebx,ebx
.key:
    mov rsi,[param_keys+rbx*8]
    call slice_eq
    je .save
    inc ebx
    cmp ebx,param_count
    jb .key
    jmp .next
.save:
    cmp qword [params+rbx*8],0
    jne gguf_error
    mov rax,[r14+16]
    mov [params+rbx*8],rax
.next:
    add r14,24
    dec r15
    jnz .each
    ret

; A tensor directory need not be in file-offset order. Heap-sort a private
; copy so overlap checks and padded layer footprints work for shuffled exports.
sort_records:
    mov r10,[records]
    mov r9,[ntensor]
    cmp r9,2
    jb .done
    mov r8,r9
    shr r8,1
.build:
    dec r8
    mov rax,r8
    call .sift
    test r8,r8
    jnz .build
.pop:
    dec r9
    mov rsi,r9
    shl rsi,5
    add rsi,r10
    mov rdi,r10
    call .swap
    xor eax,eax
    call .sift
    cmp r9,1
    ja .pop
.done:
    ret
.sift:
    lea rcx,[rax*2+1]
    cmp rcx,r9
    jae .done
    mov rsi,rcx
    shl rsi,5
    add rsi,r10
    lea rdx,[rcx+1]
    cmp rdx,r9
    jae .child
    mov rdx,[rsi+32]
    cmp rdx,[rsi]
    jbe .child
    inc rcx
    add rsi,32
.child:
    mov rdi,rax
    shl rdi,5
    add rdi,r10
    mov rdx,[rdi]
    cmp rdx,[rsi]
    jae .done
    call .swap
    mov rax,rcx
    jmp .sift
.swap:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rdi]
    movdqu xmm3,[rdi+16]
    movdqu [rsi],xmm2
    movdqu [rsi+16],xmm3
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm1
    ret

%macro FIELD_NUM 2
    mov rsi,%1
    mov edi,1
    call write_cstr
    mov rsi,%2
    mov edi,1
    call write_u64
    mov rsi,lf
    mov edi,1
    call write_cstr
%endmacro
section .rodata
l_arch: db 'architecture=',0
l_version: db 'gguf_version=',0
l_tensors: db 'tensors=',0
l_metadata: db 'metadata_entries=',0
l_weights: db 'tensor_bytes=',0
l_data: db 'data_offset=',0
l_payload: db 'data_region_bytes=',0
l_file: db 'file_bytes=',0
l_alignment: db 'alignment=',0
l_shards: db 'shard_count=',0
l_unknown: db 'tensor_bytes=unknown',10,0
section .text
inspect:
    mov edi,1
    mov esi,l_arch
    call write_cstr
    mov rsi,[arch_ptr]
    mov rdx,[arch_len]
    test rdx,rdx
    jnz .have
    mov esi,unknown
    mov edx,7
.have:
    ; Architecture names are displayed as a single, terminal-safe field.
    xor ebx,ebx
.check:
    cmp rbx,rdx
    jae .show
    cmp byte [rsi+rbx],32
    jb gguf_error
    cmp byte [rsi+rbx],127
    jae gguf_error
    inc rbx
    jmp .check
.show:
    mov edi,1
    call sys_write_all
    mov edi,1
    mov esi,lf
    call write_cstr
    FIELD_NUM l_version,[version]
    FIELD_NUM l_file,[file_size]
    FIELD_NUM l_metadata,[nmeta]
    FIELD_NUM l_tensors,[ntensor]
    FIELD_NUM l_alignment,[alignment]
    FIELD_NUM l_data,[data_offset]
    FIELD_NUM l_payload,[payload]
    FIELD_NUM l_shards,[shards]
    cmp byte [unknown_type],0
    jne .unknown
    FIELD_NUM l_weights,[tensor_bytes]
    jmp success
.unknown:
    mov edi,1
    mov esi,l_unknown
    call write_cstr
    jmp success
