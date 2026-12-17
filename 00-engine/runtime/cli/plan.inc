section .rodata
l_layout_dense: db 'weight_layout=phase07-native',10,0
l_layout_hybrid: db 'weight_layout=phase08-padded-gguf',10,'native_kv_dtype=fp32',10,0
l_layout_packed: db 'weight_layout=packed-tensors',10,0
l_nlayers: db 'layers=',0
l_full: db 'attention_layers=',0
l_weight: db 'weight_bytes=',0
l_state: db 'recurrent_state_bytes=',0
l_kv16: db 'kv_fp16_bytes_per_token=',0
l_kv32: db 'kv_fp32_bytes_per_token=',0
l_cap: db 'training_context=',0
l_ctx: db 'requested_context=',0
l_kv_total16: db 'kv_fp16_bytes=',0
l_kv_total32: db 'kv_fp32_bytes=',0
l_cards: db 'plan_cards=',0
l_card: db 'card=',0
l_capacity: db 'capacity_bytes=',0
l_fixed: db 'weights_state_reserve_bytes=',0
l_req16: db 'required_fp16_bytes=',0
l_req32: db 'required_fp32_bytes=',0
l_max16: db 'max_context_fp16=',0
l_max32: db 'max_context_fp32=',0
l_native_max: db 'native_context_ceiling_fp32=',0
l_fit16: db 'fits_fp16=',0
l_fit32: db 'fits_fp32=',0
section .bss
layer_count: resq 1
train_limit: resq 1
geometry: resq 1                  ; per layer: weight bytes, FP16 KV/token, FP32 state
global_weight: resq 1
total_weight: resq 1
total_state: resq 1
total_kv: resq 1
full_layers: resq 1
card_fixed: resq MAX_CARDS
card_kv: resq MAX_CARDS
max16: resq 1
max32: resq 1
required16: resq 1
required32: resq 1
section .text
; Parameter slot edi, layer r14. A scalar or a per-layer array is accepted.
; Missing values return zero, allowing the caller to apply GGUF defaults.
parameter:
    mov rsi,[params+rdi*8]
    test rsi,rsi
    jz .missing
    call load32
    mov edi,eax
    add rsi,4
    cmp edi,9
    jne meta_integer
    call load32
    cmp eax,12
    ja plan_error
    mov edi,eax
    add rsi,4
    call load64
    cmp rax,[layer_count]
    jne plan_error
    cmp r14,rax
    jae plan_error
    add rsi,8
    movzx ecx,byte [value_width+rdi]
    imul rcx,r14
    add rsi,rcx
    jmp meta_integer
.missing:
    xor eax,eax
    ret

%macro REQUIRED_VALUE 1
    mov edi,%1
    call parameter
    test rax,rax
    jz plan_error
%endmacro
%macro PRODUCT 1
    mul %1
    jc plan_error
%endmacro
plan:
    cmp byte [known_arch],0
    je plan_error
    cmp byte [unknown_type],0
    jne plan_error
    cmp qword [ntensor],0
    je plan_error
    xor r14d,r14d
    REQUIRED_VALUE 0
    cmp rax,65536                   ; bound planner work on untrusted scalar metadata
    ja plan_error
    mov [layer_count],rax
    imul rdi,rax,24
    jo plan_error
    call sys_mmap_anon
    test rax,rax
    js plan_error
    mov [geometry],rax
    REQUIRED_VALUE 1
    mov [train_limit],rax
    cmp qword [context],0
    jne .weights
    mov ecx,4096
    cmp rcx,rax
    cmova rcx,rax
    mov [context],rcx
.weights:
    call weight_layout
    xor r14d,r14d
    mov r15,[geometry]
.layer:
    cmp byte [hybrid],0
    je .attention
    cmp qword [params+8*8],0
    je .interval
    mov edi,8
    call parameter
    cmp rax,1
    ja plan_error
    test eax,eax
    jz .attention
    jmp .recurrent
.interval:
    mov edi,7
    call parameter
    mov ecx,4
    test rax,rax
    cmovnz rcx,rax
    lea rax,[r14+1]
    xor edx,edx
    div rcx
    test rdx,rdx
    jz .attention
.recurrent:
    ; DeltaNet keeps D*D*Hvalue state and (conv-1) Q/K/V rows in FP32.
    REQUIRED_VALUE 9
    mov r12,rax                    ; D
    REQUIRED_VALUE 11
    PRODUCT r12
    mov r13,rax                    ; D * Hvalue
    REQUIRED_VALUE 10
    PRODUCT r12
    add rax,rax
    jc plan_error
    add rax,r13
    jc plan_error
    mov rbx,rax                    ; convolution width
    REQUIRED_VALUE 12
    dec rax
    PRODUCT rbx
    mov rbx,rax
    mov rax,r13
    PRODUCT r12
    add rax,rbx
    jc plan_error
    mov ecx,4
    PRODUCT rcx
    mov [r15+16],rax
    add [total_state],rax
    jc plan_error
    jmp .next
.attention:
    inc qword [full_layers]
    REQUIRED_VALUE 3
    mov rbx,rax                    ; query heads
    mov edi,4
    call parameter
    cmp qword [params+4*8],0
    cmove rax,rbx                  ; MHA when KV head count is omitted
    test rax,rax
    jz plan_error
    mov r13,rax
    mov edi,5
    call parameter
    test rax,rax
    jnz .key
    REQUIRED_VALUE 2
    xor edx,edx
    div rbx
    test rdx,rdx
    jnz plan_error
.key:
    mov r12,rax
    mov edi,6
    call parameter
    test rax,rax
    cmovz rax,r12
    add rax,r12
    jc plan_error
    PRODUCT r13
    add rax,rax
    jc plan_error
    mov [r15+8],rax
    add [total_kv],rax
    jc plan_error
.next:
    add r15,24
    inc r14
    cmp r14,[layer_count]
    jb .layer
    FIELD_NUM l_nlayers,[layer_count]
    FIELD_NUM l_full,[full_layers]
    FIELD_NUM l_weight,[total_weight]
    FIELD_NUM l_state,[total_state]
    FIELD_NUM l_kv16,[total_kv]
    mov rbx,[total_kv]
    add rbx,rbx
    jc plan_error
    FIELD_NUM l_kv32,rbx
    FIELD_NUM l_cap,[train_limit]
    FIELD_NUM l_ctx,[context]
    mov rax,[total_kv]
    PRODUCT qword [context]
    mov rbx,rax
    FIELD_NUM l_kv_total16,rbx
    add rbx,rbx
    jc plan_error
    FIELD_NUM l_kv_total32,rbx
    cmp qword [card_count],0
    jne .custom
    mov qword [card_count],1
    mov eax,12
    shl rax,30
    mov [cards],rax
    call device_plan
    shl qword [cards],1
    call device_plan
    mov rax,[cards]
    mov [cards+8],rax
    mov qword [card_count],2
.custom:
    call device_plan
    jmp success

weight_layout:
    cmp byte [hybrid],0
    jne .padded
    cmp byte [big_endian],0
    jne .packed
    mov rdi,[file_base]
    mov rsi,[file_size]
    call gg_parse
    test eax,eax
    jnz .packed
    mov rax,[gg_weights_size]
    mov [total_weight],rax
    mov rbx,[gg_norm_offset]
    sub rax,rbx
    add rax,[gg_layer_tensors+gt.dst]
    mov [global_weight],rax
    mov rcx,[layer_count]
    lea rsi,[gg_layer_tensors+gt.dst]
    mov rdi,[geometry]
.native_layer:
    mov rax,rbx
    cmp rcx,1
    je .last
    mov rax,[rsi+GG_LAYER_SLOTS*gt_size]
.last:
    sub rax,[rsi]
    mov [rdi],rax
    add rsi,GG_LAYER_SLOTS*gt_size
    add rdi,24
    dec rcx
    jnz .native_layer
    mov esi,l_layout_dense
    jmp .print
.padded:
    mov rax,[payload]
    mov [total_weight],rax
    mov rbx,[records]
    mov rax,[rbx]                  ; leading gap belongs to the first device
    mov [global_weight],rax
    jmp .directory
.packed:
    mov rax,[tensor_bytes]
    mov [total_weight],rax
.directory:
    mov rcx,[ntensor]
    mov rbx,[records]
.record:
    mov rdx,[rbx+8]
    cmp byte [hybrid],0
    je .assign
    mov rdx,[payload]
    cmp rcx,1
    je .end_offset
    mov rdx,[rbx+32]
.end_offset:
    sub rdx,[rbx]
.assign:
    mov rax,[rbx+16]
    mov rdi,global_weight
    cmp rax,-1
    je .add
    cmp rax,[layer_count]
    jae plan_error
    imul rax,24
    add rax,[geometry]
    mov rdi,rax
.add:
    add [rdi],rdx
    jc plan_error
    add rbx,32
    dec rcx
    jnz .record
    mov esi,l_layout_packed
    mov eax,l_layout_hybrid
    cmp byte [hybrid],0
    cmovne rsi,rax
.print:
    mov edi,1
    jmp write_cstr

device_plan:
    mov rdi,card_fixed
    mov rax,[reserve]
    mov rcx,[card_count]
    rep stosq
    mov rdi,card_kv
    xor eax,eax
    mov rcx,[card_count]
    rep stosq
    mov rax,[global_weight]
    add [card_fixed],rax
    jc plan_error
    mov r15,[geometry]
    xor r14d,r14d
.place:
    ; Contiguous layers. For heterogeneous cards --cards describes the actual
    ; capacities; limits are computed per card, never against pooled VRAM.
    mov rax,r14
    mul qword [card_count]
    div qword [layer_count]
    mov rcx,[r15]
    add rcx,[r15+16]
    jc plan_error
    add [card_fixed+rax*8],rcx
    jc plan_error
    mov rcx,[r15+8]
    add [card_kv+rax*8],rcx
    jc plan_error
    add r15,24
    inc r14
    cmp r14,[layer_count]
    jb .place
    mov rax,[train_limit]
    mov [max16],rax
    mov [max32],rax
    FIELD_NUM l_cards,[card_count]
    xor r14d,r14d
.card:
    FIELD_NUM l_card,r14
    FIELD_NUM l_capacity,[cards+r14*8]
    mov rbx,[card_fixed+r14*8]
    FIELD_NUM l_fixed,rbx
    mov r13,[card_kv+r14*8]
    mov rax,[context]
    PRODUCT r13
    mov r12,rax
    add rax,rbx
    jc plan_error
    mov [required16],rax
    add rax,r12
    jc plan_error
    mov [required32],rax
    FIELD_NUM l_req16,[required16]
    FIELD_NUM l_req32,[required32]
    mov rax,[cards+r14*8]
    sub rax,rbx
    jc .over
    test r13,r13
    jz .next
    xor edx,edx
    div r13
    cmp rax,[max16]
    jae .fp32
    mov [max16],rax
.fp32:
    shr rax,1
    cmp rax,[max32]
    jae .next
    mov [max32],rax
    jmp .next
.over:
    mov qword [max16],0
    mov qword [max32],0
.next:
    inc r14
    cmp r14,[card_count]
    jb .card
    FIELD_NUM l_max16,[max16]
    FIELD_NUM l_max32,[max32]
    cmp byte [hybrid],0
    je .fits
    cmp qword [card_count],1
    jne .fits
    mov ebx,32768                   ; phase 08's compiled single-device context ceiling
    cmp rbx,[max32]
    cmova rbx,[max32]
    FIELD_NUM l_native_max,rbx
.fits:
    xor ebx,ebx
    mov rax,[context]
    cmp rax,[max16]
    setbe bl
    FIELD_NUM l_fit16,rbx
    mov rax,[context]
    cmp rax,[max32]
    setbe bl
    FIELD_NUM l_fit32,rbx
    ret
