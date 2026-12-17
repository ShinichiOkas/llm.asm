; Bake one sparse FFN after RMSNorm. RDI is the first slot, RSI is the
; layer index, EDX selects the batched graph. Return the next slot in RAX.
bake_moe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdx
    lea rbp,[g_gmod]
    mov r12,rdi
    imul rsi,GG_LAYER_SLOTS*gt_size
    lea r13,[gg_layer_tensors+rsi]
    mov r14,[rbp+GMOD_VA_XB]
    mov r15,[rbp+GMOD_VA_X]
    test edx,edx
    jz .buffers
    mov r14,[rbp+GMOD_VA_PATT]
    mov r15,[rbp+GMOD_VA_PX]
.buffers:
%macro slot 4-5 1024
    mov rdi,r12
    lea rsi,[%1]
    mov rdx,%2
    mov ecx,%3
    mov r8d,%4
    mov r9d,%5
    call alloc_qmd_slot
%endmacro
%macro ptr 2
    mov rcx,%2
    mov [rdx+0x160+%1],rcx
%endmacro
%macro scalar 2
    mov ecx,%2
    mov [rdx+0x160+%1],ecx
%endmacro
%macro weight 2
    mov rcx,[r13+%2*gt_size+gt.dst]
    add rcx,[rbp+GMOD_VRAM_WEIGHTS]
    mov [rdx+0x160+%1],rcx
%endmacro
%macro next_slot 1
    cmp qword [rsp],0
    je %%ready
    mov rdi,r12
    sub rdi,[bp_slot_base]
    mov esi,%1
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
    call record_bp_patch
%%ready:
    inc r12
%endmacro
    slot k_gemv_f32_4w,[expert_count],128,48
    weight 0,GG_ROUTER
    ptr 8,r14
    ptr 16,[moe_route]
    scalar 24,[expert_count]
    scalar 28,[g_ctx+CTX_DIM]
    scalar 32,[r13+GG_ROUTER*gt_size+gt.dst_stride]
    next_slot BP_PATCH_GY_B

    slot k_moe_router_topk_256,1,256,32
    ptr 0,[moe_route]
    ptr 8,[moe_ids]
    ptr 16,[moe_probs]
    scalar 24,[expert_count]
    scalar 28,[expert_used]
    scalar 32,[expert_scale]
    next_slot BP_PATCH_MOE_ROUTE

    cmp qword [rsp],0
    je .indexed
    slot k_bucket_slots,32,128,40
    ptr 0,[moe_ids]
    ptr 8,[moe_counts]
    ptr 16,[rbp+GMOD_STATE_VA]
    ptr 24,[moe_slots]
    inc r12
    mov rbx,[expert_width]
    shr rbx,6
%macro group_projection 4
    ; R127 holds the slot-table offset. Reserve the next allocation granule.
    slot %4,rbx,128,136,16384
    mov ecx,[expert_count]
    mov [rax+52],ecx
    ptr 0,[%1]
    weight 8,%2
%if %3 == 2
    ptr 16,[moe_hidden]
    ptr 24,[moe_probs]
%else
    ptr 16,r14
    ptr 24,[moe_gate]
%endif
    ptr 32,[moe_counts]
    ptr 48,[moe_slots]
%if %3 == 2
    scalar 56,[g_ctx+CTX_DIM]
    scalar 60,[expert_width]
%else
    scalar 56,[expert_width]
    scalar 60,[g_ctx+CTX_DIM]
%endif
    scalar 64,[r13+%2*gt_size+gt.dst_stride]
    mov dword [rdx+0x1a4],%3
    next_slot BP_PATCH_GZ_TILES
%endmacro
    group_projection moe_gate,GG_EG,0,k_grouped_q4k
    group_projection moe_hidden,GG_EU,1,k_grouped_q4k
    mov rbx,[g_ctx+CTX_DIM]
    shr rbx,6
    cmp dword [r13+GG_ED*gt_size+gt.type],GGML_Q6_K
    je .group_q6
    group_projection moe_partial,GG_ED,2,k_grouped_q4k
    jmp .indexed
.group_q6:
    group_projection moe_partial,GG_ED,2,k_grouped_q6k
.indexed:
    mov rbx,[expert_width]
    shr rbx,2
    slot k_moe_gate_up_swiglu_q4k,rbx,128,64
    mov ecx,[expert_used]
    mov [rax+52],ecx
    weight 0,GG_EG
    weight 8,GG_EU
    ptr 16,r14
    ptr 24,[moe_hidden]
    ptr 32,[moe_ids]
    scalar 40,[expert_width]
    scalar 44,[g_ctx+CTX_DIM]
    scalar 48,[r13+GG_EG*gt_size+gt.dst_stride]
    scalar 52,[expert_used]
    next_slot BP_PATCH_GZ_B

.down:
    mov rbx,[g_ctx+CTX_DIM]
    shr rbx,2
    cmp dword [r13+GG_ED*gt_size+gt.type],GGML_Q6_K
    je .q6_down
    slot k_moe_down_q4k,rbx,128,64
    jmp .down_args
.q6_down:
    slot k_moe_down_q6k,rbx,128,64
.down_args:
    mov ecx,[expert_used]
    mov [rax+52],ecx
    weight 0,GG_ED
    ptr 8,[moe_hidden]
    ptr 16,[moe_partial]
    scalar 24,[g_ctx+CTX_DIM]
    scalar 28,[expert_width]
    scalar 32,[r13+GG_ED*gt_size+gt.dst_stride]
    scalar 36,[expert_used]
    ptr 40,[moe_ids]
    ptr 48,[moe_probs]
    next_slot BP_PATCH_GZ_B

.scatter:
    mov rbx,[g_ctx+CTX_DIM]
    add rbx,511
    shr rbx,9
    slot k_moe_scatter_add,rbx,128,32
    ptr 0,r15
    ptr 8,[moe_partial]
    scalar 16,[g_ctx+CTX_DIM]
    scalar 20,[expert_used]
    next_slot BP_PATCH_GY_B
    mov rax,r12
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
