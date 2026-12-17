; Little-endian GGUF v2/v3 reader and row-split Q8 upload.
bits 64
default rel
%include "constants.inc"
%include "gguf_consts.inc"
extern g_ctx, gg_tokenizer_init, gpu_dma_copy
global gg_emb, gg_fn, gg_out, gg_tied_embeddings, gg_add_bos
global gg_parse, gg_upload, gg_tokens, gg_merges, gg_types, gg_bos
global gg_weights_size, gg_layers_offset, gg_norm_offset, gg_output_offset
global gg_layer_tensors, gg_has_norm, gg_has_bias, gg_arch

section .bss
gg_end: resq 1
gg_base: resq 1
gg_saved_stack: resq 1
gg_tensor_count: resq 1
gg_alignment: resq 1
gg_tokens: resq 1
gg_merges: resq 1
gg_types: resq 1
gg_bos: resq 1
gg_arch: resq 1
gg_weights_size: resq 1
gg_layers_offset: resq 1
gg_norm_offset: resq 1
gg_output_offset: resq 1
gg_has_norm: resd 1
gg_has_bias: resd 1
gg_tied_embeddings: resd 1
gg_add_bos: resd 1
alignb 8
gg_emb: resb gt_size
gg_fn: resb gt_size
gg_out: resb gt_size
gg_rope: resb gt_size
gg_layer_tensors: resb GG_MAX_LAYERS * GG_LAYER_SLOTS * gt_size
global gg_rope, llama_headers, expert_width, expert_count, expert_used, expert_scale
llama_headers: resd 1
expert_scale: resd 1
expert_width: resq 1
expert_count: resq 1
expert_used: resq 1
global system_style
system_style: resq 1
metadata: resq 23
section .rodata
; Metadata lookup uses full names for global keys and architecture suffixes
; for the dimensions. Suffixes are considered only for recognized prefixes.
%macro named 1
    %strlen %%len %1
    db %%len, %1
%endmacro
meta_names:
    named "general.architecture"
    named "general.alignment"
    named "tokenizer.ggml.tokens"
    named "tokenizer.ggml.merges"
    named "tokenizer.ggml.token_type"
    named "tokenizer.ggml.bos_token_id"
    named "tokenizer.ggml.eos_token_id"
    named "embedding_length"
    named "feed_forward_length"
    named "block_count"
    named "attention.head_count"
    named "attention.head_count_kv"
    named "attention.key_length"
    named "attention.layer_norm_rms_epsilon"
    named "rope.freq_base"
    named "context_length"
    named "tokenizer.ggml.add_bos_token"
    named "tokenizer.ggml.pre"
    named "expert_feed_forward_length"
    named "expert_count"
    named "expert_used_count"
    named "expert_weights_scale"
    named "tokenizer.chat_template"
    db 0
tensor_names:
    named "token_embd.weight"
    named "output_norm.weight"
    named "output.weight"
    named "rope_freqs.weight"
    db 0
layer_names:
    named "attn_norm.weight"
    named "attn_q_norm.weight"
    named "attn_k_norm.weight"
    named "ffn_norm.weight"
    named "attn_q.weight"
    named "attn_k.weight"
    named "attn_v.weight"
    named "attn_output.weight"
    named "ffn_gate.weight"
    named "ffn_up.weight"
    named "ffn_down.weight"
    named "attn_q.bias"
    named "attn_k.bias"
    named "attn_v.bias"
    named "ffn_gate_inp.weight"
    named "ffn_gate_exps.weight"
    named "ffn_up_exps.weight"
    named "ffn_down_exps.weight"
    db 0
align 8
; Each entry describes the source and device block layouts and a row codec.
; A null packer reserves the type for a future native execution kernel.
global gg_matrix_formats
%macro codec 5
    dd %1, %2, %3, %4
    dq %5, 0
%endmacro
gg_matrix_formats:
    codec 1, 4, 32, 34, pack_f32_row
    codec 1, 2, 32, 34, pack_f16_row
    times 6*gf_size db 0
    codec 32, 34, 32, 34, pack_q8_row
    times 3*gf_size db 0
    codec 256, 144, 256, 144, pack_q4k_row ; Q4_K
    times gf_size db 0
    codec 256, 210, 256, 210, pack_q6k_row ; Q6_K
abs_mask: dd 0x7fffffff
q8_limit: dd 127.0
widths: db 1,1,2,2,4,4,4,1,0,0,8,8,8
section .text
; r12 is the read cursor. All cursor advances check the mapped end.
take:
    mov rdx, [gg_end]
    sub rdx, r12
    cmp rax, rdx
    ja malformed
    mov rdx, r12
    add r12, rax
    ret
string:
    mov eax, 8
    call take
    mov rax, [rdx]
    jmp take

; Find slice (rsi, rcx) in a length-prefixed table at rdi.
; Returns index in eax or -1. Preserves input slice and cursor.
lookup:
    xor eax, eax
.next:
    movzx r8d, byte [rdi]
    test r8d, r8d
    jz .absent
    inc rdi
    cmp rcx, r8
    jne .advance
    push rdi
    push rsi
    push rcx
    repe cmpsb
    pop rcx
    pop rsi
    pop rdi
    je .found
.advance:
    add rdi, r8
    inc eax
    jmp .next
.absent:
    mov eax, -1
.found:
    ret

gg_parse:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [gg_saved_stack], rsp
    mov [gg_base], rdi
    lea rax, [rdi+rsi]
    mov [gg_end], rax
    mov r12, rdi
    mov eax, 24
    call take
    mov eax, [rdx+4]
    sub eax, 2
    cmp eax, 1
    ja malformed
    mov rax, [rdx+8]
    cmp rax, 65536
    ja malformed
    mov [gg_tensor_count], rax
    mov r13, [rdx+16]
    cmp r13, 65536
    ja malformed
.meta:
    test r13, r13
    jz .metadata_done
    call string
    mov rsi, rdx
    mov rcx, rax
    lea rdi, [meta_names]
    cmp rcx, 6
    jb .lookup
    cmp dword [rsi],'qwen'
    jne .llama
    cmp rcx,9
    jb .dense_prefix
    cmp dword [rsi+4],'3moe'
    jne .dense_prefix
    cmp byte [rsi+8],'.'
    jne .lookup
    add rsi,9
    sub rcx,9
    jmp .lookup
.dense_prefix:
    cmp byte [rsi+5],'.'
    jne .lookup
    cmp byte [rsi+4],'2'
    je .strip
    cmp byte [rsi+4],'3'
    jne .lookup
    jmp .strip
.llama:
    cmp dword [rsi],'llam'
    jne .lookup
    cmp word [rsi+4],'a.'
    jne .lookup
.strip:
    add rsi, 6
    sub rcx, 6
    lea rdi, [meta_names]
.lookup:
    call lookup
    mov r14d, eax
    mov eax, 4
    call take
    mov r15d, [rdx]
    cmp r15d, 12
    ja malformed
    cmp r14d, -1
    je .skip
    lea rdi, [metadata]
    cmp qword [rdi+r14*8], 0
    jne malformed
    mov [rdi+r14*8], rdx
.skip:
    mov ebx, 64
    call .value
    dec r13
    jmp .meta

; Skip a complete typed value. Arrays of arrays carry their own element
; types and counts. Bound nesting independently of element count.
.value:
    cmp r15d, 8
    je string
    mov ecx, 1
    cmp r15d, 9
    jne .fixed
.array:
    mov eax, 12
    call take
    mov r15d, [rdx]
    mov rcx, [rdx+4]
    cmp r15d, 12
    ja malformed
    cmp r15d, 9
    je .nested
    cmp r15d, 8
    jne .fixed
.strings:
    test rcx, rcx
    jz .value_done
    call string
    dec rcx
    jmp .strings
.nested:
    test rcx, rcx
    jz .value_done
    dec ebx
    jz malformed
.children:
    push rcx
    call .array
    pop rcx
    dec rcx
    jnz .children
    inc ebx
.value_done:
    ret
.fixed:
    lea rdx, [widths]
    movzx eax, byte [rdx+r15]
    mul rcx
    test rdx, rdx
    jnz malformed
    jmp take

.metadata_done:
    lea rbx, [g_ctx]
    lea rbp, [metadata]
    mov rax, [rbp]
    test rax, rax
    jz malformed
    cmp dword [rax], 8
    jne malformed
    cmp qword [rax+4], 8
    jne .dense_arch
    mov rcx,'qwen3moe'
    cmp [rax+12],rcx
    jne malformed
    mov edx,ARCH_MOE
    jmp .arch_ok
.dense_arch:
    cmp qword [rax+4], 5
    jne malformed
    mov edx, 3
    cmp dword [rax+12],'qwen'
    jne .arch_llama
    cmp byte [rax+16],'3'
    je .arch_ok
    mov edx, 2
    cmp byte [rax+16],'2'
    jne malformed
    jmp .arch_ok
.arch_llama:
    mov edx, 1
    cmp dword [rax+12],'llam'
    jne malformed
    cmp byte [rax+16],'a'
    jne malformed
.arch_ok:
    mov [gg_arch], rdx
    cmp edx,1
    jne .token_profile_done
    mov rcx,[rbp+17*8]
    test rcx,rcx
    jz .token_profile_done
    cmp dword [rcx],8
    jne malformed
    cmp qword [rcx+4],8
    jne .llama_profile
    mov rax,'minicpm5'
    cmp [rcx+12],rax
    je .token_profile_done
.llama_profile:
    mov dword [llama_headers],1
    mov dword [gg_add_bos],1
.token_profile_done:
    mov rsi,[rbp+22*8]
    test rsi,rsi
    jz .template_done
    cmp dword [rsi],8
    jne malformed
    mov rcx,[rsi+4]
    add rsi,12
    mov r8,"Cutting "
    mov r9,"You are "
.scan_template:
    cmp rcx,8
    jb .template_done
    mov rax,[rsi]
    cmp rax,r8
    je .dated_template
    cmp rax,r9
    jne .next_char
    cmp rcx,12
    jb .template_done
    cmp dword [rsi+8],"Qwen"
    je .qwen_template
.next_char:
    inc rsi
    dec rcx
    jmp .scan_template
.qwen_template:
    cmp dword [gg_arch],2
    jne .template_done
    mov dword [system_style],2
    jmp .template_done
.dated_template:
    cmp dword [llama_headers],1
    jne .template_done
    mov dword [system_style],1
.template_done:
    mov eax, 32
    cmp qword [rbp+8], 0
    je .align_ok
    mov ecx, 1
    call u32_value
    cmp eax, 65536
    ja malformed
    test eax, eax
    jz malformed
    lea edx, [eax-1]
    test edx, eax
    jnz malformed
.align_ok:
    mov [gg_alignment], rax
%macro array_key 3
    mov rax, [rbp+8*%1]
    test rax, rax
    jz malformed
    cmp dword [rax], 9
    jne malformed
    cmp dword [rax+4], %2
    jne malformed
    add rax, 8
    mov [%3], rax
%endmacro
    array_key 2, 8, gg_tokens
    array_key 3, 8, gg_merges
    array_key 4, 5, gg_types
    mov rax, [gg_tokens]
    mov rdx, [rax]
    cmp rdx, 262144
    ja malformed
    cmp rdx, 256
    jb malformed
    test edx, 3
    jnz malformed
    mov [rbx+CTX_VOCAB_SIZE], rdx
    mov rax, [gg_types]
    cmp [rax], rdx
    jne malformed
    mov rax, [gg_merges]
    cmp qword [rax], 393216
    ja malformed
    mov ecx, 5
    cmp qword [rbp+5*8], 0
    je .no_bos
    call u32_value
    cmp rax, [rbx+CTX_VOCAB_SIZE]
    jae malformed
    mov [gg_bos], rax
.no_bos:
    mov rax, [rbp+16*8]
    test rax, rax
    jz .eos
    cmp dword [rax], 7
    jne malformed
    movzx eax, byte [rax+4]
    cmp eax, 1
    ja malformed
    mov [gg_add_bos], eax
    test eax, eax
    jz .eos
    cmp qword [rbp+5*8], 0
    je malformed
.eos:
    mov ecx, 6
    call u32_value
    cmp rax, [rbx+CTX_VOCAB_SIZE]
    jae malformed
    mov [rbx+CTX_EOS_1], rax
    mov [rbx+CTX_EOS_2], rax
%macro dimension 3
    mov ecx, %1
    call u32_value
    test eax, eax
    jz malformed
    cmp eax, %3
    ja malformed
    mov [rbx+%2], rax
%endmacro
    dimension 7, CTX_DIM, 16384
    dimension 8, CTX_HIDDEN_DIM, 131072
    cmp dword [gg_arch],ARCH_MOE
    jne .dense_geometry
    mov ecx,18
    call u32_value
    test eax,eax
    jz malformed
    cmp eax,8192
    ja malformed
    test eax,255
    jnz unsupported
    mov [expert_width],rax
    mov [rbx+CTX_HIDDEN_DIM],rax
    mov ecx,19
    call u32_value
    cmp eax,128
    jne unsupported
    mov [expert_count],rax
    mov ecx,20
    call u32_value
    cmp eax,8
    jne unsupported
    mov [expert_used],rax
    mov eax,__float32__(1.0)
    mov rcx,[rbp+21*8]
    test rcx,rcx
    jz .scale
    cmp dword [rcx],6
    jne malformed
    mov eax,[rcx+4]
.scale:
    mov [expert_scale],eax
.dense_geometry:
    dimension 9, CTX_N_LAYERS, GG_MAX_LAYERS
    dimension 10, CTX_N_HEADS, 256
    dimension 11, CTX_N_KV_HEADS, 128
    mov ecx, 12
    cmp qword [rbp+12*8], 0
    jne .key_length
    mov rax, [rbx+CTX_DIM]
    xor edx, edx
    div qword [rbx+CTX_N_HEADS]
    test edx, edx
    jnz malformed
    jmp .hd
.key_length:
    call u32_value
.hd:
    cmp eax, 128
    jne malformed
    mov [rbx+CTX_HEAD_DIM], rax
    imul rax, [rbx+CTX_N_HEADS]
    mov [rbx+CTX_Q_DIM], rax
    mov rax, [rbx+CTX_HEAD_DIM]
    imul rax, [rbx+CTX_N_KV_HEADS]
    mov [rbx+CTX_KV_DIM], rax
    mov rax, [rbx+CTX_N_HEADS]
    xor edx, edx
    div qword [rbx+CTX_N_KV_HEADS]
    test rdx, rdx
    jnz malformed
    test qword [rbx+CTX_DIM], 127
    jnz malformed
    test qword [rbx+CTX_HIDDEN_DIM], 127
    jnz malformed
    mov rcx, [rbp+13*8]
    test rcx, rcx
    jz malformed
    cmp dword [rcx], 6
    jne malformed
    mov eax, [rcx+4]
    mov [rbx+CTX_RMS_EPS], eax
    mov eax,__float32__(10000.0)
    mov rcx, [rbp+14*8]
    test rcx, rcx
    jz .theta
    cmp dword [rcx], 6
    jne malformed
    mov eax, [rcx+4]
.theta:
    mov [rbx+CTX_ROPE_THETA], eax
    dimension 15, CTX_MAX_SEQ, 1048576
    mov r13, [gg_tensor_count]
.tensor:
    test r13, r13
    jz .layout
    call string
    mov rcx, rax
    mov rsi, rdx
    lea rdi, [tensor_names]
    lea r14, [gg_emb]
    cmp rcx, 6
    jb .find_tensor
    cmp dword [rsi],'blk.'
    jne .find_tensor
    add rsi, 4
    sub rcx, 4
    xor eax, eax
.layer_digit:
    test rcx, rcx
    jz malformed
    movzx edx, byte [rsi]
    inc rsi
    dec rcx
    cmp dl,'.'
    je .layer_name
    sub edx,'0'
    cmp edx, 9
    ja malformed
    imul eax, 10
    add eax, edx
    cmp rax, [rbx+CTX_N_LAYERS]
    jae malformed
    jmp .layer_digit
.layer_name:
    imul eax, GG_LAYER_SLOTS*gt_size
    lea r14, [gg_layer_tensors]
    add r14, rax
    lea rdi, [layer_names]
.find_tensor:
    call lookup
    test eax, eax
    js .unknown
    imul eax, gt_size
    add r14, rax
    cmp dword [r14+gt.rank], 0
    jne malformed
    jmp .rank
.unknown:
    xor r14d, r14d
.rank:
    mov eax, 4
    call take
    mov r15d, [rdx]
    lea eax, [r15-1]
    cmp eax, 3
    ja malformed
    lea eax, [r15*8+12]
    call take
    test r14, r14
    jz .next_tensor
    cmp r15d, 3
    ja malformed
    mov [r14+gt.rank], r15d
    mov rax, [rdx]
    mov [r14+gt.cols], rax
    mov eax, 1
    cmp r15d, 1
    je .row
    mov rax, [rdx+8]
.row:
    cmp r15d,3
    jne .rows_ready
    mov rcx,[rdx+16]
    cmp rcx,[expert_count]
    jne malformed
    test rcx,rcx
    jz malformed
    imul rax,rcx
    jo malformed
.rows_ready:
    mov [r14+gt.rows], rax
    mov eax, [rdx+r15*8]
    mov [r14+gt.type], eax
    mov rax, [rdx+r15*8+4]
    mov [r14+gt.src], rax
.next_tensor:
    dec r13
    jmp .tensor
.layout:
    sub r12, [gg_base]
    mov rax, [gg_alignment]
    lea r12, [r12+rax-1]
    neg rax
    and r12, rax
    add r12, [gg_base]
    cmp r12, [gg_end]
    ja malformed
    xor r13d, r13d                         ; current VRAM byte offset
    lea r14, [gg_emb]
    mov rsi, [rbx+CTX_DIM]
    mov rdi, [rbx+CTX_VOCAB_SIZE]
    call plan
    mov [gg_layers_offset], r13
    lea r14, [gg_layer_tensors]
    cmp dword [r14+GG_QN*gt_size+gt.rank], 0
    setne byte [gg_has_norm]
    cmp dword [r14+GG_QBIAS*gt_size+gt.rank], 0
    setne byte [gg_has_bias]
    cmp dword [gg_arch],ARCH_MOE
    jne .layers_init
    cmp dword [gg_has_norm],1
    jne malformed
.layers_init:
    mov r15, [rbx+CTX_N_LAYERS]
.layers:
    push r13
%macro vector 1
    mov rsi, [rbx+%1]
    mov edi, 1
    call plan
%endmacro
    vector CTX_DIM
%macro optional_norm 0
    cmp dword [gg_has_norm], 0
    jne %%present
    cmp dword [r14+gt.rank], 0
    jne malformed
    mov [r14+gt.dst], r13
    mov rax, [rbx+CTX_HEAD_DIM]
    lea r13, [r13+rax*4]
    add r14, gt_size
    jmp %%done
%%present:
    vector CTX_HEAD_DIM
%%done:
%endmacro
    optional_norm
    optional_norm
    vector CTX_DIM
%macro matrix 2
    mov rsi, [rbx+%1]
    mov rdi, [rbx+%2]
    call plan
%endmacro
    matrix CTX_DIM, CTX_Q_DIM
    matrix CTX_DIM, CTX_KV_DIM
    matrix CTX_DIM, CTX_KV_DIM
    matrix CTX_Q_DIM, CTX_DIM
    cmp dword [gg_arch],ARCH_MOE
    jne .dense_ffn
    %rep GG_ROUTER-GG_GATE
        cmp dword [r14+gt.rank],0
        jne malformed
        add r14,gt_size
    %endrep
    mov rsi,[rbx+CTX_DIM]
    mov rdi,[expert_count]
    mov ecx,2
    call raw_matrix
    %rep 2
        cmp dword [r14+gt.type],12
        jne unsupported
        mov rsi,[rbx+CTX_DIM]
        mov rdi,[expert_width]
        imul rdi,[expert_count]
        mov ecx,3
        call raw_matrix
    %endrep
    mov rsi,[expert_width]
    mov rdi,[rbx+CTX_DIM]
    imul rdi,[expert_count]
    mov ecx,3
    call raw_matrix
    jmp .stride_done
.dense_ffn:
    matrix CTX_DIM, CTX_HIDDEN_DIM
    matrix CTX_DIM, CTX_HIDDEN_DIM
    matrix CTX_HIDDEN_DIM, CTX_DIM
    cmp dword [gg_has_bias], 0
    je .skip_bias
    vector CTX_Q_DIM
    vector CTX_KV_DIM
    vector CTX_KV_DIM
    jmp .stride
.skip_bias:
    cmp dword [r14+gt.rank], 0
    jne malformed
    cmp dword [r14+gt_size+gt.rank], 0
    jne malformed
    cmp dword [r14+2*gt_size+gt.rank], 0
    jne malformed
    add r14, 3*gt_size
.stride:
    %rep 4
        cmp dword [r14+gt.rank],0
        jne malformed
        add r14,gt_size
    %endrep
.stride_done:
    mov rax, r13
    pop rcx
    sub rax, rcx
    mov [rbx+CTX_LAYER_STRIDE], rax
    dec r15
    jnz .layers
    mov [gg_norm_offset], r13
    lea r14, [gg_fn]
    vector CTX_DIM
    cmp dword [r14+gt.rank], 0
    sete byte [gg_tied_embeddings]
    je .tied
    mov [gg_output_offset], r13
    matrix CTX_DIM, CTX_VOCAB_SIZE
.tied:
    lea r14,[gg_rope]
    cmp dword [r14+gt.rank],0
    je .no_factors
    cmp dword [r14+gt.type],GGML_F32
    jne unsupported
    mov rsi,[rbx+CTX_HEAD_DIM]
    shr rsi,1
    mov edi,1
    call plan
    mov rcx,[gg_rope+gt.cols]
    mov rsi,[gg_rope+gt.src]
.factor:
    lodsd
    test eax,eax
    jle malformed
    cmp eax,0x7f800000
    jae malformed
    loop .factor
.no_factors:
    mov [gg_weights_size], r13
    call gg_tokenizer_init
    test eax, eax
    jnz malformed
    xor eax, eax
    jmp parse_ret

u32_value:
    mov rax, [rbp+rcx*8]
    test rax, rax
    jz malformed
    cmp dword [rax], 4
    jne malformed
    mov eax, [rax+4]
    ret

; Validate tensor extents and reserve its native VRAM layout.
plan:
    cmp [r14+gt.cols], rsi
    jne malformed
    cmp [r14+gt.rows], rdi
    jne malformed
    mov eax, [r14+gt.type]
    cmp rdi, 1
    je .vector
    cmp dword [r14+gt.rank], 2
    jne malformed
    cmp eax, GGML_Q6_K
    ja unsupported
    imul eax, gf_size
    lea r8, [gg_matrix_formats]
    add r8, rax
    cmp qword [r8+gf.pack], 0
    je unsupported
%macro row_stride 3
    mov rax, rsi
    xor edx, edx
    mov ecx, [r8+%1]
    div rcx
    test edx, edx
    jnz malformed
    mov ecx, [r8+%2]
    imul rax, rcx
    mov [r14+%3], rax
%endmacro
    row_stride gf.src_elems, gf.src_bytes, gt.src_stride
    row_stride gf.dst_elems, gf.dst_bytes, gt.dst_stride
    mov rdx, rax
    imul rdx, rdi
    mov rcx, [r14+gt.src_stride]
    imul rcx, rdi
    jmp .extent
.vector:
    cmp dword [r14+gt.rank], 1
    jne malformed
    lea rcx, [rsi*2]
    lea rdx, [rsi*4]
    cmp eax, GGML_F16
    je .vector_strides
    cmp eax, GGML_F32
    jne malformed
    mov rcx, rdx
.vector_strides:
    mov [r14+gt.src_stride], rcx
    mov [r14+gt.dst_stride], rdx
.extent:
    mov [r14+gt.dst], r13
    mov [r14+gt.bytes], rdx
    add r13, rdx
    mov rax, [r14+gt.src]
    add rax, r12
    jc malformed
    cmp rax, [gg_end]
    ja malformed
    mov rdx, [gg_end]
    sub rdx, rax
    cmp rcx, rdx
    ja malformed
    mov [r14+gt.src], rax
    add r14, gt_size
    ret
; Expert tensors keep their GGUF blocks. The router stays in FP32.
raw_matrix:
    cmp [r14+gt.rank],ecx
    jne malformed
    cmp [r14+gt.cols],rsi
    jne malformed
    cmp [r14+gt.rows],rdi
    jne malformed
    mov eax,[r14+gt.type]
    cmp ecx,2
    jne .expert
    test eax,eax
    jnz unsupported
    lea rax,[rsi*4]
    jmp .stride
.expert:
    test esi,255
    jnz unsupported
    shr rsi,8
    mov ecx,144
    cmp eax,12
    je .block
    mov ecx,210
    cmp eax,14
    jne unsupported
.block:
    imul rsi,rcx
    mov rax,rsi
.stride:
    mov [r14+gt.src_stride],rax
    mov [r14+gt.dst_stride],rax
    imul rax,rdi
    mov rcx,rax
    mov rdx,rax
    jmp plan.extent
unsupported:
    mov rsp, [gg_saved_stack]
    mov eax, -2
    jmp parse_ret
malformed:
    mov rsp, [gg_saved_stack]
    mov eax, -1
parse_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; gg_upload(weight VA, stage VA, CPU-mapped flag). On small BAR systems
; stream one or more whole rows through the existing 16 MiB copy buffer.
gg_upload:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov [rsp], rdi
    mov [rsp+8], rsi
    mov [rsp+16], rdx
    lea rbx, [gg_emb]
    lea rax, [g_ctx]
    imul rbp, [rax+CTX_N_LAYERS], GG_LAYER_SLOTS*gt_size
    lea rax, [gg_layer_tensors]
    add rbp, rax
.next:
    cmp rbx, rbp
    jae .end
    cmp dword [rbx+gt.rank], 0
    je .skip
    cmp rbx,gg_rope
    je .skip
    mov qword [rsp+32], 0
    cmp dword [gg_arch],ARCH_MOE
    jne .check_reorder
    cmp rbx,gg_layer_tensors
    jb .source
    mov rax,rbx
    sub rax,gg_layer_tensors
    xor edx,edx
    mov ecx,GG_LAYER_SLOTS*gt_size
    div rcx
    cmp edx,GG_ROUTER*gt_size
    jb .source
    mov qword [rsp+32],2
    jmp .source
.check_reorder:
    cmp qword [gg_arch], 1
    jne .source
    lea rax, [gg_layer_tensors]
    cmp rbx, rax
    jb .source
    mov rcx, rbx
    sub rcx, rax
    mov rax, rcx
    xor edx, edx
    mov ecx, GG_LAYER_SLOTS*gt_size
    div rcx
    cmp edx, GG_Q*gt_size
    je .reorder
    cmp edx, GG_K*gt_size
    jne .source
.reorder:
    mov qword [rsp+32], 1
.source:
    mov r12, [rbx+gt.src]
    mov r13, [rbx+gt.dst]
    add r13, [rsp]
    mov r14, [rbx+gt.rows]
    mov r15, [rbx+gt.cols]
.chunk:
    mov eax, 16<<20
    xor edx, edx
    div qword [rbx+gt.dst_stride]
    cmp rax, r14
    cmova rax, r14
    mov [rsp+24], rax
    mov rdi, [rsp+8]
    cmp qword [rsp+16], 0
    cmovne rdi, r13
    mov rsi, r12
    cmp qword [rsp+32],2
    jne .pack
    imul rax,[rbx+gt.src_stride]
    mov rcx,rax
    shr rcx,3
    rep movsq
    mov ecx,eax
    and ecx,7
    rep movsb
    jmp .flush
.pack:
    cmp dword [rbx+gt.rank], 1
    je .norm
    mov rdx, rax
    imul eax, [rbx+gt.type], gf_size
    lea r9, [gg_matrix_formats]
    mov r10, [r9+rax+gf.pack]
.row_loop:
    cmp qword [rsp+32], 0
    je .row_ready
    mov rax, [rbx+gt.rows]
    sub rax, r14
    add rax, [rsp+24]
    sub rax, rdx
    mov rcx, rax
    and ecx, 63
    add ecx, ecx
    bt eax, 6
    adc ecx, 0
    and rax, -128
    add rax, rcx
    imul rax, [rbx+gt.src_stride]
    mov rsi, [rbx+gt.src]
    add rsi, rax
.row_ready:
    call r10
    dec rdx
    jnz .row_loop
    mov rax, [rbx+gt.dst_stride]
    imul rax, [rsp+24]
    jmp .flush
.norm:
    mov rcx, r15
    cmp dword [rbx+gt.type], GGML_F16
    je .half
    rep movsd
    jmp .norm_done
.half:
    vcvtph2ps xmm0, [rsi]
    vmovups [rdi], xmm0
    add rsi, 8
    add rdi, 16
    sub rcx, 4
    jnz .half
.norm_done:
    lea rax, [r15*4]
.flush:
    mov r12, rsi
    cmp qword [rsp+16], 0
    jne .advance
    push rax
    sfence
    mov rdx, rax
    mov rdi, r13
    mov rsi, [rsp+16]
    call gpu_dma_copy
    pop rax
.advance:
    add r13, rax
    sub r14, [rsp+24]
    jnz .chunk
.skip:
    add rbx, gt_size
    jmp .next
.end:
    sfence
    vzeroupper
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; Row codec ABI: rsi = source, rdi = native destination, r15 = K.
; Advance both pointers and preserve rdx, r10 and callee-saved registers.
pack_q8_row:
    lea r8, [rdi+r15]
    mov rcx, r15
    shr rcx, 5
.block:
    movzx eax, word [rsi]
    vmovdqu ymm0, [rsi+2]
    mov [r8], ax
    vmovdqu [rdi], ymm0
    add rsi, 34
    add rdi, 32
    add r8, 2
    dec rcx
    jnz .block
    mov rdi, r8
    ret

; Floating matrices use the same runtime row format as interleaved Q8_0.
; Input scales and zero blocks use the representable FP16 scale.
%macro FLOAT_ROW 1
    lea r8, [rdi+r15]
    mov rcx, r15
    shr rcx, 5
    vbroadcastss ymm7, [abs_mask]
%%block:
    %assign j 0
    %rep 4
        %if %1 == 2
            vcvtph2ps ymm %+ j, [rsi+j*16]
        %else
            vmovups ymm %+ j, [rsi+j*32]
        %endif
        %assign j j+1
    %endrep
    vandps ymm4, ymm0, ymm7
    vandps ymm5, ymm1, ymm7
    vmaxps ymm4, ymm4, ymm5
    vandps ymm5, ymm2, ymm7
    vmaxps ymm4, ymm4, ymm5
    vandps ymm5, ymm3, ymm7
    vmaxps ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vmaxps xmm4, xmm4, xmm5
    vpermilps xmm5, xmm4, 0x4e
    vmaxps xmm4, xmm4, xmm5
    vpermilps xmm5, xmm4, 0xb1
    vmaxss xmm4, xmm4, xmm5
    vdivss xmm4, xmm4, [q8_limit]
    vcvtps2ph xmm5, xmm4, 0
    vmovd eax, xmm5
    mov [r8], ax
    test ax, ax
    jz %%zero
    vcvtph2ps xmm4, xmm5
    vbroadcastss ymm4, xmm4
    %assign j 0
    %rep 4
        vdivps ymm5, ymm %+ j, ymm4
        vcvtps2dq ymm5, ymm5
        vextracti128 xmm6, ymm5, 1
        vpackssdw xmm5, xmm5, xmm6
        vpacksswb xmm5, xmm5, xmm5
        vmovq [rdi+j*8], xmm5
        %assign j j+1
    %endrep
    jmp %%next
%%zero:
    vpxor ymm5, ymm5, ymm5
    vmovdqu [rdi], ymm5
%%next:
    add rsi, 32*%1
    add rdi, 32
    add r8, 2
    dec rcx
    jnz %%block
    mov rdi, r8
    ret
%endmacro

pack_f32_row:
    FLOAT_ROW 4
pack_f16_row:
    FLOAT_ROW 2

; Native Q4_K / Q6_K row codecs: verbatim super-block copy with zero expansion.
pack_q4k_row:
    mov rcx, r15
    shr rcx, 8
    imul rcx, 18                        ; 144 / 8 = 18 qwords per Q4_K block
    rep movsq
    ret

pack_q6k_row:
    mov rcx, r15
    shr rcx, 8
    imul rcx, 210
    mov rax, rcx
    shr rcx, 3
    rep movsq
    mov rcx, rax
    and ecx, 7
    rep movsb
    ret
