; ============================================================================
; load/gguf_check.inc - Run upstream's own GGUF parsers over a buffer in RAM.
;
; The parser sources are included verbatim from kernels/sm86 (split into
; text and bss by load/split_sections.awk; see the Makefile). Only names that
; collide inside one image are renamed, by %define around each include.
;
; gc_dense(rdi = base, rsi = size) -> eax = 0 ok / -1 malformed / -2 unsupported
;     dense gguf_loader.asm gg_parse: g_ctx, gg_emb/gg_fn/gg_out,
;     gg_layer_tensors and the VRAM plan (gg_weights_size) are then valid,
;     and gg_upload can run in this image once gpu_dma_copy is real.
; gc_qwen35(rdi = base, rsi = size) -> eax = 1 ok / 0 rejected
;     qwen35-moe gguf_qwen35.asm gg_open through the bare-metal bridge's
;     sys_* shims (as qwen35/bm_qwen35_main.asm): tensor_index, tensor_count,
;     data_base, data_bytes are then valid.
; gc_summary_dense / gc_summary_qwen35: print what the parser built.
; ============================================================================

%macro GC_DENSE_NAMES 0
%define metadata dn_metadata
%endmacro
%macro GC_DENSE_UNNAMES 0
%undef metadata
%endmacro
%macro GC_Q35_NAMES 0
%define metadata q35_metadata
%endmacro
%macro GC_Q35_UNNAMES 0
%undef metadata
%endmacro

; Position independence: the image runs at 0x180000000, and the assembler
; flags exactly two non-RIP-relative spots in these sources. gguf_loader.asm's
; gg_matrix_formats holds gf.pack as absolute qwords; the Makefile's split
; step rewrites them to PREFERRED_BASE+label-image (entry refuses to run at
; any other base), so gg_upload's call through them works in this image.
; gguf_qwen35.asm's gg_make_slice uses
; [extra_tensors+rax] (a 32-bit absolute address, fine at upstream's link
; address 0x400000); gg_open does not call it.

; ---- dense (Qwen3) --------------------------------------------------------
GC_DENSE_NAMES
%include "dense_text.inc"
GC_DENSE_UNNAMES

; The dense engine builds its BPE tables from the GGUF strings at the end of
; gg_parse; that needs an 8 MiB map and the encoder, which the GPU slice's
; engine brings. Here it reports success and builds nothing.
gg_tokenizer_init:
    xor eax,eax
    ret
%ifndef BM_HAVE_GPU_DMA_COPY
; gg_upload's copy hook; the GPU slice supplies the real one. bmload never
; calls gg_upload.
gpu_dma_copy:
    ret
%endif

gc_dense:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdi
    push rsi
    lea rdi,[gc_dense_bss_start]
    lea rcx,[gc_dense_bss_end]
    sub rcx,rdi
    xor eax,eax
    rep stosb
    pop rsi
    pop rdi
    call gg_parse
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%ifndef GC_NO_Q35
; ---- qwen35 ----------------------------------------------------------------
%define BAREMETAL_BRIDGE 1
%if __NASM_VERSION_ID__ >= 0x02100300
[warning push]
[warning -reloc-abs-dword]
%endif
GC_Q35_NAMES
%include "q35_text.inc"
GC_Q35_UNNAMES
%if __NASM_VERSION_ID__ >= 0x02100300
[warning pop]
%endif

; The bridge's file shims: the "file" is the buffer (bm_qwen35_main.asm:725-741).
sys_openat_ro:
    xor eax,eax
    ret
sys_fstat:
    mov rax,[gc_size]
    mov [rsi+48],rax                    ; struct stat st_size
    xor eax,eax
    ret
sys_mmap_file:
    mov rax,[gc_base]
    ret
sys_close:
    xor eax,eax
    ret
; fatal(rdi = message): upstream exits; here gc_qwen35 returns 0.
fatal:
    call puts
    mov rsp,[gc_saved_rsp]
    xor eax,eax
    jmp gc_qwen35.ret

gc_qwen35:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [gc_base],rdi
    mov [gc_size],rsi
    lea rdi,[gc_q35_bss_start]
    lea rcx,[gc_q35_bss_end]
    sub rcx,rdi
    xor eax,eax
    rep stosb
    mov [gc_saved_rsp],rsp
    call gg_open
    mov eax,1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%endif
; ---- summaries ---------------------------------------------------------------
%macro gc_kv 2                          ; label zstr, value in rax
    say %1
    call print_dec
%endmacro

; gc_print_lstr(rdi = pointer to a GGUF string: u64 length, bytes)
gc_print_lstr:
    push rbx
    push r12
    mov rbx,[rdi]
    lea r12,[rdi+8]
    cmp rbx,60
    jbe .lp
    mov ebx,60
.lp:
    test rbx,rbx
    jz .ret
    mov al,[r12]
    call emit
    inc r12
    dec rbx
    jmp .lp
.ret:
    pop r12
    pop rbx
    ret

gc_summary_dense:
    say k_gc_dense
    mov rax,[gg_tensor_count]
    gc_kv k_gc_tensors,rax
    mov rax,[g_ctx+CTX_N_LAYERS]
    gc_kv k_gc_layers,rax
    mov rax,[g_ctx+CTX_DIM]
    gc_kv k_gc_dim,rax
    mov rax,[g_ctx+CTX_HIDDEN_DIM]
    gc_kv k_gc_ffn,rax
    mov rax,[g_ctx+CTX_N_HEADS]
    gc_kv k_gc_heads,rax
    mov rax,[g_ctx+CTX_N_KV_HEADS]
    gc_kv k_gc_kv,rax
    mov rax,[g_ctx+CTX_VOCAB_SIZE]
    gc_kv k_gc_vocab,rax
    call nl
    say k_gc_plan
    mov rax,[gg_weights_size]
    call print_dec
    say k_gc_bytes
    mov eax,[gg_tied_embeddings]
    gc_kv k_gc_tied,rax
    mov eax,[gg_emb+gt.type]
    gc_kv k_gc_embt,rax
    mov eax,[gg_layer_tensors+GG_Q*gt_size+gt.type]
    gc_kv k_gc_qt,rax
    call nl
    ret

; qwen35: tensor and type counts, data offset, and the furthest tensor end
; against the data size (the parser has already rejected any span past it).
%ifndef GC_NO_Q35
gc_summary_qwen35:
    push rbx
    push r12
    push r13
    push r14
    push r15
    say k_gc_q35
    mov rax,[tensor_count]
    gc_kv k_gc_tensors,rax
    mov rax,[data_base]
    sub rax,[file_base]
    gc_kv k_gc_dataoff,rax
    mov rax,[data_bytes]
    gc_kv k_gc_databytes,rax
    call nl
    lea rdi,[gc_type_counts]
    xor eax,eax
    mov ecx,32
    rep stosd
    lea rbx,[tensor_index]
    mov r12,[tensor_count]
    xor r13d,r13d                       ; max end
    xor r14d,r14d                       ; largest bytes
    xor r15d,r15d                       ; largest tensor
.t:
    mov eax,[rbx+tensor.type]
    and eax,31
    lea rcx,[gc_type_counts]
    inc dword [rcx+rax*4]
    mov rax,[rbx+tensor.offset]
    add rax,[rbx+tensor.bytes]
    cmp rax,r13
    jbe .no_end
    mov r13,rax
.no_end:
    mov rax,[rbx+tensor.bytes]
    cmp rax,r14
    jbe .no_big
    mov r14,rax
    mov r15,rbx
.no_big:
    add rbx,tensor_size
    dec r12
    jnz .t
    say k_gc_maxend
    mov rax,r13
    call print_dec
    say k_gc_largest
    mov rdi,[r15+tensor.name]
    call gc_print_lstr
    mov al,' '
    call emit
    mov rax,r14
    call print_dec
    call nl
    say k_gc_types
    xor ebx,ebx
.ty:
    lea rcx,[gc_type_counts]
    mov eax,[rcx+rbx*4]
    test eax,eax
    jz .ty_next
    mov al,'t'
    call emit
    mov rax,rbx
    call print_dec
    mov al,':'
    call emit
    lea rcx,[gc_type_counts]
    mov eax,[rcx+rbx*4]
    call print_dec
    mov al,' '
    call emit
.ty_next:
    inc ebx
    cmp ebx,32
    jb .ty
    call nl
    say k_gc_first
    mov rdi,[tensor_index+tensor.name]
    call gc_print_lstr
    say k_gc_last
    mov rax,[tensor_count]
    dec rax
    imul rax,rax,tensor_size
    lea rdi,[tensor_index]
    mov rdi,[rdi+rax+tensor.name]
    call gc_print_lstr
    call nl
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%endif
