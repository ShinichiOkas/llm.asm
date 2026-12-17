; ============================================================================
; bm_qwen35_main.asm - Zero-Linux Bare-Metal Engine Bridge for Qwen3.5 / 3.6
;
; Linked at fixed VA 0x400000 alongside unmodified qwen35-moe kernels.o,
; math.o, and tokenizer.o. Pure model engine driver: parses GGUF (reading
; general.name & general.architecture dynamically), auto-sizes 64K FP16 KV,
; uploads weights to GPU GDDR6X, populates BOOTX64.EFI's model-agnostic
; hal/llm_ops.inc vtable, and hands control to os_main_run!
; ============================================================================

bits 64
default rel

%include "../gpu_strings.inc"   ; GPU_CARD etc., per TARGET_DEFINES

%define CHUNK 512
; Prefill runs in steps of at most BM_PREFILL_STEP tokens (buffers stay CHUNK
; sized). The SM86 prefill kernels give run-to-run different (wrong) results when
; one forward call holds more than 128 rows, which corrupted the KV cache for
; long inputs such as the ~1K-token system prompt after /clear.
%define BM_PREFILL_STEP 128
%define BAREMETAL_BRIDGE 1
%include "p20_flags.inc"
%include "nvrm_consts.inc"

extern exp_f64
extern sass_begin,sass_end

%macro DECLARE_TYPES 1
extern %1 %+ _f32,%1 %+ _f16,%1 %+ _q8,%1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k,%1 %+ _iq4xs,%1 %+ _bf16
%endmacro
DECLARE_TYPES k_gemv
DECLARE_TYPES k_embed
DECLARE_TYPES k_moe_expert_gate_up_swiglu
DECLARE_TYPES k_moe_expert_down_accum
extern k_argmax_tiles,k_argmax_token,k_l2_128,k_norm,k_add,k_swiglu,k_attn_gate,k_shared_gate,k_conv4,k_delta128
extern k_moe_router_topk_sm86,k_rope,k_attn128,k_attn256
extern k_embed_q8_fast,k_gemv_q8_1w,k_gemv_q8_4w,k_gemv_q8_swiglu_1w,k_gemv_q8_swiglu_4w
extern k_gemv_q4k_1w,k_moe_gate_up_swiglu_q4k,k_moe_down_q5k_accum,k_moe_down_q4k_accum,k_gemv_q6k_1w,k_gemv_f32_4w
extern k_rmsnorm_256,k_conv4_l2_fused,k_delta128_fast,k_rmsnorm_swiglu_heads
extern k_quant_q8_1_vec,k_matvec_q6_k_q8_1,k_moe_gate_up_dp4a,k_moe_gate_up_dp4a_softmax
extern k_flash256_half
extern k_gemv_q8_planar
extern k_shared_gu_q8_dp4a
extern k_router_rank256,k_router_gemv2048
extern k_gemv_q8_dp4a,k_norm_quant256
extern k_qk_norm_rope_kv_half,k_attn_gate_128_half,k_attn_gate_256_half,k_attn_gate_256_prefill_half
extern k_qk_norm_rope_kv,k_attn_gate_128,k_attn_gate_256
extern k_argmax_fast_p1,k_argmax_fast_p2,k_vec_add_128,k_moe_router_topk_256
extern k_gemm_imma_16x16_sk4_q8_0
extern k_q8_planar
extern k_quant_q8_batch,k_gemm_imma_q8_0,k_gemm_imma_64x128_q8_0
extern k_gemm_q8_0_hmma_sm86,k_gemm_f32_hmma_sm86,k_gemm_q4k_hmma_sm86,k_gemm_q5k_hmma_sm86,k_gemm_q6k_hmma_sm86,k_gemm_bf16_hmma_sm86
extern k_attn_gate_256_stripes,k_attn_merge_stripes
extern k_moe_bucket_512,k_moe_grouped_q4k_hmma,k_moe_grouped_q5k_gu_hmma,k_moe_grouped_iq4xs_hmma,k_moe_grouped_q5k_hmma,k_moe_grouped_q4k_down_hmma,k_moe_scatter_add
extern k_moe_bucket_p1_cnt,k_moe_bucket_p2_scan,k_moe_bucket_p3_scatter
extern k_delta_gates_precompute,k_delta128_prefill,k_attn_gate_256_prefill
extern k_hc_broadcast,k_hc_norm4,k_hc_down_silu,k_hc_gate_mean,k_hc_write
extern k_ple_gate_bcast,k_ple_conv_add,k_moe_gate_up_swiglu_iq4xs,k_mtp_eh_combine,k_rmsnorm_sigmoid_heads
extern k_gemv_q5k_1w,k_mtp_pack_eh,k_vram_copy_128
extern k_gemv_q8_b4,k_gemv_q5k_b4,k_gemv_q6k_b4,k_gemv_q8_b2,k_gemv_q5k_b2,k_gemv_q6k_b2

; Bare-metal environment table passed by BOOTX64.EFI in RDI
%define ENV_GGUF_BASE       0
%define ENV_GGUF_SIZE       8
%define ENV_GPU_ALLOC       16
%define ENV_GPU_DMA_COPY    24
%define ENV_GPU_SUBMIT      32
%define ENV_GPU_WAIT_U64    40
%define ENV_GPU_FILL_QMD    48
%define ENV_EMIT            56
%define ENV_EMIT_SER        64
%define ENV_UI_ENTER        72
%define ENV_READ_LINE       80
%define ENV_SET_FG          88
%define ENV_REBOOT          96
%define ENV_POWEROFF        104
%define ENV_TIMER_PORT      112
%define ENV_TUI_INIT        120
%define ENV_TUI_CLEAR       128
%define ENV_HUD_REFRESH     136
%define ENV_HUD_METRICS     144
%define ENV_VRAM_FREE       152
%define ENV_NET_POLL        160
%define ENV_NET_REGISTER    168
%define ENV_NET_INFO        176
%define ENV_NET_POLL_RX     184
%define ENV_NET_ANNOUNCE    192
%define ENV_NET_INIT        200
%define ENV_LLM_OPS         208
%define ENV_OS_RUN          216
%define ENV_PLE_BASE        224
%define ENV_PLE_SIZE        232

; Shared HUD metrics struct offsets (matches ui/tui_hud.inc)
%define HM_CTX_POS          0
%define HM_CTX_MAX          8
%define HM_CUR_TPS10        16
%define HM_PEAK_TPS10       24
%define HM_TOTAL_GEN        32
%define HM_TURNS            40
%define HM_LAYERS           48
%define HM_EXPERTS          56
%define HM_WTS_MB           64
%define HM_KV_MB            72
%define HM_INFERRING        80
%define HM_THINK_ON         84
%define HM_IS_35B           88

; hal/llm_ops.inc vtable & llm_info_t offsets
%define LLM_OPS_RESET           0
%define LLM_OPS_ENCODE          8
%define LLM_OPS_DECODE_PIECE    16
%define LLM_OPS_PREFILL         24
%define LLM_OPS_GREEDY_HEAD     32
%define LLM_OPS_DECODE_STEP     40
%define LLM_OPS_COMMIT_LAST     48
%define LLM_OPS_GET_INFO        56
%define LLM_OPS_SET_TEMP        64
%define LLM_OPS_SET_SAMPLING    72
%define LLM_OPS_SET_JSON        80
%define BM_DEF_TOP_P            __?float32?__(0.95)     ; Qwen's recommended thinking-mode settings
%define BM_DEF_TOP_K            20

%define LLM_INFO_NAME_PTR       0
%define LLM_INFO_ARCH_PTR       8
%define LLM_INFO_CTX_POS        16
%define LLM_INFO_CTX_MAX        24
%define LLM_INFO_N_LAYERS       32
%define LLM_INFO_N_EXPERTS      40
%define LLM_INFO_TOK_IM_START   48
%define LLM_INFO_TOK_IM_END     52
%define LLM_INFO_TOK_THINK_S    56
%define LLM_INFO_TOK_THINK_E    60
%define LLM_INFO_FAMILY_ID      64
%define LLM_INFO_FLAGS          68
%define LLM_INFO_SHORT_PTR      72
%define LLM_INFO_WTS_MB         80
%define LLM_INFO_KV_MB          88
%define LLM_INFO_TOK_TR_OPEN    96
%define LLM_INFO_TOK_TR_CLOSE   100

global bm_qwen35_entry
global sys_write_all
global str_len

; ============================================================================
; Entry point pinned at exact 0x400000 (.text.entry)
; RDI = pointer to bm_env in BOOTX64.EFI
; ============================================================================
section .text.entry
bm_qwen35_entry:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [bm_env_ptr],rdi
    mov [bm_saved_rsp],rsp
    fninit

    ; Default engine configuration (auto-sized FP16 KV up to 64K, IMMA Tensor Cores)
    mov byte [use_imma],1
    mov byte [kv_half],1
    mov dword [device],0
    mov qword [max_seq],8192
    mov qword [gen_count],192
    mov byte [no_think],1
    mov byte [raw_mode],0
    ; Sample instead of greedy decoding: Qwen3.5/Qwen4 thinking models loop endlessly
    ; under greedy decoding. Qwen's recommended thinking-mode settings; /temp changes
    ; the temperature (0 = greedy).
    mov dword [temperature],__?float32?__(0.6)
    mov dword [sample_p],BM_DEF_TOP_P
    mov dword [sample_k],BM_DEF_TOP_K
    rdtsc                               ; seed the xorshift sampler (no getrandom here)
    shl rdx,32
    or rax,rdx
    mov rdx,0x9e3779b97f4a7c15
    xor rax,rdx
    jnz .seed_ok
    inc rax
.seed_ok:
    mov [rng_state],rax

    lea rdi,[k_bm_open]
    call sys_write_str
    lea rdi,[k_dummy_path]
    call gg_open
    mov rax,[bm_env_ptr]
    mov rdi,[rax+ENV_PLE_BASE]
    mov rsi,[rax+ENV_PLE_SIZE]
    test rdi,rdi
    jz .bm_no_ple
    test rsi,rsi
    jz .bm_no_ple
    call gg_parse_ple_mem
.bm_no_ple:

    lea rdi,[k_bm_init]
    call sys_write_str
    call graph_init
    call bm_extract_gguf_meta

    ; Auto-size max_seq (64K -> 32K -> 16K -> 8K -> 4K -> 2K) to exact free VRAM!
    mov rax,[bm_env_ptr]
    mov rbx,[rax+ENV_VRAM_FREE]
    mov rcx,[data_bytes]
    add rcx,260*1024*1024               ; activations + DeltaNet + alignment headroom
    cmp byte [is_qwen4],0
    je .bm_q35_est
    add rcx,320*1024*1024               ; Qwen4 HC/PLE/MTP activation + rollback buffers
    mov rdx,800*1024*1024               ; ~690 MiB IMMA Q8 planar views on Qwen4-35B-A3B
    jmp .imma_est
.bm_q35_est:
    mov rdx,350*1024*1024
    cmp qword [experts],0
    je .imma_est
    mov rdx,1460*1024*1024              ; ~1.43 GiB IMMA Q8 planar views on 35B MoE
.imma_est:
    add rcx,rdx
    xor r8d,r8d                         ; r8 = free bytes available for FP16 KV
    cmp rbx,rcx
    jbe .ctx_floor
    mov r8,rbx
    sub r8,rcx
    ; bytes_per_token = (nlayer - nlinear + mtp_ready) * 2 (K+V) * kvwidth * 2 (FP16)
    mov rax,[nlayer]
    sub rax,[nlinear]
    movzx edx,byte [mtp_ready]
    add rax,rdx
    shl rax,2
    imul rax,[kvwidth]                  ; rax = bytes_per_tok (20-22 KiB on 35B!)
    mov rcx,65536
.ctx_try:
    mov rdx,rax
    imul rdx,rcx
    cmp rdx,r8
    jbe .ctx_pick
    shr rcx,1
    cmp rcx,2048
    jae .ctx_try
.ctx_floor:
    mov ecx,2048
.ctx_pick:
    mov [max_seq],rcx
    mov rax,[kvwidth]
    imul rax,rcx
    shl rax,1                           ; FP16 KV bytes per K or V buffer
    mov [kv_bytes],rax

    call tokenizer_init
    ; Optional non-fatal lookup of native <tool_response> / </tool_response> special IDs
    mov dword [bm_tok_tr_open],0
    mov dword [bm_tok_tr_close],0
    lea rsi,[k_tok_tr_open]
    mov edx,15
    call vslot
    test edx,edx
    jz .no_tro
    dec edx
    mov [bm_tok_tr_open],edx
.no_tro:
    lea rsi,[k_tok_tr_close]
    mov edx,16
    call vslot
    test edx,edx
    jz .no_trc
    dec edx
    mov [bm_tok_tr_close],edx
.no_trc:

    lea rdi,[k_bm_upload]
    call sys_write_str
    xor edi,edi
    call device_init

    lea rdi,[k_bm_alloc]
    call sys_write_str
    call graph_alloc

    lea rdi,[k_bm_ready]
    call sys_write_str

    ; Populate shared HUD metrics struct (exact geometry + VRAM breakdown + 64K ctx)
    mov rbx,[bm_env_ptr]
    mov rbx,[rbx+ENV_HUD_METRICS]
    mov qword [rbx+HM_CTX_POS],0
    mov rax,[max_seq]
    mov [rbx+HM_CTX_MAX],rax
    mov rax,[nlayer]
    mov [rbx+HM_LAYERS],rax
    mov rcx,[experts]
    mov [rbx+HM_EXPERTS],rcx
    xor edx,edx
    test rcx,rcx
    setnz dl
    mov [rbx+HM_IS_35B],edx
    mov rax,[data_bytes]
    shr rax,20
    mov [rbx+HM_WTS_MB],rax
    mov [bm_wts_mb],rax
    ; Exact FP16 KV MiB = (nlayer - nlinear + mtp_ready) * 2 * kv_bytes / 1 MiB
    mov rax,[nlayer]
    sub rax,[nlinear]
    movzx edx,byte [mtp_ready]
    add rax,rdx
    shl rax,1
    imul rax,[kv_bytes]
    shr rax,20
    mov [rbx+HM_KV_MB],rax
    mov [bm_kv_mb],rax
    mov dword [rbx+HM_INFERRING],0
    mov dword [rbx+HM_THINK_ON],0

    ; Register model-agnostic hal/llm_ops.inc vtable in BOOTX64.EFI!
    mov rax,[bm_env_ptr]
    mov rbx,[rax+ENV_LLM_OPS]
    test rbx,rbx
    jz .skip_ops
    lea rcx,[bm_llm_reset]
    mov [rbx+LLM_OPS_RESET],rcx
    lea rcx,[bm_llm_encode]
    mov [rbx+LLM_OPS_ENCODE],rcx
    lea rcx,[bm_llm_decode_piece]
    mov [rbx+LLM_OPS_DECODE_PIECE],rcx
    lea rcx,[bm_llm_prefill]
    mov [rbx+LLM_OPS_PREFILL],rcx
    lea rcx,[bm_llm_greedy_head]
    mov [rbx+LLM_OPS_GREEDY_HEAD],rcx
    lea rcx,[bm_llm_decode_step]
    mov [rbx+LLM_OPS_DECODE_STEP],rcx
    lea rcx,[bm_llm_commit_last]
    mov [rbx+LLM_OPS_COMMIT_LAST],rcx
    lea rcx,[bm_llm_get_info]
    mov [rbx+LLM_OPS_GET_INFO],rcx
    lea rcx,[bm_llm_set_temp]
    mov [rbx+LLM_OPS_SET_TEMP],rcx
    lea rcx,[bm_llm_set_sampling]
    mov [rbx+LLM_OPS_SET_SAMPLING],rcx
    lea rcx,[bm_llm_set_json]
    mov [rbx+LLM_OPS_SET_JSON],rcx
.skip_ops:

    ; Bring up bare-metal NIC + DHCPv4 AFTER 20.5 GiB GPU weight upload so
    ; the e1000 RX ring never overflows during boot!
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_INIT]

    ; Hand control to the model-agnostic Self-Evolving Bare-Metal OS!
    mov rax,[bm_env_ptr]
    call [rax+ENV_OS_RUN]

bm_return:
    mov rsp,[bm_saved_rsp]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Dynamic GGUF Metadata Extraction (general.name & general.architecture)
; Supports Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Qwen3.5-0.8B, etc. automatically!
; ============================================================================
section .text
bm_copy_gguf_str:
    ; rdi=dst, esi=max_chars, rdx=gg_meta_val_ptr -> eax=1 copied / 0 absent
    test rdx,rdx
    jz .no
    cmp dword [rdx],8                   ; GGUF_TYPE_STRING
    jne .no
    mov rcx,[rdx+4]                     ; string byte length
    test rcx,rcx
    jz .no
    cmp rcx,rsi
    jbe .len_ok
    mov rcx,rsi
.len_ok:
    lea r8,[rdx+12]
    xor r9d,r9d
.cp:
    cmp r9,rcx
    jae .fin
    mov al,[r8+r9]
    cmp al,32
    jb .fin
    cmp al,126
    ja .fin
    mov [rdi+r9],al
    inc r9
    jmp .cp
.fin:
    mov byte [rdi+r9],0
    test r9,r9
    jz .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

bm_copy_zstr:
    ; rdi=dst, rsi=src_zstr
.lp:
    mov al,[rsi]
    mov [rdi],al
    inc rsi
    inc rdi
    test al,al
    jnz .lp
    ret

bm_extract_gguf_meta:
    push rbx
    ; 1. general.name -> bm_model_name
    lea rdi,[k_gg_name]
    call gg_meta
    lea rdi,[bm_model_name]
    mov esi,48
    mov rdx,rax
    call bm_copy_gguf_str
    test eax,eax
    jnz .have_name
    lea rdi,[bm_model_name]
    lea rsi,[k_def_name_08b]
    cmp qword [experts],0
    je .def_nm
    lea rsi,[k_def_name_35b]
.def_nm:
    call bm_copy_zstr

.have_name:
    ; 2. general.architecture -> bm_model_arch
    lea rdi,[k_gg_arch]
    call gg_meta
    lea rdi,[bm_model_arch]
    mov esi,24
    mov rdx,rax
    call bm_copy_gguf_str
    test eax,eax
    jnz .have_arch
    lea rdi,[bm_model_arch]
    lea rsi,[arch_dense]
    cmp qword [experts],0
    je .def_ar
    lea rsi,[arch_moe]
.def_ar:
    call bm_copy_zstr

.have_arch:
    ; 3. Derive short prompt/badge prefix bm_model_short (up to first '-'/' ' or 12 chars)
    lea rsi,[bm_model_name]
    lea rdi,[bm_model_short]
    xor ecx,ecx
.sh_lp:
    cmp ecx,12
    jae .sh_end
    mov al,[rsi+rcx]
    test al,al
    jz .sh_end
    cmp al,'-'
    je .sh_end
    cmp al,' '
    je .sh_end
    mov [rdi+rcx],al
    inc ecx
    jmp .sh_lp
.sh_end:
    mov byte [rdi+rcx],0
    test ecx,ecx
    jnz .done
    lea rdi,[bm_model_short]
    lea rsi,[k_def_short]
    call bm_copy_zstr
.done:
    pop rbx
    ret

; ============================================================================
; hal/llm_ops.inc SysV-ABI Implementations (all preserve rbx,rbp,r12-r15!)
; ============================================================================
bm_llm_reset:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call clear_state
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov qword [rcx+HM_CTX_POS],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; u64 bm_llm_encode(rdi=text, rsi=len, rdx=out_ids, rcx=max_ids) -> rax=count
bm_llm_encode:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    test rsi,rsi
    jz .zero
    test rcx,rcx
    jz .zero
    ; Clamp input byte length to min(len, max_ids, 65536) because BPE emits <= 1 tok/byte!
    cmp rsi,rcx
    jbe .c1
    mov rsi,rcx
.c1:
    mov rax,65536
    cmp rsi,rax
    jbe .c2
    mov rsi,rax
.c2:
    mov rbp,rdx                         ; save out_ids start
    ; encode_text(rsi=text, rdx=len, rdi=out_ids) -> rdi=out_end
    mov rax,rdi                         ; text
    mov rdi,rdx                         ; out_ids
    mov rdx,rsi                         ; len
    mov rsi,rax                         ; text
    call encode_text
    mov rax,rdi
    sub rax,rbp
    shr rax,2
    jmp .out
.zero:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; (rax=bytes_ptr, rdx=len) bm_llm_decode_piece(edi=tok_id)
bm_llm_decode_piece:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call decode_token_piece             ; returns rsi=merge_buf, rdx=len
    mov rax,rsi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void bm_llm_prefill(rdi=ids_ptr, rsi=count)
bm_llm_prefill:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    test rsi,rsi
    jz .done
    mov rdx,rsi
    mov rsi,rdi
    call bm_prefill_ids
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov rax,[position]
    mov [rcx+HM_CTX_POS],rax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; eax=tok_id bm_llm_greedy_head(void)
bm_llm_greedy_head:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    test dword [temperature],0x7fffffff
    jz .greedy
    call project_head                   ; full logits for the sampler
    call flush_graph
    call sample_logits
    call bm_json_advance
    jmp .out
.greedy:
    call greedy_head
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; eax=tok_id bm_llm_decode_step(edi=tok_id)
bm_llm_decode_step:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [bm_last_tok],edi
    lea rsi,[bm_last_tok]
    mov edx,1
    call bm_hist_put
    mov edi,[bm_last_tok]
    call decode_step_and_head
    test dword [temperature],0x7fffffff
    jz .picked
    call sample_logits                  ; decode_step_and_head left the logits in [logits]
    call bm_json_advance
.picked:
    push rax
    mov rcx,[bm_env_ptr]
    mov rcx,[rcx+ENV_HUD_METRICS]
    mov rdx,[position]
    mov [rcx+HM_CTX_POS],rdx
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void bm_llm_commit_last(edi=tok_id)
bm_llm_commit_last:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [bm_last_tok],edi
    lea rsi,[bm_last_tok]
    mov edx,1
    call bm_hist_put
    call forward
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov rax,[position]
    mov [rcx+HM_CTX_POS],rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void bm_llm_get_info(rdi=out_llm_info_128b)
bm_llm_get_info:
    lea rax,[bm_model_name]
    mov [rdi+LLM_INFO_NAME_PTR],rax
    lea rax,[bm_model_arch]
    mov [rdi+LLM_INFO_ARCH_PTR],rax
    mov rax,[position]
    mov [rdi+LLM_INFO_CTX_POS],rax
    mov rax,[max_seq]
    mov [rdi+LLM_INFO_CTX_MAX],rax
    mov rax,[nlayer]
    mov [rdi+LLM_INFO_N_LAYERS],rax
    mov rax,[experts]
    mov [rdi+LLM_INFO_N_EXPERTS],rax
    mov eax,[tok_start]
    mov [rdi+LLM_INFO_TOK_IM_START],eax
    mov eax,[tok_end]
    mov [rdi+LLM_INFO_TOK_IM_END],eax
    mov eax,[tok_think]
    mov [rdi+LLM_INFO_TOK_THINK_S],eax
    mov eax,[tok_think_end]
    mov [rdi+LLM_INFO_TOK_THINK_E],eax
    mov dword [rdi+LLM_INFO_FAMILY_ID],0 ; FAM_QWEN_CHATML
    mov dword [rdi+LLM_INFO_FLAGS],1     ; has_think_tokens
    lea rax,[bm_model_short]
    mov [rdi+LLM_INFO_SHORT_PTR],rax
    mov rax,[bm_wts_mb]
    mov [rdi+LLM_INFO_WTS_MB],rax
    mov rax,[bm_kv_mb]
    mov [rdi+LLM_INFO_KV_MB],rax
    mov eax,[bm_tok_tr_open]
    mov [rdi+LLM_INFO_TOK_TR_OPEN],eax
    mov eax,[bm_tok_tr_close]
    mov [rdi+LLM_INFO_TOK_TR_CLOSE],eax
    ret

; Record rdx token ids at rsi into sample_history[position..] (the sampler's
; repeat-penalty window). Preserves rsi, rdx.
bm_hist_put:
    push rcx
    push rsi
    push rdi
    mov rdi,[position]
    lea rcx,[rdi+rdx]
    cmp rcx,65536                       ; sample_history capacity
    ja .out
    lea rdi,[sample_history+rdi*4]
    mov rcx,rdx
    cld
    rep movsd
.out:
    pop rdi
    pop rsi
    pop rcx
    ret

; void bm_llm_set_temp(edi = temperature as f32 bits; <=0 or non-finite = greedy)
bm_llm_set_temp:
    test edi,0x80000000                 ; negative or -0.0 -> greedy (+0.0)
    jnz .zero
    cmp edi,0x7f800000                  ; Inf/NaN -> greedy (+0.0)
    jae .zero
    mov [temperature],edi
    ret
.zero:
    mov dword [temperature],0
    ret

; void bm_llm_set_sampling(edi = temperature f32 bits (<=0 or non-finite = greedy),
; esi = top-p f32 bits (<=0 or non-finite = default), edx = top-k (0 = default),
; rcx = RNG seed (0 = leave the RNG alone))
bm_llm_set_sampling:
    test edi,0x80000000
    jnz .t_zero
    cmp edi,0x7f800000
    jb .t_set
.t_zero:
    xor edi,edi
.t_set:
    mov [temperature],edi
    test esi,esi
    jz .p_def
    test esi,0x80000000
    jnz .p_def
    cmp esi,0x7f800000
    jb .p
.p_def:
    mov esi,BM_DEF_TOP_P
.p:
    mov [sample_p],esi
    test edx,edx
    jnz .k
    mov edx,BM_DEF_TOP_K
.k:
    mov [sample_k],edx
    test rcx,rcx
    jz .ret
    mov [rng_state],rcx
.ret:
    ret

%include "json_gate.inc"               ; jg_reset, jg_feed

; void bm_llm_set_json(edi = 1: JSON mode on, starting a new object; 0: off)
; In JSON mode the sampler only gets tokens that keep the reply one JSON object.
bm_llm_set_json:
    xor eax,eax
    test edi,edi
    jz .set
    lea rdi,[bm_json_state]
    call jg_reset
    lea rax,[bm_json_gate]
.set:
    mov [sample_gate],rax
    ret

; The sampler's gate in JSON mode: eax = token id -> eax = 1 when the reply is still the
; beginning of a JSON object with this token added. The end-of-turn token passes once
; the object is closed, and then nothing else does. Preserves all other registers.
bm_json_gate:
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    cmp byte [bm_json_state+JG_MODE],JG_M_DONE
    sete bl
    cmp eax,[tok_end]
    je .verdict                         ; bl: may the turn end?
    xor bl,1
    jz .verdict                         ; the object is closed: only the end may follow
    xor ebx,ebx
    mov edi,eax
    call decode_token_piece             ; rsi = bytes, rdx = len (clobbers rax,rbx,rcx,rdi,r8,r9)
    xor ebx,ebx
    test rdx,rdx
    jz .verdict                         ; a token that writes nothing would never finish
    push rsi
    lea rsi,[bm_json_state]
    lea rdi,[bm_json_try]
    mov ecx,JG_SIZE
    rep movsb
    pop rsi
    lea rdi,[bm_json_try]
    call jg_feed
    mov ebx,eax
.verdict:
    movzx eax,bl
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

; eax = the token just sampled: move the JSON checker past it. Preserves rax.
bm_json_advance:
    cmp qword [sample_gate],0
    je .ret
    cmp eax,[tok_end]
    je .ret
    push rax
    mov edi,eax
    call decode_token_piece
    lea rdi,[bm_json_state]
    call jg_feed
    pop rax
.ret:
    ret

bm_prefill_ids:
    mov [bm_chunk_in],rsi
    mov [bm_chunk_rem],rdx
.lp:
    mov rdx,[bm_chunk_rem]
    test rdx,rdx
    jz .done
    mov eax,BM_PREFILL_STEP
    cmp rdx,rax
    cmova rdx,rax
    mov [bm_chunk_sz],rdx
    mov rsi,[bm_chunk_in]
    call bm_hist_put
    call forward
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_POLL_RX]
    mov rax,[bm_chunk_sz]
    sub [bm_chunk_rem],rax
    shl rax,2
    add [bm_chunk_in],rax
    jmp .lp
.done:
    ret

; ============================================================================
; Bare-Metal Shims replacing nvrm.o & syscalls.o (ZERO Linux syscalls!)
; ============================================================================
gpu_init:
    xor eax,eax
    ret

gpu_alloc:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_ALLOC]

gpu_dma_copy:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_DMA_COPY]

gpu_submit_compute:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_SUBMIT]

gpu_wait_u64:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_WAIT_U64]

gpu_fill_qmd_base:
    mov r10,rcx
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_FILL_QMD]

bm_emit:
    push rcx
    mov rcx,[bm_env_ptr]
    call [rcx+ENV_EMIT]
    pop rcx
    ret

bm_emit_ser:
    push rcx
    mov rcx,[bm_env_ptr]
    call [rcx+ENV_EMIT_SER]
    pop rcx
    ret

sys_openat_ro:
    mov eax,3
    ret

sys_fstat:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_SIZE]
    mov [rsi+48],rax
    xor eax,eax
    ret

sys_mmap_file:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_BASE]
    ret

sys_close:
    xor eax,eax
    ret

sys_write_all:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    xor ebx,ebx
.lp:
    cmp rbx,r13
    jae .done
    movzx eax,byte [r12+rbx]
    cmp al,10
    jne .not_nl
    mov al,13
    call bm_emit
    mov al,10
    call bm_emit
    jmp .nxt
.not_nl:
    cmp al,9
    jne .not_tab
    mov al,' '
    call bm_emit
    call bm_emit
    jmp .nxt
.not_tab:
    cmp al,32
    jb .nxt
    cmp al,126
    jbe .raw
    call bm_emit_ser
    jmp .nxt
.raw:
    call bm_emit
.nxt:
    inc rbx
    jmp .lp
.done:
    mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret

sys_write_str:
    push rdi
    call str_len
    pop rsi
    mov rdx,rax
    mov edi,1
    jmp sys_write_all

sys_print_u64:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    mov rax,rdi
    test rax,rax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .pr
.div:
    test rax,rax
    jz .pr
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.pr:
    mov rdi,rbx
    call sys_write_str
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

str_len:
    xor eax,eax
.lp:
    cmp byte [rdi+rax],0
    je .done
    inc rax
    jmp .lp
.done:
    ret

usage_error:
fatal:
    call sys_write_str
    lea rdi,[newline]
    call sys_write_str
    jmp bm_return
success:
    jmp bm_return
next_option:
parse_f32:
    xorps xmm0,xmm0
    ret

; ============================================================================
; Data & BSS
; ============================================================================
section .rodata
k_dummy_path:   db 'MODEL.GGUF',0
k_gg_name:      db 'general.name',0
k_gg_arch:      db 'general.architecture',0
k_def_name_35b: db 'Qwen3.5-35B-A3B',0
k_def_name_08b: db 'Qwen3.5-0.8B',0
k_def_short:    db 'Qwen',0
k_tok_tr_open:  db '<tool_response>'
k_tok_tr_close: db '</tool_response>'
newline:        db 10,0
k_bm_open:      db 'M3-Engine: Parsing GGUF v3 header in RAM...',10,0
k_bm_init:      db 'M3-Engine: Building graph geometry & BPE tokenizer...',10,0
k_bm_upload:    db 'M3-Engine: Uploading weights -> ', GPU_CARD, ' GDDR6X via 0xC7B5 DMA...',10,0
k_bm_alloc:     db 'M3-Engine: Packing IMMA Q8 views, DeltaNet/KV states & decode graph...',10,0
k_bm_ready:     db '*** BARE-METAL LLM ENGINE READY ON REAL ', GPU_CARD, ' (ZERO LINUX!) ***',10,0

section .bss
bm_env_ptr:     resq 1
bm_saved_rsp:   resq 1
bm_chunk_in:    resq 1
bm_chunk_rem:   resq 1
bm_chunk_sz:    resq 1
bm_wts_mb:      resq 1
bm_kv_mb:       resq 1
bm_last_tok:    resd 1
bm_tok_tr_open: resd 1
bm_tok_tr_close: resd 1
first_id:       resd 1
device:         resd 1
kv_half:        resb 1
use_imma:       resb 1
no_think:       resb 1
raw_mode:       resb 1
alignb 8
gen_count:      resq 1
prompt_text:    resq 1
processed:      resq 1
bm_model_name:  resb 64
bm_model_arch:  resb 32
bm_model_short: resb 24

; The GPU's enabled SMs for the pack's stream-K GEMMs (host_graph.asm). Nothing
; on bare metal asks GSP-RM for the count yet, so it stays 0 and the host sizes
; stream-K for 80 SMs (the A10G's). That only sets how the work is split: the
; GEMMs and their fixup kernel need no CTA to wait on another, so they are
; correct on any SM count.
section .data
global gpu_sm_count
align 4
gpu_sm_count:   dd 0
%define GPU_SM_COUNT_LOCAL
section .bss

; Include the EXACT unmodified battle-tested Qwen3.5/3.6 MoE engine modules!
%include "gguf_qwen35.asm"
%include "host_device.asm"
%include "host_graph.asm"
%include "host_tokenizer.asm"
%include "host_sampling.asm"
section .bss
bm_json_state: resb JG_SIZE             ; where the reply is in its JSON object
bm_json_try:   resb JG_SIZE             ; scratch copy for trying a candidate token
section .text
