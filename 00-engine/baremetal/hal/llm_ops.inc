; ============================================================================
; hal/llm_ops.inc - Model-Agnostic Bare-Metal LLM Engine HAL Contract
;
; Decouples the Self-Evolving Bare-Metal OS (Agent Harness, Split-Pane WM,
; Tool Loop, HTTP/SSE Server, Tiny-C App Runtime) from any specific model
; engine (Qwen3.5/3.6 MoE, future Dense / Llama / Gemma / DeepSeek engines).
; ============================================================================

; Unified bare-metal LLM engine vtable (64 bytes, 8 qword function pointers)
; Populated at runtime by whichever model engine initializes (e.g. qwen35_bm):
;   +0  : reset()                                     -> clears KV/recurrent state
;   +8  : encode(rdi=text, rsi=len, rdx=ids, rcx=max) -> rax = token count
;   +16 : decode_piece(edi=tok_id)                    -> rax = bytes_ptr, rdx = len
;   +24 : prefill(rdi=ids_ptr, rsi=count)             -> advances KV/recurrent state
;   +32 : greedy_head()                               -> eax = next tok_id
;   +40 : decode_step(edi=tok_id)                     -> eax = next tok_id
;   +48 : commit_last(edi=tok_id)                     -> commits final tok into KV
;   +56 : get_info(rdi=out_llm_info_128b)             -> fills llm_info_t
%define LLM_OPS_RESET           0
%define LLM_OPS_ENCODE          8
%define LLM_OPS_DECODE_PIECE    16
%define LLM_OPS_PREFILL         24
%define LLM_OPS_GREEDY_HEAD     32
%define LLM_OPS_DECODE_STEP     40
%define LLM_OPS_COMMIT_LAST     48
%define LLM_OPS_GET_INFO        56
%define LLM_OPS_SET_TEMP        64      ; void(edi = sampling temperature, f32 bits; 0 = greedy)
; void(edi = temperature f32 bits (0 = greedy), esi = top-p f32 bits (0 = engine default),
;      edx = top-k (0 = engine default), rcx = RNG seed (0 = leave the RNG as it is))
%define LLM_OPS_SET_SAMPLING    72
; void(edi = 1: until switched off, the model can only write one JSON object and can only
;      end its turn once the object is closed; 0: off). Needs a nonzero temperature.
%define LLM_OPS_SET_JSON        80
%define LLM_OPS_TABLE_SIZE      88

; Model metadata struct filled by LLM_OPS_GET_INFO (128 bytes):
%define LLM_INFO_NAME_PTR       0       ; u64 -> NUL-terminated dynamic GGUF name
%define LLM_INFO_ARCH_PTR       8       ; u64 -> NUL-terminated GGUF general.architecture
%define LLM_INFO_CTX_POS        16      ; u64 -> current context position
%define LLM_INFO_CTX_MAX        24      ; u64 -> maximum context length
%define LLM_INFO_N_LAYERS       32      ; u64 -> transformer/recurrent layer count
%define LLM_INFO_N_EXPERTS      40      ; u64 -> MoE expert count (0 = dense)
%define LLM_INFO_TOK_IM_START   48      ; u32 -> special start-of-turn token ID
%define LLM_INFO_TOK_IM_END     52      ; u32 -> special end-of-turn / EOS token ID
%define LLM_INFO_TOK_THINK_S    56      ; u32 -> <think> token ID (0 = none)
%define LLM_INFO_TOK_THINK_E    60      ; u32 -> </think> token ID (0 = none)
%define LLM_INFO_FAMILY_ID      64      ; u32 -> FAM_QWEN_CHATML / LLAMA3 / GEMMA / DEEPSEEK
%define LLM_INFO_FLAGS          68      ; u32 -> bit 0 = has_think_tokens
%define LLM_INFO_SHORT_PTR      72      ; u64 -> short badge/prompt name (e.g. "Qwen3.6")
%define LLM_INFO_WTS_MB         80      ; u64 -> weights MiB
%define LLM_INFO_KV_MB          88      ; u64 -> KV cache MiB
%define LLM_INFO_TOK_TR_OPEN    96      ; u32 -> optional <tool_response> special token ID
%define LLM_INFO_TOK_TR_CLOSE   100     ; u32 -> optional </tool_response> special token ID
%define LLM_INFO_SIZE           128

; Chat family IDs (shared with os/chat_families.inc)
%define FAM_QWEN_CHATML         0
%define FAM_LLAMA3              1
%define FAM_GEMMA               2
%define FAM_DEEPSEEK            3
%define FAM_QWEN4               4

; ----------------------------------------------------------------------------
; Thin HAL dispatch wrappers (all SysV ABI, 100% PIC-safe via llm_ops_table)
; ----------------------------------------------------------------------------
llm_hal_reset:
    mov rax,[llm_ops_table+LLM_OPS_RESET]
    test rax,rax
    jz .ret
    jmp rax
.ret:
    ret

llm_hal_encode:
    mov rax,[llm_ops_table+LLM_OPS_ENCODE]
    test rax,rax
    jz .zero
    jmp rax
.zero:
    xor eax,eax
    ret

llm_hal_decode_piece:
    mov rax,[llm_ops_table+LLM_OPS_DECODE_PIECE]
    test rax,rax
    jz .zero
    jmp rax
.zero:
    xor eax,eax
    xor edx,edx
    ret

llm_hal_prefill:
    mov rax,[llm_ops_table+LLM_OPS_PREFILL]
    test rax,rax
    jz .ret
    jmp rax
.ret:
    ret

llm_hal_set_temp:
    mov rax,[llm_ops_table+LLM_OPS_SET_TEMP]
    test rax,rax
    jz .none
    jmp rax
.none:
    ret

llm_hal_set_sampling:
    mov rax,[llm_ops_table+LLM_OPS_SET_SAMPLING]
    test rax,rax
    jz .none
    jmp rax
.none:
    ret

llm_hal_set_json:
    mov rax,[llm_ops_table+LLM_OPS_SET_JSON]
    test rax,rax
    jz .none
    jmp rax
.none:
    ret

llm_hal_greedy_head:
    mov rax,[llm_ops_table+LLM_OPS_GREEDY_HEAD]
    test rax,rax
    jz .zero
    jmp rax
.zero:
    xor eax,eax
    ret

llm_hal_decode_step:
    mov rax,[llm_ops_table+LLM_OPS_DECODE_STEP]
    test rax,rax
    jz .zero
    jmp rax
.zero:
    xor eax,eax
    ret

llm_hal_commit_last:
    mov rax,[llm_ops_table+LLM_OPS_COMMIT_LAST]
    test rax,rax
    jz .ret
    jmp rax
.ret:
    ret

llm_hal_get_info:
    mov rax,[llm_ops_table+LLM_OPS_GET_INFO]
    test rax,rax
    jz .ret
    jmp rax
.ret:
    ret

; Refresh cached llm_info_cur snapshot from active engine
llm_hal_refresh_info:
    lea rdi,[llm_info_cur]
    jmp llm_hal_get_info
