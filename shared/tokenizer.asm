; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc).
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_bpe
global tok_build_chat_prompt
global tok_build_chat_prompt_sys
global tok_write_stdout
%ifndef BARE_METAL
global g_tok_pretok
extern pretok_next
%endif

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
; Default: the whole text is one piece. With --pretok (g_tok_pretok != 0) the
; text is first cut into the pieces of the reference tokenizer's regex
; pre-tokenizer (pretok.asm) and each piece is encoded by itself, so merges do
; not cross a piece. The bare-metal kernel has no pre-tokenizer.
; All of the text or nothing: rax = TOK_TOO_LONG (-1) when its tokens do not
; fit in max_toks.
; ----------------------------------------------------------------------------
tok_encode_bpe:
%ifndef BARE_METAL
    cmp     qword [rel g_tok_pretok], 0
    je      tok_bpe_piece
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; text
    mov     rbp, rsi                    ; bytes left
    mov     r12, rdx                    ; out_toks
    mov     r13, rcx                    ; max_toks
    xor     r14d, r14d                  ; tokens so far
.pt_lp:
    test    rbp, rbp
    jz      .pt_done
    mov     rdi, rbx
    mov     rsi, rbp
    call    pretok_next
    mov     r15, rax                    ; bytes of the piece
    mov     rdi, rbx
    mov     rsi, r15
    lea     rdx, [r12 + r14*4]
    mov     rcx, r13
    sub     rcx, r14                    ; room left (0 when full: any piece is too long)
    call    tok_bpe_piece
    test    rax, rax
    js      .pt_long
    add     r14, rax
    add     rbx, r15
    sub     rbp, r15
    jmp     .pt_lp
.pt_long:
    mov     r14, rax                    ; TOK_TOO_LONG
.pt_done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; Long pieces keep a list of live tokens and a minimum tree of merge candidates.
; A leaf is (unsigned rank, original byte index), so a tie always goes left.
; Only the two neighbors of a merge and the removed leaf need re-evaluation.
%define BPE_TREE_MIN 32
%define BPE_TOK     0
%define BPE_PREV    4
%define BPE_NEXT    8
%define BPE_MERGED 12
%ifdef BARE_METAL
%define BPE_OS_SLOTS 1024              ; enough for a Phase 2 line or boot prompt
%endif

tok_bpe_piece:
    cmp     rsi, BPE_TREE_MIN
    jb      tok_bpe_scan
%ifdef BARE_METAL
    cmp     rsi, BPE_OS_SLOTS
    ja      tok_bpe_scan
    cmp     rsi, rcx                    ; preserve the kernel scan's input limit
    ja      tok_bpe_scan
%else
    cmp     rsi, TOK_WORK_SLOTS
    ja      tok_bpe_scan               ; same input limit and fallback as before
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     [rsp], rdi                 ; text
    mov     [rsp + 8], rsi             ; bytes
    mov     [rsp + 16], rdx            ; output
    mov     [rsp + 24], rcx            ; capacity
    mov     ebx, esi                   ; number of live nodes

    lea     rax, [rsi - 1]
    bsr     rcx, rax
    mov     r13d, 2
    shl     r13, cl                    ; leaf count = next power of two >= len
%ifdef BARE_METAL
    ; Only the BSP uses the tokenizer; avoid putting 32 KiB on its stack.
    lea     r12, [rel bpe_os_work]
%else
    lea     rsi, [rbx + r13]
    shl     rsi, 4                     ; len * 16 for nodes, leaves * 16 for tree
    mov     [rsp + 32], rsi
    xor     edi, edi                   ; mmap(NULL, size, RW, PRIVATE | ANON, -1, 0)
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, 9
    syscall
    cmp     rax, -4095
    jae     .fallback
    mov     r12, rax
%endif
    mov     rax, rbx
    shl     rax, 4
    lea     r14, [r12 + rax]           ; tree[1] is the root; first leaf at tree[r13]
    lea     rdi, [r14 + r13*8]
    mov     rcx, r13
    mov     rax, -1
    rep     stosq                     ; all leaves start without a valid pair

    lea     rax, [rel g_ctx]
    mov     r8, [rax + CTX_B2T_PTR]
    mov     rdi, [rsp]
    xor     ecx, ecx
    mov     rdx, r12
.map:
    movzx   eax, byte [rdi + rcx]
    mov     eax, [r8 + rax*4]
    mov     [rdx + BPE_TOK], eax
    lea     eax, [rcx - 1]
    mov     [rdx + BPE_PREV], eax
    inc     ecx
    mov     [rdx + BPE_NEXT], ecx
    add     rdx, 16
    cmp     ecx, ebx
    jb      .map
    mov     dword [rdx - 16 + BPE_NEXT], -1

    xor     r8d, r8d
.leaves:
    call    .candidate
    lea     rdx, [r13 + r8]
    mov     [r14 + rdx*8], rax
    inc     r8d
    cmp     r8d, ebx
    jb      .leaves
    lea     rdx, [r13 - 1]
.build:
    lea     r9, [rdx + rdx]
    mov     rax, [r14 + r9*8]
    mov     rcx, [r14 + r9*8 + 8]
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [r14 + rdx*8], rax
    dec     edx
    jnz     .build

.merge:
    mov     rax, [r14 + 8]
    cmp     rax, -1
    je      .emit
    mov     r15d, eax                  ; left node survives, keeping its order
    mov     edi, eax
    shl     rdi, 4
    add     rdi, r12
    mov     esi, [rdi + BPE_PREV]
    mov     ebp, [rdi + BPE_NEXT]
    mov     eax, [rdi + BPE_MERGED]
    mov     [rdi + BPE_TOK], eax
    mov     rax, rbp
    shl     rax, 4
    lea     rdx, [r12 + rax]
    mov     eax, [rdx + BPE_NEXT]
    mov     [rdi + BPE_NEXT], eax
    mov     dword [rdx + BPE_NEXT], -1
    test    eax, eax
    js      .repair
    shl     rax, 4
    mov     [r12 + rax + BPE_PREV], r15d
.repair:
    mov     r8d, ebp
    call    .update                     ; remove the right node's pair
    mov     r8d, r15d
    call    .update                     ; merged token -> following token
    test    esi, esi
    js      .merged
    mov     r8d, esi
    call    .update                     ; preceding token -> merged token
.merged:
    dec     ebx
    jmp     .merge

.emit:
    mov     edi, ebx
    cmp     rdi, [rsp + 24]
    ja      .too_long
    mov     rdi, [rsp + 16]
    xor     eax, eax
.copy:
    shl     rax, 4
    mov     edx, [r12 + rax + BPE_TOK]
    mov     [rdi], edx
    add     rdi, 4
    mov     eax, [r12 + rax + BPE_NEXT]
    test    eax, eax
    jns     .copy
    jmp     .unmap
.too_long:
    mov     rbx, TOK_TOO_LONG
.unmap:
%ifndef BARE_METAL
    mov     rdi, r12
    mov     rsi, [rsp + 32]
    mov     eax, 11                     ; munmap
    syscall
%endif
    mov     rax, rbx
    jmp     .return
%ifndef BARE_METAL
.fallback:
    mov     rdi, [rsp]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 16]
    mov     rcx, [rsp + 24]
    mov     rax, -2                    ; internal sentinel for the scan path
%endif
.return:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
%ifndef BARE_METAL
    cmp     rax, -2
    je      tok_bpe_scan
%endif
    ret

; r8d = node index; return candidate in rax, stash its merged token in the node.
; Preserve rsi (the preceding node when repairing leaves).
.candidate:
    mov     r9, r8
    shl     r9, 4
    add     r9, r12
    mov     eax, [r9 + BPE_NEXT]
    test    eax, eax
    js      .absent
    shl     rax, 4
    mov     r10d, [r9 + BPE_TOK]
    shl     r10, 32
    mov     edx, [r12 + rax + BPE_TOK]
    or      r10, rdx
    mov     rdx, FIB_MULT_64
    imul    rdx, r10
    shr     rdx, HT_SHIFT
    lea     rdi, [rel g_ctx]
    mov     rcx, [rdi + CTX_HT_PTR]
    mov     r11, [rdi + CTX_HT_MASK]
    and     rdx, r11
    push    rdx                         ; start_slot
.probe:
    mov     rdi, rdx
    shl     rdi, 4
    mov     eax, [rcx + rdi + HT_RANK]
    cmp     eax, HT_EMPTY_RANK
    je      .absent_pop
    cmp     [rcx + rdi + HT_KEY], r10
    je      .hit
    inc     rdx
    and     rdx, r11
    cmp     rdx, [rsp]
    jne     .probe
.absent_pop:
    add     rsp, 8
    jmp     .absent
.hit:
    add     rsp, 8
    mov     edx, [rcx + rdi + HT_MERGED]
    mov     [r9 + BPE_MERGED], edx
    shl     rax, 32
    or      rax, r8
    ret
.absent:
    mov     rax, -1
    ret

; Update one leaf and walk to the root until an ancestor is unchanged.
.update:
    call    .candidate
    lea     rdx, [r13 + r8]
.propagate:
    cmp     [r14 + rdx*8], rax
    je      .updated
    mov     [r14 + rdx*8], rax
    cmp     edx, 1
    je      .updated
    mov     ecx, edx
    xor     ecx, 1
    mov     rcx, [r14 + rcx*8]
    cmp     rax, rcx
    cmova   rax, rcx
    shr     edx, 1
    jmp     .propagate
.updated:
    ret

; Byte-level BPE scan for short pieces or when tree workspace is unavailable.
; The merges start from one token per byte, in out_toks when the piece has no
; more bytes than max_toks. A longer piece is merged by the same loop in an
; anonymous mapping with a slot per byte, and its tokens are copied to out_toks
; if they fit: the same ids as with room for every byte, since the merges never
; look at the room. TOK_TOO_LONG when they do not fit, when the piece has more
; than TOK_WORK_SLOTS bytes or when the mapping fails. Raw syscalls, because
; tokenizer.o is also linked into hosts without syscalls.o; none of those
; passes less room than bytes.
tok_bpe_scan:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     qword [rsp], 0              ; the mapping, 0: merged in out_toks
    mov     [rsp + 8], rdx              ; out_toks
    mov     [rsp + 16], rcx             ; max_toks
    mov     [rsp + 24], rdi             ; text
    mov     [rsp + 32], rsi             ; len

    test    rsi, rsi
    jz      .ret_zero
    mov     r15, rdx                    ; tokens: out_toks
    cmp     rsi, rcx
    jbe     .len_ok
%ifdef BARE_METAL
    mov     rsi, rcx                    ; the kernel's lines (1 KiB) never get here
    test    rsi, rsi
    jz      .ret_zero
%else
    cmp     rsi, TOK_WORK_SLOTS
    ja      .too_long
    xor     edi, edi                    ; mmap(0, len * 4, RW, PRIVATE | ANON, -1, 0)
    shl     rsi, 2
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, 9
    syscall
    cmp     rax, -4095
    jae     .too_long
    mov     [rsp], rax
    mov     r15, rax                    ; tokens: the mapping
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 32]
%endif
.len_ok:
    lea     r12, [rel g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[524288]
    mov     r14, [r12 + CTX_HT_MASK]    ; 524287
    mov     rbx, rsi                    ; n = len

    ; Step 1: map each raw UTF-8 byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx*4]
    mov     [r15 + rax*4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
    cmp     rbx, 2
    jb      .done

    mov     ebp, HT_EMPTY_RANK          ; best_rank = 0xFFFFFFFF
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     r11, [rbx - 1]              ; limit = n - 1
    xor     ecx, ecx                    ; i = 0
    mov     rsi, FIB_MULT_64            ; Fibonacci multiplier
.scan_lp:
    cmp     rcx, r11
    jae     .scan_done

    ; key = ((uint64)toks[i] << 32) | toks[i + 1]
    mov     eax, [r15 + rcx*4]
    shl     rax, 32
    mov     edx, [r15 + rcx*4 + 4]
    or      rax, rdx                    ; rax = key

    ; slot = ((key * FIB_MULT_64) >> 45) & ht_mask
    mov     rdx, rax
    imul    rdx, rsi
    shr     rdx, HT_SHIFT
    and     rdx, r14
    push    rdx                         ; start_slot

.probe_lp:
    mov     rdi, rdx
    shl     rdi, 4                      ; slot * 16 bytes
    mov     r8d, [r13 + rdi + HT_RANK]
    cmp     r8d, HT_EMPTY_RANK
    je      .probe_miss                 ; empty slot -> pair not in merge table
    cmp     [r13 + rdi + HT_KEY], rax
    je      .found_pair_pop
    inc     rdx
    and     rdx, r14                    ; (slot + 1) & ht_mask
    cmp     rdx, [rsp]
    jne     .probe_lp
.probe_miss:
    add     rsp, 8
    jmp     .scan_next

.found_pair_pop:
    add     rsp, 8
.found_pair:
    cmp     r8d, ebp                    ; rank < best_rank?
    jae     .scan_next
    mov     ebp, r8d
    mov     r9, rcx
    mov     r10d, [r13 + rdi + HT_MERGED]

.scan_next:
    inc     rcx
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found!

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9*4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx*4 + 4]
    mov     [r15 + rcx*4], eax
    inc     rcx
    jmp     .shift_lp
.shift_done:
    dec     rbx
    jmp     .bpe_loop

.ret_zero:
    xor     eax, eax
    jmp     .exit
.done:
    mov     rax, rbx
%ifndef BARE_METAL
    cmp     qword [rsp], 0
    je      .exit
    mov     r12, TOK_TOO_LONG
    cmp     rax, [rsp + 16]
    ja      .unmap
    mov     r12, rax
    mov     rdi, [rsp + 8]              ; the mapping -> out_toks
    mov     rsi, r15
    mov     rcx, rax
    rep     movsd
.unmap:
    mov     rdi, [rsp]                  ; munmap(mapping, len * 4)
    mov     rsi, [rsp + 32]
    shl     rsi, 2
    mov     eax, 11
    syscall
    mov     rax, r12
    jmp     .exit
.too_long:
    mov     rax, TOK_TOO_LONG
%endif
.exit:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; Returns total number of tokens written to out_toks, or TOK_TOO_LONG (-1)
; when the prompt does not fit.
;
; tok_build_chat_prompt_sys: same, plus r9 = system prompt (0 or "" = none) for
; a leading <|im_start|>system turn. Ignored in QWEN35 builds. TOK_TOO_LONG
; also when the system prompt does not fit.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    xor     r9d, r9d                    ; no system prompt; fall through
tok_build_chat_prompt_sys:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned
    sub     rsp, 32                     ; [rsp]=system [rsp+8]=think [rsp+16]=prompt len

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     [rsp + 8], r8               ; think_mode
    mov     [rsp], r9                   ; system

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_bpe
    jmp     .done

.chat_mode:
    xor     ebx, ebx                    ; rbx = tokens written so far
%ifdef QWEN35
    ; Template ids come from g_ctx (header-driven; Qwen3 legacy ids when the header fields are 0)
    lea     r15, [rel g_ctx]            ; raw_mode no longer needed
%else
    ; Optional system turn: <|im_start|> system \n {system} <|im_end|> \n
    mov     r9, [rsp]
    test    r9, r9
    jz      .user_turn
    cmp     byte [r9], 0
    je      .user_turn
    mov     [rsp + 16], rax             ; save user prompt byte length
    mov     dword [r13 + 0], TOK_IM_START
    mov     dword [r13 + 4], TOK_SYSTEM
    mov     dword [r13 + 8], TOK_NL
    mov     rdi, r9
    call    str_len
    mov     rdi, [rsp]
    mov     rsi, rax
    lea     rdx, [r13 + 12]
    lea     rcx, [r14 - 24]             ; room for the 5 system tags + user tags
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    lea     rbx, [rax + 3]
    mov     dword [r13 + rbx*4 + 0], TOK_IM_END
    mov     dword [r13 + rbx*4 + 4], TOK_NL
    add     rbx, 2
    mov     rax, [rsp + 16]             ; restore user prompt length
.user_turn:
%endif
    ; Prefix: <|im_start|> user \n  (3 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + 0], edx
    mov     edx, [r15 + CTX_TOK_USER]
    mov     [r13 + 4], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + 8], edx
%else
    mov     dword [r13 + rbx*4 + 0], TOK_IM_START
    mov     dword [r13 + rbx*4 + 4], TOK_USER
    mov     dword [r13 + rbx*4 + 8], TOK_NL
%endif

    ; Encode user message after the 3-token prefix
    mov     rdi, r12
    mov     rsi, rax
    lea     rdx, [r13 + rbx*4 + 12]
    mov     rcx, r14
    sub     rcx, rbx
    sub     rcx, 16
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    lea     rcx, [rax + rbx + 3]        ; current count

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_END]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_ASSISTANT]
    mov     [r13 + rcx*4 + 12], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 16], edx
%else
    mov     dword [r13 + rcx*4 + 0],  TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  TOK_NL
    mov     dword [r13 + rcx*4 + 8],  TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], TOK_NL
%endif
    add     rcx, 5

%ifdef QWEN35
    ; think_mode == 0: empty think block <think>\n\n</think>\n\n (4 tokens), both families.
    ; think_mode == 1: Qwen3.5 appends "<think>\n" (2 tokens); Qwen3 appends nothing.
%else
    ; If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
%endif
    cmp     qword [rsp + 8], 0          ; think_mode
%ifdef QWEN35
    jnz     .think_on
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_THINK_END]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 12], edx
%else
    jnz     .ret_cnt
    mov     dword [r13 + rcx*4 + 0],  TOK_THINK_START
    mov     dword [r13 + rcx*4 + 4],  TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  TOK_THINK_END
    mov     dword [r13 + rcx*4 + 12], TOK_NL2
%endif
    add     rcx, 4
%ifdef QWEN35
    jmp     .ret_cnt
.think_on:
    cmp     qword [r15 + CTX_TPL_THINK_NL], 0
    je      .ret_cnt
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    add     rcx, 2
%endif

.ret_cnt:
    mov     rax, rcx
.done:
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    sub     r8, rdx                     ; byte length
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

section .bss
%ifdef BARE_METAL
alignb 16
; For n bytes, the list uses 16*n bytes and the tree uses 2*L qwords,
; with L = next power of two >= n (including all padding leaves).
; BPE_OS_SLOTS is a power of two, so both n and L are <= BPE_OS_SLOTS.
bpe_os_work:   resb 32 * BPE_OS_SLOTS
%else
alignb 8
g_tok_pretok:   resq 1                  ; 1 = --pretok (default 0)
%endif
