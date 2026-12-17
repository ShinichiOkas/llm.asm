; ============================================================================
; bm_dense_main.asm: the M3 engine blob's own code ([bm-engine]).
;
; The blob is the unmodified dense engine (kernels/sm86/dense with
; -DSASS_SM120 and shared/), linked position-independent with this file in
; place of main.asm:
;   - every raw `syscall` in the engine sources is a call to bm_linux_syscall
;     (m3/bm_syscall.mac), which serves the few Linux calls the engine makes
;     from the M3 image: open/fstat/mmap of the one model file (the GGUF
;     [bm-load] fetched into RAM), anonymous mmap/munmap (boot-services
;     pages), write (console/log, or the HTTP token stream), clock_gettime
;     (TSC) and exit_group (unwinds to the blob's caller);
;   - nvrm.o's GPU entry points are weakened at link time and defined here
;     on the image's GB20x engine HAL (m3_env.inc); nvrm's CPU-only QMD
;     builders (gpu_fill_qmd_base, gpu_qmd_to_v5) run verbatim.
;
; bm_dense_entry(rdi = m3 env) loads the model (gpu_model_init), then runs
; the q-bm/m3-ref.md self-test: prompt A (chat) and prompt B (raw), greedy,
; -n 32, printing the same "Prompt token IDs:" / "Gen token IDs:" lines as
; asm-llm-gpu --tokens. It stores bm_dense_generate (the net/http_openai.inc
; bm_http_generate contract) in the env. rax = 0, or the negative
; gpu_model_init error, or -1000 - code after an exit_group.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "nvrm_consts.inc"
%include "m3_env.inc"

%define SELFTEST_N 32
%define HTTP_PROMPT_CAP 16384
%define HTTP_DEFAULT_TOKENS 512

; net/http_openai.inc request / stats layouts
%define HREQ_MSGS_PTR 0
%define HREQ_MSG_COUNT 8
%define HREQ_MAX_TOKENS 16
%define HREQ_STREAM_CB 24
%define HREQ_CB_CTX 32
%define HTTP_MSG_ENTRY_SZ 24
%define HSTAT_PROMPT_TOKS 0
%define HSTAT_COMP_TOKS 8
%define HSTAT_TPS10 16
%define HSTAT_FINISH 24

extern g_ctx, g_gpu
extern gpu_model_init, gpu_forward, gpu_prefill_batch
extern gg_encode_prompt, gg_im_end, gg_arch
extern tok_write_stdout
extern sys_clock_ns
extern write_cstr, write_u64

global bm_dense_entry
global bm_linux_syscall
global gpu_init, gpu_alloc, gpu_submit_compute, gpu_submit_copy, gpu_wait_u64, gpu_dma_copy

section .rodata
k_model:    db "model.gguf",0
k_banner:   db "M3 blob: dense engine (SASS_SM120) on the GB20x engine HAL",10,0
k_load_ok:  db "M3 model loaded, ms ",0
k_load_err: db "M3 FAIL gpu_model_init err=",0
k_prompt_a: db "What is the capital of France?",0
k_prompt_b: db "The capital of France is",0
k_sel_a:    db "=== A chat",10,0
k_sel_b:    db "=== B raw",10,0
k_in_ids:   db "Prompt token IDs: ",0
k_out:      db "--- Output ---",10,0
k_gen_ids:  db 10,"Gen token IDs: ",0
k_dec:      db "decode tokens ",0
k_ms:       db " ms ",0
k_sp:       db " ",0
k_nl:       db 10,0
k_tok_err:  db "M3 FAIL tokenize",10,0
k_sys_bad:  db "M3 unhandled syscall ",0

section .data
align 8
env:        dq 0
exit_rsp:   dq 0
sink_cb:    dq 0
sink_ctx:   dq 0
sink_stop:  dq 0

section .bss
alignb 16
http_prompt: resb HTTP_PROMPT_CAP

section .text

; ---------------------------------------------------------------------------
; Entry points share one frame shape (six pushes), so exit_group can unwind
; to whichever is running.
%macro enter_blob 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [rel exit_rsp],rsp
%endmacro

bm_dense_entry:
    enter_blob
    mov [rel env],rdi
    lea rax,[rel bm_dense_generate]
    mov [rdi+M3E_GENERATE],rax
    mov edi,2
    lea rsi,[rel k_banner]
    call write_cstr

    call sys_clock_ns
    mov r14,rax
    lea rdi,[rel k_model]
    mov esi,2048                        ; asm-llm-gpu default --max-seq
    xor edx,edx
    call gpu_model_init
    test rax,rax
    js .load_fail
    call sys_clock_ns
    sub rax,r14
    xor edx,edx
    mov ecx,1000000
    div rcx
    mov rbx,rax
    mov edi,2
    lea rsi,[rel k_load_ok]
    call write_cstr
    mov edi,2
    mov rsi,rbx
    call write_u64
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr

    mov edi,2
    lea rsi,[rel k_sel_a]
    call write_cstr
    lea rdi,[rel k_prompt_a]
    xor esi,esi
    call selftest
    test eax,eax
    jnz blob_out
    mov edi,2
    lea rsi,[rel k_sel_b]
    call write_cstr
    lea rdi,[rel k_prompt_b]
    mov esi,1
    call selftest
    jmp blob_out
.load_fail:
    mov rbx,rax
    mov edi,2
    lea rsi,[rel k_load_err]
    call write_cstr
    mov rsi,rbx
    neg rsi
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr
    mov rax,rbx
blob_out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; selftest(rdi = prompt, esi = raw): main.asm's one-prompt path with -n 32
; --tokens, greedy, from KV position 0. eax = 0, or 1 when tokenizing failed.
selftest:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    lea rbx,[rel g_ctx]
    mov ecx,esi
    mov rsi,[rbx+CTX_BUF_PROMPT]
    mov rdx,[rbx+CTX_MAX_SEQ]
    xor r8d,r8d
    mov r9d,1                           ; kv_pos == 0
    call gg_encode_prompt
    test rax,rax
    jle .tok_fail
    mov r12,rax
    mov edi,2
    lea rsi,[rel k_in_ids]
    call write_cstr
    xor ebp,ebp
.in_ids:
    mov rax,[rbx+CTX_BUF_PROMPT]
    mov esi,[rax+rbp*4]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel k_sp]
    call write_cstr
    inc rbp
    cmp rbp,r12
    jb .in_ids
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr
    mov edi,2
    lea rsi,[rel k_out]
    call write_cstr
    mov rdi,[rbx+CTX_BUF_PROMPT]
    mov rsi,r12
    call prefill
    mov r15d,eax
    mov r13,r12
    call sys_clock_ns
    mov r14,rax
    xor ebp,ebp
.dec:
    cmp rbp,SELFTEST_N
    jae .done
    cmp r13,[rbx+CTX_MAX_SEQ]
    jae .done
    call is_eos
    jnz .done
    mov rax,[rbx+CTX_BUF_GEN]
    mov [rax+rbp*4],r15d
    inc rbp
    mov edi,r15d
    call tok_write_stdout
    cmp rbp,SELFTEST_N
    jae .done
    cmp r13,[rbx+CTX_MAX_SEQ]
    jae .done
    mov edi,r15d
    mov rsi,r13
    mov edx,1
    call gpu_forward
    mov r15d,eax
    inc r13
    jmp .dec
.done:
    call sys_clock_ns
    sub r14,rax
    neg r14
    mov edi,2
    lea rsi,[rel k_gen_ids]
    call write_cstr
    xor r12d,r12d
.gen_ids:
    cmp r12,rbp
    jae .gen_done
    mov rax,[rbx+CTX_BUF_GEN]
    mov esi,[rax+r12*4]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel k_sp]
    call write_cstr
    inc r12
    jmp .gen_ids
.gen_done:
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr
    mov edi,2
    lea rsi,[rel k_dec]
    call write_cstr
    mov edi,2
    mov rsi,rbp
    call write_u64
    mov edi,2
    lea rsi,[rel k_ms]
    call write_cstr
    mov rax,r14
    xor edx,edx
    mov ecx,1000000
    div rcx
    mov rsi,rax
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr
    xor eax,eax
    jmp .out
.tok_fail:
    mov edi,2
    lea rsi,[rel k_tok_err]
    call write_cstr
    mov eax,1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; prefill(rdi = ids, rsi = n) -> eax = first generated token, as main.asm:
; batched (IMMA) from 2 tokens, else one forward with logits.
prefill:
    cmp rsi,2
    jb .one
    xor edx,edx
    mov ecx,1
    jmp gpu_prefill_batch
.one:
    mov edi,[rdi]
    xor esi,esi
    mov edx,1
    jmp gpu_forward

; is_eos(r15d = token, rbx = g_ctx): ZF clear when it ends the turn
; (main.asm DECODE_LOOP's checks, in its order).
is_eos:
    cmp qword [rel gg_arch],0
    je .model
    cmp r15d,[rel gg_im_end]
    je .yes
.model:
    cmp r15,[rbx+CTX_EOS_1]
    je .yes
    cmp r15,[rbx+CTX_EOS_2]
    je .yes
    xor eax,eax                         ; ZF set: not EOS
    ret
.yes:
    or eax,1                            ; ZF clear
    ret

; ---------------------------------------------------------------------------
; bm_dense_generate(rdi = request, rsi = stats): net/http_openai.inc's
; bm_http_generate. One stateless turn: the last user message through the
; chat template (no think), greedy from KV position 0, each token's bytes
; streamed through the request callback.
bm_dense_generate:
    enter_blob
    mov r12,rdi                         ; request
    mov r14,rsi                         ; stats
    xor eax,eax
    mov [r14+HSTAT_PROMPT_TOKS],rax
    mov [r14+HSTAT_COMP_TOKS],rax
    mov [r14+HSTAT_TPS10],rax
    mov [r14+HSTAT_FINISH],rax
    ; last user message -> http_prompt (NUL-terminated)
    xor esi,esi
    xor edx,edx
    mov rcx,[r12+HREQ_MSG_COUNT]
    mov rax,[r12+HREQ_MSGS_PTR]
.msg:
    test rcx,rcx
    jz .found
    cmp qword [rax],1
    jne .msg_next
    mov rsi,[rax+8]
    mov rdx,[rax+16]
.msg_next:
    add rax,HTTP_MSG_ENTRY_SZ
    dec rcx
    jmp .msg
.found:
    cmp rdx,HTTP_PROMPT_CAP - 1
    jbe .fits
    mov edx,HTTP_PROMPT_CAP - 1
.fits:
    lea rdi,[rel http_prompt]
    mov rcx,rdx
    rep movsb
    mov byte [rdi],0
    lea rbx,[rel g_ctx]
    lea rdi,[rel http_prompt]
    mov rsi,[rbx+CTX_BUF_PROMPT]
    mov rdx,[rbx+CTX_MAX_SEQ]
    xor ecx,ecx
    xor r8d,r8d
    mov r9d,1
    call gg_encode_prompt
    test rax,rax
    jle blob_out
    mov [r14+HSTAT_PROMPT_TOKS],rax
    mov r13,rax                         ; position
    mov rdi,[rbx+CTX_BUF_PROMPT]
    mov rsi,rax
    call prefill
    mov r15d,eax
    mov rbp,[r12+HREQ_MAX_TOKENS]
    test rbp,rbp
    jz .dflt
    cmp rbp,HTTP_DEFAULT_TOKENS * 4
    jbe .limit
.dflt:
    mov ebp,HTTP_DEFAULT_TOKENS
.limit:
    mov rax,[r12+HREQ_STREAM_CB]
    mov [rel sink_cb],rax
    mov rax,[r12+HREQ_CB_CTX]
    mov [rel sink_ctx],rax
    mov qword [rel sink_stop],0
    call sys_clock_ns
    push rax
    push rax
.tok:
    call is_eos
    jnz .stop
    cmp r13,[rbx+CTX_MAX_SEQ]
    jae .length
    mov edi,r15d
    call tok_write_stdout
    cmp qword [rel sink_stop],0
    je .tok_cnt
    cmp qword [rel sink_stop],2         ; stop sequence matched: count token and stop
    jne .abort
    inc qword [r14+HSTAT_COMP_TOKS]
    jmp .stop
.tok_cnt:
    inc qword [r14+HSTAT_COMP_TOKS]
    cmp [r14+HSTAT_COMP_TOKS],rbp
    jae .length
    mov edi,r15d
    mov rsi,r13
    mov edx,1
    call gpu_forward
    mov r15d,eax
    inc r13
    jmp .tok
.abort:
    mov qword [r14+HSTAT_FINISH],2
    jmp .rate
.length:
    mov qword [r14+HSTAT_FINISH],1
    jmp .rate
.stop:
    mov qword [r14+HSTAT_FINISH],0
.rate:
    xor eax,eax
    mov [rel sink_cb],rax
    call sys_clock_ns
    pop rcx
    pop rcx
    sub rax,rcx
    jz .done
    mov rcx,rax
    mov rax,[r14+HSTAT_COMP_TOKS]
    mov rdx,10000000000                 ; tokens * 10 * 1e9 / ns
    mul rdx
    div rcx
    mov [r14+HSTAT_TPS10],rax
.done:
    xor eax,eax
    jmp blob_out

; ---------------------------------------------------------------------------
; GPU entry points on the HAL (nvrm.o's are weak in the blob).
gpu_init:
    lea rax,[rel g_gpu]
    mov dword [rax+GPU_COMPUTE_CLASS],0xcec0   ; clcec0.h BLACKWELL_COMPUTE_B
    mov dword [rax+GPU_SASS_VERSION],QMD_SASS_SM120
    mov dword [rax+GPU_COPY_CLASS],0xcab5      ; clcab5.h BLACKWELL_DMA_COPY_B
    mov rax,[rel env]
    call [rax+M3E_GPU_INIT]
    test eax,eax
    jz .fail
    xor eax,eax
    ret
.fail:
    mov rax,-13
    ret

%macro via_env 2
%1:
    mov rax,[rel env]
    jmp [rax+%2]
%endmacro
via_env gpu_alloc, M3E_ALLOC
via_env gpu_submit_compute, M3E_SUBMIT_COMP
via_env gpu_submit_copy, M3E_SUBMIT_COPY
via_env gpu_wait_u64, M3E_WAIT_U64
via_env gpu_dma_copy, M3E_DMA_COPY

; ---------------------------------------------------------------------------
; bm_linux_syscall: rax = Linux x86-64 number, arguments rdi rsi rdx r10 r8
; r9; rax = result. Keeps every other register (a real syscall clobbers rcx
; and r11; keeping them is stricter).
bm_linux_syscall:
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r12
    push rbp
    mov rbp,rsp                         ; Linux keeps the vector registers across
    and rsp,-16                         ; a syscall; firmware calls (MS ABI) may
    sub rsp,512                         ; not (xmm0-5), so save them here
    fxsave64 [rsp]
    mov rbx,[rel env]
    cmp eax,SYS_write
    je .write
    cmp eax,SYS_openat
    je .open
    cmp eax,SYS_close
    je .zero
    cmp eax,SYS_fstat
    je .fstat
    cmp eax,SYS_mmap
    je .mmap
    cmp eax,SYS_munmap
    je .munmap
    cmp eax,SYS_madvise
    je .zero
    cmp eax,SYS_clock_gettime
    je .clock
    cmp eax,SYS_exit_group
    je .exit
    cmp eax,SYS_exit
    je .exit
    ; anything else is a path the M3 blob does not expect: say so, ENOSYS
    mov r12d,eax
    lea rdi,[rel k_sys_bad]
    call log_cstr
    mov eax,r12d
    call log_dec
    mov rax,-38
    jmp .ret
.write:
    mov r12,rdx
    cmp edi,1
    jne .log
    cmp qword [rel sink_cb],0
    je .log
    mov rdi,rsi                         ; token bytes -> HTTP stream callback
    mov esi,edx
    mov rdx,[rel sink_ctx]
    call [rel sink_cb]
    cmp eax,1
    je .written
    mov qword [rel sink_stop],1
    cmp eax,-1
    jne .written
    mov qword [rel sink_stop],2
    jmp .written
.log:
    mov rdi,rsi
    mov rsi,rdx
    call [rbx+M3E_WRITE]
.written:
    mov rax,r12
    jmp .ret
.open:
    mov eax,3                           ; the model file
    jmp .ret
.fstat:
    cmp edi,3
    jne .ebadf
    mov rdi,rsi
    xor eax,eax
    mov ecx,144 / 8
    rep stosq
    mov rax,[rbx+M3E_GGUF_SIZE]
    mov [rsi+48],rax                    ; st_size
    xor eax,eax
    jmp .ret
.mmap:
    test r10d,0x20                      ; MAP_ANONYMOUS
    jnz .anon
    cmp r8d,3
    jne .ebadf
    mov rax,[rbx+M3E_GGUF_BASE]
    add rax,r9
    jmp .ret
.anon:
    mov rdi,rsi
    call [rbx+M3E_PAGES]
    test rax,rax
    jnz .ret
    mov rax,-12                         ; ENOMEM
    jmp .ret
.munmap:
    mov rax,rdi
    sub rax,[rbx+M3E_GGUF_BASE]
    cmp rax,[rbx+M3E_GGUF_SIZE]
    jb .zero                            ; the model stays where [bm-load] put it
    call [rbx+M3E_FREE]
    jmp .zero
.clock:
    mov r12,rsi
    rdtsc
    shl rdx,32
    or rax,rdx
    mov ecx,1000000
    mul rcx
    div qword [rbx+M3E_TSC_MS]          ; ns
    xor edx,edx
    mov ecx,1000000000
    div rcx
    mov [r12],rax
    mov [r12+8],rdx
    xor eax,eax
    jmp .ret
.exit:
    movsxd rax,edi
    neg rax
    sub rax,1000
    mov rsp,[rel exit_rsp]
    jmp blob_out
.ebadf:
    mov rax,-9
    jmp .ret
.zero:
    xor eax,eax
.ret:
    fxrstor64 [rsp]
    mov rsp,rbp
    pop rbp
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

; log_cstr(rdi = NUL-terminated) / log_dec(eax): straight to the env
; console, for the emulator's own messages.
log_cstr:
    mov rsi,rdi
.len:
    cmp byte [rsi],0
    je .go
    inc rsi
    jmp .len
.go:
    sub rsi,rdi
    mov rax,[rel env]
    jmp [rax+M3E_WRITE]
log_dec:
    sub rsp,40
    lea rdi,[rsp+31]
    mov byte [rdi],10
    mov ecx,10
.d:
    xor edx,edx
    div ecx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test eax,eax
    jnz .d
    lea rsi,[rsp+32]
    sub rsi,rdi
    mov rax,[rel env]
    call [rax+M3E_WRITE]
    add rsp,40
    ret
