; gb20x_m3.inc: M3, the dense engine on bare-metal GB20x ([bm-engine]).
;
; m3_run(rdi = bm_model of Qwen3-0.6B, fetched and parsed by load/) loads
; the engine blob (m3/, the unmodified dense engine linked with
; m3/bm_dense_main.asm) below 2 GB, applies its fixups and calls it under
; eh_guard with the m3/m3_env.inc table: the model in RAM and the GB20x
; engine HAL (gb20x_eh.inc). The blob loads the weights into VRAM and runs
; the q-bm/m3-ref.md self-test (prompt A chat, prompt B raw, greedy, 32
; tokens, printing "Prompt token IDs:" / "Gen token IDs:"). Then the
; engine serves /v1/chat/completions through net/http_openai.inc until a
; key stops it or a GPU wait runs out (eh_abort); either way m3_run returns
; and the image takes its clean exit (client free, GSP unload, reset).
;
; Needs from the image: efi_call, boot_call, bs, puts, print_hex,
; print_dec, the HAL (eh_init already done, eh_tsc_ms set), net/ (net_poll,
; net_now_ms, http_register_engine, http_req_count), and three adapters:
;   m3_key_stop -> eax = 1 to stop serving (one key read, no wait)
;   m3_wd(edi = code)  re-arm the image's watchdog
;   m3_say(rdi = NUL-terminated) the console or RAM log
; Data M3_DATA, bss M3_BSS.

%include "m3/m3_env.inc"

%define M3_BS_ALLOCATE_PAGES 40
%define M3_BS_FREE_PAGES 48
%define M3_ALLOC_MAX_ADDRESS 1
%define M3_LOADER_DATA 2
%define M3_BLOB_MAX 0x7fffffff          ; tokenizer_gguf's R_X86_64_32S tables
%define M3_WD_ENGINE 0x4d330001
%define M3_WD_SERVE 0x4d330002
%define M3_SERVE_TICK_MS 250
%ifndef M3_SERVE_S
%define M3_SERVE_S 1800                 ; serving ends by itself after this
%endif
%define M3_OUT_CHUNK 240

; m3_run(rdi = bm_model) -> eax = 1 self-test ran and serving ended by key,
; 0 otherwise (m3_why: 1 model, 2 AVX, 3 blob memory, 4 blob header,
; 5 engine error, 6 GPU fault, 7 GPU fault while serving).
m3_run:
    push rbx
    push r12
    mov rbx,rdi
    mov byte [m3_why],0
    mov byte [m3_dead],0
    mov eax,[rbx+BM_FLAGS]
    and eax,BM_F_RECEIVED | BM_F_SHA_OK | BM_F_PARSED
    cmp eax,BM_F_RECEIVED | BM_F_SHA_OK | BM_F_PARSED
    mov byte [m3_why],1
    jne .fail
    call eh_cpu_avx
    mov byte [m3_why],2
    test eax,eax
    jz .fail
    call m3_blob_load
    test rax,rax
    jz .fail
    mov r12,rax
    ; the env table
    lea rdi,[m3_env]
    mov rax,[rbx+BM_BASE]
    mov [rdi+M3E_GGUF_BASE],rax
    mov rax,[rbx+BM_SIZE]
    mov [rdi+M3E_GGUF_SIZE],rax
    lea rax,[eh_alloc]
    mov [rdi+M3E_ALLOC],rax
    lea rax,[eh_dma_copy]
    mov [rdi+M3E_DMA_COPY],rax
    lea rax,[eh_submit_compute]
    mov [rdi+M3E_SUBMIT_COMP],rax
    lea rax,[eh_submit_copy]
    mov [rdi+M3E_SUBMIT_COPY],rax
    lea rax,[eh_wait_u64]
    mov [rdi+M3E_WAIT_U64],rax
    lea rax,[eh_gpu_init]
    mov [rdi+M3E_GPU_INIT],rax
    lea rax,[m3_env_write]
    mov [rdi+M3E_WRITE],rax
    lea rax,[m3_env_pages]
    mov [rdi+M3E_PAGES],rax
    lea rax,[m3_env_free]
    mov [rdi+M3E_FREE],rax
    mov rax,[eh_tsc_ms]
    mov [rdi+M3E_TSC_MS],rax
    mov qword [rdi+M3E_GENERATE],0
    lea rdi,[m3_k_blob]
    call m3_say
    mov rax,r12
    mov ecx,16
    call print_hex
    lea rdi,[m3_k_nl]
    call m3_say
    ; engine: model to VRAM + self-test, under the HAL's abort guard
    mov edi,M3_WD_ENGINE
    mov [eh_wd_code],edi
    call m3_wd
    lea rdi,[m3_enter]
    mov rsi,r12
    call eh_guard
    mov r12,rax
    lea rdi,[m3_k_rc]
    call m3_say
    mov rax,r12
    mov ecx,16
    call print_hex
    lea rdi,[m3_k_fault]
    call m3_say
    mov eax,[eh_fault]
    call print_dec
    lea rdi,[m3_k_nl]
    call m3_say
    mov byte [m3_why],6
    cmp dword [eh_fault],0
    jne .fail
    mov byte [m3_why],5
    test r12,r12
    jnz .fail
    ; serve
    lea rdi,[m3_k_model_name]
    call http_set_model_name
    lea rdi,[m3_http_generate]
    call http_register_engine
    lea rdi,[m3_k_serving]
    call m3_say
    call m3_serve
    mov byte [m3_why],7
    cmp byte [m3_dead],0
    jne .fail
    mov byte [m3_why],0
    mov eax,1
    jmp .out
.fail:
    lea rdi,[m3_k_fail]
    call m3_say
    movzx eax,byte [m3_why]
    call print_dec
    lea rdi,[m3_k_nl]
    call m3_say
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; m3_enter(rdi = blob base): the blob's entry with the env table.
m3_enter:
    mov rax,rdi
    add rax,[m3_blob+M3B_ENTRY]
    lea rdi,[m3_env]
    jmp rax

; m3_blob_load -> rax = base of the blob, mapped, zeroed and fixed up below
; 2 GB; 0 on failure (m3_why 3 or 4).
m3_blob_load:
    push rbx
    push r12
    mov byte [m3_why],4
    mov rax,'BMDENSE1'
    cmp [m3_blob],rax
    jne .fail
    mov rax,[m3_blob+M3B_MEM_BYTES]
    cmp rax,[m3_blob+M3B_FILE_BYTES]
    jb .fail
    mov byte [m3_why],3
    mov qword [m3_base],M3_BLOB_MAX
    mov edi,M3_ALLOC_MAX_ADDRESS
    mov esi,M3_LOADER_DATA
    mov rdx,[m3_blob+M3B_MEM_BYTES]
    add rdx,0xfff
    shr rdx,12
    lea rcx,[m3_base]
    boot_call M3_BS_ALLOCATE_PAGES
    test rax,rax
    jnz .fail
    mov rbx,[m3_base]
    mov rdi,rbx
    mov rcx,[m3_blob+M3B_MEM_BYTES]
    xor eax,eax
    rep stosb
    mov rdi,rbx
    lea rsi,[m3_blob+M3B_HDR]
    mov rcx,[m3_blob+M3B_FILE_BYTES]
    rep movsb
    ; fixups: (offset, width) pairs after the image
    mov r12,rbx
    sub r12,[m3_blob+M3B_LINK_BASE]     ; delta
    mov rcx,[m3_blob+M3B_NRELOC]
.fix:
    test rcx,rcx
    jz .done
    mov rdx,[rsi]
    cmp qword [rsi+8],4
    je .w4
    add [rbx+rdx],r12
    jmp .next
.w4:
    add [rbx+rdx],r12d
.next:
    add rsi,16
    dec rcx
    jmp .fix
.done:
    mov rax,rbx
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; Env callbacks (called from the blob's syscall emulator, which keeps the
; blob's registers).
m3_env_write:                           ; rdi = bytes, rsi = length
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
.chunk:
    test r13,r13
    jz .out
    mov rcx,r13
    cmp rcx,M3_OUT_CHUNK
    jbe .n
    mov ecx,M3_OUT_CHUNK
.n:
    sub r13,rcx
    lea rdi,[m3_out]
    mov rsi,r12
    add r12,rcx
.c:
    lodsb
    test al,al
    jnz .k
    mov al,'.'                          ; a NUL byte would end the string
.k:
    stosb
    dec rcx
    jnz .c
    mov byte [rdi],0
    lea rdi,[m3_out]
    call m3_say
    jmp .chunk
.out:
    pop r13
    pop r12
    pop rbx
    ret

m3_env_pages:                           ; rdi = bytes -> rax = zeroed pages or 0
    push rbx
    lea rbx,[rdi+0xfff]
    shr rbx,12
    xor edi,edi                         ; AllocateAnyPages
    mov esi,M3_LOADER_DATA
    mov rdx,rbx
    lea rcx,[m3_page]
    boot_call M3_BS_ALLOCATE_PAGES
    test rax,rax
    jnz .fail
    mov rdi,[m3_page]
    mov rcx,rbx
    shl rcx,9
    xor eax,eax
    rep stosq
    mov rax,[m3_page]
    pop rbx
    ret
.fail:
    xor eax,eax
    pop rbx
    ret

m3_env_free:                            ; rdi = address, rsi = bytes
    add rsi,0xfff
    shr rsi,12
    boot_call M3_BS_FREE_PAGES
    ret

; m3_http_generate(rdi = request, rsi = stats): net/http_openai.inc's
; engine hook. The blob runs under eh_guard; a GPU fault ends serving.
m3_http_generate:
    cmp byte [m3_dead],0
    jne .dead
    mov [m3_gen_stats],rsi
    mov rsi,rdi
    lea rdi,[m3_gen]
    call eh_guard
    cmp dword [eh_fault],0
    je .ok
    mov byte [m3_dead],1
    lea rdi,[m3_k_gen_fault]
    call m3_say
    mov eax,[eh_fault]
    call print_dec
    lea rdi,[m3_k_nl]
    call m3_say
.dead:
    mov rsi,[m3_gen_stats]
    mov qword [rsi+HSTAT_FINISH],2
.ok:
    ret
m3_gen:                                 ; rdi = request
    mov rsi,[m3_gen_stats]
    jmp [m3_env+M3E_GENERATE]

; m3_serve: poll the network; four times a second re-arm the watchdog,
; print a changed request count and read a key. Ends on a key, a fault or
; after M3_SERVE_S seconds (so a lost keyboard still ends in the clean exit).
m3_serve:
    push rbx
    push r12
    push r13
    mov rbx,[http_req_count]
    call net_now_ms
    mov r12,rax
    lea r13,[rax+M3_SERVE_S*1000]
.loop:
    cmp byte [m3_dead],0
    jne .out
    call net_poll
    call net_now_ms
    cmp rax,r13
    jae .time
    cmp rax,r12
    jb .loop
    add rax,M3_SERVE_TICK_MS
    mov r12,rax
    mov edi,M3_WD_SERVE
    mov [eh_wd_code],edi
    call m3_wd
    mov rax,[http_req_count]
    cmp rax,rbx
    je .key
    mov rbx,rax
    lea rdi,[m3_k_requests]
    call m3_say
    mov rax,rbx
    call print_dec
    lea rdi,[m3_k_nl]
    call m3_say
.key:
    call m3_key_stop
    test eax,eax
    jz .loop
    jmp .out
.time:
    lea rdi,[m3_k_serve_time]
    call m3_say
.out:
    pop r13
    pop r12
    pop rbx
    ret


%macro M3_DATA 0
%ifdef BM_M5
m3_k_model_name: db 'qwen3.5-35b-a3b',0
m3_k_blob: db 'M5 blob at ',0
m3_k_rc: db 'M5 engine rc ',0
m3_k_fault: db ' fault ',0
m3_k_serving: db 'M5 SERVING /v1/chat/completions (real engine)',13,10,0
m3_k_requests: db 'M5 HTTP requests ',0
m3_k_serve_time: db 'M5 serving time is up',13,10,0
m3_k_gen_fault: db 'M5 GPU fault while serving, stopping: ',0
m3_k_fail: db 'M5 FAIL why ',0
m3_k_nl: db 13,10,0
align 16, db 0
m3_blob: incbin "build/m5blob/m5_blob.bin"
%else
m3_k_model_name: db 'qwen3-0.6b-q8_0',0
m3_k_blob: db 'M3 blob at ',0
m3_k_rc: db 'M3 engine rc ',0
m3_k_fault: db ' fault ',0
m3_k_serving: db 'M3 SERVING /v1/chat/completions (real engine)',13,10,0
m3_k_requests: db 'M3 HTTP requests ',0
m3_k_serve_time: db 'M3 serving time is up',13,10,0
m3_k_gen_fault: db 'M3 GPU fault while serving, stopping: ',0
m3_k_fail: db 'M3 FAIL why ',0
m3_k_nl: db 13,10,0
align 16, db 0
m3_blob: incbin "build/m3blob/m3_blob.bin"
%endif
%endmacro

%macro M3_BSS 0
alignb 16
m3_env: resb M3E_SIZE
m3_base: resq 1
m3_page: resq 1
m3_gen_stats: resq 1
m3_why: resb 1
m3_dead: resb 1
m3_out: resb M3_OUT_CHUNK + 1
%endmacro
