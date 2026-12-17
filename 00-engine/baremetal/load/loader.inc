; ============================================================================
; load/loader.inc - bmload's per-file pipeline, for any image that includes
; the bmnet stack plus net/tcp_client.inc, load/http_get.inc, load/sha256.inc
; and load/gguf_check.inc.
;
; load_all: every load_manifest entry in order into bm_models[], stopping
; after the first failure ([load_all_ok], [load_index]).
; load_one(rdi = manifest entry, rsi = bm_model) -> eax = 1 pass: allocate,
; GET, sha256, parse, with screen output and the watchdog re-armed.
; Needs from the image: watchdog, key_stop, puts/nl/emit/print_dec/print_hex/
; print_ms/print_mbps/print_digest/print_efi_status, boot_call, say, the
; WD_* and LOAD_* defines, and the k_* strings bmload.asm defines.
; ============================================================================

%ifndef BS_FREE_PAGES
%define BS_FREE_PAGES 48
%endif

; ----------------------------------------------------------------------------
; load_all: every manifest entry in order; stops after the first failure.
; ----------------------------------------------------------------------------
load_all:
    push rbx
    push r12
    lea rbx,[load_manifest]
    lea r12,[bm_models]
    mov dword [load_index],0
    mov byte [load_all_ok],1
.next:
    mov eax,[load_index]
    cmp eax,LOAD_FILES
    jae .ret
    mov rdi,rbx
    mov rsi,r12
    call load_one
    test eax,eax
    jz .fail
    add rbx,LM_SIZE
    add r12,BM_MODEL_SIZE
    inc dword [load_index]
    jmp .next
.fail:
    mov byte [load_all_ok],0
.ret:
    pop r12
    pop rbx
    ret

; load_one(rdi = manifest entry, rsi = bm_model record) -> eax = 1 pass
load_one:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov rbp,rsi
    mov rdi,rbp
    xor eax,eax
    mov ecx,BM_MODEL_SIZE/8
    rep stosq
    ; header line: [i/N] GET http://ip:port/name, size
    call nl
    mov al,'['
    call emit
    mov eax,[load_index]
    inc eax
    call print_dec
    mov al,'/'
    call emit
    mov eax,LOAD_FILES
    call print_dec
    say k_get
    lea rdi,[net_fmt_buf]
    mov esi,LOAD_SRV_IP
    call net_fmt_ip
    lea rdi,[net_fmt_buf]
    call puts
    mov al,':'
    call emit
    mov eax,LOAD_SRV_PORT
    call print_dec
    mov al,'/'
    call emit
    lea rdi,[rbx+LM_NAME]
    call puts
    say k_comma
    mov rax,[rbx+LM_BYTES]
    call print_dec
    say k_bytes_nl
    ; buffer
    mov rdx,[rbx+LM_BYTES]
    add rdx,4095
    shr rdx,12
    mov [rbp+BM_PAGES],rdx
    xor edi,edi                         ; AllocateAnyPages
    mov esi,2                           ; EfiLoaderData
    lea rcx,[rbp+BM_BASE]
    boot_call BS_ALLOCATE_PAGES
    test rax,rax
    jz .allocated
    say k_alloc_fail
    call print_efi_status
    call nl
    jmp .fail
.allocated:
    mov rax,[rbx+LM_BYTES]
    mov [rbp+BM_SIZE],rax
    say k_buffer
    mov rax,[rbp+BM_BASE]
    mov ecx,12
    call print_hex
    say k_dash
    mov rax,[rbp+BM_BASE]
    mov rcx,[rbp+BM_PAGES]
    shl rcx,12
    add rax,rcx
    dec rax
    mov ecx,12
    call print_hex
    say k_paren
    mov rax,[rbp+BM_PAGES]
    call print_dec
    say k_pages_nl
    ; transfer
    mov edi,WD_RUN_S
    mov esi,WD_CODE_XFER
    call watchdog
    call net_now_ms
    mov r12,rax                         ; t0
    lea rdi,[rbx+LM_NAME]
    mov rsi,[rbp+BM_BASE]
    mov rdx,[rbx+LM_BYTES]
    mov ecx,LOAD_SRV_IP
    mov r8d,LOAD_SRV_PORT
    mov qword [tcpc_ooo],0
    call hg_start
    test eax,eax
    jnz .http_fail
    call transfer_loop
    test eax,eax
    jnz .http_fail
    call net_now_ms
    mov r13,rax
    sub r13,r12                         ; transfer ms
    or dword [rbp+BM_FLAGS],BM_F_RECEIVED
    say k_got
    mov rax,[hg_off]
    call print_dec
    say k_bytes_in
    mov rax,r13
    call print_ms
    say k_eq
    mov rax,[hg_off]
    mov rcx,r13
    call print_mbps
    say k_ooo
    mov rax,[tcpc_ooo]
    call print_dec
    mov al,')'
    call emit
    call nl
    mov [rbp+BM_XFER_MS],r13d
    ; sha256
    mov edi,WD_RUN_S
    mov esi,WD_CODE_HASH
    call watchdog
    call net_now_ms
    mov r12,rax
    mov rdi,rbp
    call hash_buffer
    call net_now_ms
    sub rax,r12
    mov r13,rax
    mov [rbp+BM_HASH_MS],r13d
    say k_sha
    lea rdi,[rbp+BM_SHA256]
    call print_digest
    lea rsi,[rbp+BM_SHA256]
    lea rdi,[rbx+LM_SHA256]
    mov ecx,32
    repe cmpsb
    jne .sha_bad
    or dword [rbp+BM_FLAGS],BM_F_SHA_OK
    say k_match
    mov rax,r13
    call print_ms
    mov al,')'
    call emit
    call nl
    ; parser
    mov eax,[rbx+LM_PARSER]
    mov [rbp+BM_PARSER],eax
    cmp eax,BM_PARSER_DENSE
    je .dense
    cmp eax,BM_PARSER_QWEN35
    je .q35
    say k_no_parser
    jmp .pass
.dense:
    mov rdi,[rbp+BM_BASE]
    mov rsi,[rbp+BM_SIZE]
    call gc_dense
    test eax,eax
    jnz .dense_bad
    or dword [rbp+BM_FLAGS],BM_F_PARSED
    call gc_summary_dense
    jmp .pass
.dense_bad:
    say k_parse_bad
    neg eax
    call print_dec
    call nl
    jmp .fail
.q35:
    mov rdi,[rbp+BM_BASE]
    mov rsi,[rbp+BM_SIZE]
    call gc_qwen35
    test eax,eax
    jz .q35_bad
    or dword [rbp+BM_FLAGS],BM_F_PARSED
    call gc_summary_qwen35
    jmp .pass
.q35_bad:
    say k_parse_bad
    call nl
    jmp .fail
.sha_bad:
    say k_mismatch
    lea rdi,[rbx+LM_SHA256]
    call print_digest
    call nl
    jmp .fail
.http_fail:
    push rax
    say k_http_fail
    pop rax
    call print_dec
    say k_http_at
    mov rax,[hg_off]
    call print_dec
    say k_http_status
    mov eax,[hg_status]
    call print_dec
    say k_http_tcp
    movzx eax,byte [tcpc_state]
    call print_dec
    call nl
    call tcpc_close
.fail:
    mov rdi,[rbp+BM_BASE]
    test rdi,rdi
    jz .fail_msg
    mov rsi,[rbp+BM_PAGES]
    push rsi
    boot_call BS_FREE_PAGES
    pop rsi
    test rax,rax
    jnz .free_done
    say k_freed
    mov rax,rsi
    call print_dec
    say k_pages_nl
.free_done:
    mov qword [rbp+BM_BASE],0
    mov qword [rbp+BM_PAGES],0
    mov qword [rbp+BM_SIZE],0
.fail_msg:
    say k_file_fail
    xor eax,eax
    jmp .ret
.pass:
    say k_file_pass
    mov eax,1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; transfer_loop: pump until the body is complete -> eax = 0 / HG_E* error.
; Four times a second: watchdog, keyboard, stall check; once a second a
; progress line.
transfer_loop:
    push rbx
    push r12
    push r13
    push r14
    call net_now_ms
    mov r12,rax                         ; next 250 ms tick
    mov r13,rax                         ; last progress time
    mov r14,[hg_off]                    ; bytes at last progress
    xor ebx,ebx                         ; tick count
.loop:
    call tcpc_pump
    cmp byte [hg_phase],HG_DONE
    je .done
    cmp byte [hg_phase],HG_FAIL
    je .hg_fail
    cmp al,TCPC_RESET
    je .reset
    cmp al,TCPC_PEER_FIN
    je .early
    cmp al,TCPC_EST
    jne .reset
    call net_now_ms
    cmp rax,r12
    jb .loop
    lea r12,[rax+250]
    mov rcx,[hg_off]
    cmp rcx,r14
    je .no_progress
    mov r14,rcx
    mov r13,rax
    mov edi,WD_RUN_S
    mov esi,WD_CODE_XFER
    call watchdog
    jmp .key
.no_progress:
    sub rax,r13
    cmp rax,STALL_MS
    jae .stall
    call tcpc_send_ack                  ; window update / duplicate ACK
.key:
    call key_stop
    test eax,eax
    jnz .abort
    inc ebx
    test ebx,3
    jnz .loop
    call progress
    jmp .loop
.done:
    call progress
    call nl
    ; let the server's FIN arrive (HTTP/1.0 close), then close our side
    call net_now_ms
    lea r12,[rax+500]
.fin_wait:
    call tcpc_pump
    cmp al,TCPC_EST
    jne .close
    call net_now_ms
    cmp rax,r12
    jb .fin_wait
.close:
    call tcpc_close
    xor eax,eax
    jmp .ret
.hg_fail:
    movzx eax,byte [hg_err]
    jmp .err
.reset:
    mov eax,HG_E_RESET
    jmp .err
.early:
    mov eax,HG_E_EARLY
    jmp .err
.stall:
    mov eax,HG_E_STALL
    jmp .err
.abort:
    mov eax,HG_E_ABORT
.err:
    push rax
    call nl
    pop rax
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; progress: "\r  <MiB> / <MiB> MiB"
progress:
    say k_cr_sp
    mov rax,[hg_off]
    shr rax,20
    call print_dec
    say k_slash
    mov rax,[hg_expect]
    shr rax,20
    call print_dec
    say k_mib
    ret

; hash_buffer(rdi = bm_model): sha256 of [base, base+size) into BM_SHA256,
; HASH_CHUNK at a time with the watchdog re-armed between chunks.
hash_buffer:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    lea rdi,[sha256_ctx]
    call sha256_init
    mov r12,[rbx+BM_BASE]
    mov r13,[rbx+BM_SIZE]
.chunk:
    cmp r13,HASH_CHUNK
    jb .tail
    lea rdi,[sha256_ctx]
    mov rsi,r12
    mov edx,HASH_CHUNK/64
    call sha256_blocks
    add r12,HASH_CHUNK
    sub r13,HASH_CHUNK
    mov edi,WD_RUN_S
    mov esi,WD_CODE_HASH
    call watchdog
    jmp .chunk
.tail:
    lea rdi,[sha256_ctx]
    mov rsi,r12
    mov rdx,r13
    shr rdx,6
    call sha256_blocks
    mov rdx,r13
    and rdx,-64
    lea rsi,[r12+rdx]
    and r13,63
    lea rdi,[sha256_ctx]
    mov rdx,r13
    mov rcx,[rbx+BM_SIZE]
    lea r8,[rbx+BM_SHA256]
    call sha256_final
    pop r13
    pop r12
    pop rbx
    ret

