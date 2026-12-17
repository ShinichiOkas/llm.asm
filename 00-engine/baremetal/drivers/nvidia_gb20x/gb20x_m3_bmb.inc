; gb20x_m3_bmb.inc: M3 inside the BM-B image ([bm-engine]). bmb.asm built
; with BMB_STEP=9 -DBMB_ENGINE (make m3hw) runs the dense engine on the GPU
; after M2 passes: the model over the LAN into RAM, then M1/M2 as always,
; then the engine blob on the GB20x engine HAL, then /v1/chat/completions,
; then the image's own exit (client free, GSP unload, reset).
;
; The hook (q-bm/m3-hook.patch, applied by [bm-gsp]) places four things:
;   bmb.asm code:  %include "drivers/nvidia_gb20x/gb20x_m3_bmb.inc"
;   bmb.asm data:  M3B_DATA        bmb.asm bss (after reserve_align): M3B_BSS
;   run, after b0_preflight:  bm_engine_fetch (eax = 0 -> x0, no GPU state)
;   bmb_rm.inc after m2_run:  bm_engine_run;  after m2_release: bm_engine_end
;   x0 and x1:                m3b_net_stop
;
; bm_engine_fetch runs while the GOP console still works (before B8 hands
; BAR1 to GSP), so the address, the bearer token and the fetch result are
; on screen. From the B8 marker on, bmb's puts writes the RAM log, which
; bmb replays after the GSP unload; M3's lines (self-test IDs, requests)
; land there too. HTTP works the whole time.
;
; Name clashes. The net stack, loader and GGUF check (net/, load/,
; bmload's load_data/load_bss) were written against bmload.asm's glue:
; watchdog(edi = seconds, esi = code), and puts/print_* that keep every
; register. bmb.asm has watchdog(edi = phase) and puts/print_* that do not.
; Inside M3B_NS_ON .. M3B_NS_OFF those names, and the labels both sides
; define (sha256_init, sha256_k, k_slash, k_eq, k_hold, k_reset), are
; renamed to m3b_*; the m3b_* versions below keep bmload's contracts.
; Outside, gb20x_eh.inc and gb20x_m3.inc use bmb's own print_hex/print_dec
; and puts (their callers keep only callee-saved registers across them).

%ifndef BS_ALLOCATE_PAGES
%define BS_ALLOCATE_PAGES 40
%endif
%ifndef ST_NUM_TABLES
%define ST_NUM_TABLES 104
%endif
%ifndef ST_CONFIG_TABLE
%define ST_CONFIG_TABLE 112
%endif
%ifndef SCAN_ESC
%define SCAN_ESC 0x17
%endif
%define STALL_MS 20000
%define HASH_CHUNK (64 << 20)
%define NET_TCP_CLIENT 1
%define WD_INIT_S 180
%define WD_RUN_S 60
%define WD_CODE_INIT 0x4c440001
%define WD_CODE_XFER 0x4c440002
%define WD_CODE_HASH 0x4c440003
%define WD_CODE_HOLD 0x4c440004
%define M3B_WD_S 120                    ; the engine's watchdog, re-armed by the HAL
%define NET_TSC_STALL                   ; net clock from a firmware Stall: no port I/O
%define LOAD_NO_GGUF_CHECK              ; the blob parses (see gc_dense below)
%define EH_WATCHDOG m3_wd

%include "net/tcp_layout.inc"
%include "load/bm_model.inc"
%include "manifest_defs.inc"

%macro M3B_NS_ON 0
%define watchdog m3b_watchdog
%define puts m3b_puts
%define print_dec m3b_print_dec
%define print_hex m3b_print_hex
%define print_digest m3b_print_digest
%define sha256_init m3b_sha256_init
%define sha256_k m3b_sha256_k
%define k_slash m3b_k_slash
%define k_eq m3b_k_eq
%define k_hold m3b_k_hold
%define k_reset m3b_k_reset
%define key_stop m3b_key_stop
%endmacro
%macro M3B_NS_OFF 0
%undef watchdog
%undef puts
%undef print_dec
%undef print_hex
%undef print_digest
%undef sha256_init
%undef sha256_k
%undef k_slash
%undef k_eq
%undef k_hold
%undef k_reset
%undef key_stop
%endmacro
%macro m3b_save 0
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbx
%endmacro
%macro m3b_restore 0
    pop rbx
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
%endmacro

; bm_engine_fetch -> eax = 1: the model is in RAM, checked and parsed, and
; the network is up. eax = 0: the network is stopped again and no GPU state
; was touched.
bm_engine_fetch:
    mov rax,[image_handle]
    mov [net_snp_image],rax
    mov rax,[bs]
    mov [net_snp_bs],rax
    lea rdi,[m3b_k_fetch]
    call puts
    call sha256_detect
    call net_stack_init
    test eax,eax
    jz .fail
    mov byte [m3b_net_up],1
    call load_all
    cmp byte [load_all_ok],0
    je .fail
    mov byte [m3b_fetched],1
    lea rdi,[m3b_k_fetched]
    call puts
    movzx edi,byte [phase]
    call watchdog                       ; bmb's again
    mov eax,1
    ret
.fail:
    lea rdi,[m3b_k_fetch_fail]
    call puts
    call m3b_net_stop
    movzx edi,byte [phase]
    call watchdog
    xor eax,eax
    ret

; bm_engine_run: from bmb_rm.inc after m2_run, the client still up. Only
; when M2 passed and the model is in RAM.
bm_engine_run:
    cmp byte [m2_ok],0
    je .skip
    cmp byte [m3b_fetched],0
    je .skip
%ifdef BM_M5
    call m3b_perf_boost
%endif
    call eh_init
    test eax,eax
    jz .init_fail
    lea rdi,[bm_models]
    call m3_run
    ret
.init_fail:
    lea rdi,[m3b_k_eh_fail]
    call puts
    movzx eax,byte [eh_why]
    call print_dec
    lea rdi,[m3b_k_nl]
    call puts
    ret
.skip:
    lea rdi,[m3b_k_skip]
    call puts
    ret

%ifdef BM_M5
; Non-fatal NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X (0x20800a9a) on M_H_SUBDEV,
; matching OGKM 610 kern_perf_boost.c:110-121 and ctrl2080internal.h:1704-1712:
;   struct NV2080_CTRL_INTERNAL_PERF_BOOST_SET_PARAMS_2X { NvBool flags; NvU32 duration; } (8 B)
;   flags@+0 = 0x52 (BOOST_TO_MAX | CUDA_YES | CUDA_PRIORITY_HIGH), duration@+4 = 0xffffffff (INFINITE).
; Pure GSP RPC on M_H_SUBDEV, zero BAR0 writes.
m3b_perf_boost:
    push rbx
    mov ebx,[m_nv_status]
    mov dword [m_nv_status],0
    call m_clear
    mov byte [m_tx+M_CTL_HDR+0],0x52        ; NvBool flags (bytes +1..+3 zeroed by m_clear)
    mov dword [m_tx+M_CTL_HDR+4],0xffffffff ; NV2080_CTRL_PERF_BOOST_DURATION_INFINITE
    mov edx,0x20800a9a                      ; NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X
    mov ecx,8                               ; sizeof(NV2080_CTRL_INTERNAL_PERF_BOOST_SET_PARAMS_2X)
    call m_ctl
    test eax,eax
    jz .skip
    lea rdi,[m3b_k_boost_ok]
    call puts
    jmp .done
.skip:
    lea rdi,[m3b_k_boost_skip]
    call puts
    mov eax,[m_nv_status]
    mov ecx,8
    call print_hex
    lea rdi,[m3b_k_nl]
    call puts
.done:
    mov [m_nv_status],ebx
    pop rbx
    ret
%endif

; bm_engine_end: from bmb_rm.inc after m2_release. The HAL's pool goes back
; only once the client is freed (as m2_release's arena); the network stops.
bm_engine_end:
    cmp byte [m_client_up],0
    jne .net
    call eh_pool_free
.net:
    jmp m3b_net_stop

; m3b_net_stop: SNP Shutdown/Stop once, if bm_engine_fetch started it.
m3b_net_stop:
    cmp byte [m3b_net_up],0
    je .out
    mov byte [m3b_net_up],0
    call net_snp_shutdown
.out:
    ret

; gb20x_m3.inc's adapters.
m3_say:
    jmp puts                            ; bmb's: ConOut, or the RAM log after B8
m3_key_stop:
    jmp m3b_key_stop
m3_wd:                                  ; edi = code
    mov esi,edi
    mov edi,M3B_WD_S
    jmp m3b_watchdog

M3B_NS_ON
%define NET_SNP_DRIVER 1
%include "hal/net_ops.inc"
%include "drivers/net_snp/snp.inc"
%include "net/eth_arp.inc"
%include "net/ipv4_icmp.inc"
%include "net/udp_dhcp.inc"
%include "net/tcp_client.inc"
%include "net/tcp.inc"
%include "net/http_openai.inc"
%include "load/http_get.inc"
%include "load/sha256.inc"
%include "load/loader.inc"

; No load/gguf_check.inc here: the engine blob runs the same parser
; at model load, and m3_run stops on its error. Keeping the parser's text
; out of the image keeps the audit's code range plain code.
%ifdef BM_M5
gc_dense:                               ; -> eax = -1: not an M5 model
    mov eax,-1
    ret
gc_summary_dense:
    ret
gc_qwen35:                              ; -> eax = 1: parse deferred to blob (loader.inc:220 tests jz)
    mov eax,1
    ret
gc_summary_qwen35:
    push rdi
    lea rdi,[m3b_k_parse_later]
    call puts
    pop rdi
    ret
%else
gc_dense:                               ; -> eax = 0: parse deferred to the blob
    xor eax,eax
    ret
gc_summary_dense:
    push rdi
    lea rdi,[m3b_k_parse_later]
    call puts
    pop rdi
    ret
gc_qwen35:                              ; -> eax = 0: not an M3 model
gc_summary_qwen35:
    xor eax,eax
    ret
%endif

; bmload.asm's glue, same contracts (every register kept unless named).
; watchdog(edi = seconds, esi = code)
watchdog:
    xor edx,edx
    xor ecx,ecx
    boot_call BS_SET_WATCHDOG_TIMER
    ret

puts:
    m3b_save
    call m3b_bmb_puts
    m3b_restore
    ret

nl:
    push rdi
    lea rdi,[k_crlf]
    call puts
    pop rdi
    ret

; emit(al = character)
emit:
    push rdi
    mov [emit_buf],al
    mov byte [emit_buf+1],0
    lea rdi,[emit_buf]
    call puts
    pop rdi
    ret

ui_set_fg:
    ret

; print_dec(rax = unsigned)
print_dec:
    m3b_save
    call m3b_bmb_print_dec
    m3b_restore
    ret

; print_hex(rax, ecx = nibbles)
print_hex:
    m3b_save
    call m3b_bmb_print_hex
    m3b_restore
    ret

; print_ms(rax = milliseconds) -> "S.mmm s"
print_ms:
    m3b_save
    xor edx,edx
    mov ecx,1000
    div rcx
    call print_dec
    mov al,'.'
    call emit
    mov rax,rdx
    mov ecx,3
    call print_dec_pad
    lea rdi,[k_s]
    call puts
    m3b_restore
    ret

; print_dec_pad(rax, ecx = digits) zero-padded
print_dec_pad:
    m3b_save
    lea rdi,[m3b_digits+23]
    mov byte [rdi],0
    mov r8d,10
.d:
    xor edx,edx
    div r8
    add dl,'0'
    dec rdi
    mov [rdi],dl
    dec ecx
    jnz .d
    call puts
    m3b_restore
    ret

; print_mbps(rax = bytes, rcx = ms) -> "X.Y MB/s" (10^6 bytes)
print_mbps:
    m3b_save
    test rcx,rcx
    jnz .div
    inc rcx
.div:
    imul rcx,rcx,100
    xor edx,edx
    div rcx
    xor edx,edx
    mov ecx,10
    div rcx
    call print_dec
    mov al,'.'
    call emit
    mov rax,rdx
    call print_dec
    lea rdi,[k_mbps]
    call puts
    m3b_restore
    ret

; print_digest(rdi = 32 bytes) as 64 hex digits
print_digest:
    m3b_save
    mov rsi,rdi
    xor ebx,ebx
.b:
    movzx eax,byte [rsi+rbx]
    mov ecx,2
    call print_hex
    inc ebx
    cmp ebx,32
    jb .b
    m3b_restore
    ret

; print_efi_status(rax = EFI_STATUS): E<n>, error bit dropped
print_efi_status:
    push rax
    mov al,'E'
    call emit
    pop rax
    btr rax,63
    jmp print_dec
M3B_NS_OFF

%include "drivers/nvidia_gb20x/gb20x_eh.inc"
%include "drivers/nvidia_gb20x/gb20x_m3.inc"

; bmb's own puts/print_dec/print_hex, reached from the renamed wrappers.
m3b_bmb_puts:
    jmp puts
m3b_bmb_print_dec:
    jmp print_dec
m3b_bmb_print_hex:
    jmp print_hex

; m3b_key_stop -> eax = 1 if q/Q/Esc was pressed (one key read, no wait)
m3b_key_stop:
    mov rdi,[con_in]
    lea rsi,[key]
    mov rax,[rdi+CON_IN_READ_KEY]
    call efi_call
    test rax,rax
    jnz .no
    cmp word [key],SCAN_ESC
    je .yes
    mov ax,[key+2]
    or ax,0x20
    cmp ax,'q'
    je .yes
.no:
    xor eax,eax
    ret
.yes:
    mov byte [user_stop],1
    mov eax,1
    ret

%macro M3B_DATA 0
M3_DATA
%ifdef BM_M5
m3b_k_fetch: db 'M5: model over the LAN into RAM (address and token below)',13,10,0
m3b_k_fetched: db 'M5: model in RAM; the engine runs after M2, HTTP on the address above',13,10,0
m3b_k_fetch_fail: db 'M5: no model, stopping before any GPU step',13,10,0
m3b_k_eh_fail: db 'M5: eh_init failed, why ',0
m3b_k_skip: db 'M5: skipped (M2 did not pass or no model)',13,10,0
m3b_k_nl: db 13,10,0
m3b_k_parse_later: db '  GGUF parse: in the engine blob after M2 (same gg_open)',13,10,0
m3b_k_boost_ok: db 'M5: PERF_BOOST_2X (0x20800a9a, P0 max) ok (status 00000000)',13,10,0
m3b_k_boost_skip: db 'M5: PERF_BOOST_2X (0x20800a9a) skipped, status ',0
%else
m3b_k_fetch: db 'M3: model over the LAN into RAM (address and token below)',13,10,0
m3b_k_fetched: db 'M3: model in RAM; the engine runs after M2, HTTP on the address above',13,10,0
m3b_k_fetch_fail: db 'M3: no model, stopping before any GPU step',13,10,0
m3b_k_eh_fail: db 'M3: eh_init failed, why ',0
m3b_k_skip: db 'M3: skipped (M2 did not pass or no model)',13,10,0
m3b_k_nl: db 13,10,0
m3b_k_parse_later: db '  GGUF parse: in the engine blob after M2 (same gg_parse)',13,10,0
%endif
M3B_NS_ON
%include "load/load_data.inc"
M3B_NS_OFF
%endmacro

%macro M3B_BSS 0
foreground: resd 1
tui_active: resb 1
user_stop: resb 1
load_all_ok: resb 1
sha256_use_ni: resb 1
load_index: resd 1
emit_buf: resb 2
m3b_net_up: resb 1
m3b_fetched: resb 1
m3b_digits: resb 24
M3B_NS_ON
%include "load/load_bss.inc"
M3B_NS_OFF
EH_BSS
M3_BSS
%endmacro
