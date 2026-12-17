; bmnet: llm.asm bare-metal LAN API (network slice), run as a UEFI application.
;
; It stays in UEFI boot services. A UEFI driver runs the NIC (the iPXE EFI
; driver from \EFI\NET\IPXE.EFI, see drivers/net_snp/snp.inc), and the
; upstream stack in net/ (ARP, IPv4, ICMP, DHCP, TCP, the OpenAI HTTP server
; on port 8080) runs on its SNP from one polling loop. The engine is a mock
; that streams "[mock] " and the last user message back, until the GPU slice
; provides the real one. No GPU access, no disk access beyond firmware loading
; the driver from the boot media.
;
; Exit: q or Esc on the console -> SNP Shutdown and Stop, ResetSystem(cold).
; Watchdog: 180 s during start-up (code 0x4e4d0001); while serving the loop
; re-arms it to 60 s four times a second (code 0x4e4d0002), so a hang resets
; the machine within a minute. Without a NIC or SNP: 60 s hold, then reset.
;
; Build: make bmnet (from 00-engine/baremetal).

%include "efi_header.inc"
%include "net/tcp_layout.inc"

%define ST_CON_IN 48
%define ST_CON_OUT 64
%define ST_RUNTIME_SERVICES 88
%define ST_BOOT_SERVICES 96
%define ST_NUM_TABLES 104
%define ST_CONFIG_TABLE 112
%define RT_RESET_SYSTEM 104
%define BS_STALL 248
%define BS_SET_WATCHDOG_TIMER 256
%define CON_IN_READ_KEY 8
%define CON_OUT_OUTPUT_STRING 8
%define CON_OUT_CLEAR_SCREEN 48
%define RESET_COLD 0
%define SCAN_ESC 0x17
%define WIDE_CHARS 160
%define WD_INIT_S 180
%ifndef WD_RUN_S
%define WD_RUN_S 60
%endif
%define WD_CODE_INIT 0x4e4d0001
%define WD_CODE_RUN 0x4e4d0002
%define MOCK_ECHO_CAP 256

; rax = firmware function, remaining arguments in SysV order (up to six).
efi_call:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,48
    mov [rsp+32],r8
    mov [rsp+40],r9
    mov r9,rcx
    mov r8,rdx
    mov rdx,rsi
    mov rcx,rdi
    call rax
    leave
    ret
%macro boot_call 1
    mov rax,[bs]
    mov rax,[rax+%1]
    call efi_call
%endmacro
%macro say 1
    lea rdi,[rel %1]
    call puts
%endmacro

%define NET_SNP_DRIVER 1
%include "hal/net_ops.inc"
%include "drivers/net_snp/snp.inc"
%include "net/eth_arp.inc"
%include "net/ipv4_icmp.inc"
%include "net/udp_dhcp.inc"
%include "net/tcp.inc"
%include "net/http_openai.inc"

entry:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    cld
    mov [image_handle],rcx
    mov [sys_table],rdx
    mov rax,[rdx+ST_CON_IN]
    mov [con_in],rax
    mov rax,[rdx+ST_CON_OUT]
    mov [con_out],rax
    mov rax,[rdx+ST_BOOT_SERVICES]
    mov [bs],rax
    mov rdi,[con_out]
    mov rax,[rdi+CON_OUT_CLEAR_SCREEN]
    call efi_call
    say k_banner
    lea rax,[entry]
    cmp [data_page],rax
    je .relocated
    say k_reloc
    jmp .hold
.relocated:
    mov edi,WD_INIT_S
    mov esi,WD_CODE_INIT
    call watchdog
    mov rax,[image_handle]
    mov [net_snp_image],rax
    mov rax,[bs]
    mov [net_snp_bs],rax
    call acpi_pm_timer
    call net_stack_init
    test eax,eax
    jz .hold
    lea rdi,[mock_generate]
    call http_register_engine
    say k_serving
%ifdef BMNET_HANG_TEST
    mov edi,WD_RUN_S
    mov esi,WD_CODE_RUN
    call watchdog
    jmp $                               ; QEMU-only: the watchdog must reset
%endif
    call serve
    call net_snp_shutdown
    jmp .reset
.hold:
    say k_hold
    mov edi,60000000
    boot_call BS_STALL
.reset:
    say k_reset
    mov rax,[sys_table]
    mov rax,[rax+ST_RUNTIME_SERVICES]
    mov rax,[rax+RT_RESET_SYSTEM]
    mov edi,RESET_COLD
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call efi_call
    xor eax,eax
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret

; watchdog(edi = seconds, esi = code)
watchdog:
    xor edx,edx
    xor ecx,ecx
    boot_call BS_SET_WATCHDOG_TIMER
    ret

; serve: poll the stack; four times a second re-arm the watchdog, report a
; changed request count and check the keyboard. Returns on q or Esc.
serve:
    push rbx
    push r12
    mov rbx,[http_req_count]
    call net_now_ms
    mov r12,rax
.loop:
    call net_poll
    call net_now_ms
    cmp rax,r12
    jb .loop
    add rax,250
    mov r12,rax
    mov edi,WD_RUN_S
    mov esi,WD_CODE_RUN
    call watchdog
    mov rax,[http_req_count]
    cmp rax,rbx
    je .key
    mov rbx,rax
    say k_requests
    mov rax,rbx
    call print_dec
    call nl
.key:
    mov rdi,[con_in]
    lea rsi,[key]
    mov rax,[rdi+CON_IN_READ_KEY]
    call efi_call
    test rax,rax
    jnz .loop
    cmp word [key],SCAN_ESC
    je .stop
    mov ax,[key+2]
    or ax,0x20
    cmp ax,'q'
    jne .loop
.stop:
    say k_stopping
    pop r12
    pop rbx
    ret

; acpi_pm_timer: [timer_port] = the FADT PM timer I/O port (0 if none), for
; net_calibrate_tsc.
acpi_pm_timer:
    mov word [timer_port],0
    mov rax,[sys_table]
    mov rcx,[rax+ST_NUM_TABLES]
    mov rdx,[rax+ST_CONFIG_TABLE]
.cfg:
    test rcx,rcx
    jz .none
    mov rax,[rdx]
    cmp rax,[acpi20_guid]
    jne .cfg_next
    mov rax,[rdx+8]
    cmp rax,[acpi20_guid+8]
    je .rsdp
.cfg_next:
    add rdx,24
    dec rcx
    jmp .cfg
.rsdp:
    mov rsi,[rdx+16]
    mov rsi,[rsi+24]                    ; XSDT
    mov ecx,[rsi+4]
    sub ecx,36
    shr ecx,3
    lea rdx,[rsi+36]
.sdt:
    test ecx,ecx
    jz .none
    mov rax,[rdx]
    cmp dword [rax],'FACP'
    je .fadt
    add rdx,8
    dec ecx
    jmp .sdt
.fadt:
    mov ecx,[rax+76]                    ; PM_TMR_BLK
    test ecx,ecx
    jnz .port
    cmp dword [rax+4],220
    jb .none
    cmp byte [rax+208],1                ; X_PM_TMR_BLK in system I/O space
    jne .none
    mov ecx,[rax+212]
.port:
    mov [timer_port],cx
    say k_pmt
    movzx eax,word [timer_port]
    mov ecx,4
    call print_hex
    call nl
    ret
.none:
    say k_no_pmt
    ret

; ----------------------------------------------------------------------------
; mock_generate(rdi = request, rsi = stats): the bm_http_generate contract of
; net/http_openai.inc. Streams "[mock] " and then the last user message (at
; most MOCK_ECHO_CAP bytes) in 4-byte pieces, one per completion token, up to
; max_tokens. Prompt tokens are reported as prompt bytes / 4.
; ----------------------------------------------------------------------------
mock_generate:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r15,rsi
    xor r12d,r12d                       ; echo pointer
    xor r13d,r13d                       ; echo bytes left
    xor r14d,r14d                       ; prompt bytes
    mov rcx,[rbx+HREQ_MSG_COUNT]
    mov rdx,[rbx+HREQ_MSGS_PTR]
.msg:
    test rcx,rcx
    jz .scanned
    add r14,[rdx+16]
    cmp qword [rdx],1                   ; user
    jne .msg_next
    mov r12,[rdx+8]
    mov r13,[rdx+16]
.msg_next:
    add rdx,HTTP_MSG_ENTRY_SZ
    dec rcx
    jmp .msg
.scanned:
    ; Cap echo length at MOCK_ECHO_CAP on a valid UTF-8 code-point boundary.
    mov rdi,r12
    mov rsi,r13
    mov edx,MOCK_ECHO_CAP
    call utf8_fit_prefix
    mov r13,rax
.capped:
    shr r14,2
    mov [r15+HSTAT_PROMPT_TOKS],r14
    mov qword [r15+HSTAT_COMP_TOKS],0
    mov qword [r15+HSTAT_TPS10],0
    lea rdi,[k_mock_prefix]
    mov esi,K_MOCK_PREFIX_LEN
    call .token
    test eax,eax
    jz .abort
.piece:
    test r13,r13
    jz .stop
    mov rax,[r15+HSTAT_COMP_TOKS]
    cmp rax,[rbx+HREQ_MAX_TOKENS]
    jae .length
    ; Emit whole UTF-8 code points up to 4 bytes per piece so stopping at
    ; max_tokens never truncates a multi-byte character.
    mov rdi,r12
    mov rsi,r13
    mov edx,4
    call utf8_fit_prefix
    test rax,rax
    jz .stop                            ; trailing malformed lead byte: do not emit invalid UTF-8
    mov esi,eax
.len_ok:
    mov rdi,r12
    add r12,rsi
    sub r13,rsi
    call .token
    test eax,eax
    jnz .piece
.abort:
    mov qword [r15+HSTAT_FINISH],2
    jmp .ret
.length:
    mov qword [r15+HSTAT_FINISH],1
    jmp .ret
.stop:
    mov qword [r15+HSTAT_FINISH],0
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.token:
    mov rdx,[rbx+HREQ_CB_CTX]
    call [rbx+HREQ_STREAM_CB]
    cmp eax,1
    je .token_cnt
    cmp eax,-1                          ; stop sequence hit: count token, then stop
    jne .token_rej
    inc qword [r15+HSTAT_COMP_TOKS]
    xor eax,eax
    ret
.token_cnt:
    inc qword [r15+HSTAT_COMP_TOKS]
.token_rej:
    ret


; ----------------------------------------------------------------------------
; utf8_fit_prefix(rdi = ptr, rsi = avail, edx = max_bytes) -> rax = byte len
; Returns the largest byte count <= min(avail, max_bytes) ending on a complete
; UTF-8 code-point boundary. Never splits a 2/3/4-byte sequence.
; ----------------------------------------------------------------------------
utf8_fit_prefix:
    cmp rsi,rdx
    jbe .lim_ok
    mov rsi,rdx
.lim_ok:
    xor eax,eax                         ; accepted bytes
.cp:
    cmp rax,rsi
    jae .done
    movzx ecx,byte [rdi+rax]
    cmp cl,0x80
    jb .w1
    cmp cl,0xc2
    jb .done                            ; lone continuation or overlong lead
    cmp cl,0xe0
    jb .w2
    cmp cl,0xf0
    jb .w3
    cmp cl,0xf5
    jae .done
    mov edx,4
    jmp .chk
.w3:
    mov edx,3
    jmp .chk
.w2:
    mov edx,2
    jmp .chk
.w1:
    mov edx,1
.chk:
    lea r8,[rax+rdx]
    cmp r8,rsi
    ja .done                            ; code point does not fit in limit
    ; Verify continuation bytes (10xxxxxx) for multi-byte sequences
    mov r9d,1
.cont:
    cmp r9d,edx
    jae .take
    lea r10,[rdi+rax]
    movzx ecx,byte [r10+r9]
    and cl,0xc0
    cmp cl,0x80
    jne .done
    inc r9d
    jmp .cont
.take:
    mov rax,r8
    jmp .cp
.done:
    ret

; ----------------------------------------------------------------------------
; Console glue for net/ (the upstream loader's console.inc contract): puts,
; nl, emit, print_dec and ui_set_fg, through firmware ConOut. Strings carry
; their own CR LF. All registers are preserved.
; ----------------------------------------------------------------------------
%macro save_volatile 0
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
%macro restore_volatile 0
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

; puts(rdi = NUL-terminated ASCII)
puts:
    save_volatile
    lea rbx,[wide]
.char:
    movzx eax,byte [rdi]
    inc rdi
    test eax,eax
    jz .last
    mov [rbx],ax
    add rbx,2
    lea rax,[wide+(WIDE_CHARS-1)*2]
    cmp rbx,rax
    jb .char
    call .flush
    jmp .char
.last:
    call .flush
    restore_volatile
    ret
.flush:
    mov word [rbx],0
    push rdi
    mov rdi,[con_out]
    lea rsi,[wide]
    mov rax,[rdi+CON_OUT_OUTPUT_STRING]
    call efi_call
    pop rdi
    lea rbx,[wide]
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
    save_volatile
    lea rdi,[digits+23]
    mov byte [rdi],0
    mov ecx,10
.digit:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test rax,rax
    jnz .digit
    call puts
    restore_volatile
    ret

; print_hex(rax, ecx = nibbles)
print_hex:
    save_volatile
    lea rdi,[digits+23]
    mov byte [rdi],0
    lea r8,[k_hex]
.digit:
    dec rdi
    mov edx,eax
    and edx,15
    mov dl,[r8+rdx]
    mov [rdi],dl
    shr rax,4
    dec ecx
    jnz .digit
    call puts
    restore_volatile
    ret

align 4096, db 0
; One DIR64 fixup on the first data qword, which entry checks.
reloc_page:
    dd data_page-image,12
    dw 0xa000,0
align 4096, db 0
data_page:
    dq PREFERRED_BASE+entry-image
acpi20_guid: dd 0x8868e871
    dw 0xe4f1,0x11d3
    db 0xbc,0x22,0x00,0x80,0xc7,0x3c,0x88,0x81
k_banner: db 'llm.asm bare-metal LAN API (network slice, mock engine), UEFI boot services',13,10
    db 'No GPU access. q or Esc stops and resets.',13,10,0
k_reloc: db 'Image relocation mismatch; stopping.',13,10,0
k_pmt: db 'ACPI PM timer port 0x',0
k_no_pmt: db 'ACPI PM timer not found; net clock falls back to a fixed TSC rate',13,10,0
k_serving: db 'Serving on port 8080 (mock engine). q or Esc stops.',13,10,0
k_requests: db 'HTTP requests: ',0
k_stopping: db 'Stopping: SNP Shutdown/Stop.',13,10,0
k_hold: db 'Network unavailable; holding 60 s.',13,10,0
k_reset: db 'ResetSystem(cold).',13,10,0
k_crlf: db 13,10,0
k_hex: db '0123456789ABCDEF'
k_ui_you: db 'You> ',0
k_mock_prefix: db '[mock] '
K_MOCK_PREFIX_LEN equ $-k_mock_prefix
%include "drivers/net_snp/snp_data.inc"
%include "net/net_data.inc"
%include "net/web_ui.inc"
align 512, db 0
data_end:
absolute data_end
%imacro reserve_align 1
    resb (-($-image)) & (%1-1)
%endmacro
image_handle: resq 1
sys_table: resq 1
con_in: resq 1
con_out: resq 1
bs: resq 1
key: resq 1
timer_port: resw 1
foreground: resd 1
tui_active: resb 1
emit_buf: resb 2
digits: resb 24
wide: resw WIDE_CHARS
%include "drivers/net_snp/snp_state.inc"
%include "net/net_state.inc"
reserve_align 4096
virtual_end:
