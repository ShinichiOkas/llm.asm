; bmload: fetch GGUF model files from a LAN HTTP server into UEFI host
; memory, check each sha256, and run upstream's GGUF parser over it.
;
; Network bring-up is bmnet's (iPXE EFI driver SNP, upstream net/ stack,
; DHCP). Each manifest entry (built from the server's files, see
; tests/bmload_manifest.py) is fetched with one HTTP GET into its own
; AllocatePages(EfiLoaderData) buffer, timed, hashed, and parsed by
; kernels/sm86/dense/gguf_loader.asm (Qwen3) or
; kernels/sm86/qwen35-moe/gguf_qwen35.asm (qwen35, qwen35moe). The next entry
; runs only if the previous one passed. The result per file is a bm_model
; record (load/bm_model.inc), the hand-off to the GPU slice.
; No GPU access, no disk access beyond firmware loading the NIC driver.
;
; Exit: q or Esc -> SNP Shutdown/Stop, ResetSystem(cold); otherwise the
; result screen holds for HOLD_S seconds, then resets.
; Watchdog codes: 0x4c440001 start-up (180 s), 0x4c440002 transfer,
; 0x4c440003 hash/parse, 0x4c440004 result hold (60 s each, re-armed while
; the work makes progress).
;
; Build: make bmload BMLOAD_SERVER=<ip>:<port> BMLOAD_FILES="<gguf> ..."

%include "efi_header.inc"
%include "net/tcp_layout.inc"
%include "load/bm_model.inc"
%include "manifest_defs.inc"

%define ST_CON_IN 48
%define ST_CON_OUT 64
%define ST_RUNTIME_SERVICES 88
%define ST_BOOT_SERVICES 96
%define ST_NUM_TABLES 104
%define ST_CONFIG_TABLE 112
%define RT_RESET_SYSTEM 104
%define BS_ALLOCATE_PAGES 40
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
%define WD_CODE_INIT 0x4c440001
%define WD_CODE_XFER 0x4c440002
%define WD_CODE_HASH 0x4c440003
%define WD_CODE_HOLD 0x4c440004
%ifndef HOLD_S
%define HOLD_S 900
%endif
%define STALL_MS 20000
%define HASH_CHUNK (64 << 20)
%define NET_TCP_CLIENT 1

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
%include "net/tcp_client.inc"
%include "net/tcp.inc"
%include "net/http_openai.inc"
%include "load/http_get.inc"
%include "load/sha256.inc"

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
    call sha256_detect
    say k_sha_impl
    lea rdi,[k_sha_scalar]
    cmp byte [sha256_use_ni],0
    je .impl
    lea rdi,[k_sha_ni]
.impl:
    call puts
    call net_stack_init
    test eax,eax
    jz .hold
%ifdef BMLOAD_HANG_TEST
    mov edi,WD_RUN_S
    mov esi,WD_CODE_XFER
    call watchdog
    jmp $                               ; QEMU-only: the watchdog must reset
%endif
    call load_all
%ifdef BM_M3SIM
    call m3sim_main                     ; tests/m3_sim.inc (QEMU only)
%else
    call result_hold
%endif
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

; key_stop -> eax = 1 if q/Q/Esc was pressed (one key read, no wait)
key_stop:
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

%include "load/loader.inc"

; result_hold: final verdict, then hold HOLD_S seconds (watchdog re-armed,
; network answered) or until q/Esc.
result_hold:
    push rbx
    push r12
    call nl
    say k_result
    lea rdi,[k_pass]
    cmp byte [load_all_ok],0
    jne .verdict
    lea rdi,[k_fail]
.verdict:
    call puts
    mov eax,[load_index]
    call print_dec
    mov al,'/'
    call emit
    mov eax,LOAD_FILES
    call print_dec
    say k_files_ok
    cmp byte [user_stop],0
    jne .ret
    call net_now_ms
    lea rbx,[rax+HOLD_S*1000]
    mov r12,rax
.lp:
    call net_poll_rx_only
    call net_now_ms
    cmp rax,rbx
    jae .ret
    cmp rax,r12
    jb .lp
    lea r12,[rax+250]
    mov edi,WD_RUN_S
    mov esi,WD_CODE_HOLD
    call watchdog
    call key_stop
    test eax,eax
    jz .lp
.ret:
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
; Console glue (as bmnet.asm): puts, nl, emit, print_dec, print_hex,
; ui_set_fg through firmware ConOut. All registers are preserved.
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

; print_ms(rax = milliseconds) -> "S.mmm s"
print_ms:
    save_volatile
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
    restore_volatile
    ret

; print_dec_pad(rax, ecx = digits) zero-padded
print_dec_pad:
    save_volatile
    lea rdi,[digits+23]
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
    restore_volatile
    ret

; print_mbps(rax = bytes, rcx = ms) -> "X.Y MB/s" (10^6 bytes)
print_mbps:
    save_volatile
    test rcx,rcx
    jnz .div
    inc rcx
.div:
    imul rcx,rcx,100                    ; bytes / (ms * 100) = MB/s * 10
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
    restore_volatile
    ret

; print_digest(rdi = 32 bytes) as 64 hex digits
print_digest:
    save_volatile
    mov rsi,rdi
    xor ebx,ebx
.b:
    movzx eax,byte [rsi+rbx]
    mov ecx,2
    call print_hex
    inc ebx
    cmp ebx,32
    jb .b
    restore_volatile
    ret

; print_efi_status(rax = EFI_STATUS): E<n>, error bit dropped
print_efi_status:
    push rax
    mov al,'E'
    call emit
    pop rax
    btr rax,63
    jmp print_dec

%include "load/gguf_check.inc"
%ifdef BM_M3SIM
%include "tests/m3_sim.inc"
%endif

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
k_banner: db 'llm.asm bare-metal model loader (GGUF over the LAN into RAM), UEFI boot services',13,10
    db 'No GPU access. q or Esc stops and resets.',13,10,0
k_reloc: db 'Image relocation mismatch; stopping.',13,10,0
k_pmt: db 'ACPI PM timer port 0x',0
k_no_pmt: db 'ACPI PM timer not found; net clock falls back to a fixed TSC rate',13,10,0
k_sha_impl: db 'SHA-256: ',0
k_sha_ni: db 'SHA-NI',13,10,0
k_sha_scalar: db 'scalar',13,10,0
%include "load/load_data.inc"
%ifdef BM_M3SIM
M3SIM_DATA
%endif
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
user_stop: resb 1
load_all_ok: resb 1
sha256_use_ni: resb 1
load_index: resd 1
emit_buf: resb 2
digits: resb 24
wide: resw WIDE_CHARS
%include "load/load_bss.inc"
%ifdef BM_M3SIM
M3SIM_BSS
%endif
reserve_align 4096
virtual_end:
