; nvprobe: read-only NVIDIA GPU probe, run as a UEFI application.
;
; It lists every PCI display controller (base class 0x03) through
; EFI_PCI_IO_PROTOCOL. For vendor 0x10de it prints the BAR resources and a few
; BAR0 status registers of a GB20x (RTX 50-series) board. Then it waits for a
; key, at most 60 s, and returns EFI_SUCCESS to the boot manager.
;
; Guarantees, by construction:
; - No PCI configuration writes. Config space is read only through
;   PciIo->Pci.Read. The command register stays as firmware set it; if memory
;   decode is off, BAR0 is not read.
; - No MMIO writes. BAR0 is read only through PciIo->Mem.Read, BAR index 0.
;   PciIo Mem.Write, Io.Read, Io.Write and Pci.Write are never called.
; - No port I/O. The image has no IN or OUT instructions: no 0xCF8/0xCFC
;   config cycles and no direct COM1 access. Output goes through firmware
;   ConOut only, which OVMF also mirrors to its serial console.
; - No storage access. No EFI_BLOCK_IO, EFI_DISK_IO or
;   EFI_SIMPLE_FILE_SYSTEM; firmware alone reads this image from the media.
; - Stays in boot services. No ExitBootServices, no runtime services (no
;   SetVariable, no ResetSystem) and no SetWatchdogTimer, so the firmware's
;   boot watchdog stays armed.
;
; Build: make nvprobe (from 00-engine/baremetal).

%include "efi_header.inc"

; EFI_SYSTEM_TABLE, EFI_BOOT_SERVICES and protocol member offsets (x64).
%define ST_CON_IN 48
%define ST_CON_OUT 64
%define ST_BOOT_SERVICES 96
%define BS_FREE_POOL 72
%define BS_CREATE_EVENT 80
%define BS_SET_TIMER 88
%define BS_WAIT_FOR_EVENT 96
%define BS_CLOSE_EVENT 112
%define BS_HANDLE_PROTOCOL 152
%define BS_STALL 248
%define BS_LOCATE_HANDLE_BUFFER 312
%define CON_IN_READ_KEY 8
%define CON_IN_WAIT_FOR_KEY 16
%define CON_OUT_OUTPUT_STRING 8
%define CON_OUT_CLEAR_SCREEN 48
%define PCI_IO_MEM_READ 16
%define PCI_IO_PCI_READ 48
%define PCI_IO_GET_LOCATION 112
%define PCI_IO_GET_BAR_ATTRIBUTES 128
%define WIDTH_UINT32 2
%define BY_PROTOCOL 2
%define EVT_TIMER 0x80000000
%define TIMER_RELATIVE 2
%define TIMEOUT_100NS 600000000
%define STALL_US 60000000
%define WIDE_CHARS 160
%ifndef PROBE_VENDOR
%define PROBE_VENDOR 0x10de
%endif

; Register kinds select the decode printed after the raw value.
%define RAW 0
%define BOOT42 1
%define VRAM_MB 2
%define FSP_BOOT 3
%define WPR2 4
%define HWCFG2 5

; rax = firmware function, remaining arguments in SysV order.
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
    jmp .wait
.relocated:
    call probe_pci
.wait:
    call wait_key
    say k_return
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

probe_pci:
    mov edi,BY_PROTOCOL
    lea rsi,[pci_io_guid]
    xor edx,edx
    lea rcx,[handle_count]
    lea r8,[handles]
    boot_call BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    jns .located
    push rax
    say k_locate_fail
    pop rax
    mov ecx,16
    call print_hex
    say k_nl
    jmp .verdict
.located:
    say k_handles
    mov rax,[handle_count]
    call print_dec
    say k_nl
    xor ebx,ebx
.handle:
    cmp rbx,[handle_count]
    jae .free
    mov rax,[handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[pci_io_guid]
    lea rdx,[pci_io]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .next
    xor edx,edx
    lea r8,[cfg_id]
    call cfg_read
    js .next
    mov edx,8
    lea r8,[cfg_class]
    call cfg_read
    js .next
    cmp byte [cfg_class+3],3
    jne .next
    call show_device
    cmp word [cfg_id],PROBE_VENDOR
    je .match
    say k_skip
    jmp .next
.match:
    inc qword [match_count]
    say k_nl
    call probe_gpu
.next:
    inc rbx
    jmp .handle
.free:
    mov rdi,[handles]
    boot_call BS_FREE_POOL
.verdict:
    cmp qword [match_count],0
    jne .done
    say k_no_gpu
.done:
    ret

; cfg_read: read one config dword at offset edx into [r8].
; Returns the EFI status in rax with flags set from it.
cfg_read:
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov ecx,1
    mov rax,[rdi+PCI_IO_PCI_READ]
    call efi_call
    test rax,rax
    ret

; Prints "display SSSS:BB:DD.F VVVV:DDDD class CCCCCC" without a newline.
show_device:
    say k_display
    mov rdi,[pci_io]
    lea rsi,[location]
    lea rdx,[location+8]
    lea rcx,[location+16]
    lea r8,[location+24]
    mov rax,[rdi+PCI_IO_GET_LOCATION]
    call efi_call
    test rax,rax
    jns .located
    say k_no_location
    jmp .ids
.located:
    mov rax,[location]
    mov ecx,4
    call print_hex
    say k_colon
    mov rax,[location+8]
    mov ecx,2
    call print_hex
    say k_colon
    mov rax,[location+16]
    mov ecx,2
    call print_hex
    say k_dot
    mov rax,[location+24]
    mov ecx,1
    call print_hex
.ids:
    say k_space
    movzx eax,word [cfg_id]
    mov ecx,4
    call print_hex
    say k_colon
    movzx eax,word [cfg_id+2]
    mov ecx,4
    call print_hex
    say k_class
    mov eax,[cfg_class]
    shr eax,8
    mov ecx,6
    call print_hex
    ret

probe_gpu:
    mov dword [cfg_cmd],0
    mov edx,4
    lea r8,[cfg_cmd]
    call cfg_read
    say k_command
    movzx eax,word [cfg_cmd]
    mov ecx,4
    call print_hex
    say k_status
    movzx eax,word [cfg_cmd+2]
    mov ecx,4
    call print_hex
    say k_nl
    xor r12d,r12d
.bar:
    mov rdi,[pci_io]
    mov esi,r12d
    xor edx,edx
    lea rcx,[resources]
    mov rax,[rdi+PCI_IO_GET_BAR_ATTRIBUTES]
    call efi_call
    test rax,rax
    js .next_bar
    call show_bar
    mov rdi,[resources]
    boot_call BS_FREE_POOL
.next_bar:
    inc r12d
    cmp r12d,6
    jb .bar
    test byte [cfg_cmd],2
    jnz .registers
    say k_decode_off
    ret
.registers:
    lea r12,[registers]
.register:
    mov dword [mmio_value],0
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    xor edx,edx
    mov ecx,[r12]
    mov r8d,1
    lea r9,[mmio_value]
    mov rax,[rdi+PCI_IO_MEM_READ]
    call efi_call
    mov r13,rax
    say k_indent
    lea rdi,[r12+5]
    call puts
    say k_plus
    mov eax,[r12]
    mov ecx,6
    call print_hex
    say k_equals
    test r13,r13
    jns .read
    say k_read_fail
    mov rax,r13
    mov ecx,16
    call print_hex
    jmp .end_line
.read:
    mov r14d,[mmio_value]
    mov eax,r14d
    mov ecx,8
    call print_hex
    call decode
.end_line:
    say k_nl
    add r12,24
    lea rax,[registers_end]
    cmp r12,rax
    jb .register
    ret

; show_bar: r12d = BAR index, [resources] = its ACPI address space descriptor.
; Unused BARs come back without a QWORD descriptor or with length 0.
show_bar:
    mov r13,[resources]
    cmp byte [r13],0x8a
    jne .done
    cmp qword [r13+38],0
    je .done
    say k_bar
    mov eax,r12d
    mov ecx,1
    call print_hex
    cmp byte [r13+3],0
    jne .io
    say k_mem
    mov rax,[r13+6]
    call print_dec
    mov al,[r13+5]
    and al,6
    cmp al,6
    jne .base
    say k_prefetch
    jmp .base
.io:
    say k_io
.base:
    say k_base
    mov rax,[r13+14]
    mov ecx,16
    call print_hex
    say k_length
    mov rax,[r13+38]
    mov ecx,16
    call print_hex
    say k_nl
.done:
    ret

; decode: r14d = value read from the register entry at r12.
decode:
    mov eax,r14d
    and eax,0xfff00000
    cmp eax,0xbad00000
    jne .known
    say k_pri_error
    ret
.known:
    movzx eax,byte [r12+4]
    cmp eax,BOOT42
    je .boot42
    cmp eax,VRAM_MB
    je .vram
    cmp eax,FSP_BOOT
    je .fsp
    cmp eax,WPR2
    je .wpr2
    cmp eax,HWCFG2
    je .hwcfg2
    ret
.boot42:
    say k_arch
    mov eax,r14d
    shr eax,24
    and eax,0x3f
    mov ecx,2
    call print_hex
    say k_impl
    mov eax,r14d
    shr eax,20
    and eax,15
    mov ecx,1
    call print_hex
    ret
.vram:
    say k_space
    mov eax,r14d
    call print_dec
    say k_mib
    ret
.fsp:
    cmp r14d,0xff
    jne .fsp_pending
    say k_fsp_done
    ret
.fsp_pending:
    say k_fsp_pending
    ret
.wpr2:
    test r14d,r14d
    jnz .wpr2_up
    say k_wpr2_down
    ret
.wpr2_up:
    say k_wpr2_up
    ret
.hwcfg2:
    say k_lockdown
    mov eax,r14d
    shr eax,13
    and eax,1
    mov ecx,1
    call print_hex
    ret

wait_key:
    mov ebx,64
.drain:
    mov rdi,[con_in]
    lea rsi,[key]
    mov rax,[rdi+CON_IN_READ_KEY]
    call efi_call
    test rax,rax
    js .drained
    dec ebx
    jnz .drain
.drained:
    mov edi,EVT_TIMER
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[events+8]
    boot_call BS_CREATE_EVENT
    test rax,rax
    js .stall
    mov rdi,[events+8]
    mov esi,TIMER_RELATIVE
    mov edx,TIMEOUT_100NS
    boot_call BS_SET_TIMER
    test rax,rax
    js .close_and_stall
    mov rax,[con_in]
    mov rax,[rax+CON_IN_WAIT_FOR_KEY]
    mov [events],rax
    say k_wait
    mov edi,2
    lea rsi,[events]
    lea rdx,[event_index]
    boot_call BS_WAIT_FOR_EVENT
    test rax,rax
    js .close_and_stall
    cmp qword [event_index],0
    jne .timeout
    mov rdi,[con_in]
    lea rsi,[key]
    mov rax,[rdi+CON_IN_READ_KEY]
    call efi_call
    say k_key
    jmp .close
.timeout:
    say k_timeout
.close:
    mov rdi,[events+8]
    boot_call BS_CLOSE_EVENT
    ret
.close_and_stall:
    mov rdi,[events+8]
    boot_call BS_CLOSE_EVENT
.stall:
    say k_stall
    mov edi,STALL_US
    boot_call BS_STALL
    ret

; puts: print the NUL-terminated ASCII string at rdi through ConOut, turning
; LF into CR LF. Clobbers rax, rcx, rdx and r8-r11, like an EFI call.
puts:
    push rbx
    push rsi
    push rdi
    lea rbx,[wide]
.char:
    movzx eax,byte [rdi]
    inc rdi
    test eax,eax
    jz .last
    cmp eax,10
    jne .store
    mov word [rbx],13
    add rbx,2
.store:
    mov [rbx],ax
    add rbx,2
    lea rax,[wide+(WIDE_CHARS-3)*2]
    cmp rbx,rax
    jb .char
    call .flush
    jmp .char
.last:
    call .flush
    pop rdi
    pop rsi
    pop rbx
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

; print_hex: print the low ecx nibbles of rax.
print_hex:
    push rdi
    lea rdi,[digits+20]
    mov byte [rdi],0
    lea r8,[hex_digits]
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
    pop rdi
    ret

; print_dec: print rax as an unsigned decimal.
print_dec:
    push rdi
    lea rdi,[digits+20]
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
    pop rdi
    ret

align 4096, db 0
; One DIR64 fixup on the first data qword, which entry checks.
reloc_page:
    dd data_page-image,12
    dw 0xa000,0
align 4096, db 0
data_page:
    dq PREFERRED_BASE+entry-image
pci_io_guid: dd 0x4cf5b200
    dw 0x68b8,0x4ca5
    db 0x9e,0xec,0xb2,0x3e,0x3f,0x50,0x02,0x9a
hex_digits: db '0123456789ABCDEF'

; BAR0 registers, read in this order. Entry: dd offset, db kind, name padded
; to 18 characters plus NUL (24 bytes).
%macro register 3
    dd %1
    db %2
%%name: db %3
    times 18-($-%%name) db ' '
    db 0
%endmacro
registers:
; NV_PMC_BOOT_0. OGKM 620.73.04 src/common/inc/swref/published/nv_ref.h:108.
register 0x000000,RAW,'PMC_BOOT_0'
; NV_PMC_BOOT_42: ARCHITECTURE 29:24, IMPLEMENTATION 23:20 (nv_ref.h:152-156).
; GB20x reports architecture 0x1B (tinygrad nvdev.py:108-111, rev 2e59495).
register 0x000a00,BOOT42,'PMC_BOOT_42'
; NV_PGC6_AON_SECURE_SCRATCH_GROUP_42 holds the VRAM size in MiB
; (OGKM ampere/ga102/dev_gc6_island.h:34; nouveau nvkm/subdev/fb/ga102.c:31
; and tinygrad nvdev.py:126 shift it left by 20).
register 0x1183a4,VRAM_MB,'VRAM_MIB'
; NV_THERM_I2CS_SCRATCH: 0xFF once FSP has finished its boot
; (OGKM blackwell/gb202/dev_therm.h:27, dev_therm_addendum.h:27-30;
; tinygrad ip.py:316).
register 0xad00bc,FSP_BOOT,'FSP_BOOT_STATUS'
; Two candidates for WPR2_ADDR_HI; nonzero means WPR2 is up.
; NV_PFB_PRI_MMU_WPR2_ADDR_HI (OGKM turing/tu102/dev_fb.h:42), read by
; kgspIsWpr2Up_TU102 and by tinygrad on every chip (nvdev.py:96-100).
register 0x1fa828,WPR2,'WPR2_HI_PFB'
; NV_HUBMMU0_PRI_BASE + NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI = 0x880000 + 0xa828
; (OGKM blackwell/gb100/hwproject.h:36, dev_hubmmu_base.h:94), read by
; kgspIsWpr2Up_GB100 (kernel_gsp_gb100.c:431-446), which
; generated/g_kernel_gsp_nvoc.c:1231-1252 binds to GB202.
register 0x88a828,WPR2,'WPR2_HI_HUBMMU'
; GSP falcon (base 0x110000, OGKM ampere/ga102/dev_gsp.h:26) HWCFG2 at +0xf4;
; bit 13 RISCV_BR_PRIV_LOCKDOWN (OGKM hopper/gh100/dev_falcon_v4.h:39,79-81;
; nouveau nvkm/subdev/gsp/gh100.c:64; tinygrad ip.py:354).
register 0x1100f4,HWCFG2,'GSP_HWCFG2'
; FSP command queue and message queue 0 pointers
; (OGKM hopper/gh100/dev_fsp_pri.h:44-60; nouveau nvkm/subdev/fsp/gh100.c:74,130;
; tinygrad ip.py:366-372 uses the GH100 block on GB202).
register 0x8f2c00,RAW,'FSP_QUEUE_HEAD0'
register 0x8f2c04,RAW,'FSP_QUEUE_TAIL0'
register 0x8f2c80,RAW,'FSP_MSGQ_HEAD0'
register 0x8f2c84,RAW,'FSP_MSGQ_TAIL0'
registers_end:

k_banner: db 'nvprobe: read-only NVIDIA GPU probe in UEFI boot services',10
    db 'No PCI config writes, no MMIO writes, no port I/O, no disk access.',10,0
k_reloc: db 'Image relocation mismatch; probe skipped.',10,0
k_locate_fail: db 'LocateHandleBuffer(PCI I/O) failed, status ',0
k_handles: db 'PCI I/O handles: ',0
k_display: db 'display ',0
k_no_location: db '????:??:??.?',0
k_class: db ' class ',0
k_skip: db ' skipped',10,0
k_no_gpu: db 'no 10de display device',10,0
k_command: db '  command ',0
k_status: db ' status ',0
k_bar: db '  BAR',0
k_mem: db ' mem',0
k_prefetch: db ' prefetchable',0
k_io: db ' io',0
k_base: db ' base ',0
k_length: db ' length ',0
k_decode_off: db '  Memory decode is off; BAR0 not read.',10,0
k_indent: db '  ',0
k_plus: db ' +',0
k_equals: db ' = ',0
k_read_fail: db 'read failed, status ',0
k_pri_error: db ' (priv error)',0
k_arch: db ' arch ',0
k_impl: db ' impl ',0
k_mib: db ' MiB',0
k_fsp_done: db ' FSP boot complete',0
k_fsp_pending: db ' FSP boot not complete',0
k_wpr2_down: db ' WPR2 down',0
k_wpr2_up: db ' WPR2 up',0
k_lockdown: db ' lockdown ',0
k_wait: db 'Press any key to return to firmware (60 s timeout).',10,0
k_key: db 'Key pressed.',10,0
k_timeout: db 'Timed out.',10,0
k_stall: db 'Timer unavailable; waiting 60 s.',10,0
k_return: db 'Returning EFI_SUCCESS to firmware.',10,0
k_colon: db ':',0
k_dot: db '.',0
k_space: db ' ',0
k_nl: db 10,0
align 512, db 0
data_end:
absolute data_end
con_in: resq 1
con_out: resq 1
bs: resq 1
handle_count: resq 1
handles: resq 1
pci_io: resq 1
match_count: resq 1
location: resq 4
resources: resq 1
events: resq 2
event_index: resq 1
key: resq 1
cfg_id: resd 1
cfg_class: resd 1
cfg_cmd: resd 1
mmio_value: resd 1
digits: resb 24
wide: resw WIDE_CHARS
%imacro reserve_align 1
    resb (-($-image)) & (%1-1)
%endmacro
reserve_align 4096
virtual_end:
