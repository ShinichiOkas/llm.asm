%include "efi_header.inc"
%define EFI_ERROR 0x8000000000000000
%define UC_BITS 0x18
%define WC_BITS 0x80
%define HIGH_TEST 0x0000123400000000
%define HIGH_FB 0x0000222200000000
%define Q35_PLE_VA 0x0000333300000000   ; PLE table loaded in pieces is mapped here, contiguous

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
%macro checked 0
    test rax,rax
    js fail
%endmacro
%macro say 1
    lea rdi,[rel %1]
    call puts
%endmacro
%macro field 2
    say %1
    mov rax,%2
    call hex
%endmacro
entry:
    cld
    mov [handle],rcx
    mov [system_table],rdx
    mov rax,[rdx+96]
    mov [bs],rax
    ; Detect hypervisor (CPUID.1:ECX[31]) so bare-metal hardware skips VM-only paths
    push rbx
    mov eax,1
    cpuid
    bt ecx,31
    setc al
    mov [is_hypervisor],al
    pop rbx
    call serial_init
    ; On real hardware (or when COM1 is absent), mirror pre-EBS logs to UEFI ConOut.
    ; Under OVMF with COM1, ConOut already mirrors to serial, so skip to avoid duplicates.
    cmp byte [is_hypervisor],0
    je .en_conout
    cmp byte [serial_present],0
    jne .skip_conout
.en_conout:
    mov byte [efi_conout_en],1
.skip_conout:
    say welcome
    lea rax,[entry]
    cmp [data_page],rax
    jne fail
    say k_image
    lea rax,[image]
    call hex
    call nl
    mov rdi,[handle]
    lea rsi,[loaded_guid]
    lea rdx,[protocol]
    boot_call 152
    checked
    mov rdi,[protocol]
    mov rdi,[rdi+24]
    lea rsi,[fs_guid]
    lea rdx,[protocol]
    boot_call 152
    checked
    mov rdi,[protocol]
    lea rsi,[volume]
    mov rax,[rdi+8]
    call efi_call
    checked
%ifdef QWEN35_ENGINE
    call load_qwen35_payloads
%elifdef GPU_TARGET_POLARIS
    ; Polaris M2 needs no ESP payloads: RLC/MEC microcode is linked into the image.
%else
    call find_payload_volume
    lea r12,[manifest]
    lea r13,[payloads]
    mov ebx,2
.next_file:
%ifdef FAST_DEV
    cmp ebx,2
    je .skip_file
%endif
    call load_file
.skip_file:
    ; Each manifest entry includes a variable-length UTF-16 name.
    lea r12,[r12+16]
.name_end:
    add r12,2
    cmp word [r12-2],0
    jne .name_end
    add r12,7
    and r12,-8
    add r13,16
    dec ebx
    jnz .next_file
    mov rdi,[volume]
    mov rax,[rdi+16]
    call efi_call
    checked
%endif
    lea rdi,[gop_guid]
    xor esi,esi
    lea rdx,[protocol]
    boot_call 320
    checked
%ifdef QWEN35_ENGINE
    ; Split-pane Zero-App OS needs >= 1280x800; real AMI UEFI often boots in
    ; 1024x768 or 800x600. Pick the smallest GOP mode >= 1280x800 with valid FB.
    mov r12,[protocol]                  ; EFI_GRAPHICS_OUTPUT_PROTOCOL*
    mov rax,[r12+24]                    ; Mode*
    mov r13d,[rax+0]                    ; MaxMode
    mov r14d,0xffffffff                 ; best_mode
    mov r15,0xffffffffffffffff          ; best_area
    xor ebx,ebx                         ; m = 0
.gop_scan:
    cmp ebx,r13d
    jae .gop_scan_done
    mov rdi,r12                         ; This
    mov esi,ebx                         ; ModeNumber
    lea rdx,[file_info]                 ; &SizeOfInfo
    lea rcx,[file_info+8]               ; &Info
    mov qword [file_info+8],0
    mov rax,[r12+0]                     ; QueryMode
    call efi_call
    test rax,rax
    js .gop_next
    mov rsi,[file_info+8]
    test rsi,rsi
    jz .gop_next
    mov eax,[rsi+4]                     ; HorizontalResolution
    mov ecx,[rsi+8]                     ; VerticalResolution
    mov edx,[rsi+12]                    ; PixelFormat
    push rax
    push rcx
    push rdx
    mov rdi,rsi
    boot_call 72                        ; FreePool(Info)
    pop rdx
    pop rcx
    pop rax
    cmp edx,2
    ja .gop_next
    cmp eax,1280
    jb .gop_next
    cmp ecx,800
    jb .gop_next
    imul rax,rcx                        ; area = W * H
    cmp rax,r15
    jae .gop_next
    mov r15,rax
    mov r14d,ebx
.gop_next:
    inc ebx
    jmp .gop_scan
.gop_scan_done:
    cmp r14d,0xffffffff
    je .gop_mode_ok
    mov rax,[r12+24]
    cmp r14d,[rax+4]                    ; already active?
    je .gop_mode_ok
    mov rdi,r12
    mov esi,r14d
    mov rax,[r12+8]                     ; SetMode
    call efi_call
.gop_mode_ok:
%endif
    mov rax,[protocol]
    mov rax,[rax+24]
    mov rdx,[rax+24]
    mov [fb],rdx
    mov rcx,[rax+32]
    mov [fb_size],rcx
    mov rax,[rax+8]
    mov edx,[rax+4]
    mov [width],edx
    mov edx,[rax+8]
    mov [height],edx
    mov edx,[rax+12]
    cmp edx,2
    ja fail
    mov [pixel_format],edx
    movdqu xmm0,[rax+16]
    movdqu [masks],xmm0
    mov dword [foreground],0x00ffffff
    cmp dword [pixel_format],2
    jne .color
    mov edx,[masks]
    or edx,[masks+4]
    or edx,[masks+8]
    jz fail
    mov [foreground],edx
.color:
    mov edx,[rax+32]
    mov [stride],edx
    cmp edx,[width]
    jb fail
    cmp dword [width],8
    jb fail
    cmp dword [height],8
    jb fail
    mov eax,[height]
    mul rdx
    mov r8,rax
    shr r8,62
    jnz fail
    shl rax,2
    cmp rax,rcx
    ja fail
%ifdef GPU_TARGET_POLARIS
    ; Real boards rarely have COM1 wired: draw the log on the GOP from here on,
    ; so pre-ExitBootServices failures are visible too.
    call clear_screen
    mov byte [draw_enabled],1
    say welcome
%endif
    call discover_acpi
    call scan_pci
    call read_bar_resources
    call report_pci
%ifdef GPU_TARGET_POLARIS
    call pol_fixup_bar_lengths
    ; Coherent CPU+GPU sysmem pool (identity-mapped WB, GPU VA == PA via AGP)
    xor edi,edi                         ; AllocateAnyPages
    mov esi,2                           ; EfiLoaderData
    mov edx,POL_SYSPOOL_PAGES
    lea rcx,[pol_sys_pa]
    boot_call 40
    checked
%endif
    ; Allocate the xHCI keyboard DMA block below 4 GiB (best-effort)
    mov eax,0xfffff000
    mov [xhci_dma_pa],rax
    mov edi,1                           ; AllocateMaxAddress (< 4 GiB)
    mov esi,2                           ; EfiLoaderData
    mov edx,xhci_dma_pages              ; rings/contexts + up to 1023 scratchpad pages
    lea rcx,[xhci_dma_pa]
    boot_call 40
    test rax,rax
    jns .xhci_dma_ok
    mov qword [xhci_dma_pa],0
.xhci_dma_ok:
    ; Allocate page tables before the final memory-map transaction.
    xor edi,edi
    mov esi,2
    mov edx,4096
    lea rcx,[pt_base]
    boot_call 40
    checked
    xor edi,edi
    xor esi,esi
    lea rdx,[map_key]
    lea rcx,[desc_size]
    lea r8,[desc_version]
    lea rdi,[map_len]
    boot_call 56
    mov rcx,EFI_ERROR+5
    cmp rax,rcx
    jne fail
.grow_map:
    mov rdx,[map_len]
    add rdx,16384+4095
    jc fail
    and rdx,-4096
    mov [map_capacity],rdx
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[map_ptr]
    boot_call 40
    checked
    mov byte [efi_conout_en],0          ; Stop UEFI ConOut before final GetMemoryMap/ExitBootServices
.retry:
    mov rax,[map_capacity]
    mov [map_len],rax
    lea rdi,[map_len]
    mov rsi,[map_ptr]
    lea rdx,[map_key]
    lea rcx,[desc_size]
    lea r8,[desc_version]
    boot_call 56
    mov rcx,EFI_ERROR+5
    cmp rax,rcx
    je .grow_map
    checked
    mov rdi,[handle]
    mov rsi,[map_key]
    ; Exercise OVMF's invalid-key retry only under a hypervisor; real AMI/Insyde
    ; UEFI firmware receives the valid map_key directly on the first call.
    cmp byte [is_hypervisor],0
    je .exit
    cmp byte [retry_seen],0
    jne .exit
    xor rsi,1
.exit:
    boot_call 232
    mov rcx,EFI_ERROR+2
    cmp rax,rcx
    jne .exited
    inc byte [retry_seen]
    jz fail
    jmp .retry
.exited:
    checked
    cli
    lea rsp,[stack_top]
    call install_descriptors
    call setup_cpu
    call build_tables
    call install_pat
    say survived
    field k_retry,[retry_seen]
    call nl
    call report_acpi
    call report_gop
    call init_allocator
%ifndef GPU_TARGET_POLARIS
    call clear_screen
%endif
    mov byte [draw_enabled],1
    say console_ready
    call xhci_kbd_init
    cmp byte [xhci_active],0
    je .xhci_done
    say xhci_ready_msg
.xhci_done:
%ifndef QWEN35_ENGINE
    call net_stack_init
%endif
    call gpu_probe
    cmp byte [net_up],0
    jne .enter_shell
    call net_stack_init
.enter_shell:
    jmp shell
fail:
    push rax
    say failure
    pop rax
    call hex
    call nl
halt:
    cli
    hlt
    jmp halt

; Check whether current [volume] has MODEL.DAT; if not (e.g. fast 2-disk boot),
; scan all EFI SimpleFileSystem handles to find the volume carrying MODEL.DAT.
find_payload_volume:
    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[manifest+16]
    mov ecx,1
    xor r8d,r8d
    mov rax,[rdi+8]
    call efi_call
    test rax,rax
    js .scan_fs
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
    ret
.scan_fs:
    mov rdi,[volume]
    mov rax,[rdi+16]
    call efi_call
    mov edi,2                       ; ByProtocol
    lea rsi,[fs_guid]
    xor edx,edx
    lea rcx,[fs_count]
    lea r8,[fs_handles]
    boot_call 312                   ; LocateHandleBuffer
    checked
    xor ebx,ebx
.try_h:
    cmp rbx,[fs_count]
    jae fail
    mov rax,[fs_handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[fs_guid]
    lea rdx,[protocol]
    boot_call 152                   ; HandleProtocol
    test rax,rax
    js .next_h
    mov rdi,[protocol]
    lea rsi,[volume]
    mov rax,[rdi+8]                 ; OpenVolume
    call efi_call
    test rax,rax
    js .next_h
    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[manifest+16]
    mov ecx,1
    xor r8d,r8d
    mov rax,[rdi+8]                 ; Open
    call efi_call
    test rax,rax
    js .close_vol
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
    ret
.close_vol:
    mov rdi,[volume]
    mov rax,[rdi+16]
    call efi_call
.next_h:
    inc rbx
    jmp .try_h

load_file:
    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[r12+16]
    mov ecx,1
    xor r8d,r8d
    mov rax,[rdi+8]
    call efi_call
    checked
    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]
    call efi_call
    checked
    mov r14,[file_info+8]
    cmp r14,[r12+8]
    jne .bad_size
    mov [r13+8],r14
    mov rdx,r14
    add rdx,4095
    jc fail
    shr rdx,12
    xor edi,edi
    mov esi,2
    mov rcx,r13
    boot_call 40
    checked
    mov r15,[r13]
    add r14,r15
    jc fail
.read:
    mov rcx,r14
    sub rcx,r15
    jz .done
    mov eax,1048576
    cmp rcx,rax
    cmova rcx,rax
    mov [io_len],rcx
    mov [requested],rcx
    mov rdi,[file_handle]
    lea rsi,[io_len]
    mov rdx,r15
    mov rax,[rdi+32]
    call efi_call
    checked
    mov rax,[io_len]
    test rax,rax
    jz .bad_read
    cmp rax,[requested]
    ja .bad_read
    add r15,rax
    jmp .read
.done:
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
    checked
    mov rsi,[r13]
    mov eax,[rsi]
    cmp eax,[r12]
    jne .bad_magic
    mov rcx,[r13+8]
    call crc32
    cmp eax,[r12+4]
    jne .bad_crc
    mov rdi,[r13]
    mov rsi,[r13+8]
    cmp dword [r12],'ASML'
    jne .elf
    call check_model
    say k_model
    jmp .log
.elf:
    lea rdx,[fw_ranges]
    call fw_sections
    test eax,eax
    jz fail
    say k_firmware
.log:
    field k_bytes,[r13+8]
    say k_crc
    mov eax,[r12+4]
    call hex
    call nl
    ret

.bad_crc:
    push rax
    say k_crc_fail
    pop rax
    call hex
    say k_expected
    mov eax,[r12+4]
    call hex
    call nl
    jmp halt
.bad_size:
    say k_bad_size
    jmp halt
.bad_magic:
    say k_bad_magic
    jmp halt
.bad_read:
    say k_bad_read
    jmp halt

; ASML v2: bound ordered, aligned major sections and the entire layer span.
check_model:
    cmp rsi,128
    jb fail
    cmp dword [rdi+4],2
    jne fail
    cmp [rdi+104],rsi
    jne fail
    test byte [rdi+60],4
    jz fail
    mov rcx,[rdi+64]
    cmp rcx,128
    jb fail
    mov rax,[rdi+72]
    cmp rax,rcx
    jbe fail
    or rcx,rax
    mov rdx,[rdi+80]
    cmp rdx,rax
    jbe fail
    or rcx,rdx
    or rcx,[rdi+88]
    or rcx,[rdi+96]
    test ecx,63
    jnz fail
    mov eax,[rdi+16]
    test eax,eax
    jz fail
    mul qword [rdi+88]
    test rdx,rdx
    jnz fail
    add rax,[rdi+80]
    jc fail
    cmp rax,[rdi+96]
    ja fail
    mov eax,[rdi+8]
    shl rax,2
    add rax,[rdi+96]
    jc fail
    cmp rax,rsi
    ja fail
    ret

%include "crc32.inc"

%include "discovery.inc"
%include "runtime.inc"
%include "console.inc"
%include "mouse.inc"
%include "drivers/usb_xhci/xhci_kbd.inc"
%define GUEST 1
%include "hal/gpu_ops.inc"
%include "hal/net_ops.inc"
%ifdef QWEN35_ENGINE
%include "hal/llm_ops.inc"
%include "os/theme.inc"
%endif
%include "drivers/net_e1000/e1000.inc"
%include "drivers/net_rtl8168h/rtl8168h.inc"
%include "net/eth_arp.inc"
%include "net/ipv4_icmp.inc"
%include "net/udp_dhcp.inc"
%include "net/tcp.inc"
%define HTTP_HAS_FB 1
%include "net/http_openai.inc"
%include "drivers/nvidia_ga10x/r610_rpc.asm"
%include "drivers/nvidia_ga10x/radix3.asm"
%include "drivers/nvidia_ga10x/vbios_fwsec.asm"
%include "drivers/nvidia_ga10x/gmmu_v2.asm"
%ifdef GPU_TARGET_POLARIS
%include "drivers/amd_polaris10/polaris_m2.inc"
%else
%include "drivers/nvidia_ga10x/ga10x_probe.inc"
%include "drivers/nvidia_ga10x/ga10x_m1.inc"
%include "drivers/nvidia_ga10x/ga10x_m2.inc"
%ifdef QWEN35_ENGINE
%include "ui/tui_hud.inc"
%include "os/chat_families.inc"
%include "os/tiny_c.inc"
%include "os/app_fs.inc"
%include "os/wm_split.inc"
%include "os/agent_harness.inc"
%include "drivers/nvidia_ga10x/ga10x_qwen35.inc"
%else
%include "drivers/nvidia_ga10x/ga10x_m3.inc"
%endif
%endif
%include "tests/shared.inc"
align 4096, db 0
reloc_page:
    dd data_page,12
    dw 0xa000,0
align 4096, db 0
data_page:
    dq PREFERRED_BASE+entry
align 8,db 0
manifest:
%ifndef GPU_TARGET_POLARIS
%include "build/manifest.inc"
%endif
%include "data.inc"
%ifndef GPU_TARGET_POLARIS
%include "build/ga102_blobs.inc"
%endif
align 512, db 0
data_end:
absolute data_end
%imacro reserve_align 1
    resb (-($-image)) & (%1-1)
%endmacro
reserve_align 4096
%include "state.inc"
reserve_align 4096
virtual_end:
