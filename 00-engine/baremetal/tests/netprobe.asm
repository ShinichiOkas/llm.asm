; netprobe: UEFI network path probe (bare-metal M0a), run as a UEFI application.
;
; P1  lists every PCI network controller (class 0x02) with its location, ids,
;     command register, BAR0 and the drivers that hold its PCI I/O by driver,
;     then counts SNP, NII 3.1 and NII handles.
; P2  ConnectController(recursive) on each network controller, with firmware
;     drivers only, then counts again and tests every SNP (P4).
; P3  loads \EFI\NET\IPXE.EFI (an iPXE EFI driver) from the boot volume, starts
;     it, disconnects every driver from each network controller and connects
;     iPXE to it alone, counts again and tests every SNP (P4).
; P4  per SNP: maps it to its PCI device, Start, Initialize, waits up to 25 s
;     for media, sends ARP probes (sender 0.0.0.0) for two LAN addresses and
;     listens 6 s, then Shutdown and Stop. An ARP reply proves TX and RX.
;
; Guarantees, by construction:
; - No PCI configuration writes and no MMIO writes. Config space is read only
;   through PciIo->Pci.Read. No port I/O instructions.
; - No storage access beyond firmware LoadImage of IPXE.EFI from the boot media.
; - No GPU access: only class 0x02 controllers are touched.
; - Stays in boot services. Every phase re-arms the firmware watchdog
;   (WATCHDOG_S, code 0x4e5000nn, nn = phase), so a hung firmware call resets
;   the machine. The end screen holds HOLD_S s or until a key, then
;   ResetSystem(EfiResetCold).
;
; Build: make netprobe (from 00-engine/baremetal).

%include "efi_header.inc"

%define ST_FW_VENDOR 24
%define ST_FW_REVISION 32
%define ST_CON_IN 48
%define ST_CON_OUT 64
%define ST_RUNTIME_SERVICES 88
%define ST_BOOT_SERVICES 96
%define RT_RESET_SYSTEM 104
%define BS_FREE_POOL 72
%define BS_CREATE_EVENT 80
%define BS_SET_TIMER 88
%define BS_WAIT_FOR_EVENT 96
%define BS_CLOSE_EVENT 112
%define BS_HANDLE_PROTOCOL 152
%define BS_LOCATE_DEVICE_PATH 184
%define BS_LOAD_IMAGE 200
%define BS_START_IMAGE 208
%define BS_STALL 248
%define BS_SET_WATCHDOG_TIMER 256
%define BS_CONNECT_CONTROLLER 264
%define BS_DISCONNECT_CONTROLLER 272
%define BS_OPEN_PROTOCOL_INFORMATION 296
%define BS_LOCATE_HANDLE_BUFFER 312
%define CON_IN_READ_KEY 8
%define CON_IN_WAIT_FOR_KEY 16
%define CON_OUT_OUTPUT_STRING 8
%define CON_OUT_CLEAR_SCREEN 48
%define PCI_IO_MEM_READ 16
%define PCI_IO_PCI_READ 48
%define PCI_IO_GET_LOCATION 112
%define PCI_IO_GET_BAR_ATTRIBUTES 128
%define LI_DEVICE_HANDLE 24
%define CN_GET_DRIVER_NAME 0
%define CN_SUPPORTED_LANGUAGES 16
%define SNP_START 8
%define SNP_STOP 16
%define SNP_INITIALIZE 24
%define SNP_SHUTDOWN 40
%define SNP_RECEIVE_FILTERS 48
%define SNP_GET_STATUS 88
%define SNP_TRANSMIT 96
%define SNP_RECEIVE 104
%define SNP_MODE 120
%define MODE_STATE 0
%define MODE_CURRENT_ADDRESS 552
%define MODE_MEDIA_PRESENT_SUPPORTED 651
%define MODE_MEDIA_PRESENT 652
%define OPEN_BY_DRIVER 0x10
%define WIDTH_UINT32 2
%define BY_PROTOCOL 2
%define EVT_TIMER 0x80000000
%define TIMER_RELATIVE 2
%define RESET_COLD 0
%define EFI_NOT_READY 0x8000000000000006
%define WIDE_CHARS 160
%define MAX_NICS 4
%define NIC_SIZE 64
%define NIC_HANDLE 0
%define NIC_PCI_IO 8
%define NIC_ID 16
%define NIC_BDF 20
%define NIC_IPXE_OWNED 24
%define NIC_RES 32                      ; per phase (fw, ipxe), 8 bytes: snps, replies, link ms + 1
%define NIC_MAC 48
%define RX_CAP 1600
%define DP_BUF_CAP 1024
%ifndef WATCHDOG_S
%define WATCHDOG_S 180
%endif
%ifndef HOLD_S
%define HOLD_S 120
%endif
; ARP probe targets, network byte order as little-endian dwords.
%ifndef ARP_T0
%define ARP_T0 0x0202000a                ; 10.0.2.2 (QEMU slirp gateway; override with -DARP_T0=...)
%endif
%ifndef ARP_T1
%define ARP_T1 0x0302000a                ; 10.0.2.3 (QEMU slirp DNS; override with -DARP_T1=...)
%endif

; rax = firmware function; arguments in rdi, rsi, rdx, rcx, r8, r9, r10, r11.
efi_call:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,64
    mov [rsp+32],r8
    mov [rsp+40],r9
    mov [rsp+48],r10
    mov [rsp+56],r11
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
%macro snp_call 1
    mov rdi,[snp]
    mov rax,[rdi+%1]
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
    mov rax,[sys_table]
    mov rdi,[rax+ST_FW_VENDOR]
    call puts_wide
    say k_rev
    mov rax,[sys_table]
    mov eax,[rax+ST_FW_REVISION]
    mov ecx,8
    call print_hex
    say k_nl
    lea rax,[entry]
    cmp [data_page],rax
    je .relocated
    say k_reloc
    jmp .hold
.relocated:
    mov edi,1
    call watchdog
    say k_p1
    call find_nics
    call nic_drivers
    call count_protocols

    mov edi,2
    call watchdog
    say k_p2
    xor ebx,ebx
.p2_nic:
    cmp ebx,[nic_count]
    jae .p2_done
    mov r12d,ebx
    shl r12d,6
    lea rax,[nics]
    add r12,rax
    say k_connect
    call print_nic_bdf
    say k_space
    mov rdi,[r12+NIC_HANDLE]
    xor esi,esi
    xor edx,edx
    mov ecx,1
    boot_call BS_CONNECT_CONTROLLER
    call print_status_nl
    inc ebx
    jmp .p2_nic
.p2_done:
    call nic_drivers
    call count_protocols
    mov byte [phase_ipxe],0
    mov edi,3
    call watchdog
    call test_all_snp

    mov edi,4
    call watchdog
    say k_p3
    call load_ipxe
    test eax,eax
    jz .verdict
    xor ebx,ebx
.p3_nic:
    cmp ebx,[nic_count]
    jae .p3_done
    mov r12d,ebx
    shl r12d,6
    lea rax,[nics]
    add r12,rax
    say k_disconnect
    call print_nic_bdf
    say k_space
    mov rdi,[r12+NIC_HANDLE]
    xor esi,esi
    xor edx,edx
    boot_call BS_DISCONNECT_CONTROLLER
    call print_status_nl
    say k_connect_ipxe
    call print_nic_bdf
    say k_space
    mov rdi,[r12+NIC_HANDLE]
    lea rsi,[ipxe_list]
    xor edx,edx
    xor ecx,ecx
    boot_call BS_CONNECT_CONTROLLER
    call print_status_nl
    inc ebx
    jmp .p3_nic
.p3_done:
    call nic_drivers
    call count_protocols
    mov byte [phase_ipxe],1
    mov edi,5
    call watchdog
    call test_all_snp

.verdict:
    call print_summary
    say k_verdict
    mov eax,[fw_snp_max]
    call print_dec
    say k_v_fw_ok
    mov eax,[fw_ok_id]
    call print_id_or_none
    say k_v_ipxe_snp
    mov eax,[ipxe_snp_max]
    call print_dec
    say k_v_ipxe_ok
    mov eax,[ipxe_ok_id]
    call print_id_or_none
    say k_nl
.hold:
    mov edi,6
    call watchdog
    call wait_key
    say k_reset
    mov edi,1000000
    boot_call BS_STALL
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

; watchdog(edi = phase): firmware watchdog WATCHDOG_S s, code 0x4e500000 + phase.
watchdog:
    mov esi,edi
    or esi,0x4e500000
    mov edi,WATCHDOG_S
    xor edx,edx
    xor ecx,ecx
    boot_call BS_SET_WATCHDOG_TIMER
    ret

; find_nics: record up to MAX_NICS class 0x02 PCI I/O handles in nics[], printing each.
find_nics:
    push rbx
    push r12
    mov edi,BY_PROTOCOL
    lea rsi,[pci_io_guid]
    xor edx,edx
    lea rcx,[handle_count]
    lea r8,[handles]
    boot_call BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    jns .located
    say k_no_pci
    call print_status_nl
    jmp .ret
.located:
    say k_pci_handles
    mov rax,[handle_count]
    call print_dec
    say k_nl
    xor ebx,ebx
.handle:
    cmp rbx,[handle_count]
    jae .free
    mov rax,[handles]
    mov rdi,[rax+rbx*8]
    mov [cur_handle],rdi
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
    cmp byte [cfg_class+3],2
    jne .next
    cmp dword [nic_count],MAX_NICS
    jae .next
    mov r12d,[nic_count]
    shl r12d,6
    lea rax,[nics]
    add r12,rax
    mov rax,[cur_handle]
    mov [r12+NIC_HANDLE],rax
    mov rax,[pci_io]
    mov [r12+NIC_PCI_IO],rax
    mov eax,[cfg_id]
    mov [r12+NIC_ID],eax
    call pci_bdf
    mov [r12+NIC_BDF],eax
    inc dword [nic_count]
    call show_nic
.next:
    inc rbx
    jmp .handle
.free:
    mov rdi,[handles]
    boot_call BS_FREE_POOL
    cmp dword [nic_count],0
    jne .ret
    say k_no_nic
.ret:
    pop r12
    pop rbx
    ret

; cfg_read: read one config dword of [pci_io] at offset edx into [r8].
cfg_read:
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov ecx,1
    mov rax,[rdi+PCI_IO_PCI_READ]
    call efi_call
    test rax,rax
    ret

; pci_bdf: eax = bus<<16 | dev<<8 | fn of [pci_io], or -1.
pci_bdf:
    mov rdi,[pci_io]
    lea rsi,[location]
    lea rdx,[location+8]
    lea rcx,[location+16]
    lea r8,[location+24]
    mov rax,[rdi+PCI_IO_GET_LOCATION]
    call efi_call
    test rax,rax
    js .none
    mov eax,[location+8]
    shl eax,8
    or eax,[location+16]
    shl eax,8
    or eax,[location+24]
    ret
.none:
    mov eax,-1
    ret

; print_bdf(eax = bdf): "BB:DD.F".
print_bdf:
    push rbx
    mov ebx,eax
    cmp eax,-1
    jne .ok
    say k_unknown_bdf
    pop rbx
    ret
.ok:
    shr eax,16
    mov ecx,2
    call print_hex
    say k_colon
    mov eax,ebx
    shr eax,8
    mov ecx,2
    call print_hex
    say k_dot
    mov eax,ebx
    mov ecx,1
    call print_hex
    pop rbx
    ret

; print_id(eax = device<<16 | vendor): "VVVV:DDDD".
print_id:
    push rbx
    mov ebx,eax
    mov ecx,4
    call print_hex
    say k_colon
    mov eax,ebx
    shr eax,16
    mov ecx,4
    call print_hex
    pop rbx
    ret

print_id_or_none:
    test eax,eax
    jnz print_id
    say k_none
    ret

; print_nic_bdf: r12 = nic entry.
print_nic_bdf:
    mov eax,[r12+NIC_BDF]
    call print_bdf
    say k_space
    mov eax,[r12+NIC_ID]
    call print_id
    ret

; show_nic: r12 = nic entry, [pci_io] current. Prints ids, command, BAR0 and,
; for the I225, the STATUS and RAL0/RAH0 registers (PciIo->Mem.Read only).
show_nic:
    say k_nic
    call print_nic_bdf
    mov dword [cfg_cmd],0
    mov edx,4
    lea r8,[cfg_cmd]
    call cfg_read
    say k_cmd
    movzx eax,word [cfg_cmd]
    mov ecx,4
    call print_hex
    say k_nl
    mov qword [bar_desc],0
    mov rdi,[pci_io]
    xor esi,esi
    xor edx,edx
    lea rcx,[bar_desc]
    mov rax,[rdi+PCI_IO_GET_BAR_ATTRIBUTES]
    call efi_call
    test rax,rax
    js .no_bar
    mov rsi,[bar_desc]
    test rsi,rsi
    jz .no_bar
    cmp byte [rsi],0x8a                 ; ACPI QWORD address space descriptor
    jne .free_bar
    say k_bar0
    mov rsi,[bar_desc]
    mov rax,[rsi+14]
    mov ecx,12
    call print_hex
    say k_len
    mov rsi,[bar_desc]
    mov rax,[rsi+38]
    mov ecx,8
    call print_hex
    say k_nl
.free_bar:
    mov rdi,[bar_desc]
    boot_call BS_FREE_POOL
.no_bar:
    cmp dword [r12+NIC_ID],0x15f38086
    jne .ret
    test byte [cfg_cmd],2               ; memory decode
    jz .ret
    say k_i225
    mov esi,0x0008                      ; STATUS
    call bar0_read
    say k_i225_ral
    mov esi,0x5404                      ; RAH0
    call bar0_read
    mov esi,0x5400                      ; RAL0
    call bar0_read
    say k_nl
.ret:
    ret

; bar0_read(esi = offset): print one BAR0 dword of [pci_io] as 8 hex digits.
bar0_read:
    push rbx
    mov rdi,[pci_io]
    mov ecx,esi
    mov esi,WIDTH_UINT32
    xor edx,edx
    mov r8d,1
    lea r9,[mmio_value]
    mov dword [mmio_value],0
    mov rax,[rdi+PCI_IO_MEM_READ]
    call efi_call
    test rax,rax
    js .fail
    mov eax,[mmio_value]
    mov ecx,8
    call print_hex
    say k_space
    pop rbx
    ret
.fail:
    say k_read_fail
    pop rbx
    ret

; nic_drivers: for each NIC, name every agent that opened its PCI I/O by driver.
nic_drivers:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor ebx,ebx
.nic:
    cmp ebx,[nic_count]
    jae .ret
    mov r12d,ebx
    shl r12d,6
    lea rax,[nics]
    add r12,rax
    say k_drivers
    call print_nic_bdf
    say k_colon
    mov byte [r12+NIC_IPXE_OWNED],0
    mov rdi,[r12+NIC_HANDLE]
    lea rsi,[pci_io_guid]
    lea rdx,[open_info]
    lea rcx,[open_count]
    boot_call BS_OPEN_PROTOCOL_INFORMATION
    test rax,rax
    js .fail
    xor r13d,r13d
    xor r14d,r14d
.entry:
    cmp r13,[open_count]
    jae .done_entries
    mov rax,[open_info]
    imul rcx,r13,24
    lea r15,[rax+rcx]
    test dword [r15+16],OPEN_BY_DRIVER
    jz .next_entry
    mov rax,[ipxe_list]
    test rax,rax
    jz .not_ipxe_owner
    cmp [r15],rax
    jne .not_ipxe_owner
    mov byte [r12+NIC_IPXE_OWNED],1
.not_ipxe_owner:
    say k_space
    mov rdi,[r15]
    call print_driver_name
    inc r14d
.next_entry:
    inc r13
    jmp .entry
.done_entries:
    mov rdi,[open_info]
    boot_call BS_FREE_POOL
    test r14d,r14d
    jnz .nl
    say k_none_space
.nl:
    say k_nl
    inc ebx
    jmp .nic
.fail:
    call print_status_nl
    inc ebx
    jmp .nic
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; print_driver_name(rdi = driver binding handle): ComponentName2, then
; ComponentName, in the first supported language; else the handle value.
print_driver_name:
    push rbx
    push r12
    mov rbx,rdi
    lea r12,[cn2_guid]
    call .try
    test eax,eax
    jnz .ret
    lea r12,[cn_guid]
    call .try
    test eax,eax
    jnz .ret
    say k_handle
    mov rax,rbx
    mov ecx,8
    call print_hex
.ret:
    pop r12
    pop rbx
    ret
.try:
    mov rdi,rbx
    mov rsi,r12
    lea rdx,[cn_proto]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .no
    mov rsi,[cn_proto]
    mov rsi,[rsi+CN_SUPPORTED_LANGUAGES]
    test rsi,rsi
    jz .no
    lea rdi,[lang]
    mov ecx,15
.copy:
    mov al,[rsi]
    test al,al
    jz .term
    cmp al,';'
    je .term
    mov [rdi],al
    inc rsi
    inc rdi
    dec ecx
    jnz .copy
.term:
    mov byte [rdi],0
    mov rdi,[cn_proto]
    lea rsi,[lang]
    lea rdx,[name_ptr]
    mov rax,[rdi+CN_GET_DRIVER_NAME]
    call efi_call
    test rax,rax
    js .no
    mov rdi,[name_ptr]
    call puts_wide
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; count_protocols: print SNP, NII 3.1 and NII handle counts; keep the SNP count.
count_protocols:
    say k_count_snp
    lea rsi,[snp_guid]
    call count_handles
    mov [snp_count],eax
    call print_dec
    say k_count_nii31
    lea rsi,[nii31_guid]
    call count_handles
    call print_dec
    say k_count_nii
    lea rsi,[nii_guid]
    call count_handles
    call print_dec
    say k_nl
    ret

; count_handles(rsi = guid) -> eax = number of handles with it (0 on error).
count_handles:
    mov edi,BY_PROTOCOL
    xor edx,edx
    lea rcx,[count_tmp]
    lea r8,[count_buf]
    boot_call BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    js .zero
    mov rdi,[count_buf]
    boot_call BS_FREE_POOL
    mov eax,[count_tmp]
    ret
.zero:
    xor eax,eax
    ret

; load_ipxe -> eax = 1 when IPXE.EFI loaded and started (ipxe_list set).
load_ipxe:
    push rbx
    mov rdi,[image_handle]
    lea rsi,[loaded_image_guid]
    lea rdx,[loaded_image]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .fail_li
    mov rax,[loaded_image]
    mov rdi,[rax+LI_DEVICE_HANDLE]
    lea rsi,[device_path_guid]
    lea rdx,[dp_ptr]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .fail_li
    ; Copy the boot volume path without its end node, append the file node.
    mov rsi,[dp_ptr]
    lea rdi,[dp_buf]
    lea rbx,[dp_buf+DP_BUF_CAP-64]
.node:
    cmp byte [rsi],0x7f
    je .append
    movzx ecx,word [rsi+2]
    cmp ecx,4
    jb .fail_li
    lea rax,[rdi+rcx]
    cmp rax,rbx
    ja .fail_li
    rep movsb
    jmp .node
.append:
    lea rsi,[ipxe_file_node]
    mov ecx,IPXE_FILE_NODE_LEN
    rep movsb
    say k_load
    xor edi,edi
    mov rsi,[image_handle]
    lea rdx,[dp_buf]
    xor ecx,ecx
    xor r8d,r8d
    lea r9,[ipxe_list]
    boot_call BS_LOAD_IMAGE
    call print_status_nl
    test rax,rax
    js .fail
    say k_start
    mov rdi,[ipxe_list]
    xor esi,esi
    xor edx,edx
    boot_call BS_START_IMAGE
    call print_status_nl
    test rax,rax
    js .fail
    mov eax,1
    pop rbx
    ret
.fail_li:
    say k_no_volume
.fail:
    xor eax,eax
    pop rbx
    ret

; test_all_snp: run snp_test on every SNP handle; track the results per phase.
test_all_snp:
    push rbx
    mov edi,BY_PROTOCOL
    lea rsi,[snp_guid]
    xor edx,edx
    lea rcx,[snp_handle_count]
    lea r8,[snp_handles]
    boot_call BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    js .ret
    cmp byte [phase_ipxe],0
    jne .ipxe_zero
    mov eax,[snp_handle_count]
    mov [fw_snp_max],eax
    jmp .loop_start
.ipxe_zero:
    mov dword [ipxe_snp_max],0
.loop_start:
    xor ebx,ebx
.h:
    cmp rbx,[snp_handle_count]
    jae .free
    mov edi,3
    cmp byte [phase_ipxe],0
    je .wd
    mov edi,5
.wd:
    call watchdog
    mov rax,[snp_handles]
    mov rdi,[rax+rbx*8]
    call snp_test
    inc rbx
    jmp .h
.free:
    mov rdi,[snp_handles]
    boot_call BS_FREE_POOL
.ret:
    pop rbx
    ret

; snp_test(rdi = SNP handle).
snp_test:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov qword [cur_handle],0
    mov dword [snp_pci_id],0
    mov dword [snp_bdf],-1
    mov rdi,rbx
    lea rsi,[snp_guid]
    lea rdx,[snp]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .ret
    ; Nearest PCI I/O on the SNP device path names the controller.
    mov rdi,rbx
    lea rsi,[device_path_guid]
    lea rdx,[dp_ptr]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .report
    lea rdi,[pci_io_guid]
    lea rsi,[dp_ptr]
    lea rdx,[cur_handle]
    boot_call BS_LOCATE_DEVICE_PATH
    test rax,rax
    js .report
    mov rdi,[cur_handle]
    lea rsi,[pci_io_guid]
    lea rdx,[pci_io]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .report
    xor edx,edx
    lea r8,[cfg_id]
    call cfg_read
    js .report
    mov eax,[cfg_id]
    mov [snp_pci_id],eax
    call pci_bdf
    mov [snp_bdf],eax
.report:
    call nic_slot
    cmp byte [phase_ipxe],0
    je .do_report
    mov rax,[cur_nic]
    test rax,rax
    jz .ret
    cmp byte [rax+NIC_IPXE_OWNED],0
    je .ret
    inc dword [ipxe_snp_max]
.do_report:
    say k_snp
    mov eax,[snp_bdf]
    call print_bdf
    say k_space
    mov eax,[snp_pci_id]
    call print_id
    mov r12,[snp]
    mov r12,[r12+SNP_MODE]
    mov rax,[cur_res]
    test rax,rax
    jz .no_slot
    inc byte [rax]
    mov rcx,[cur_nic]
    mov eax,[r12+MODE_CURRENT_ADDRESS]
    mov [rcx+NIC_MAC],eax
    mov ax,[r12+MODE_CURRENT_ADDRESS+4]
    mov [rcx+NIC_MAC+4],ax
.no_slot:
    say k_state
    mov eax,[r12+MODE_STATE]
    call print_dec
    say k_mac
    lea rsi,[r12+MODE_CURRENT_ADDRESS]
    call print_mac
    say k_mps
    movzx eax,byte [r12+MODE_MEDIA_PRESENT_SUPPORTED]
    call print_dec
    say k_nl
    cmp dword [r12+MODE_STATE],0
    jne .started
    say k_snp_start
    snp_call SNP_START
    call print_status_nl
.started:
    cmp dword [r12+MODE_STATE],1
    jne .initialized
    say k_snp_init
    xor esi,esi
    xor edx,edx
    snp_call SNP_INITIALIZE
    call print_status_nl
.initialized:
    cmp dword [r12+MODE_STATE],2
    jne .stop
    mov esi,5                           ; unicast | broadcast
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    snp_call SNP_RECEIVE_FILTERS
    say k_filters
    call print_status_nl
    lea rdi,[r12+MODE_CURRENT_ADDRESS]
    call build_arp
    mov qword [outstanding],0
    ; Wait up to 10 s for media.
    xor r13d,r13d
.media:
    call snp_poll_status
    cmp byte [r12+MODE_MEDIA_PRESENT_SUPPORTED],0
    je .media_unknown
    cmp byte [r12+MODE_MEDIA_PRESENT],0
    jne .media_up
    cmp r13d,2500
    jae .no_media
    mov edi,10000
    boot_call BS_STALL
    inc r13d
    jmp .media
.no_media:
    say k_no_media
    jmp .shutdown
.media_unknown:
    say k_media_unknown
    jmp .arp
.media_up:
    mov rcx,[cur_res]
    test rcx,rcx
    jz .media_print
    imul eax,r13d,10
    inc eax
    mov [rcx+4],eax
.media_print:
    say k_media_up
    imul eax,r13d,10
    call print_dec
    say k_ms
.arp:
    call arp_listen
.shutdown:
    say k_shutdown
    snp_call SNP_SHUTDOWN
    call print_status_nl
.stop:
    say k_stop
    snp_call SNP_STOP
    call print_status_nl
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; nic_slot: [cur_nic] and [cur_res] (this phase's result) for the NIC whose
; BDF is [snp_bdf], else 0.
nic_slot:
    xor eax,eax
    mov [cur_nic],rax
    mov [cur_res],rax
    mov rdx,[cur_handle]
    test rdx,rdx
    jz .ret
    lea rcx,[nics]
    mov r8d,[nic_count]
.l:
    test r8d,r8d
    jz .ret
    cmp [rcx+NIC_HANDLE],rdx
    je .hit
    add rcx,NIC_SIZE
    dec r8d
    jmp .l
.hit:
    mov [cur_nic],rcx
    movzx eax,byte [phase_ipxe]
    lea rax,[rcx+NIC_RES+rax*8]
    mov [cur_res],rax
.ret:
    ret

; print_summary: one line per NIC with both phases' results.
print_summary:
    push rbx
    push r12
    say k_summary
    xor ebx,ebx
.n:
    cmp ebx,[nic_count]
    jae .ret
    mov r12d,ebx
    shl r12d,6
    lea rax,[nics]
    add r12,rax
    say k_indent
    call print_nic_bdf
    say k_mac
    lea rsi,[r12+NIC_MAC]
    call print_mac
    say k_s_fw
    lea rsi,[r12+NIC_RES]
    call print_res
    say k_s_ipxe
    lea rsi,[r12+NIC_RES+8]
    call print_res
    say k_nl
    inc ebx
    jmp .n
.ret:
    pop r12
    pop rbx
    ret

; print_res(rsi = phase result): "snp N link Nms arp N", "link -" without link.
print_res:
    push r13
    mov r13,rsi
    say k_s_snp
    movzx eax,byte [r13]
    call print_dec
    say k_s_link
    mov eax,[r13+4]
    test eax,eax
    jz .nolink
    dec eax
    call print_dec
    say k_s_ms
    jmp .arp
.nolink:
    say k_dash
.arp:
    say k_s_arp
    movzx eax,byte [r13+1]
    call print_dec
    pop r13
    ret

; snp_poll_status: GetStatus once, counting a recycled TX buffer.
snp_poll_status:
    lea rsi,[irq_status]
    lea rdx,[tx_done]
    mov qword [tx_done],0
    snp_call SNP_GET_STATUS
    cmp qword [tx_done],0
    je .ret
    cmp qword [outstanding],0
    je .ret
    dec qword [outstanding]
.ret:
    ret

; build_arp(rdi = our MAC): two ARP probes (sender 0.0.0.0) for ARP_T0/ARP_T1.
build_arp:
    push rbx
    mov rbx,rdi
    lea rdi,[arp_frames]
    mov ecx,128
    xor eax,eax
    rep stosb
    xor ecx,ecx
.frame:
    imul rdx,rcx,64
    lea rdi,[arp_frames]
    add rdi,rdx
    mov dword [rdi],-1
    mov word [rdi+4],-1
    mov eax,[rbx]
    mov [rdi+6],eax
    mov ax,[rbx+4]
    mov [rdi+10],ax
    mov dword [rdi+12],0x01000608       ; type 0806, htype 0001
    mov dword [rdi+16],0x04060008       ; ptype 0800, hlen 6, plen 4
    mov word [rdi+20],0x0100            ; request
    mov eax,[rbx]
    mov [rdi+22],eax
    mov ax,[rbx+4]
    mov [rdi+26],ax
    mov eax,ARP_T0
    test ecx,ecx
    jz .t
    mov eax,ARP_T1
.t:
    mov [rdi+38],eax
    inc ecx
    cmp ecx,2
    jb .frame
    mov dword [reply_count],0
    pop rbx
    ret

; arp_listen: send both probes at 0, 2 and 4 s; receive for 6 s.
arp_listen:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov qword [rx_frames],0
    mov qword [rx_bcast],0
    ; Calibrate TSC ticks/ms over a 20 ms UEFI Stall so the 6 s deadline and
    ; 0/2/4 s probe schedule advance on wall time even under continuous RX traffic.
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r12,rax                         ; t0_cal
    mov edi,20000
    boot_call BS_STALL
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r12
    xor edx,edx
    mov ecx,20
    div rcx
    cmp rax,100000
    jae .cal_ok
    mov eax,2000000                     ; 2 GHz conservative fallback if TSC flat
.cal_ok:
    mov r15,rax                         ; tsc_per_ms
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r12,rax                         ; wall-clock t0
    xor r13d,r13d                       ; elapsed ms (wall-clock, plus fallback)
    xor r14d,r14d                       ; next send time
.loop:
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r12
    xor edx,edx
    div r15
    cmp rax,r13
    cmova r13,rax                       ; monotonic wall-clock ms on both RX paths
    cmp r13,6000
    jae .done
    cmp r13,r14
    jb .rx
    cmp r14,4000
    ja .rx
    call send_probes
    add r14,2000
.rx:
    call snp_poll_status
    mov qword [rx_len],RX_CAP
    xor esi,esi
    lea rdx,[rx_len]
    lea rcx,[rx_buf]
    xor r8d,r8d
    xor r9d,r9d
    xor r10d,r10d
    snp_call SNP_RECEIVE
    test rax,rax
    jz .frame
    mov edi,1000
    boot_call BS_STALL
    inc r13
    jmp .loop
.frame:
    inc qword [rx_frames]
    cmp dword [rx_buf],-1
    jne .arp
    inc qword [rx_bcast]
.arp:
    cmp qword [tx_frames],0
    je .loop
    cmp qword [rx_len],42
    jb .loop
    cmp word [rx_buf+12],0x0608         ; EtherType ARP
    jne .loop
    cmp word [rx_buf+14],0x0100         ; htype = Ethernet (1)
    jne .loop
    cmp word [rx_buf+16],0x0008         ; ptype = IPv4 (0x0800)
    jne .loop
    cmp word [rx_buf+18],0x0406         ; hlen = 6, plen = 4
    jne .loop
    cmp word [rx_buf+20],0x0200         ; oper = ARP Reply (2)
    jne .loop
    cmp dword [rx_buf+38],0             ; TPA must match our probe SPA (0.0.0.0)
    jne .loop
    mov eax,[rx_buf+28]                 ; SPA must match one of our probe targets
    cmp eax,ARP_T0
    je .arp_mac
    cmp eax,ARP_T1
    jne .loop
.arp_mac:
    mov rsi,[snp]
    mov rsi,[rsi+SNP_MODE]
    mov eax,[rsi+MODE_CURRENT_ADDRESS]
    cmp eax,[rx_buf+32]
    jne .loop
    mov ax,[rsi+MODE_CURRENT_ADDRESS+4]
    cmp ax,[rx_buf+36]
    jne .loop
    call note_reply
    jmp .loop
.done:
    say k_rx
    mov rax,[rx_frames]
    call print_dec
    say k_bcast
    mov rax,[rx_bcast]
    call print_dec
    say k_replies
    mov eax,[reply_count]
    call print_dec
    say k_nl
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

send_probes:
    push rbx
    xor ebx,ebx
.p:
    cmp qword [outstanding],2
    jae .skip
    xor esi,esi
    mov edx,60
    imul rcx,rbx,64
    lea rax,[arp_frames]
    add rcx,rax
    xor r8d,r8d
    xor r9d,r9d
    xor r10d,r10d
    snp_call SNP_TRANSMIT
    test rax,rax
    jnz .err
    inc qword [outstanding]
    inc qword [tx_frames]
    jmp .skip
.err:
    say k_tx_err
    call print_status_nl
.skip:
    inc ebx
    cmp ebx,2
    jb .p
    pop rbx
    ret

; note_reply: print a new ARP reply sender once and record the phase result.
note_reply:
    mov eax,[rx_buf+28]
    mov ecx,[reply_count]
    lea rdx,[reply_ips]
.seen:
    test ecx,ecx
    jz .new
    cmp [rdx],eax
    je .ret
    add rdx,4
    dec ecx
    jmp .seen
.new:
    cmp dword [reply_count],4
    jae .ret
    mov [rdx],eax
    inc dword [reply_count]
    mov rcx,[cur_res]
    test rcx,rcx
    jz .print
    inc byte [rcx+1]
.print:
    say k_reply
    mov esi,[rx_buf+28]
    call print_ip
    say k_is_at
    lea rsi,[rx_buf+22]
    call print_mac
    say k_nl
    mov eax,[snp_pci_id]
    lea rcx,[fw_ok_id]
    cmp byte [phase_ipxe],0
    je .rec
    lea rcx,[ipxe_ok_id]
.rec:
    mov [rcx],eax
.ret:
    ret

; print_mac(rsi = 6 bytes).
print_mac:
    push rbx
    push r12
    mov r12,rsi
    xor ebx,ebx
.b:
    test ebx,ebx
    jz .h
    say k_colon
.h:
    movzx eax,byte [r12+rbx]
    mov ecx,2
    call print_hex
    inc ebx
    cmp ebx,6
    jb .b
    pop r12
    pop rbx
    ret

; print_ip(esi = address in network byte order).
print_ip:
    push rbx
    push r12
    mov r12d,esi
    xor ebx,ebx
.b:
    test ebx,ebx
    jz .d
    say k_dot
.d:
    mov eax,r12d
    shr r12d,8
    movzx eax,al
    call print_dec
    inc ebx
    cmp ebx,4
    jb .b
    pop r12
    pop rbx
    ret

; print_status_nl(rax = EFI status): "ok" or "E<n>", then a newline. Keeps rax.
print_status_nl:
    push rax
    test rax,rax
    jnz .err
    say k_ok
    jmp .nl
.err:
    push rax
    say k_e
    pop rax
    btr rax,63
    call print_dec
.nl:
    say k_nl
    pop rax
    test rax,rax
    ret

wait_key:
    push rbx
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
    mov edx,HOLD_S*10000000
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
.close:
    mov rdi,[events+8]
    boot_call BS_CLOSE_EVENT
    pop rbx
    ret
.close_and_stall:
    mov rdi,[events+8]
    boot_call BS_CLOSE_EVENT
.stall:
    mov edi,HOLD_S*1000000
    boot_call BS_STALL
    pop rbx
    ret

; puts_wide(rdi = CHAR16 string), straight to ConOut.
puts_wide:
    test rdi,rdi
    jz .ret
    mov rsi,rdi
    mov rdi,[con_out]
    mov rax,[rdi+CON_OUT_OUTPUT_STRING]
    jmp efi_call
.ret:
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
%macro guid 11
    dd %1
    dw %2,%3
    db %4,%5,%6,%7,%8,%9,%10,%11
%endmacro
pci_io_guid:        guid 0x4cf5b200,0x68b8,0x4ca5,0x9e,0xec,0xb2,0x3e,0x3f,0x50,0x02,0x9a
snp_guid:           guid 0xa19832b9,0xac25,0x11d3,0x9a,0x2d,0x00,0x90,0x27,0x3f,0xc1,0x4d
nii31_guid:         guid 0x1aced566,0x76ed,0x4218,0xbc,0x81,0x76,0x7f,0x1f,0x97,0x7a,0x89
nii_guid:           guid 0xe18541cd,0xf755,0x4f73,0x92,0x8d,0x64,0x3c,0x8a,0x79,0xb2,0x29
device_path_guid:   guid 0x09576e91,0x6d3f,0x11d2,0x8e,0x39,0x00,0xa0,0xc9,0x69,0x72,0x3b
loaded_image_guid:  guid 0x5b1b31a1,0x9562,0x11d2,0x8e,0x3f,0x00,0xa0,0xc9,0x69,0x72,0x3b
cn2_guid:           guid 0x6a7a5cff,0xe8d9,0x4f70,0xba,0xda,0x75,0xab,0x30,0x25,0xce,0x14
cn_guid:            guid 0x107a772c,0xd5e1,0x11d4,0x9a,0x46,0x00,0x90,0x27,0x3f,0xc1,0x4d
hex_digits: db '0123456789ABCDEF'
; MEDIA_FILEPATH_DP node for \EFI\NET\IPXE.EFI, then the end node.
ipxe_file_node:
    db 4,4
    dw ipxe_path_end-ipxe_file_node
    dw __utf16__('\EFI\NET\IPXE.EFI'),0
ipxe_path_end:
    db 0x7f,0xff,4,0
IPXE_FILE_NODE_LEN equ $-ipxe_file_node

k_banner: db 'netprobe: UEFI network path probe (llm.asm bare-metal M0a)',10
    db 'No PCI config writes, no MMIO writes, no GPU access. Firmware: ',0
k_rev: db ' rev ',0
k_reloc: db 'Image relocation mismatch; probe skipped.',10,0
k_p1: db 'P1 PCI network controllers',10,0
k_p2: db 'P2 firmware ConnectController(recursive)',10,0
k_p3: db 'P3 iPXE driver \EFI\NET\IPXE.EFI',10,0
k_no_pci: db 'LocateHandleBuffer(PCI I/O) ',0
k_pci_handles: db 'PCI I/O handles: ',0
k_no_nic: db 'no class 02 controller',10,0
k_nic: db 'NIC ',0
k_cmd: db ' cmd ',0
k_bar0: db '  BAR0 ',0
k_len: db ' len ',0
k_i225: db '  I225 STATUS ',0
k_i225_ral: db 'RAH0 RAL0 ',0
k_read_fail: db 'read-fail ',0
k_drivers: db 'drivers ',0
k_handle: db 'handle ',0
k_none_space: db ' none',0
k_none: db 'none',0
k_count_snp: db 'handles: SNP ',0
k_count_nii31: db ' NII31 ',0
k_count_nii: db ' NII ',0
k_connect: db 'connect ',0
k_connect_ipxe: db 'connect iPXE ',0
k_disconnect: db 'disconnect ',0
k_load: db 'LoadImage ',0
k_start: db 'StartImage ',0
k_no_volume: db 'boot volume path unavailable',10,0
k_snp: db 'SNP ',0
k_state: db ' state ',0
k_mac: db ' mac ',0
k_mps: db ' mps ',0
k_snp_start: db '  Start ',0
k_snp_init: db '  Initialize ',0
k_filters: db '  ReceiveFilters ',0
k_no_media: db '  no media in 25 s',10,0
k_media_unknown: db '  media state unsupported',10,0
k_media_up: db '  media up after ',0
k_ms: db ' ms',10,0
k_shutdown: db '  Shutdown ',0
k_stop: db '  Stop ',0
k_tx_err: db '  Transmit ',0
k_rx: db '  6 s: rx ',0
k_bcast: db ' bcast ',0
k_replies: db ' arp-replies ',0
k_reply: db '  ARP reply ',0
k_is_at: db ' is-at ',0
k_summary: db 'SUMMARY per NIC: fw = firmware drivers (P2), ipxe = iPXE driver (P3)',10,0
k_indent: db '  ',0
k_s_fw: db ' | fw ',0
k_s_ipxe: db ' | ipxe ',0
k_s_snp: db 'snp ',0
k_s_link: db ' link ',0
k_s_ms: db 'ms',0
k_dash: db '-',0
k_s_arp: db ' arp ',0
k_verdict: db 'VERDICT fw_snp=',0
k_v_fw_ok: db ' fw_rxtx=',0
k_v_ipxe_snp: db ' ipxe_snp=',0
k_v_ipxe_ok: db ' ipxe_rxtx=',0
k_unknown_bdf: db '??:??.?',0
k_wait: db 'Hold: any key or timeout resets.',10,0
k_reset: db 'ResetSystem(cold).',10,0
k_ok: db 'ok',0
k_e: db 'E',0
k_colon: db ':',0
k_dot: db '.',0
k_space: db ' ',0
k_nl: db 10,0
align 512, db 0
data_end:
absolute data_end
image_handle: resq 1
sys_table: resq 1
con_in: resq 1
con_out: resq 1
bs: resq 1
handle_count: resq 1
handles: resq 1
cur_handle: resq 1
cur_nic: resq 1
cur_res: resq 1
pci_io: resq 1
location: resq 4
bar_desc: resq 1
open_info: resq 1
open_count: resq 1
cn_proto: resq 1
name_ptr: resq 1
count_tmp: resq 1
count_buf: resq 1
loaded_image: resq 1
dp_ptr: resq 1
ipxe_list: resq 2
snp_handle_count: resq 1
snp_handles: resq 1
snp: resq 1
irq_status: resq 1
tx_done: resq 1
outstanding: resq 1
tx_frames: resq 1
rx_frames: resq 1
rx_bcast: resq 1
rx_len: resq 1
events: resq 2
event_index: resq 1
key: resq 1
nic_count: resd 1
snp_count: resd 1
snp_pci_id: resd 1
snp_bdf: resd 1
fw_snp_max: resd 1
ipxe_snp_max: resd 1
fw_ok_id: resd 1
ipxe_ok_id: resd 1
reply_count: resd 1
reply_ips: resd 4
cfg_id: resd 1
cfg_class: resd 1
cfg_cmd: resd 1
mmio_value: resd 1
phase_ipxe: resb 1
lang: resb 16
digits: resb 24
%imacro reserve_align 1
    resb (-($-image)) & (%1-1)
%endmacro
reserve_align 16
nics: resb MAX_NICS*NIC_SIZE
arp_frames: resb 128
rx_buf: resb RX_CAP
dp_buf: resb DP_BUF_CAP
wide: resw WIDE_CHARS
reserve_align 4096
virtual_end:
