; ============================================================================
; drivers/net_snp/snp.inc - hal/net_ops.inc over UEFI EFI_SIMPLE_NETWORK_PROTOCOL
;
; For an app that stays in UEFI boot services. A UEFI driver runs the NIC:
; the iPXE EFI driver at \EFI\NET\IPXE.EFI on the boot volume when present
; (tests/build_ipxe.sh: iPXE intel + aqc1xx), which net_init connects to every
; supported NIC alone and non-recursively, so no firmware network stack sits on
; its SNP; otherwise any SNP the firmware installed. net_pci_id_table orders
; the NICs; the first one with an SNP wins.
;
; Before net_init the app stores its image handle in [net_snp_image] and the
; boot services table in [net_snp_bs], and provides puts, nl and print_dec.
; Every entry point preserves all registers except rax.
; ============================================================================

%include "drivers/net_snp/pci_ids.inc"

%define NS_BS_FREE_POOL 72
%define NS_BS_HANDLE_PROTOCOL 152
%define NS_BS_LOCATE_DEVICE_PATH 184
%define NS_BS_LOAD_IMAGE 200
%define NS_BS_START_IMAGE 208
%define NS_BS_STALL 248
%define NS_BS_CONNECT_CONTROLLER 264
%define NS_BS_DISCONNECT_CONTROLLER 272
%define NS_BS_LOCATE_HANDLE_BUFFER 312
%define NS_BY_PROTOCOL 2
%define NS_LI_DEVICE_HANDLE 24
%define NS_PCI_IO_PCI_READ 48
%define NS_PCI_IO_GET_LOCATION 112
%define NS_SNP_START 8
%define NS_SNP_STOP 16
%define NS_SNP_INITIALIZE 24
%define NS_SNP_SHUTDOWN 40
%define NS_SNP_RECEIVE_FILTERS 48
%define NS_SNP_GET_STATUS 88
%define NS_SNP_TRANSMIT 96
%define NS_SNP_RECEIVE 104
%define NS_SNP_MODE 120
%define NS_MODE_STATE 0
%define NS_MODE_CURRENT_ADDRESS 552
%define NS_MODE_MEDIA_PRESENT_SUPPORTED 651
%define NS_MODE_MEDIA_PRESENT 652
%define NS_FILTER_UNICAST_BROADCAST 5
%define NS_MAX_SNP 16
%define NS_TX_SLOTS 32                  ; net_tx_bufs: 32 x 2048
%define NS_LINK_WAIT_10MS 2500          ; 25 s

; rax = firmware function; arguments in rdi, rsi, rdx, rcx, r8, r9, r10, r11.
net_snp_efi:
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
%macro ns_boot 1
    mov rax,[net_snp_bs]
    mov rax,[rax+%1]
    call net_snp_efi
%endmacro
%macro ns_snp 1
    mov rdi,[net_snp]
    mov rax,[rdi+%1]
    call net_snp_efi
%endmacro
%macro ns_save 0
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
    push r13
    push r14
%endmacro
%macro ns_restore 0
    pop r14
    pop r13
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
%endmacro

; ----------------------------------------------------------------------------
; net_init() -> eax = 1 SNP initialized / 0 no usable SNP
; ----------------------------------------------------------------------------
net_init:
    ns_save
    mov byte [net_snp_ready],0
    mov qword [net_rx_pkts],0
    mov qword [net_tx_pkts],0

    call net_snp_pick
    test rax,rax
    jnz .have_snp
    call net_snp_connect_fw
    call net_snp_pick
    test rax,rax
    jnz .have_snp
    call net_snp_load_ipxe
    call net_snp_pick
    test rax,rax
    jz .fail
.have_snp:
    mov [net_snp],rax
    mov r12,[rax+NS_SNP_MODE]
    mov [net_snp_mode],r12
    say k_ns_use
    mov rdi,[net_name_ptr]
    call puts
    say k_ns_at
    mov eax,[net_snp_bdf]
    call net_snp_print_bdf
    call nl
    cmp dword [r12+NS_MODE_STATE],0
    jne .started
    ns_snp NS_SNP_START
.started:
    cmp dword [r12+NS_MODE_STATE],1
    jne .initialized
    xor esi,esi
    xor edx,edx
    ns_snp NS_SNP_INITIALIZE
.initialized:
    cmp dword [r12+NS_MODE_STATE],2
    jne .fail_state
    mov esi,NS_FILTER_UNICAST_BROADCAST
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    ns_snp NS_SNP_RECEIVE_FILTERS
    mov eax,[r12+NS_MODE_CURRENT_ADDRESS]
    mov [net_mac],eax
    mov ax,[r12+NS_MODE_CURRENT_ADDRESS+4]
    mov [net_mac+4],ax
    lea rdi,[net_snp_busy]
    mov ecx,NS_TX_SLOTS
    xor eax,eax
    rep stosb
    mov dword [net_tx_cur],0
    mov byte [net_snp_ready],1
    call net_snp_wait_link
    mov eax,1
    ns_restore
    ret
.fail_state:
    say k_ns_state
    mov eax,[r12+NS_MODE_STATE]
    call print_dec
    call nl
.fail:
    say k_ns_none
    xor eax,eax
    ns_restore
    ret

; net_snp_wait_link: poll media up to 25 s and report it.
net_snp_wait_link:
    xor ebx,ebx
.poll:
    call net_link_status
    test eax,eax
    jnz .up
    cmp ebx,NS_LINK_WAIT_10MS
    jae .down
    mov edi,10000
    ns_boot NS_BS_STALL
    inc ebx
    jmp .poll
.up:
    say k_ns_link_up
    imul eax,ebx,10
    call print_dec
    say k_ns_ms
    ret
.down:
    say k_ns_link_down
    ret

; ----------------------------------------------------------------------------
; net_rx_poll(rdi = dst, esi = max_len) -> eax = frame_len (0 if none)
; ----------------------------------------------------------------------------
net_rx_poll:
    cmp byte [net_snp_ready],0
    jne .go
    xor eax,eax
    ret
.go:
    ns_save
    mov rcx,rdi
    mov esi,esi
    mov [net_snp_rxlen],rsi
    xor esi,esi
    lea rdx,[net_snp_rxlen]
    xor r8d,r8d
    xor r9d,r9d
    xor r10d,r10d
    ns_snp NS_SNP_RECEIVE
    test rax,rax
    jnz .none
    inc qword [net_rx_pkts]
    mov eax,[net_snp_rxlen]
    ns_restore
    ret
.none:
    xor eax,eax
    ns_restore
    ret

; ----------------------------------------------------------------------------
; net_tx_send(rdi = src, esi = len) -> eax = 1 queued / 0 error
; The frame is copied into a driver-owned slot of net_tx_bufs, because SNP
; may read the buffer until GetStatus hands it back; short frames are padded.
; ----------------------------------------------------------------------------
net_tx_send:
    cmp byte [net_snp_ready],0
    je .refuse
    cmp esi,2048
    jbe .go
.refuse:
    xor eax,eax
    ret
.go:
    ns_save
    mov r12,rdi
    mov ebx,esi
    mov r13d,[net_tx_cur]
    xor r14d,r14d
.wait_slot:
    call net_snp_reclaim
    lea rax,[net_snp_busy]
    cmp byte [rax+r13],0
    je .copy
    inc r14d
    cmp r14d,100000
    jb .wait_slot
    jmp .fail
.copy:
    mov rdi,r13
    shl rdi,11
    lea rax,[net_tx_bufs]
    add rdi,rax
    mov r14,rdi
    mov rsi,r12
    mov ecx,ebx
    rep movsb
    cmp ebx,60
    jae .sized
    mov ecx,60
    sub ecx,ebx
    xor eax,eax
    rep stosb
    mov ebx,60
.sized:
    xor r12d,r12d
.transmit:
    xor esi,esi
    mov edx,ebx
    mov rcx,r14
    xor r8d,r8d
    xor r9d,r9d
    xor r10d,r10d
    ns_snp NS_SNP_TRANSMIT
    test rax,rax
    jz .sent
    inc r12d
    cmp r12d,64
    jae .fail
    call net_snp_reclaim
    jmp .transmit
.sent:
    lea rax,[net_snp_busy]
    mov byte [rax+r13],1
    inc r13d
    and r13d,NS_TX_SLOTS-1
    mov [net_tx_cur],r13d
    inc qword [net_tx_pkts]
    mov eax,1
    ns_restore
    ret
.fail:
    xor eax,eax
    ns_restore
    ret

; net_snp_reclaim: take back every TX buffer GetStatus returns.
net_snp_reclaim:
    push rbx
    mov ebx,NS_TX_SLOTS*2
.next:
    mov qword [net_snp_txdone],0
    lea rsi,[net_snp_irq]
    lea rdx,[net_snp_txdone]
    ns_snp NS_SNP_GET_STATUS
    test rax,rax
    jnz .done
    mov rax,[net_snp_txdone]
    test rax,rax
    jz .done
    lea rcx,[net_tx_bufs]
    sub rax,rcx
    shr rax,11
    cmp rax,NS_TX_SLOTS
    jae .count
    lea rcx,[net_snp_busy]
    mov byte [rcx+rax],0
.count:
    dec ebx
    jnz .next
.done:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_get_mac(rdi = out_6bytes)
; ----------------------------------------------------------------------------
net_get_mac:
    mov eax,[net_mac+0]
    mov [rdi+0],eax
    mov ax,[net_mac+4]
    mov [rdi+4],ax
    ret

; ----------------------------------------------------------------------------
; net_link_status() -> eax = 1 link up / 0 down (1 when SNP cannot tell)
; GetStatus with a NULL TxBuf leaves recycled TX buffers for net_snp_reclaim.
; ----------------------------------------------------------------------------
net_link_status:
    cmp byte [net_snp_ready],0
    jne .go
    xor eax,eax
    ret
.go:
    ns_save
    lea rsi,[net_snp_irq]
    xor edx,edx
    ns_snp NS_SNP_GET_STATUS
    mov rcx,[net_snp_mode]
    mov eax,1
    cmp byte [rcx+NS_MODE_MEDIA_PRESENT_SUPPORTED],0
    je .done
    movzx eax,byte [rcx+NS_MODE_MEDIA_PRESENT]
.done:
    ns_restore
    ret

; net_snp_shutdown: Shutdown and Stop the SNP (for a clean exit).
net_snp_shutdown:
    cmp byte [net_snp_ready],0
    je .ret
    ns_save
    mov byte [net_snp_ready],0
    ns_snp NS_SNP_SHUTDOWN
    ns_snp NS_SNP_STOP
    ns_restore
.ret:
    ret


; ----------------------------------------------------------------------------
; net_snp_connect_fw: ask UEFI to bind its own firmware / option-ROM SNP driver
; to every supported PCI NIC (non-recursive ConnectController, no external blob).
; ----------------------------------------------------------------------------
net_snp_connect_fw:
    push rbx
    push r12
    mov edi,NS_BY_PROTOCOL
    lea rsi,[ns_pci_io_guid]
    xor edx,edx
    lea rcx,[net_snp_count]
    lea r8,[net_snp_buf]
    ns_boot NS_BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    jnz .ret
    xor ebx,ebx
.pci:
    cmp rbx,[net_snp_count]
    jae .free
    mov rax,[net_snp_buf]
    mov r12,[rax+rbx*8]
    mov rdi,r12
    call net_snp_pci_id
    test eax,eax
    jz .next
    call net_match_pci_id
    test rax,rax
    jz .next
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    ns_boot NS_BS_CONNECT_CONTROLLER
.next:
    inc rbx
    jmp .pci
.free:
    mov rdi,[net_snp_buf]
    ns_boot NS_BS_FREE_POOL
.ret:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_snp_load_ipxe: load and start \EFI\NET\IPXE.EFI from our boot volume,
; then give it every supported NIC: DisconnectController, ConnectController
; with iPXE only, not recursive. Prints each step; no effect without the file.
; ----------------------------------------------------------------------------
net_snp_load_ipxe:
    push rbx
    push r12
    mov rdi,[net_snp_image]
    lea rsi,[ns_loaded_image_guid]
    lea rdx,[net_snp_li]
    ns_boot NS_BS_HANDLE_PROTOCOL
    test rax,rax
    jnz .ret
    mov rax,[net_snp_li]
    mov rdi,[rax+NS_LI_DEVICE_HANDLE]
    lea rsi,[ns_device_path_guid]
    lea rdx,[net_snp_dp]
    ns_boot NS_BS_HANDLE_PROTOCOL
    test rax,rax
    jnz .ret
    mov rsi,[net_snp_dp]
    lea rdi,[net_snp_path]
    lea rbx,[net_snp_path+1024-NS_IPXE_NODE_LEN]
.node:
    cmp byte [rsi],0x7f
    je .append
    movzx ecx,word [rsi+2]
    cmp ecx,4
    jb .ret
    lea rax,[rdi+rcx]
    cmp rax,rbx
    ja .ret
    rep movsb
    jmp .node
.append:
    lea rsi,[ns_ipxe_node]
    mov ecx,NS_IPXE_NODE_LEN
    rep movsb
    xor edi,edi
    mov rsi,[net_snp_image]
    lea rdx,[net_snp_path]
    xor ecx,ecx
    xor r8d,r8d
    lea r9,[net_snp_ipxe]
    ns_boot NS_BS_LOAD_IMAGE
    test rax,rax
    jnz .ret
    say k_ns_ipxe
    mov rdi,[net_snp_ipxe]
    xor esi,esi
    xor edx,edx
    ns_boot NS_BS_START_IMAGE
.status:
    call net_snp_print_status
    call nl
    test rax,rax
    jnz .ret
    mov qword [net_snp_ipxe+8],0
    ; Every PCI I/O handle with a supported id gets iPXE.
    mov edi,NS_BY_PROTOCOL
    lea rsi,[ns_pci_io_guid]
    xor edx,edx
    lea rcx,[net_snp_count]
    lea r8,[net_snp_buf]
    ns_boot NS_BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    jnz .ret
    xor ebx,ebx
.pci:
    cmp rbx,[net_snp_count]
    jae .free
    mov rax,[net_snp_buf]
    mov r12,[rax+rbx*8]
    mov rdi,r12
    call net_snp_pci_id
    test eax,eax
    jz .next
    call net_match_pci_id
    test rax,rax
    jz .next
    say k_ns_bind
    mov eax,[net_snp_cfg]
    call net_snp_print_id
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    ns_boot NS_BS_DISCONNECT_CONTROLLER
    mov rdi,r12
    lea rsi,[net_snp_ipxe]
    xor edx,edx
    xor ecx,ecx
    ns_boot NS_BS_CONNECT_CONTROLLER
    call net_snp_print_status
    call nl
.next:
    inc rbx
    jmp .pci
.free:
    mov rdi,[net_snp_buf]
    ns_boot NS_BS_FREE_POOL
.ret:
    pop r12
    pop rbx
    ret

; net_snp_pci_id(rdi = PCI I/O handle) -> eax = device<<16 | vendor (0 on
; error), [net_snp_cfg] = the same, [net_snp_bdf] = bus<<16 | dev<<8 | fn.
net_snp_pci_id:
    mov dword [net_snp_cfg],0
    mov dword [net_snp_bdf],-1
    lea rsi,[ns_pci_io_guid]
    lea rdx,[net_snp_pciio]
    ns_boot NS_BS_HANDLE_PROTOCOL
    test rax,rax
    jnz .zero
    mov rdi,[net_snp_pciio]
    mov esi,2                           ; UINT32
    xor edx,edx
    mov ecx,1
    lea r8,[net_snp_cfg]
    mov rax,[rdi+NS_PCI_IO_PCI_READ]
    call net_snp_efi
    test rax,rax
    jnz .zero
    mov rdi,[net_snp_pciio]
    lea rsi,[net_snp_loc]
    lea rdx,[net_snp_loc+8]
    lea rcx,[net_snp_loc+16]
    lea r8,[net_snp_loc+24]
    mov rax,[rdi+NS_PCI_IO_GET_LOCATION]
    call net_snp_efi
    test rax,rax
    jnz .id
    mov eax,[net_snp_loc+8]
    shl eax,8
    or eax,[net_snp_loc+16]
    shl eax,8
    or eax,[net_snp_loc+24]
    mov [net_snp_bdf],eax
.id:
    mov eax,[net_snp_cfg]
    ret
.zero:
    xor eax,eax
    ret

; net_snp_pick -> rax = SNP of the most preferred supported NIC, or 0.
; Sets net_pci_id, net_name_ptr and net_snp_bdf for it.
net_snp_pick:
    push rbx
    push r12
    push r13
    mov edi,NS_BY_PROTOCOL
    lea rsi,[ns_snp_guid]
    xor edx,edx
    lea rcx,[net_snp_count]
    lea r8,[net_snp_buf]
    ns_boot NS_BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    jnz .none
    ; PCI id and location of the device under each SNP.
    xor ebx,ebx
.map:
    cmp rbx,[net_snp_count]
    jae .choose
    cmp ebx,NS_MAX_SNP
    jae .choose
    lea rax,[net_snp_ids]
    mov dword [rax+rbx*4],0
    mov rax,[net_snp_buf]
    mov rdi,[rax+rbx*8]
    lea rsi,[ns_device_path_guid]
    lea rdx,[net_snp_dp]
    ns_boot NS_BS_HANDLE_PROTOCOL
    test rax,rax
    jnz .map_next
    lea rdi,[ns_pci_io_guid]
    lea rsi,[net_snp_dp]
    lea rdx,[net_snp_pcih]
    ns_boot NS_BS_LOCATE_DEVICE_PATH
    test rax,rax
    jnz .map_next
    mov rdi,[net_snp_pcih]
    call net_snp_pci_id
    lea rcx,[net_snp_ids]
    mov [rcx+rbx*4],eax
    mov eax,[net_snp_bdf]
    lea rcx,[net_snp_bdfs]
    mov [rcx+rbx*4],eax
.map_next:
    inc rbx
    jmp .map
.choose:
    lea r12,[net_pci_id_table]
.entry:
    mov eax,[r12+NET_PCI_DEV_VENDOR]
    test eax,eax
    jz .free_none
    xor ebx,ebx
.scan:
    cmp rbx,[net_snp_count]
    jae .entry_next
    cmp ebx,NS_MAX_SNP
    jae .entry_next
    lea rcx,[net_snp_ids]
    cmp [rcx+rbx*4],eax
    je .found
    inc rbx
    jmp .scan
.entry_next:
    add r12,NET_PCI_ENTRY_SIZE
    jmp .entry
.found:
    mov [net_pci_id],eax
    mov eax,[r12+NET_PCI_NAME_OFF]
    lea rcx,[net_pci_id_table]
    add rax,rcx
    mov [net_name_ptr],rax
    lea rcx,[net_snp_bdfs]
    mov eax,[rcx+rbx*4]
    mov [net_snp_bdf],eax
    mov rax,[net_snp_buf]
    mov rdi,[rax+rbx*8]
    lea rsi,[ns_snp_guid]
    lea rdx,[net_snp_tmp]
    ns_boot NS_BS_HANDLE_PROTOCOL
    test rax,rax
    jnz .free_none
    mov rdi,[net_snp_buf]
    ns_boot NS_BS_FREE_POOL
    mov rax,[net_snp_tmp]
    jmp .ret
.free_none:
    mov rdi,[net_snp_buf]
    ns_boot NS_BS_FREE_POOL
.none:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; net_snp_print_status(rax = EFI status): "ok" or "E<n>". Keeps rax.
net_snp_print_status:
    push rax
    test rax,rax
    jnz .err
    say k_ns_ok
    pop rax
    ret
.err:
    say k_ns_e
    mov rax,[rsp]
    btr rax,63
    call print_dec
    pop rax
    ret

; net_snp_print_id(eax = device<<16 | vendor): "VVVV:DDDD ".
net_snp_print_id:
    push rbx
    mov ebx,eax
    mov ecx,4
    call net_snp_print_hex
    mov al,':'
    call net_snp_putc
    mov eax,ebx
    shr eax,16
    mov ecx,4
    call net_snp_print_hex
    mov al,' '
    call net_snp_putc
    pop rbx
    ret

; net_snp_print_bdf(eax = bus<<16 | dev<<8 | fn): "BB:DD.F".
net_snp_print_bdf:
    push rbx
    mov ebx,eax
    shr eax,16
    mov ecx,2
    call net_snp_print_hex
    mov al,':'
    call net_snp_putc
    mov eax,ebx
    shr eax,8
    mov ecx,2
    call net_snp_print_hex
    mov al,'.'
    call net_snp_putc
    mov eax,ebx
    mov ecx,1
    call net_snp_print_hex
    pop rbx
    ret

; net_snp_print_hex: the low ecx nibbles of eax.
net_snp_print_hex:
    push rbx
    lea rdi,[net_snp_hexbuf+8]
    mov byte [rdi],0
    lea rbx,[k_ns_hex]
.d:
    dec rdi
    mov edx,eax
    and edx,15
    mov dl,[rbx+rdx]
    mov [rdi],dl
    shr eax,4
    dec ecx
    jnz .d
    call puts
    pop rbx
    ret

net_snp_putc:
    mov [net_snp_hexbuf],al
    mov byte [net_snp_hexbuf+1],0
    lea rdi,[net_snp_hexbuf]
    jmp puts
