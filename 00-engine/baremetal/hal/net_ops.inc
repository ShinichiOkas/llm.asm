; ============================================================================
; hal/net_ops.inc - Bare-Metal NIC Driver HAL Contract (Pure x86-64 NASM)
;
; Every NIC driver under baremetal/drivers/net_<chip>/ implements this stable
; interface so the ARP/IPv4/ICMP/UDP/DHCP/TCP stack, OpenAI HTTP/SSE server,
; embedded Web Chat UI, and 1280x800 llm.asm HUD require ZERO NIC changes.
; ============================================================================

; PCI ID table entry layout (16 bytes per supported NIC SKU, 100% PIC-safe!):
;   +0  : dd pci_dev_vendor  ((device_id << 16) | vendor_id; 0 = end)
;   +4  : db bar_index       (firmware-assigned MMIO BAR)
;   +5  : db flags           (NET_PCI_F_*), +6: dw 0
;   +8  : dd name_rel_off    (offset from net_pci_id_table to name zstr)
;   +12 : dd ops_rel_off     (offset from net_pci_id_table to driver vtable)
%define NET_PCI_ENTRY_SIZE  16
%define NET_PCI_DEV_VENDOR  0
%define NET_PCI_BAR         4
%define NET_PCI_FLAGS       5
%define NET_PCI_F_PCH       1           ; Intel PCH LAN (I219): e1000_pch_bringup
%define NET_PCI_NAME_OFF    8

%define NET_PCI_OPS_OFF     12

%include "hal/net_layout.inc"

; The four signed dwords in each vtable are relative to its own base.
; init() sets net_mac and returns 1 on success. RX/TX use the registers
; documented below; the stack calls them only after successful init.
%define NET_OPS_INIT        0
%define NET_OPS_RX_POLL     4
%define NET_OPS_TX_SEND     8
%define NET_OPS_LINK_STATUS 12

; ----------------------------------------------------------------------------
; net_match_pci_id(eax = (device_id<<16)|vendor_id) -> rax = entry_ptr or 0
; Walks the shared PCI table (terminated by dword 0).
; ----------------------------------------------------------------------------
net_match_pci_id:
    push rbx
    lea rbx,[net_pci_id_table]
.lp:
    mov edx,[rbx+NET_PCI_DEV_VENDOR]
    test edx,edx
    jz .not_found
    cmp edx,eax
    je .found
    add rbx,NET_PCI_ENTRY_SIZE
    jmp .lp
.found:
    mov rax,rbx
    pop rbx
    ret
.not_found:
    xor eax,eax
    pop rbx
    ret

%ifndef NET_SNP_DRIVER
; Resolve the selected controller's BAR and dispatch table before enabling it.
net_init:
    mov rdi,[net_pci_record]
    test rdi,rdi
    jz .unavailable
    mov eax,[rdi+4]
    mov [net_pci_id],eax
    call net_match_pci_id
    movzx ecx,byte [rax+NET_PCI_BAR]
    movzx edx,byte [rax+NET_PCI_FLAGS]
    mov [net_pci_flags],dl
    lea rdx,[pci_list]
    mov rsi,rdi
    sub rsi,rdx
    lea rdx,[bar_lengths]
    add rdx,rsi
    cmp qword [rdx+8+rcx*8],0          ; no validated/mapped memory aperture
    je .unavailable
    mov rdx,[rdi+8+rcx*8]
    mov [net_mmio],rdx

    lea rdx,[net_pci_id_table]
    movsxd rcx,dword [rax+NET_PCI_NAME_OFF]
    add rcx,rdx
    mov [net_name_ptr],rcx
    movsxd rcx,dword [rax+NET_PCI_OPS_OFF]
    add rcx,rdx
    mov [net_ops],rcx

    push rbx
    mov rbx,[net_ecam]
    mov ax,[rbx+4]
    and ax,~0x0004                    ; no DMA with firmware's descriptor bases
    or ax,0x0402                      ; MMIO on, INTx disabled
    mov [rbx+4],ax
    call net_hw_init
    test eax,eax
    jz .done
    or word [rbx+4],0x0004             ; DMA only after new rings are installed
.done:
    pop rbx
    ret
.unavailable:
    xor eax,eax
    ret

%macro net_dispatch 1
    mov rax,[net_ops]
    movsxd r11,dword [rax+%1]
    add rax,r11
    jmp rax
%endmacro

net_hw_init:
    net_dispatch NET_OPS_INIT
net_rx_poll:                            ; rdi=dst, esi=capacity -> eax=bytes or 0
    net_dispatch NET_OPS_RX_POLL
net_tx_send:                            ; rdi=src, esi=length -> eax=1 queued or 0
    net_dispatch NET_OPS_TX_SEND
net_link_status:                        ; eax=1 link up or 0
    net_dispatch NET_OPS_LINK_STATUS

%endif
