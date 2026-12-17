; Exercise the production HAL and driver with RAM-backed PCI/MMIO and DMA.
bits 64
default rel
global _start

%define MMIO_BYTES 0x6000               ; up to the I219 FWSM register (0x5b54)

section .text
%include "hal/net_ops.inc"
%include "drivers/net_e1000/e1000.inc"
%include "drivers/net_rtl8168h/rtl8168h.inc"
%include "hal/net_pci_ids.inc"

%macro require 1
    %1 %%ok
    mov edi,__LINE__
    mov eax,60
    syscall
%%ok:
%endmacro

_start:
    cld
    lea rax,[pci_list]
    mov [net_pci_record],rax
    mov dword [rax+4],0x816810ec
    lea rdx,[mmio]
    mov [rax+24],rdx                     ; BAR2, not the BAR0 I/O port
    mov qword [bar_lengths+24],4096
    lea rax,[ecam]
    mov [net_ecam],rax

    ; Wrong silicon on the same PCI ID must not start DMA.
    mov word [ecam+4],4                 ; firmware previously enabled bus mastering
    mov dword [mmio+0x40],0x50900000
    call net_init
    test eax,eax
    require jz
    test word [ecam+4],4
    require jz

    ; Both hardware handshakes must time out without ever enabling DMA.
    mov dword [mmio+0x40],0x54100000
    mov byte [fault],1
    call net_init
    test eax,eax
    require jz
    test word [ecam+4],4
    require jz
    mov dword [mmio],0x33221102
    mov word [mmio+4],0x5544
    mov byte [fault],2
    call net_init
    test eax,eax
    require jz
    test word [ecam+4],4
    require jz

    mov byte [fault],0
    call net_init
    cmp eax,1
    require je
    test word [ecam+4],4
    require jnz
    mov byte [mmio+0x6c],2
    call net_link_status
    cmp eax,1
    require je
    lea rax,[net_rx_ring]
    cmp [mmio+0xe4],rax
    require je
    lea rax,[net_tx_ring]
    cmp [mmio+0x20],rax
    require je

    ; A frame too large for the caller or with CRC errors is dropped and
    ; recycled. The following valid frame crosses the ring end without FCS.
    %define RX_LAST ((NET_RX_DESC_CNT - 1) * 16)
    mov dword [net_rx_cur],NET_RX_DESC_CNT - 3
    mov dword [net_rx_ring+RX_LAST-32],0x30000050  ; 80 incl. FCS > 64-byte destination
    mov dword [net_rx_ring+RX_LAST-16],0x30080040  ; CRC error
    mov dword [net_rx_ring+RX_LAST],0x70000040     ; FS|LS|EOR + 64 incl. FCS
    mov rax,[net_rx_ring+RX_LAST+8]
    mov byte [rax],0xa5
    mov word [rax+59],0xef5a                       ; last payload byte, first FCS byte
    lea rdi,[frame]
    mov byte [rdi+60],0x7e
    mov esi,64
    call net_rx_poll
    cmp eax,60
    require je
    cmp word [frame+59],0x7e5a
    require je
    cmp byte [frame],0xa5
    require je
    cmp dword [net_rx_cur],0
    require je
    cmp dword [net_rx_ring+RX_LAST-32],0x80000800
    require je
    cmp dword [net_rx_ring+RX_LAST-16],0x80000800
    require je
    cmp dword [net_rx_ring+RX_LAST],0xc0000800
    require je
    lea rdi,[frame]
    mov esi,64
    call net_rx_poll
    test eax,eax
    require jz

    ; Short frames get zero padding, and TX ownership covers the wrap slot.
    %define TX_LAST ((NET_TX_DESC_CNT - 1) * 16)
    mov dword [net_tx_cur],NET_TX_DESC_CNT - 1
    mov rax,[net_tx_ring+TX_LAST+8]
    mov byte [rax+59],0xff
    lea rdi,[frame]
    mov esi,42
    call net_tx_send
    cmp eax,1
    require je
    cmp dword [net_tx_ring+TX_LAST],0xf000003c
    require je
    cmp dword [net_tx_cur],0
    require je
    cmp byte [mmio+0x38],0x40
    require je
    mov rax,[net_tx_ring+TX_LAST+8]
    cmp byte [rax],0xa5
    require je
    cmp byte [rax+59],0
    require je

    mov dword [net_tx_ring],0x80000000
    lea rdi,[frame]
    mov esi,42
    call net_tx_send
    test eax,eax
    require jz
    cmp dword [net_tx_cur],0
    require je

    ; I219 (PCH LAN, NET_PCI_F_PCH): BAR0, no ME (FWSM = 0), so the LANPHYPC
    ; path. A zero or broadcast MAC fails init without enabling DMA; a valid
    ; one is programmed back with AV set and DMA goes on.
    lea rdi,[mmio]
    xor eax,eax
    mov ecx,MMIO_BYTES
    rep stosb
    lea rax,[pci_list]
    mov dword [rax+4],0x15b88086
    lea rdx,[mmio]
    mov [rax+8],rdx                      ; BAR0
    mov qword [bar_lengths+8],MMIO_BYTES
    mov word [ecam+4],4
    call net_init
    test eax,eax
    require jz
    test word [ecam+4],4
    require jz
    cmp byte [net_pci_flags],NET_PCI_F_PCH
    require je
    mov dword [mmio+0x5400],0xffffffff   ; RAL0/RAH0 = ff:ff:ff:ff:ff:ff
    mov dword [mmio+0x5404],0xffff
    call net_init
    test eax,eax
    require jz
    test word [ecam+4],4
    require jz
    mov dword [mmio+0x5400],0x33221100
    mov dword [mmio+0x5404],0x5544
    or dword [mmio+0x08],2               ; STATUS.LU
    call net_init
    cmp eax,1
    require je
    test word [ecam+4],4
    require jnz
    cmp dword [net_mac],0x33221100
    require je
    cmp word [net_mac+4],0x5544
    require je
    cmp dword [mmio+0x5404],0x80005544  ; AV | MAC[5:4]
    require je
    test dword [mmio+0x00],1 << 6       ; CTRL.SLU
    require jnz

    xor edi,edi
    mov eax,60
    syscall

; In this test the device acknowledges reset/OCP on the first clock sample,
; unless the selected operation is stuck. Same register ABI as net_now_ms.
net_now_ms:
    test word [ecam+4],4                ; bus mastering stays off during init
    require jz
    cmp byte [fault],1
    je .phy
    and byte [mmio+0x37],~0x10
.phy:
    cmp byte [fault],2
    je .time
    and dword [mmio+0xb8],0x7fffffff
.time:
    mov eax,[ticks]
    inc dword [ticks]
    ret
puts:
    ret

section .bss
net_ops:        resq 1
net_ecam:       resq 1
net_pci_record: resq 1
net_mmio:       resq 1
net_name_ptr:   resq 1
net_rx_pkts:    resq 1
net_tx_pkts:    resq 1
net_pci_id:     resd 1
net_rx_cur:     resd 1
net_tx_cur:     resd 1
ticks:          resd 1
net_mac:        resb 8
net_pci_flags:  resb 1
timer_port:     resw 1
fault:          resb 1
pci_list:       resb 64
bar_lengths:    resb 64
ecam:           resb 4096
mmio:           resb MMIO_BYTES
frame:          resb 64
alignb 256
net_rx_ring:    resb NET_RX_DESC_CNT * 16
net_tx_ring:    resb NET_TX_DESC_CNT * 16
net_rx_bufs:    resb NET_RX_DESC_CNT * NET_PKT_BUF_STRIDE
net_tx_bufs:    resb NET_TX_DESC_CNT * NET_PKT_BUF_STRIDE
