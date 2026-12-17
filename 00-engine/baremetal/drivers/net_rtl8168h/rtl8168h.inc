; RTL8168H / RTL8111H (10ec:8168, MAC XID 0x541), polling C+ DMA on PCIe BAR2.
; Register and descriptor layout references: FreeBSD if_rlreg.h, Linux r8169.
%define RTL_IDR             0x00
%define RTL_TX_RING_LO      0x20
%define RTL_TX_RING_HI      0x24
%define RTL_CMD             0x37
%define RTL_TX_POLL         0x38
%define RTL_IMR             0x3c
%define RTL_ISR             0x3e
%define RTL_TCR             0x40
%define RTL_RCR             0x44
%define RTL_CFG9346         0x50
%define RTL_PHY_STATUS      0x6c
%define RTL_PHY_OCP         0xb8
%define RTL_MCU             0xd3
%define RTL_RX_MAX_SIZE     0xda
%define RTL_CPLUS_CMD       0xe0
%define RTL_RX_RING_LO      0xe4
%define RTL_RX_RING_HI      0xe8
%define RTL_EARLY_TX        0xec
%define RTL_MISC            0xf0

%define RTL_CMD_RESET       0x10
%define RTL_CMD_RX_TX       0x0c
%define RTL_TX_POLL_NPQ     0x40
%define RTL_LINK_UP         0x02
%define RTL_OCP_WRITE       (1 << 31)
%define RTL_MII_BASE        0xa400
%define RTL_XID_MASK        0x7cf00000
%define RTL_XID_8168H       0x54100000

; C+ descriptor: opts1, opts2, 64-bit buffer physical address.
%define RTL_OWN             (1 << 31)
%define RTL_EOR             (1 << 30)
%define RTL_SINGLE_FRAME    ((1 << 29) | (1 << 28))
%define RTL_RX_ERRORS       (0xf << 19) ; watchdog, error summary, runt, CRC
%define RTL_RX_LEN_MASK     0x3fff
%define RTL_FRAME_CAP       1518
%define RTL_FCS_SIZE        4

rtl8168h_init:
    mov rdx,[net_mmio]
    mov eax,[rdx+RTL_TCR]
    and eax,RTL_XID_MASK                 ; PCI ID alone matches several chips
    cmp eax,RTL_XID_8168H
    jne .unsupported

    mov word [rdx+RTL_IMR],0
    mov byte [rdx+RTL_CMD],RTL_CMD_RESET
    call net_now_ms
    lea r8,[rax+100]
.reset_wait:
    test byte [rdx+RTL_CMD],RTL_CMD_RESET
    jz .reset_done
    pause
    call net_now_ms
    cmp rax,r8
    jb .reset_wait
    lea rdi,[k_rtl_reset]
    jmp .fail
.reset_done:
    mov word [rdx+RTL_IMR],0
    mov word [rdx+RTL_ISR],0xffff
    mov eax,[rdx+RTL_IDR]
    movzx ecx,word [rdx+RTL_IDR+4]
    test al,1                           ; multicast/broadcast is not a station MAC
    jnz .bad_mac
    mov r8d,eax
    or r8d,ecx
    jz .bad_mac
    mov [net_mac],eax
    mov [net_mac+4],cx

    ; Leave firmware's PHY tuning intact. Wake the PHY and negotiate copper
    ; speeds using its standard MII registers via the H-series OCP window.
    and byte [rdx+RTL_MCU],~0x80          ; leave out-of-band receive mode
    mov edi,4
    mov esi,0x01e1                       ; 10/100 half/full-duplex advertisement
    call rtl8168h_phy_write
    test eax,eax
    jz .phy_timeout
    mov edi,9
    mov esi,0x0200                       ; 1000BASE-T full-duplex advertisement
    call rtl8168h_phy_write
    test eax,eax
    jz .phy_timeout
    xor edi,edi
    mov esi,0x1200                       ; BMCR: power on, enable + restart AN
    call rtl8168h_phy_write
    test eax,eax
    jz .phy_timeout

    lea rdi,[net_rx_ring]
    lea rsi,[net_rx_bufs]
    mov ecx,NET_RX_DESC_CNT
    mov r8d,RTL_OWN | NET_PKT_BUF_STRIDE
    call rtl8168h_ring_init
    lea rdi,[net_tx_ring]
    lea rsi,[net_tx_bufs]
    mov ecx,NET_TX_DESC_CNT
    xor r8d,r8d
    call rtl8168h_ring_init
    mov dword [net_rx_cur],0
    mov dword [net_tx_cur],0
    sfence

    mov byte [rdx+RTL_CFG9346],0xc0       ; unlock configuration writes
    mov word [rdx+RTL_CPLUS_CMD],0x0080  ; no checksum, VLAN stripping or statistics DMA
    mov eax,[net_mac]
    mov [rdx+RTL_IDR],eax
    movzx eax,word [net_mac+4]
    mov [rdx+RTL_IDR+4],eax
    lea rax,[net_rx_ring]
    mov rcx,rax
    shr rcx,32
    mov [rdx+RTL_RX_RING_HI],ecx          ; high dword before low
    mov [rdx+RTL_RX_RING_LO],eax
    lea rax,[net_tx_ring]
    mov rcx,rax
    shr rcx,32
    mov [rdx+RTL_TX_RING_HI],ecx
    mov [rdx+RTL_TX_RING_LO],eax
    mov word [rdx+RTL_RX_MAX_SIZE],RTL_FRAME_CAP + RTL_FCS_SIZE
    mov byte [rdx+RTL_EARLY_TX],0x27
    mov byte [rdx+RTL_CFG9346],0
    mov dword [rdx+RTL_TCR],(3 << 24) | (7 << 8) | (1 << 7) ; IFG, DMA burst, auto FIFO
    mov dword [rdx+RTL_RCR],(1 << 15) | (1 << 11) | (7 << 8) | 0x0a ; early RX off, station MAC + broadcast
    and dword [rdx+RTL_MISC],~(1 << 19)  ; open RXDV gate after installing rings
    mov byte [rdx+RTL_CMD],RTL_CMD_RX_TX
    mov eax,1
    ret
.unsupported:
    lea rdi,[k_rtl_xid]
    jmp .fail
.bad_mac:
    lea rdi,[k_rtl_mac]
    jmp .fail
.phy_timeout:
    lea rdi,[k_rtl_phy]
.fail:
    call puts
    xor eax,eax
    ret

; rdx=MMIO, edi=MII register, esi=value. Return 0 on a stuck OCP write.
rtl8168h_phy_write:
    lea eax,[rdi*2+RTL_MII_BASE]
    shl eax,15
    or eax,RTL_OCP_WRITE
    or eax,esi
    mov [rdx+RTL_PHY_OCP],eax
    call net_now_ms
    lea r8,[rax+10]
.wait:
    test dword [rdx+RTL_PHY_OCP],RTL_OCP_WRITE
    jz .done
    pause
    call net_now_ms
    cmp rax,r8
    jb .wait
    xor eax,eax
    ret
.done:
    mov eax,1
    ret

; rdi=ring, rsi=buffer base, ecx=count, r8d=initial opts1.
rtl8168h_ring_init:
.next:
    mov [rdi+8],rsi
    mov dword [rdi+4],0
    mov [rdi],r8d
    add rdi,16
    add rsi,NET_PKT_BUF_STRIDE
    dec ecx
    jnz .next
    or dword [rdi-16],RTL_EOR
    ret

rtl8168h_rx_poll:
    lea r8,[net_rx_ring]
    mov r10d,NET_RX_DESC_CNT
.next:
    mov r9d,[net_rx_cur]
    mov edx,r9d
    shl edx,4
    add rdx,r8
    mov eax,[rdx]
    test eax,RTL_OWN
    jnz .empty
    lfence
    xor r11d,r11d
    mov ecx,eax
    and ecx,RTL_SINGLE_FRAME | RTL_RX_ERRORS
    cmp ecx,RTL_SINGLE_FRAME
    jne .recycle
    and eax,RTL_RX_LEN_MASK
    lea ecx,[eax-RTL_FCS_SIZE]
    cmp ecx,14
    jb .recycle
    cmp ecx,RTL_FRAME_CAP
    ja .recycle
    cmp ecx,esi
    ja .recycle                         ; never hand a truncated frame to IPv4
    mov r11d,ecx
    mov rsi,[rdx+8]
    rep movsb
.recycle:
    mov dword [rdx+4],0
    mov eax,RTL_OWN | NET_PKT_BUF_STRIDE
    cmp r9d,NET_RX_DESC_MASK
    jne .publish
    or eax,RTL_EOR
.publish:
    sfence
    mov [rdx],eax
    inc r9d
    and r9d,NET_RX_DESC_MASK
    mov [net_rx_cur],r9d
    test r11d,r11d
    jnz .received
    dec r10d
    jnz .next
.empty:
    xor eax,eax
    ret
.received:
    inc qword [net_rx_pkts]
    mov eax,r11d
    ret

rtl8168h_tx_send:
    cmp esi,14
    jb .busy
    cmp esi,RTL_FRAME_CAP
    ja .busy
    mov r8d,[net_tx_cur]
    mov edx,r8d
    shl edx,4
    lea rax,[net_tx_ring]
    add rdx,rax
    test dword [rdx],RTL_OWN
    jnz .busy

    mov ecx,esi
    mov r9d,esi
    mov rsi,rdi
    mov rdi,[rdx+8]
    rep movsb
    mov ecx,60                           ; minimum Ethernet frame before FCS
    sub ecx,r9d
    jbe .commit
    xor eax,eax
    rep stosb
    mov r9d,60
.commit:
    or r9d,RTL_OWN | RTL_SINGLE_FRAME
    cmp r8d,NET_TX_DESC_MASK
    jne .publish
    or r9d,RTL_EOR
.publish:
    mov dword [rdx+4],0
    sfence
    mov [rdx],r9d
    sfence
    mov rax,[net_mmio]
    mov byte [rax+RTL_TX_POLL],RTL_TX_POLL_NPQ
    inc r8d
    and r8d,NET_TX_DESC_MASK
    mov [net_tx_cur],r8d
    inc qword [net_tx_pkts]
    mov eax,1
    ret
.busy:
    xor eax,eax
    ret

rtl8168h_link_status:
    xor eax,eax
    mov rdx,[net_mmio]
    test byte [rdx+RTL_PHY_STATUS],RTL_LINK_UP
    setnz al
    ret

align 4, db 0
rtl8168h_ops:
    dd rtl8168h_init - rtl8168h_ops, rtl8168h_rx_poll - rtl8168h_ops
    dd rtl8168h_tx_send - rtl8168h_ops, rtl8168h_link_status - rtl8168h_ops

k_rtl_xid:   db `NET: unsupported Realtek MAC revision (expected RTL8168H)\r\n`,0
k_rtl_reset: db `NET: RTL8168H MAC reset timed out\r\n`,0
k_rtl_mac:   db `NET: RTL8168H has no valid station MAC\r\n`,0
k_rtl_phy:   db `NET: RTL8168H PHY OCP request timed out\r\n`,0
