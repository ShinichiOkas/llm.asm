; tests/fuzz/dhcp_shim.asm -- host fuzz shim for the real DHCP options parser.
; Assembles the REAL net/udp_dhcp.inc and enters at net_dhcp_rx. The BOOTREPLY gating fields
; (op / xid / chaddr / magic cookie) are forced before each call so mutations always reach the
; bounds-checked TLV option walk (offset 240+). No eth/IP code is linked; the transmit path
; (net_ipv4_send) and the ms clock are stubbed. Each output buffer is followed by a zeroed
; canary zone that the C side verifies is still zero after the parse.
bits 64
default rel
global dhcp_fuzz_init, dhcp_fuzz_run
global cz_dhcp, cz_udptx, net_tx_max, net_tx_count
%define IP_PROTO_UDP 17                 ; mirrors net/ipv4_icmp.inc

section .data
k_eth_bcast: db 0xff,0xff,0xff,0xff,0xff,0xff   ; mirrors net/net_data.inc

section .bss
alignb 64
net_up:            resb 1
net_dhcp_ok:       resb 1
dhcp_state:        resb 1
dhcp_bcast:        resb 1
net_rx_cur_len:    resd 1
net_mac:           resb 8
net_ip:            resd 1
net_mask:          resd 1
net_gw:            resd 1
net_ip_id:         resw 1
                   resw 1
dhcp_xid:          resd 1
dhcp_offered_ip:   resd 1
dhcp_server_ip:    resd 1
dhcp_offered_mask: resd 1
dhcp_offered_gw:   resd 1
alignb 64
net_tx_max:        resq 1
net_tx_count:      resq 1
alignb 64
net_dhcp_buf:      resb 512
alignb 64
cz_dhcp:           resb 256
alignb 64
net_udp_tx_buf:    resb 2048
alignb 64
cz_udptx:          resb 256
alignb 64

section .text
; ---- stubs: transmit path, checksum and clock are not under test here ----
net_ipv4_send:                 ; edi=src esi=dst dl=proto rcx=payload r8d=len (record largest)
    mov eax,r8d
    cmp rax,[net_tx_max]
    jbe .k
    mov [net_tx_max],rax
.k: inc qword [net_tx_count]
    mov eax,1
    ret
net_pseudo_cksum:
    xor eax,eax
    ret
net_now_ms:
    xor eax,eax
    ret
net_poll_rx_only:
net_arp_announce:
    ret

%include "net/udp_dhcp.inc"

; void dhcp_fuzz_init(void) -- fix the identity the parser checks against.
dhcp_fuzz_init:
    mov dword [dhcp_xid],0x44332211
    mov dword [net_mac+0],0x12005452         ; chaddr 52 54 00 12 ...
    mov word  [net_mac+4],0x5634             ; ... 34 56
    ret

; void dhcp_fuzz_run(const void* pkt /rdi/, unsigned long len /rsi/)
dhcp_fuzz_run:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    mov byte [dhcp_state],DHCP_STATE_DISCOVER     ; accept an OFFER each call
    mov byte [net_dhcp_ok],0
    cmp r13,240
    jb .call
    mov byte [r12+0],2                             ; op = BOOTREPLY
    mov eax,[dhcp_xid]
    mov [r12+4],eax
    mov eax,[net_mac+0]
    mov [r12+28],eax
    mov ax,[net_mac+4]
    mov [r12+32],ax
    mov dword [r12+236],DHCP_MAGIC_LE
.call:
    mov edi,0x0100000a                             ; arbitrary src_ip
    mov rsi,r12
    mov edx,r13d
    call net_dhcp_rx
    pop r13
    pop r12
    pop rbx
    ret
