; net_ipv4_rx must hand a TCP segment and an ICMP echo addressed to us to
; TCP / ICMP whatever the sender's place in the ARP table: net_arp_update
; runs between the unicast check and the dispatch, so it must not clobber
; the unicast flag. Exits 0 on success, else the failing line.
bits 64
default rel
global _start

%macro say 1+
%endmacro
%macro field 2+
%endmacro
%macro reserve_align 1
    alignb %1
%endmacro

%include "net/tcp_layout.inc"

section .text
%include "net/eth_arp.inc"
%include "net/ipv4_icmp.inc"

%macro require 1
    %1 %%ok
    mov edi,__LINE__
    mov eax,60
    syscall
%%ok:
%endmacro

%define OUR_IP  0x7244a8c0              ; 192.168.68.114 (NBO)
%define PEER_IP 0x0a44a8c0              ; 192.168.68.10
%define GW_IP   0x0144a8c0              ; 192.168.68.1

_start:
    cld
    mov dword [net_ip],OUR_IP
    mov dword [net_mask],0x00fcffff     ; /22
    mov dword [net_gw],GW_IP

    ; the peer in slot 0 (exact match on the first entry), then in slot 1
    xor ebp,ebp
.case:
    lea rdi,[net_arp_table]
    xor eax,eax
    mov ecx,ARP_TABLE_SIZE*ARP_ENTRY_SIZE/8
    rep stosq
    mov eax,PEER_IP
    mov edx,GW_IP
    test ebp,ebp
    jz .fill
    xchg eax,edx
.fill:
    mov [net_arp_table+0],eax
    mov word [net_arp_table+10],1
    mov [net_arp_table+ARP_ENTRY_SIZE+0],edx
    mov word [net_arp_table+ARP_ENTRY_SIZE+10],1

    mov byte [pkt+23],6                 ; TCP
    mov dword [tcp_seen],0
    call rx_pkt
    cmp dword [tcp_seen],1
    require je
    mov byte [pkt+23],1                 ; ICMP
    mov dword [icmp_seen],0
    call rx_pkt
    cmp dword [icmp_seen],1
    require je

    inc ebp
    cmp ebp,2
    jb .case
    xor edi,edi
    mov eax,60
    syscall

; rx_pkt: fix the IPv4 header checksum of pkt and feed it to net_ipv4_rx
rx_pkt:
    mov word [pkt+24],0
    lea rdi,[pkt+14]
    mov esi,20
    call net_cksum
    mov [pkt+24],ax
    lea rdi,[pkt]
    lea rsi,[pkt+14]
    mov edx,40
    jmp net_ipv4_rx

net_tcp_rx:
    inc dword [tcp_seen]
    ret
net_tx_send:                            ; the echo reply leaves through here
    inc dword [icmp_seen]
    mov eax,1
    ret
net_udp_rx:
http_init_token:
net_dhcp_acquire:
net_init:
net_link_status:
net_rx_poll:
net_tcp_dispatch_http:
net_tcp_init:
net_tcp_tick:
nl:
print_dec:
puts:
    xor eax,eax
    ret
k_eth_bcast:    db 0xff,0xff,0xff,0xff,0xff,0xff
k_net_dhcp_tag:
k_net_down:
k_net_stat_tag:
k_net_up:       db 0

section .data
align 8
pkt:
    db 0x00,0x11,0x22,0x33,0x44,0x55    ; eth dst (us)
    db 0x02,0xaa,0xbb,0xcc,0xdd,0xee    ; eth src (peer)
    dw 0x0008                           ; IPv4
    db 0x45,0,0,40, 0,0,0x40,0, 64,6,0,0 ; IPv4: len 40, DF, TTL 64, proto, cksum
    dd PEER_IP, OUR_IP
    db 8,0,0xf7,0xff                    ; ICMP echo request, checksum
    times 16 db 0                       ; (TCP: only the dispatch is checked)

section .bss
alignb 8
%include "net/net_state.inc"
tcp_seen:  resd 1
icmp_seen: resd 1
timer_port: resw 1
