; ============================================================================
; net/eth_arp.inc - Pure x86-64 NASM Ethernet II + ARP + Net Clock + Poller
;
; Zero Linux, zero libc: handles Ethernet II framing (0x0806 ARP, 0x0800 IPv4),
; full ARP responder + 16-entry neighbor cache + Gratuitous ARP announce,
; ACPI PM timer millisecond clock, and non-reentrant polling entry points.
; ============================================================================

%define ETH_HDR_LEN         14
%define ETH_TYPE_IPV4       0x0800
%define ETH_TYPE_ARP        0x0806
%define ETH_TYPE_IPV4_BE    0x0008      ; wire bytes 08 00 as LE u16
%define ETH_TYPE_ARP_BE     0x0608      ; wire bytes 08 06 as LE u16

%define ARP_TABLE_SIZE      16
%define ARP_ENTRY_SIZE      16
; ARP entry layout (16 bytes):
;   +0  : dd ip_nbo (0 = empty)
;   +4  : db mac[6]
;   +10 : dw valid (1 = valid)
;   +12 : dd ts_ms

; ----------------------------------------------------------------------------
; net_calibrate_tsc() - Calibrates RDTSC ticks/ms once via 20ms ACPI PM timer
; so net_now_ms() runs with ZERO I/O port VMEXITs (never starves QEMU BQL!).
; ----------------------------------------------------------------------------
net_calibrate_tsc:
    push rbx
    push rcx
    push rdx
    push r8
    push r9
%ifdef NET_TSC_STALL
    ; No port I/O (BM-B images, tests/bmb_audit.py): TSC over a 20 ms
    ; firmware Stall instead of the PM timer.
    push rdi
    push rsi
    push r10
    push r11
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rbx,rax
    mov [net_tsc_base],rax
    mov edi,20000
    boot_call BS_STALL
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,rbx
    xor edx,edx
    mov ecx,20
    div rcx
    pop r11
    pop r10
    pop rsi
    pop rdi
    cmp rax,100000
    jb .fallback
    mov [net_tsc_per_ms],rax
    jmp .done
%else
    mov dx,[timer_port]
    test dx,dx
    jz .fallback
    in eax,dx
    and eax,0xffffff
    mov ebx,eax                         ; pm0
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r8,rax                          ; tsc0
    mov [net_tsc_base],rax
    mov dx,[timer_port]
.wait20:
    mov ecx,1000
.p:
    pause
    dec ecx
    jnz .p
    in eax,dx
    and eax,0xffffff
    sub eax,ebx
    and eax,0xffffff
    cmp eax,71591                       ; 20 ms @ 3,579,545 Hz
    jb .wait20
    mov r9d,eax
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r8
    mov rcx,3580
    mul rcx
    mov rcx,r9
    div rcx
    cmp rax,100000
    jb .fallback
    mov [net_tsc_per_ms],rax
    jmp .done
%endif
.fallback:
    rdtsc
    shl rdx,32
    or rax,rdx
    mov [net_tsc_base],rax
    mov qword [net_tsc_per_ms],2500000
.done:
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_now_ms() -> rax = monotonic milliseconds (pure RDTSC, zero VMEXITs!)
; Preserves all registers except rax.
; ----------------------------------------------------------------------------
net_now_ms:
    push rcx
    push rdx
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[net_tsc_base]
    xor edx,edx
    mov rcx,[net_tsc_per_ms]
    test rcx,rcx
    jz .tsc_fb
    div rcx
    pop rdx
    pop rcx
    ret
.tsc_fb:
    shr rax,21                          ; ~1 ms fallback
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; net_fmt_u8_dec(rdi=dst, eax=u8) -> rdi = advanced ptr (no NUL)
; ----------------------------------------------------------------------------
net_fmt_u8_dec:
    push rbx
    push rdx
    mov ebx,eax
    cmp ebx,100
    jb .lt100
    mov eax,ebx
    xor edx,edx
    mov ecx,100
    div ecx
    add al,'0'
    stosb
    mov ebx,edx
    mov eax,ebx
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    add dl,'0'
    mov al,dl
    stosb
    jmp .done
.lt100:
    cmp ebx,10
    jb .lt10
    mov eax,ebx
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    add dl,'0'
    mov al,dl
    stosb
    jmp .done
.lt10:
    mov al,bl
    add al,'0'
    stosb
.done:
    pop rdx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_fmt_ip(rdi=dst_buf, esi=ip_nbo) -> rax = ptr to NUL terminator
; Formats big-endian IPv4 dword as "A.B.C.D\0".
; ----------------------------------------------------------------------------
net_fmt_ip:
    push rbx
    push rcx
    push rdi
    mov ebx,esi
    movzx eax,bl
    call net_fmt_u8_dec
    mov al,'.'
    stosb
    shr ebx,8
    movzx eax,bl
    call net_fmt_u8_dec
    mov al,'.'
    stosb
    shr ebx,8
    movzx eax,bl
    call net_fmt_u8_dec
    mov al,'.'
    stosb
    shr ebx,8
    movzx eax,bl
    call net_fmt_u8_dec
    mov byte [rdi],0
    mov rax,rdi
    pop rdi
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_fmt_mac(rdi=dst_buf, rsi=mac6_ptr) -> rax = ptr to NUL terminator
; Formats 6-byte MAC as "AA:BB:CC:DD:EE:FF\0".
; ----------------------------------------------------------------------------
net_fmt_mac:
    push rbx
    push rcx
    push rdx
    push rsi
    xor ecx,ecx
.lp:
    movzx eax,byte [rsi+rcx]
    mov edx,eax
    shr eax,4
    and eax,0xf
    add al,'0'
    cmp al,'9'
    jbe .h1
    add al,7
.h1:
    stosb
    and edx,0xf
    mov al,dl
    add al,'0'
    cmp al,'9'
    jbe .h2
    add al,7
.h2:
    stosb
    inc ecx
    cmp ecx,6
    jae .done
    mov al,':'
    stosb
    jmp .lp
.done:
    mov byte [rdi],0
    mov rax,rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_arp_update(edi=ip_nbo, rsi=mac6_ptr)
; Clobbers only rax: net_ipv4_rx keeps its unicast flag in r8d across it.
; Updates or inserts (ip, mac) in the 16-entry ARP table.
; ----------------------------------------------------------------------------
net_arp_update:
    test edi,edi
    jz .ret
    cmp edi,0xffffffff
    je .ret
    test byte [rsi],1                   ; ignore multicast/broadcast source MAC
    jnz .ret
    push rbx
    push rcx
    push rdx
    push r12
    push r13
    push r14
    push r8                             ; scratch: best victim age
    mov r12d,edi                        ; ip
    mov r13,rsi                         ; mac6
    call net_now_ms
    mov r14d,eax                        ; now_ms (low 32)

    ; Pass 1: look for existing IP entry or first empty slot or oldest entry
    lea rbx,[net_arp_table]
    xor ecx,ecx
    mov rdx,-1                          ; best empty/victim ptr (-1 = none yet)
    xor r8d,r8d                         ; best age
.scan:
    cmp word [rbx+10],0
    je .is_empty
    cmp [rbx+0],r12d
    je .store                           ; exact IP match -> update in place
    mov eax,r14d
    sub eax,[rbx+12]                    ; age
    cmp rdx,-1
    je .take_vic
    cmp eax,r8d
    jbe .nxt
.take_vic:
    mov rdx,rbx
    mov r8d,eax
    jmp .nxt
.is_empty:
    mov rdx,rbx
    mov r8d,0xffffffff                  ; prefer empty over any valid entry
.nxt:
    add rbx,ARP_ENTRY_SIZE
    inc ecx
    cmp ecx,ARP_TABLE_SIZE
    jb .scan
    mov rbx,rdx
    cmp rbx,-1
    je .out
.store:
    mov [rbx+0],r12d
    mov eax,[r13+0]
    mov [rbx+4],eax
    mov ax,[r13+4]
    mov [rbx+8],ax
    mov word [rbx+10],1
    mov [rbx+12],r14d
.out:
    pop r8
    pop r14
    pop r13
    pop r12
    pop rdx
    pop rcx
    pop rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; net_arp_lookup(edi=ip_nbo, rsi=out_mac6) -> eax = 1 found / 0 miss
; ----------------------------------------------------------------------------
net_arp_lookup:
    cmp edi,0xffffffff
    jne .tbl
    mov dword [rsi+0],0xffffffff
    mov word [rsi+4],0xffff
    mov eax,1
    ret
.tbl:
    push rbx
    push rcx
    lea rbx,[net_arp_table]
    xor ecx,ecx
.lp:
    cmp word [rbx+10],0
    je .nxt
    cmp [rbx+0],edi
    je .hit
.nxt:
    add rbx,ARP_ENTRY_SIZE
    inc ecx
    cmp ecx,ARP_TABLE_SIZE
    jb .lp
    xor eax,eax
    pop rcx
    pop rbx
    ret
.hit:
    mov eax,[rbx+4]
    mov [rsi+0],eax
    mov ax,[rbx+8]
    mov [rsi+4],ax
    mov eax,1
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_eth_send(rdi=dst_mac6, esi=ethertype_hbo, rdx=payload, ecx=len) -> eax=1/0
; ----------------------------------------------------------------------------
net_eth_send:
    cmp ecx,1500
    ja .fail
    push rbx
    push r12
    push rsi
    push rdi
    lea r12,[net_tx_frame_buf]
    ; Dst MAC (6B)
    mov eax,[rdi+0]
    mov [r12+0],eax
    mov ax,[rdi+4]
    mov [r12+4],ax
    ; Src MAC (6B)
    mov eax,[net_mac+0]
    mov [r12+6],eax
    mov ax,[net_mac+4]
    mov [r12+10],ax
    ; EtherType (big-endian)
    mov eax,esi
    rol ax,8
    mov [r12+12],ax
    ; Payload
    mov ebx,ecx
    lea rdi,[r12+ETH_HDR_LEN]
    mov rsi,rdx
    rep movsb
    ; Transmit
    mov rdi,r12
    lea esi,[ebx+ETH_HDR_LEN]
    call net_tx_send
    pop rdi
    pop rsi
    pop r12
    pop rbx
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; net_arp_send_reply(rdi=target_mac6, esi=target_ip_nbo)
; ----------------------------------------------------------------------------
net_arp_send_reply:
    push rbx
    push r12
    mov r12,rdi                         ; target_mac6
    lea rbx,[net_arp_tx_buf]
    mov word [rbx+0],0x0100             ; HTYPE = 1 (Ethernet, BE)
    mov word [rbx+2],0x0008             ; PTYPE = 0x0800 (IPv4, BE)
    mov byte [rbx+4],6                  ; HLEN = 6
    mov byte [rbx+5],4                  ; PLEN = 4
    mov word [rbx+6],0x0200             ; OPER = 2 (Reply, BE)
    ; SHA = our MAC, SPA = our IP
    mov eax,[net_mac+0]
    mov [rbx+8],eax
    mov ax,[net_mac+4]
    mov [rbx+12],ax
    mov eax,[net_ip]
    mov [rbx+14],eax
    ; THA = target MAC, TPA = target IP
    mov eax,[r12+0]
    mov [rbx+18],eax
    mov ax,[r12+4]
    mov [rbx+22],ax
    mov [rbx+24],esi

    mov rdi,r12
    mov esi,ETH_TYPE_ARP
    mov rdx,rbx
    mov ecx,28
    call net_eth_send
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_arp_send_request(edi=target_ip_nbo)
; ----------------------------------------------------------------------------
net_arp_send_request:
    push rbx
    lea rbx,[net_arp_tx_buf]
    mov word [rbx+0],0x0100             ; HTYPE = 1
    mov word [rbx+2],0x0008             ; PTYPE = 0x0800
    mov byte [rbx+4],6
    mov byte [rbx+5],4
    mov word [rbx+6],0x0100             ; OPER = 1 (Request, BE)
    ; SHA = our MAC, SPA = our IP
    mov eax,[net_mac+0]
    mov [rbx+8],eax
    mov ax,[net_mac+4]
    mov [rbx+12],ax
    mov eax,[net_ip]
    mov [rbx+14],eax
    ; THA = 00:00:00:00:00:00, TPA = target IP
    mov dword [rbx+18],0
    mov word [rbx+22],0
    mov [rbx+24],edi

    lea rdi,[k_eth_bcast]
    mov esi,ETH_TYPE_ARP
    mov rdx,rbx
    mov ecx,28
    call net_eth_send
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_arp_announce() - Broadcast Gratuitous ARP for [net_ip]
; ----------------------------------------------------------------------------
net_arp_announce:
    cmp byte [net_up],0
    je .ret
    mov edi,[net_ip]
    test edi,edi
    jz .ret
    call net_arp_send_request
.ret:
    ret

; ----------------------------------------------------------------------------
; net_arp_resolve(edi=next_hop_ip_nbo, rsi=out_mac6) -> eax = 1 ok / 0 timeout
; ----------------------------------------------------------------------------
net_arp_resolve:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13,rsi
    call net_arp_lookup
    test eax,eax
    jnz .ok

    xor ebx,ebx                         ; attempt 0..2
.try:
    mov edi,r12d
    call net_arp_send_request
    call net_now_ms
    mov r14,rax
.wait:
    call net_poll_rx_only
    mov edi,r12d
    mov rsi,r13
    call net_arp_lookup
    test eax,eax
    jnz .ok
    call net_now_ms
    sub rax,r14
    cmp rax,120
    jb .wait
    inc ebx
    cmp ebx,3
    jb .try
    xor eax,eax
    jmp .done
.ok:
    mov eax,1
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_arp_rx(rdi=arp_pkt, esi=len)
; ----------------------------------------------------------------------------
net_arp_rx:
    cmp esi,28
    jb .ret
    cmp word [rdi+0],0x0100             ; Ethernet
    jne .ret
    cmp word [rdi+2],0x0008             ; IPv4
    jne .ret
    cmp byte [rdi+4],6
    jne .ret
    cmp byte [rdi+5],4
    jne .ret

    push rbx
    mov rbx,rdi
    ; Always learn sender (SPA, SHA) if SPA != 0
    mov edi,[rbx+14]
    lea rsi,[rbx+8]
    call net_arp_update

    ; If Request (OPER == 1) and TPA == our IP (and our IP != 0) -> reply!
    cmp word [rbx+6],0x0100
    jne .done
    mov eax,[net_ip]
    test eax,eax
    jz .done
    cmp eax,[rbx+24]
    jne .done
    lea rdi,[rbx+8]                     ; target_mac = requester SHA
    mov esi,[rbx+14]                    ; target_ip  = requester SPA
    call net_arp_send_reply
.done:
    pop rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; net_rx_dispatch(rdi=frame, esi=len)
; ----------------------------------------------------------------------------
net_rx_dispatch:
    cmp esi,ETH_HDR_LEN
    jb .ret
    cmp esi,1522
    ja .ret

    ; Check dst MAC == our MAC OR broadcast FF:FF:FF:FF:FF:FF
    mov eax,[rdi+0]
    cmp eax,[net_mac+0]
    jne .chk_bcast
    mov ax,[rdi+4]
    cmp ax,[net_mac+4]
    je .mac_ok
.chk_bcast:
    cmp dword [rdi+0],0xffffffff
    jne .ret
    cmp word [rdi+4],0xffff
    jne .ret
.mac_ok:
    movzx eax,word [rdi+12]             ; EtherType (BE)
    cmp ax,ETH_TYPE_ARP_BE
    je .do_arp
    cmp ax,ETH_TYPE_IPV4_BE
    je .do_ipv4
    ret
.do_arp:
    lea rdi,[rdi+ETH_HDR_LEN]
    sub esi,ETH_HDR_LEN
    jmp net_arp_rx
.do_ipv4:
    mov edx,esi
    sub edx,ETH_HDR_LEN
    lea rsi,[rdi+ETH_HDR_LEN]
    jmp net_ipv4_rx
.ret:
    ret

; ----------------------------------------------------------------------------
; net_poll_rx_only() - Non-reentrant RX frame drain (ARP/ICMP/UDP/TCP state)
; Safe to invoke inside DHCP wait, ARP resolve, tcp_send, and token generation!
; ----------------------------------------------------------------------------
net_poll_rx_only:
    cmp byte [net_up],0
    je .ret
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor ebx,ebx
.lp:
    cmp ebx,128
    jae .done
    lea rdi,[net_rx_frame_buf]
    mov esi,1600
    call net_rx_poll
    test eax,eax
    jz .done
    mov [net_rx_cur_len],eax
    lea rdi,[net_rx_frame_buf]
    mov esi,eax
    call net_rx_dispatch
    inc ebx
    jmp .lp
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; net_poll() - Full network stack tick (RX drain + TCP timers + HTTP dispatch)
; ----------------------------------------------------------------------------
net_poll:
    cmp byte [net_up],0
    je .ret
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call net_poll_rx_only
    call net_tcp_tick
    cmp byte [net_in_infer],0
    jne .done
    call net_tcp_dispatch_http
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; net_print_status() - Prints live NIC / IP / GW / Port / Packet stats
; ----------------------------------------------------------------------------
net_print_status:
    push rbx
    cmp byte [net_up],0
    jne .is_up
    say k_net_offline
    pop rbx
    ret
.is_up:
    say k_net_st0
    mov rdi,[net_name_ptr]
    call puts
    say k_net_st_mac
    lea rdi,[net_fmt_buf]
    lea rsi,[net_mac]
    call net_fmt_mac
    lea rdi,[net_fmt_buf]
    call puts
    say k_net_st_link
    call net_link_status
    lea rdi,[k_net_up]
    test eax,eax
    jnz .lk
    lea rdi,[k_net_down]
.lk:
    call puts
    call nl

    say k_net_st_ip
    lea rdi,[net_fmt_buf]
    mov esi,[net_ip]
    call net_fmt_ip
    lea rdi,[net_fmt_buf]
    call puts
    say k_net_st_port
    say k_net_st_gw
    lea rdi,[net_fmt_buf]
    mov esi,[net_gw]
    call net_fmt_ip
    lea rdi,[net_fmt_buf]
    call puts
    lea rdi,[k_net_dhcp_tag]
    cmp byte [net_dhcp_ok],0
    jne .dt
    lea rdi,[k_net_stat_tag]
.dt:
    call puts
    call nl

    cmp byte [http_token],0
    je .no_token
    say k_net_token
    say http_token
    jmp .token_end
.no_token:
    say k_net_no_token
.token_end:
    call nl
    say k_net_st_rx
    mov rax,[net_rx_pkts]
    call print_dec
    say k_net_st_tx
    mov rax,[net_tx_pkts]
    call print_dec
    say k_net_st_http
    mov rax,[http_req_count]
    call print_dec
    call nl
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_stack_init() - Initializes NIC, ARP/TCP tables, acquires DHCP/static IP
; ----------------------------------------------------------------------------
net_stack_init:
    push rbx
    push r12
    mov byte [net_up],0
    mov byte [net_dhcp_ok],0
    mov byte [net_in_infer],0
    mov dword [net_ip],0
    mov dword [net_mask],0
    mov dword [net_gw],0
    mov word [net_ip_id],1
    mov qword [net_pm_ticks],0
    mov qword [http_req_count],0
    mov qword [net_rx_pkts],0
    mov qword [net_tx_pkts],0

    ; Calibrate pure-RDTSC ms clock (zero VMEXITs in polling loops!)
    call net_calibrate_tsc
    call net_init
    test eax,eax
    jnz .nic_ok
    say k_net_no_nic
    xor eax,eax
    pop r12
    pop rbx
    ret

.nic_ok:
    call http_init_token

    ; Zero ARP table
    lea rdi,[net_arp_table]
    xor eax,eax
    mov ecx,(ARP_TABLE_SIZE * ARP_ENTRY_SIZE) / 8
    rep stosq

    ; Initialize TCP connection slots & bind per-slot RX/TX buffers
    call net_tcp_init

    mov byte [net_up],1

    ; Acquire IP via real DHCPv4 (or fall back cleanly to 192.168.1.250/24)
    say k_net_dhcp_start
    call net_dhcp_acquire
    call net_print_status
    mov eax,1
    pop r12
    pop rbx
    ret
