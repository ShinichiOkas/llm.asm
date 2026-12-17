; ============================================================================
; drivers/net_e1000/e1000.inc - Pure x86-64 NASM Intel e1000/e1000e NIC Driver
;
; Implements hal/net_ops.inc for Intel 82540EM (8086:100E — QEMU/Proxmox),
; 82574L (8086:10D3 — e1000e), 82545EM (8086:100F), 82543GC (8086:1004), and
; the I219 PCH LAN family (NET_PCI_F_PCH in hal/net_pci_ids.inc).
; Zero Linux, zero interrupts (pure polling Ring-0), full 64-bit DMA PA rings.
; ============================================================================

; Intel e1000 MMIO Register Offsets (BAR0, mapped UC by build_tables)
%define E1000_CTRL          0x0000
%define E1000_STATUS        0x0008
%define E1000_EERD          0x0014
%define E1000_ICR           0x00C0
%define E1000_IMS           0x00D0
%define E1000_IMC           0x00D8
%define E1000_RCTL          0x0100
%define E1000_TCTL          0x0400
%define E1000_TIPG          0x0410
%define E1000_RDBAL         0x2800
%define E1000_RDBAH         0x2804
%define E1000_RDLEN         0x2808
%define E1000_RDH           0x2810
%define E1000_RDT           0x2818
%define E1000_TDBAL         0x3800
%define E1000_TDBAH         0x3804
%define E1000_TDLEN         0x3808
%define E1000_TDH           0x3810
%define E1000_TDT           0x3818
%define E1000_MTA_BASE      0x5200
%define E1000_RAL0          0x5400
%define E1000_RAH0          0x5404
; PCH LAN (I219): offsets and bits as FreeBSD sys/dev/e1000 e1000_regs.h,
; e1000_defines.h and e1000_ich8lan.h (BSD-3-Clause, see e1000_pch_bringup)
%define E1000_CTRL_EXT      0x0018
%define E1000_FEXTNVM3      0x003C
%define E1000_FEXTNVM7      0x00E4
%define E1000_TXDCTL0       0x3828
%define E1000_TARC0         0x3840
%define E1000_RFCTL         0x5008
%define E1000_H2ME          0x5B50
%define E1000_FWSM          0x5B54
%define E1000_FWSM_FW_VALID         0x8000
%define E1000_FWSM_ULP_CFG_DONE     0x0400
%define E1000_H2ME_ULP              0x0800
%define E1000_H2ME_ENFORCE_SETTINGS 0x1000
%define E1000_CTRL_LANPHYPC_OVERRIDE 0x00010000
%define E1000_CTRL_LANPHYPC_VALUE   0x00020000
%define E1000_CTRL_EXT_LPCD         0x00000004
%define E1000_CTRL_EXT_FORCE_SMBUS  0x00000800
%define E1000_CTRL_EXT_PHYPDEN      0x00100000
%define E1000_FEXTNVM3_PHY_CFG_MASK 0x0C000000
%define E1000_FEXTNVM3_PHY_CFG_50MS 0x08000000
%define E1000_FEXTNVM7_DISABLE_SMB_PERST 0x20
%define E1000_RFCTL_NFSW_DIS        0x40
%define E1000_RFCTL_NFSR_DIS        0x80

; Control / Status / Ring bitmasks
%define E1000_CTRL_LRST     (1 << 3)
%define E1000_CTRL_ASDE     (1 << 5)
%define E1000_CTRL_SLU      (1 << 6)
%define E1000_CTRL_RST      (1 << 26)
%define E1000_CTRL_VME      (1 << 30)
%define E1000_CTRL_PHY_RST  (1 << 31)
%define E1000_STATUS_LU     (1 << 1)

; RCTL: EN(1<<1) | BAM(1<<15) | BSIZE_2048(0<<16) | SECRC(1<<26)
%define E1000_RCTL_VAL      0x04008002
; TCTL: EN(1<<1) | PSP(1<<3) | CT=0x10(<<4) | COLD=0x40(<<12)
%define E1000_TCTL_VAL      0x0004010A
; TIPG: IPGT=10 | IPGR1=8(<<10) | IPGR2=6(<<20)
%define E1000_TIPG_VAL      0x0060200A

; TX descriptor command flags: EOP(1) | IFCS(2) | RS(8)
%define E1000_TXD_CMD       0x0B
%define E1000_DESC_DD       0x01
%define E1000_RXD_EOP       0x02

; ----------------------------------------------------------------------------
; e1000_delay_ms(edi = milliseconds) - bounded wait using ACPI PM timer
; ----------------------------------------------------------------------------
e1000_delay_ms:
    push rbx
    push rcx
    push rdx
    mov dx,[timer_port]
    test dx,dx
    jz .fallback
    mov eax,edi
    imul eax,3580                       ; ~3,579.545 ticks/ms
    mov ebx,eax
    in eax,dx
    and eax,0xffffff
    mov ecx,eax
.pm_lp:
    push rcx
    mov ecx,500
.pm_p:
    pause
    dec ecx
    jnz .pm_p
    pop rcx
    in eax,dx
    and eax,0xffffff
    sub eax,ecx
    and eax,0xffffff
    cmp eax,ebx
    jb .pm_lp
    jmp .done
.fallback:
    mov ecx,edi
    shl ecx,16
.fb_lp:
    pause
    dec ecx
    jnz .fb_lp
.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; e1000_eerd_word(rdi=bar0, esi=word_addr) -> eax=u16 word (or -1 on timeout)
; Supports both 82540EM (addr<<8, done=bit4) and 82574L (addr<<2, done=bit1).
; ----------------------------------------------------------------------------
e1000_eerd_word:
    push rcx
    push rdx
    mov eax,esi
    mov edx,0x10                        ; 82540EM DONE bit = bit 4
    cmp dword [net_pci_id],0x10d38086   ; 82574L e1000e?
    jne .sh8
    shl eax,2
    mov edx,0x02                        ; 82574L DONE bit = bit 1
    jmp .start
.sh8:
    shl eax,8
.start:
    or eax,1                            ; START bit
    mov [rdi+E1000_EERD],eax
    mov ecx,200000
.poll:
    mov eax,[rdi+E1000_EERD]
    test eax,edx
    jnz .ok
    pause
    dec ecx
    jnz .poll
    mov eax,-1
    jmp .ret
.ok:
    shr eax,16
    and eax,0xffff
.ret:
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; e1000_init() -> eax = 1 ready, 0 if reset or MAC discovery failed
; ----------------------------------------------------------------------------
e1000_init:
    push r12
    push r13
    push r14
    mov r14,[net_mmio]

    ; PCH LAN: no MAC reset; leave ULP, then the MAC the NVM autoload left.
    test byte [net_pci_flags],NET_PCI_F_PCH
    jz .classic
    mov rdi,r14
    call e1000_pch_bringup
    test eax,eax
    jz .no_nic
    jmp .mac_ready
.classic:
    ; Capture pre-reset MAC from RAL0/RAH0 if firmware already loaded it.
    mov eax,[r14+E1000_RAL0]
    mov edx,[r14+E1000_RAH0]
    and edx,0xffff
    mov [net_mac+0],eax
    mov [net_mac+4],dx

    ; Mask interrupts and issue software reset (CTRL.RST).
    mov dword [r14+E1000_IMC],0xffffffff
    mov dword [r14+E1000_IMS],0
    mov eax,[r14+E1000_ICR]             ; read-to-clear pending ICR

    mov eax,[r14+E1000_CTRL]
    or eax,E1000_CTRL_RST
    mov [r14+E1000_CTRL],eax
    mov edi,10
    call e1000_delay_ms

    ; Wait for CTRL.RST self-clear (bounded)
    mov ecx,100000
.wait_rst:
    test dword [r14+E1000_CTRL],E1000_CTRL_RST
    jz .rst_ok
    pause
    dec ecx
    jnz .wait_rst
    jmp .no_nic
.rst_ok:
    ; Disable interrupts again after reset
    mov dword [r14+E1000_IMC],0xffffffff
    mov dword [r14+E1000_IMS],0
    mov eax,[r14+E1000_ICR]

    ; Set Link Up (SLU | ASDE), clear LRST / VME / PHY_RST
    mov eax,[r14+E1000_CTRL]
    and eax,~(E1000_CTRL_LRST | E1000_CTRL_VME | E1000_CTRL_PHY_RST)
    or eax,(E1000_CTRL_SLU | E1000_CTRL_ASDE)
    mov [r14+E1000_CTRL],eax
    mov edi,10
    call e1000_delay_ms

    ; Prefer post-reset RAL0/RAH0, then the saved MAC, then EEPROM.
    mov eax,[r14+E1000_RAL0]
    mov edx,[r14+E1000_RAH0]
    and edx,0xffff
    mov ecx,eax
    or ecx,edx
    jz .chk_saved_mac
    mov [net_mac+0],eax
    mov [net_mac+4],dx
    jmp .mac_ready

.chk_saved_mac:
    mov eax,[net_mac+0]
    movzx edx,word [net_mac+4]
    or eax,edx
    jnz .mac_ready

    ; Fallback: read EEPROM words 0, 1, 2 via EERD
    mov rdi,r14
    xor esi,esi
    call e1000_eerd_word
    cmp eax,-1
    je .no_nic
    mov [net_mac+0],ax

    mov rdi,r14
    mov esi,1
    call e1000_eerd_word
    cmp eax,-1
    je .no_nic
    mov [net_mac+2],ax

    mov rdi,r14
    mov esi,2
    call e1000_eerd_word
    cmp eax,-1
    je .no_nic
    mov [net_mac+4],ax

.mac_ready:
    ; Program RAL0 / RAH0 (with AV bit 31 set) so unicast filter matches our MAC
    mov eax,[net_mac+0]
    mov [r14+E1000_RAL0],eax
    movzx eax,word [net_mac+4]
    or eax,0x80000000
    mov [r14+E1000_RAH0],eax

    ; Zero 128-entry Multicast Table Array (MTA)
    xor ecx,ecx
.clr_mta:
    mov dword [r14+E1000_MTA_BASE+rcx*4],0
    inc ecx
    cmp ecx,128
    jb .clr_mta

    ; Initialize the RX ring with identity-mapped 64-bit DMA addresses.
    lea r12,[net_rx_ring]
    lea r13,[net_rx_bufs]
    xor ecx,ecx
.init_rx:
    mov [r12+0],r13                     ; 64-bit physical buffer address
    mov qword [r12+8],0                 ; length=0, cksum=0, status=0, errors=0, special=0
    add r12,16
    add r13,NET_PKT_BUF_STRIDE
    inc ecx
    cmp ecx,NET_RX_DESC_CNT
    jb .init_rx
    sfence

    lea rax,[net_rx_ring]
    mov [r14+E1000_RDBAL],eax
    shr rax,32
    mov [r14+E1000_RDBAH],eax
    mov dword [r14+E1000_RDLEN],NET_RX_DESC_CNT * 16
    mov dword [r14+E1000_RDH],0
    mov dword [r14+E1000_RDT],NET_RX_DESC_CNT - 1
    mov dword [net_rx_cur],0
    mov dword [r14+E1000_RCTL],E1000_RCTL_VAL

    ; 7. Initialize 32-descriptor TX Ring (status=DD so all slots start free)
    lea r12,[net_tx_ring]
    lea r13,[net_tx_bufs]
    xor ecx,ecx
.init_tx:
    mov [r12+0],r13                     ; 64-bit physical buffer address
    mov qword [r12+8],0
    mov byte [r12+12],E1000_DESC_DD     ; mark descriptor ready/free
    add r12,16
    add r13,NET_PKT_BUF_STRIDE
    inc ecx
    cmp ecx,NET_TX_DESC_CNT
    jb .init_tx
    sfence

    lea rax,[net_tx_ring]
    mov [r14+E1000_TDBAL],eax
    shr rax,32
    mov [r14+E1000_TDBAH],eax
    mov dword [r14+E1000_TDLEN],NET_TX_DESC_CNT * 16
    mov dword [r14+E1000_TDH],0
    mov dword [r14+E1000_TDT],0
    mov dword [net_tx_cur],0
    mov dword [r14+E1000_TIPG],E1000_TIPG_VAL
    mov dword [r14+E1000_TCTL],E1000_TCTL_VAL

    mov eax,1

.done:
    pop r14
    pop r13
    pop r12
    ret
.no_nic:
    xor eax,eax
    jmp .done

; ----------------------------------------------------------------------------
; e1000_pch_bringup(rdi = BAR0) -> eax = 1 ready (net_mac set), 0 failed.
;
; Provenance. The comments and the assembly are this project's own and are
; under the repository's MIT license. The start-up sequence (which registers,
; in which order, with which waits) and the I219 device-id table
; (hal/net_pci_ids.inc) follow the FreeBSD em(4) driver, sys/dev/e1000
; (SPDX BSD-3-Clause; the notice is reproduced below), as does
; shared/net/drivers/i219.asm. Each step names its FreeBSD counterpart as
; file:function.
;
; PCH LAN (I219) without a MAC reset: after a platform reset the MAC holds
; its NVM-loaded defaults (MAC address in RAL0/RAH0), but the PHY may have
; been left in ULP (ultra low power) by the previous OS. In order:
;   - interrupts masked, receive and transmit off
;   - ULP exit [e1000_ich8lan.c:e1000_disable_ulp_lpt_lp, force = true]:
;     ME firmware valid (FWSM.FW_VALID): H2ME.ULP cleared with
;     ENFORCE_SETTINGS, then up to 250 x 10 ms for FWSM.ULP_CFG_DONE to
;     clear, then ENFORCE_SETTINGS cleared. FreeBSD returns -E1000_ERR_PHY on
;     the timeout; here the bring-up fails and the NIC is not used.
;     No ME: the LANPHYPC toggle [e1000_toggle_lanphypc_pch_lpt: FEXTNVM3
;     PHY config counter 50 ms, LANPHYPC override with value 0 for 1 ms,
;     then up to 20 x 5 ms for CTRL_EXT.LPCD, then 30 ms], SMBus mode
;     unforced in the MAC (CTRL_EXT.FORCE_SMBUS) and FEXTNVM7
;     DISABLE_SMB_PERST cleared [e1000_disable_ulp_lpt_lp, no-ME branch].
;   - CTRL_EXT bit 22 and PHYPDEN, TXDCTL(0) bit 22, TARC(0) bits 23, 24,
;     26 and 27, RFCTL NFSW_DIS | NFSR_DIS
;     [e1000_ich8lan.c:e1000_initialize_hw_bits_ich8lan]
;   - the MAC address from RAL0/RAH0 [e1000_mac.c:e1000_read_mac_addr_generic];
;     a zero or multicast/broadcast address fails the bring-up
;   - link: CTRL.SLU set, LRST / VME / PHY_RST clear
;     [e1000_ich8lan.c:e1000_setup_copper_link_ich8lan], then up to 6 s for
;     STATUS.LU (only logged if it times out: net_link_status reports it)
; Not done: SMBus mode unforced in the PHY (CV_SMB_CTRL over MDIC) and the
; other PHY-side ULP clean-up of the no-ME branch, the MAC / PHY reset, and
; K1 / PLL / EEE configuration. -DE1000_PCH_DEBUG prints the registers.
;
; The FreeBSD notice:
;   Copyright (c) 2001-2020, Intel Corporation
;   All rights reserved.
;
;   Redistribution and use in source and binary forms, with or without
;   modification, are permitted provided that the following conditions are met:
;
;   1. Redistributions of source code must retain the above copyright notice,
;   this list of conditions and the following disclaimer.
;
;   2. Redistributions in binary form must reproduce the above copyright
;   notice, this list of conditions and the following disclaimer in the
;   documentation and/or other materials provided with the distribution.
;
;   3. Neither the name of the Intel Corporation nor the names of its
;   contributors may be used to endorse or promote products derived from
;   this software without specific prior written permission.
;
;   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
;   AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
;   IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
;   ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
;   LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
;   CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
;   SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
;   INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
;   CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
;   ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
;   POSSIBILITY OF SUCH DAMAGE.
; ----------------------------------------------------------------------------
%ifdef E1000_PCH_DEBUG
%macro PCHF 2
    say %1
    mov eax,[rbx+%2]                    ; 32-bit MMIO read
    call hex
%endmacro
%macro PCH_DUMP 0
    PCHF k_pch_ctrl,E1000_CTRL
    PCHF k_pch_status,E1000_STATUS
    PCHF k_pch_ctrlext,E1000_CTRL_EXT
    PCHF k_pch_fwsm,E1000_FWSM
    PCHF k_pch_h2me,E1000_H2ME
    PCHF k_pch_ral,E1000_RAL0
    PCHF k_pch_rah,E1000_RAH0
    call nl
%endmacro
%else
%define PCH_DUMP
%endif
e1000_pch_bringup:
    push rbx
    push r12
    mov rbx,rdi
    mov dword [rbx+E1000_IMC],0xffffffff
    mov dword [rbx+E1000_IMS],0
    mov eax,[rbx+E1000_ICR]
    mov dword [rbx+E1000_RCTL],0
    mov dword [rbx+E1000_TCTL],0
    PCH_DUMP
    test dword [rbx+E1000_FWSM],E1000_FWSM_FW_VALID
    jz .no_me
    ; ME: request ULP off and wait (250 x 10 ms) for ULP_CFG_DONE to clear
    ; [e1000_ich8lan.c:e1000_disable_ulp_lpt_lp, ME branch, force]
    mov eax,[rbx+E1000_H2ME]
    and eax,~E1000_H2ME_ULP
    or eax,E1000_H2ME_ENFORCE_SETTINGS
    mov [rbx+E1000_H2ME],eax
    mov r12d,250
.me_wait:
    test dword [rbx+E1000_FWSM],E1000_FWSM_ULP_CFG_DONE
    jz .me_done
    mov edi,10
    call e1000_delay_ms
    dec r12d
    jnz .me_wait
    lea rdi,[k_pch_me_tmo]              ; the PHY never left ULP
    jmp .fail
.me_done:
    mov eax,[rbx+E1000_H2ME]
    and eax,~E1000_H2ME_ENFORCE_SETTINGS
    mov [rbx+E1000_H2ME],eax
    lea rdi,[k_pch_me]
    call puts
    jmp .ulp_done
.no_me:
    ; No ME: LANPHYPC toggle [e1000_ich8lan.c:e1000_toggle_lanphypc_pch_lpt]:
    ; PHY config counter 50 ms, LANPHYPC overridden low for 1 ms
    mov eax,[rbx+E1000_FEXTNVM3]
    and eax,~E1000_FEXTNVM3_PHY_CFG_MASK
    or eax,E1000_FEXTNVM3_PHY_CFG_50MS
    mov [rbx+E1000_FEXTNVM3],eax
    mov eax,[rbx+E1000_CTRL]
    or eax,E1000_CTRL_LANPHYPC_OVERRIDE
    and eax,~E1000_CTRL_LANPHYPC_VALUE
    mov [rbx+E1000_CTRL],eax
    mov eax,[rbx+E1000_STATUS]          ; flush
    mov edi,1
    call e1000_delay_ms
    mov eax,[rbx+E1000_CTRL]
    and eax,~E1000_CTRL_LANPHYPC_OVERRIDE
    mov [rbx+E1000_CTRL],eax
    mov r12d,21                         ; up to 21 x 5 ms for CTRL_EXT.LPCD
.lpcd:
    mov edi,5
    call e1000_delay_ms
    test dword [rbx+E1000_CTRL_EXT],E1000_CTRL_EXT_LPCD
    jnz .lpcd_ok
    dec r12d
    jnz .lpcd
.lpcd_ok:
    mov edi,30
    call e1000_delay_ms
    ; SMBus mode unforced in the MAC, DISABLE_SMB_PERST cleared
    ; [e1000_disable_ulp_lpt_lp, no-ME branch]
    mov eax,[rbx+E1000_CTRL_EXT]
    and eax,~E1000_CTRL_EXT_FORCE_SMBUS
    mov [rbx+E1000_CTRL_EXT],eax
    mov eax,[rbx+E1000_FEXTNVM7]
    and eax,~E1000_FEXTNVM7_DISABLE_SMB_PERST
    mov [rbx+E1000_FEXTNVM7],eax
    lea rdi,[k_pch_lanphypc]
    call puts
.ulp_done:
    ; [e1000_ich8lan.c:e1000_initialize_hw_bits_ich8lan]
    mov eax,[rbx+E1000_CTRL_EXT]
    or eax,(1 << 22) | E1000_CTRL_EXT_PHYPDEN
    mov [rbx+E1000_CTRL_EXT],eax
    or dword [rbx+E1000_TXDCTL0],(1 << 22)
    or dword [rbx+E1000_TARC0],(1 << 23) | (1 << 24) | (1 << 26) | (1 << 27)
    or dword [rbx+E1000_RFCTL],E1000_RFCTL_NFSW_DIS | E1000_RFCTL_NFSR_DIS
    ; MAC from the NVM autoload, read back now that the PHY is out of ULP
    ; [e1000_mac.c:e1000_read_mac_addr_generic]
    mov eax,[rbx+E1000_RAL0]
    mov edx,[rbx+E1000_RAH0]
    and edx,0xffff
    mov ecx,eax
    or ecx,edx
    jz .bad_mac                         ; all zero
    test al,1
    jnz .bad_mac                        ; multicast, including broadcast
    mov [net_mac+0],eax
    mov [net_mac+4],dx
    ; link up, speed/duplex from the PHY
    ; [e1000_ich8lan.c:e1000_setup_copper_link_ich8lan]
    mov eax,[rbx+E1000_CTRL]
    and eax,~(E1000_CTRL_LRST | E1000_CTRL_VME | E1000_CTRL_PHY_RST)
    or eax,E1000_CTRL_SLU
    mov [rbx+E1000_CTRL],eax
    mov r12d,600
.link:
    test dword [rbx+E1000_STATUS],E1000_STATUS_LU
    jnz .link_ok
    mov edi,10
    call e1000_delay_ms
    dec r12d
    jnz .link
    lea rdi,[k_pch_nolink]
    call puts
.link_ok:
    PCH_DUMP
    mov eax,1
.out:
    pop r12
    pop rbx
    ret
.bad_mac:
    lea rdi,[k_pch_badmac]
.fail:
    call puts
    PCH_DUMP
    xor eax,eax
    jmp .out

k_pch_me:       db `I219: ULP off via ME\r\n`,0
k_pch_me_tmo:   db `I219: ME did not clear ULP_CFG_DONE in 2.5 s, NIC not used\r\n`,0
k_pch_lanphypc: db `I219: LANPHYPC toggled, SMBus released\r\n`,0
k_pch_badmac:   db `I219: no valid MAC in RAL0/RAH0, NIC not used\r\n`,0
k_pch_nolink:   db `I219: no link after 6 s\r\n`,0
%ifdef E1000_PCH_DEBUG
k_pch_ctrl:     db ` I219 CTRL=`,0
k_pch_status:   db ` STATUS=`,0
k_pch_ctrlext:  db ` CTRL_EXT=`,0
k_pch_fwsm:     db ` FWSM=`,0
k_pch_h2me:     db ` H2ME=`,0
k_pch_ral:      db ` RAL0=`,0
k_pch_rah:      db ` RAH0=`,0
%endif

; ----------------------------------------------------------------------------
; e1000_rx_poll(rdi=dst_buf, esi=max_len) -> eax = frame_len or 0
; Non-blocking! Zero MMIO reads when RX ring is empty.
; ----------------------------------------------------------------------------
e1000_rx_poll:
    push rbx
    push r12
    push r13
    mov r12,rdi                         ; dst_buf
    mov r13d,esi                        ; max_len
.again:
    mov ebx,[net_rx_cur]
    mov eax,ebx
    shl eax,4
    lea rdx,[net_rx_ring]
    add rdx,rax                         ; rdx = &rx_ring[cur]
    lfence
    movzx eax,byte [rdx+12]             ; status
    test al,E1000_DESC_DD
    jz .none

    movzx ecx,word [rdx+8]              ; frame length
    movzx r8d,byte [rdx+13]             ; errors
    mov r9d,eax                         ; save status (check EOP)

    ; Copy payload if valid single-descriptor Ethernet frame
    xor r10d,r10d                       ; copied_len = 0
    test r9b,E1000_RXD_EOP
    jz .recycle
    test r8b,r8b
    jnz .recycle
    cmp ecx,14
    jb .recycle
    cmp ecx,1522
    ja .recycle
    cmp ecx,r13d
    cmova ecx,r13d
    mov r10d,ecx

    mov rax,rbx
    shl rax,11                          ; idx * 2048
    lea rsi,[net_rx_bufs]
    add rsi,rax
    mov rdi,r12
    rep movsb
    inc qword [net_rx_pkts]

.recycle:
    mov qword [rdx+8],0                 ; clear length/status/errors for HW reuse
    sfence
    mov r11,[net_mmio]
    mov [r11+E1000_RDT],ebx             ; return descriptor ebx to hardware
    lea eax,[ebx+1]
    and eax,NET_RX_DESC_MASK
    mov [net_rx_cur],eax

    test r10d,r10d
    jz .again                           ; skipped bad/runt frame, check next
    mov eax,r10d
    pop r13
    pop r12
    pop rbx
    ret

.none:
    pop r13
    pop r12
    pop rbx
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; e1000_tx_send(rdi=frame_ptr, esi=len) -> eax = 1 ok / 0 busy or invalid
; ----------------------------------------------------------------------------
e1000_tx_send:
    cmp esi,14
    jb .fail
    cmp esi,1518
    ja .fail

    push rbx
    push rcx
    push rsi
    push rdi
    push r12

    mov ebx,[net_tx_cur]
    mov eax,ebx
    shl eax,4
    lea r12,[net_tx_ring]
    add r12,rax                         ; r12 = &tx_ring[cur]

    ; Wait briefly for TX slot DD bit (usually already 1)
    mov ecx,200000
.wait_dd:
    lfence
    test byte [r12+12],E1000_DESC_DD
    jnz .slot_ok
    pause
    dec ecx
    jnz .wait_dd
    pop r12
    pop rdi
    pop rsi
    pop rcx
    pop rbx
.fail:
    xor eax,eax
    ret

.slot_ok:
    ; Copy frame into DMA TX buffer
    mov rax,rbx
    shl rax,11                          ; idx * 2048
    lea rdx,[net_tx_bufs]
    add rdx,rax
    mov rcx,rsi                         ; len (zero-extended from esi)
    mov rsi,rdi                         ; src = frame_ptr
    mov rdi,rdx                         ; dst = net_tx_bufs[idx]
    mov edx,ecx                         ; save len
    rep movsb

    ; Fill descriptor and ring TDT doorbell
    mov [r12+8],dx                      ; length
    mov byte [r12+10],0                 ; cso
    mov byte [r12+11],E1000_TXD_CMD     ; EOP | IFCS | RS
    mov byte [r12+12],0                 ; clear DD status
    mov byte [r12+13],0                 ; css
    mov word [r12+14],0                 ; special
    sfence

    lea eax,[ebx+1]
    and eax,NET_TX_DESC_MASK
    mov [net_tx_cur],eax
    mov rdx,[net_mmio]
    mov [rdx+E1000_TDT],eax
    inc qword [net_tx_pkts]

    pop r12
    pop rdi
    pop rsi
    pop rcx
    pop rbx
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; e1000_link_status() -> eax = 1 link up, 0 down
; ----------------------------------------------------------------------------
e1000_link_status:
    xor eax,eax
    mov rdx,[net_mmio]
    test dword [rdx+E1000_STATUS],E1000_STATUS_LU
    setnz al
    ret

align 4, db 0
e1000_ops:
    dd e1000_init - e1000_ops, e1000_rx_poll - e1000_ops
    dd e1000_tx_send - e1000_ops, e1000_link_status - e1000_ops
