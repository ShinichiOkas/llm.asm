; ============================================================================
; hal/net_pci_ids.inc - Supported bare-metal Ethernet controllers
; ============================================================================

; NET_SKU vendor, device, name, ops, bar_index [, flags]
%macro NET_SKU 5-6 0
    dd ((%2 << 16) | %1)
    dd %5 | ((%6) << 8)
    dd (%3 - net_pci_id_table)
    dd (%4 - net_pci_id_table)
%endmacro

align 8, db 0
net_pci_id_table:
    NET_SKU 0x8086, 0x100e, k_nic_e1000,  e1000_ops,    0
    NET_SKU 0x8086, 0x10d3, k_nic_e1000e, e1000_ops,    0
    NET_SKU 0x8086, 0x100f, k_nic_e1000,  e1000_ops,    0
    NET_SKU 0x8086, 0x1004, k_nic_e1000,  e1000_ops,    0
    NET_SKU 0x10ec, 0x8168, k_nic_8168h,  rtl8168h_ops, 2
    ; Intel I219 (PCH LAN), the E1000_DEV_ID_PCH_*_I219_* ids of FreeBSD
    ; sys/dev/e1000/e1000_hw.h (BSD-3-Clause, notice in drivers/net_e1000/e1000.inc)
    NET_SKU 0x8086, 0x156f, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; SPT_I219_LM
    NET_SKU 0x8086, 0x1570, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; SPT_I219_V
    NET_SKU 0x8086, 0x15b7, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; SPT_I219_LM2
    NET_SKU 0x8086, 0x15b8, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; SPT_I219_V2
    NET_SKU 0x8086, 0x15b9, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; LBG_I219_LM3
    NET_SKU 0x8086, 0x15d7, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; SPT_I219_LM4
    NET_SKU 0x8086, 0x15d8, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; SPT_I219_V4
    NET_SKU 0x8086, 0x15e3, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; SPT_I219_LM5
    NET_SKU 0x8086, 0x15d6, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; SPT_I219_V5
    NET_SKU 0x8086, 0x15bd, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CNP_I219_LM6
    NET_SKU 0x8086, 0x15be, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CNP_I219_V6
    NET_SKU 0x8086, 0x15bb, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CNP_I219_LM7
    NET_SKU 0x8086, 0x15bc, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CNP_I219_V7
    NET_SKU 0x8086, 0x15df, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ICP_I219_LM8
    NET_SKU 0x8086, 0x15e0, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ICP_I219_V8
    NET_SKU 0x8086, 0x15e1, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ICP_I219_LM9
    NET_SKU 0x8086, 0x15e2, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ICP_I219_V9
    NET_SKU 0x8086, 0x0d4e, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CMP_I219_LM10
    NET_SKU 0x8086, 0x0d4f, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CMP_I219_V10
    NET_SKU 0x8086, 0x0d4c, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CMP_I219_LM11
    NET_SKU 0x8086, 0x0d4d, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CMP_I219_V11
    NET_SKU 0x8086, 0x0d53, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CMP_I219_LM12
    NET_SKU 0x8086, 0x0d55, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; CMP_I219_V12
    NET_SKU 0x8086, 0x15fb, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; TGP_I219_LM13
    NET_SKU 0x8086, 0x15fc, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; TGP_I219_V13
    NET_SKU 0x8086, 0x15f9, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; TGP_I219_LM14
    NET_SKU 0x8086, 0x15fa, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; TGP_I219_V14
    NET_SKU 0x8086, 0x15f4, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; TGP_I219_LM15
    NET_SKU 0x8086, 0x15f5, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; TGP_I219_V15
    NET_SKU 0x8086, 0x1a1e, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ADL_I219_LM16
    NET_SKU 0x8086, 0x1a1f, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ADL_I219_V16
    NET_SKU 0x8086, 0x1a1c, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ADL_I219_LM17
    NET_SKU 0x8086, 0x1a1d, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ADL_I219_V17
    NET_SKU 0x8086, 0x550c, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ADL_I219_LM19
    NET_SKU 0x8086, 0x550d, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ADL_I219_V19
    NET_SKU 0x8086, 0x550a, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; MTP_I219_LM18
    NET_SKU 0x8086, 0x550b, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; MTP_I219_V18
    NET_SKU 0x8086, 0x550e, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; LNL_I219_LM20
    NET_SKU 0x8086, 0x550f, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; LNL_I219_V20
    NET_SKU 0x8086, 0x5510, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; LNL_I219_LM21
    NET_SKU 0x8086, 0x5511, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; LNL_I219_V21
    NET_SKU 0x8086, 0x0dc7, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; RPL_I219_LM22
    NET_SKU 0x8086, 0x0dc8, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; RPL_I219_V22
    NET_SKU 0x8086, 0x0dc5, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; RPL_I219_LM23
    NET_SKU 0x8086, 0x0dc6, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; RPL_I219_V23
    NET_SKU 0x8086, 0x57a0, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ARL_I219_LM24
    NET_SKU 0x8086, 0x57a1, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; ARL_I219_V24
    NET_SKU 0x8086, 0x57b3, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; PTP_I219_LM25
    NET_SKU 0x8086, 0x57b4, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; PTP_I219_V25
    NET_SKU 0x8086, 0x57b5, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; PTP_I219_LM26
    NET_SKU 0x8086, 0x57b6, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; PTP_I219_V26
    NET_SKU 0x8086, 0x57b7, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; PTP_I219_LM27
    NET_SKU 0x8086, 0x57b8, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; PTP_I219_V27
    NET_SKU 0x8086, 0x57b9, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; NVL_I219_LM29
    NET_SKU 0x8086, 0x57ba, k_nic_i219,   e1000_ops,    0, NET_PCI_F_PCH  ; NVL_I219_V29
    dd 0, 0, 0, 0

k_nic_e1000:  db `e1000`,0
k_nic_e1000e: db `e1000e`,0
k_nic_8168h:  db `RTL8168H`,0
k_nic_i219:   db `I219 (PCH LAN)`,0
