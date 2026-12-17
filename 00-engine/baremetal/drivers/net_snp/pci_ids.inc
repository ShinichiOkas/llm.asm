; ============================================================================
; drivers/net_snp/pci_ids.inc - NICs the SNP driver will use, in preference
; order (the first one with an SNP wins). Ids are matched on the PCI device
; under the SNP's device path.
; ============================================================================

%macro NET_SKU 3
    dd ((%2 << 16) | %1)
    dd 0
    dd (%3 - net_pci_id_table)
    dd 0
%endmacro

align 8, db 0
net_pci_id_table:
    NET_SKU 0x1d6a, 0x94c0, k_nic_aqc113    ; Marvell AQtion AQC113CS 10G
    NET_SKU 0x8086, 0x15f3, k_nic_i225v     ; Intel I225-V 2.5G
    NET_SKU 0x8086, 0x10d3, k_nic_82574l    ; QEMU e1000e
    NET_SKU 0x8086, 0x100e, k_nic_82540em   ; QEMU e1000
    dd 0, 0, 0, 0

k_nic_aqc113:  db `AQC113 (SNP)`,0
k_nic_i225v:   db `I225-V (SNP)`,0
k_nic_82574l:  db `e1000e (SNP)`,0
k_nic_82540em: db `e1000 (SNP)`,0
