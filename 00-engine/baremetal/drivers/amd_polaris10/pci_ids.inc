; ============================================================================
; drivers/amd_polaris10/pci_ids.inc - Supported AMD Polaris (GCN4 / gfx803)
;
; Polaris 10/20/30 (Ellesmere) share one firmware set (polaris10_*.bin).
; Add a SKU by appending one GPU_SKU row. Flags: bit 0 = needs firmware.
; ============================================================================

%macro GPU_SKU 5
    dd ((%2 << 16) | %1)
    dd %3
    dd (%4 - gpu_pci_id_table)
    dd (k_arch_gfx803 - gpu_pci_id_table)
    dd (%5 - gpu_pci_id_table)
    dd 0
%endmacro

align 8, db 0
gpu_pci_id_table:
    ; --- Polaris 10 / 20 / 30 (Ellesmere): RX 470/480/570/580/590 ---
    GPU_SKU 0x1002, 0x67df, 1, k_sku_rx580,    k_tdp_185w
    GPU_SKU 0x1002, 0x6fdf, 1, k_sku_rx580sp,  k_tdp_185w
    GPU_SKU 0x1002, 0x67c4, 1, k_sku_wx7100,   k_tdp_130w
    GPU_SKU 0x1002, 0x67c7, 1, k_sku_wx5100,   k_tdp_75w
    dd 0, 0, 0, 0, 0, 0

k_sku_rx580:   db ` GPU 0 :: Radeon RX 470/480/570/580/590 Polaris10 `,0
k_sku_rx580sp: db ` GPU 0 :: Radeon RX 580 2048SP Polaris20 `,0
k_sku_wx7100:  db ` GPU 0 :: Radeon Pro WX 7100 Polaris10 `,0
k_sku_wx5100:  db ` GPU 0 :: Radeon Pro WX 5100 Polaris10 `,0

k_arch_gfx803: db `ARCH : GCN4 gfx803 | MEC direct-load`,0
k_tdp_185w:    db `(185W)`,0
k_tdp_130w:    db `(130W)`,0
k_tdp_75w:     db `(75W)`,0
