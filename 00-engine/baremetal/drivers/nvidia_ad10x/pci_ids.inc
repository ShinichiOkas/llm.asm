; ============================================================================
; drivers/nvidia_ad10x/pci_ids.inc - Supported NVIDIA Ada Lovelace (SM89) GPU Table
;
; Ada shares the nvidia_ga10x driver sources (FWSEC-FRTS -> SEC2 BooterLoad ->
; R610 gsp_ga10x.bin -> GMMU v2). The compile-time deltas, selected by
; -DGPU_TARGET_AD10X, are: AD102 BooterLoad/GspRmBoot bindata, the
; .fwsignature_ad10x ELF section, ADA_COMPUTE_A (0xC9C0) + ADA_A (0xC997),
; and QMD SASS_VERSION 0x89.
; ============================================================================

%macro GPU_SKU 5
    dd ((%2 << 16) | %1)
    dd %3
    dd (%4 - gpu_pci_id_table)
    dd (k_arch_sm89 - gpu_pci_id_table)
    dd (%5 - gpu_pci_id_table)
    dd 0
%endmacro

align 8, db 0
gpu_pci_id_table:
    ; --- AD102 Desktop (24 GB) - verified bare-metal on RTX 4090 10de:2684 ---
    GPU_SKU 0x10de, 0x2684, 1, k_sku_4090,   k_tdp_450w
    ; --- AD102 data center (48 GB): board with an ERoT, granted in ga10x_probe ---
    GPU_SKU 0x10de, 0x26b9, 1, k_sku_l40s,   k_tdp_350w
    ; --- AD104 data center (24 GB) ---
    GPU_SKU 0x10de, 0x27b8, 1, k_sku_l4,     k_tdp_72w
    dd 0, 0, 0, 0, 0, 0

k_sku_4090:    db ` GPU 0 :: RTX 4090 AD102 `,0
k_sku_l40s:    db ` GPU 0 :: L40S AD102 `,0
k_sku_l4:      db ` GPU 0 :: L4 AD104 `,0
k_sku_generic: db ` GPU 0 :: NVIDIA AD10x `,0

k_arch_sm89:   db `ARCH : Ada SM89 | GSP R610`,0
k_tdp_450w:    db `(BOOST 2X | 450W)`,0
k_tdp_350w:    db `(350W)`,0
k_tdp_72w:     db `(72W)`,0
