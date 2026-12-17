; ============================================================================
; drivers/nvidia_ga10x/pci_ids.inc - Supported NVIDIA Ampere (SM86) GPU Table
;
; All GA102 / GA104 / GA106 / GA107 GPUs share the SM86 ISA and R610 gsp_ga10x.bin
; GSP firmware path. Add new Ampere PCI IDs by appending one GPU_SKU row.
; ============================================================================

%macro GPU_SKU 5
    dd ((%2 << 16) | %1)
    dd %3
    dd (%4 - gpu_pci_id_table)
    dd (k_arch_sm86 - gpu_pci_id_table)
    dd (%5 - gpu_pci_id_table)
    dd 0
%endmacro

align 8, db 0
gpu_pci_id_table:
    ; --- GA102 Desktop & Workstation (24 GB / 12 GB / 10 GB / 48 GB) ---
    GPU_SKU 0x10de, 0x2204, 1, k_sku_3090,   k_tdp_350w
    GPU_SKU 0x10de, 0x2203, 1, k_sku_3090ti, k_tdp_450w
    GPU_SKU 0x10de, 0x2208, 1, k_sku_3080ti, k_tdp_350w
    GPU_SKU 0x10de, 0x220a, 1, k_sku_3080_12,k_tdp_350w
    GPU_SKU 0x10de, 0x2206, 1, k_sku_3080,   k_tdp_320w
    GPU_SKU 0x10de, 0x2216, 1, k_sku_3080,   k_tdp_320w
    GPU_SKU 0x10de, 0x2230, 1, k_sku_a6000,  k_tdp_300w
    GPU_SKU 0x10de, 0x2231, 1, k_sku_a5000,  k_tdp_230w
    GPU_SKU 0x10de, 0x2232, 1, k_sku_a4500,  k_tdp_200w
    GPU_SKU 0x10de, 0x2235, 3, k_sku_a40,    k_tdp_300w
    ; --- GA104 / GA106 Desktop & Workstation (8 GB / 12 GB / 16 GB) ---
    GPU_SKU 0x10de, 0x2482, 1, k_sku_3070ti, k_tdp_290w
    GPU_SKU 0x10de, 0x2484, 1, k_sku_3070,   k_tdp_220w
    GPU_SKU 0x10de, 0x2488, 1, k_sku_3070,   k_tdp_220w
    GPU_SKU 0x10de, 0x2486, 1, k_sku_3060ti, k_tdp_200w
    GPU_SKU 0x10de, 0x2489, 1, k_sku_3060ti, k_tdp_200w
    GPU_SKU 0x10de, 0x24b0, 1, k_sku_a4000,  k_tdp_140w
    GPU_SKU 0x10de, 0x2503, 1, k_sku_3060,   k_tdp_170w
    GPU_SKU 0x10de, 0x2504, 1, k_sku_3060,   k_tdp_170w
    ; --- GA107 Laptop (RTX 3050 Mobile, 4 GB; OEM power varies) ---
    GPU_SKU 0x10de, 0x25a2, 1, k_sku_3050_mobile, k_tdp_mobile
    ; --- GA104 Laptop (16 GB / 8 GB) ---
    GPU_SKU 0x10de, 0x249c, 1, k_sku_3080m,  k_tdp_140w
    dd 0, 0, 0, 0, 0, 0

k_sku_3090:    db ` GPU 0 :: RTX 3090 GA102 `,0
k_sku_3090ti:  db ` GPU 0 :: RTX 3090 Ti GA102 `,0
k_sku_3080ti:  db ` GPU 0 :: RTX 3080 Ti GA102 `,0
k_sku_3080_12: db ` GPU 0 :: RTX 3080 12G GA102 `,0
k_sku_3080:    db ` GPU 0 :: RTX 3080 GA102 `,0
k_sku_a6000:   db ` GPU 0 :: RTX A6000 GA102 `,0
k_sku_a5000:   db ` GPU 0 :: RTX A5000 GA102 `,0
k_sku_a4500:   db ` GPU 0 :: RTX A4500 GA102 `,0
k_sku_a40:     db ` GPU 0 :: NVIDIA A40 GA102 `,0
k_sku_3070ti:  db ` GPU 0 :: RTX 3070 Ti GA104 `,0
k_sku_3070:    db ` GPU 0 :: RTX 3070 GA104 `,0
k_sku_3060ti:  db ` GPU 0 :: RTX 3060 Ti GA104 `,0
k_sku_a4000:   db ` GPU 0 :: RTX A4000 GA104 `,0
k_sku_3060:    db ` GPU 0 :: RTX 3060 GA106 `,0
k_sku_3050_mobile: db ` GPU 0 :: RTX 3050 Laptop GA107 `,0
k_sku_3080m:   db ` GPU 0 :: RTX 3080 Laptop GA104M `,0
k_sku_generic: db ` GPU 0 :: NVIDIA GA10x `,0

k_arch_sm86:   db `ARCH : Ampere SM86 | GSP R610`,0
k_tdp_450w:    db `(BOOST 2X | 450W)`,0
k_tdp_350w:    db `(BOOST 2X | 350W)`,0
k_tdp_320w:    db `(BOOST 2X | 320W)`,0
k_tdp_300w:    db `(BOOST 2X | 300W)`,0
k_tdp_290w:    db `(BOOST 2X | 290W)`,0
k_tdp_230w:    db `(BOOST 2X | 230W)`,0
k_tdp_220w:    db `(BOOST 2X | 220W)`,0
k_tdp_200w:    db `(BOOST 2X | 200W)`,0
k_tdp_170w:    db `(BOOST 2X | 170W)`,0
k_tdp_140w:    db `(BOOST 2X | 140W)`,0
k_tdp_mobile:  db `(MOBILE | OEM TDP VARIES)`,0
