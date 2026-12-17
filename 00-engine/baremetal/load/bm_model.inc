; ============================================================================
; load/bm_model.inc - bmload's hand-off record and manifest entry layouts.
;
; bm_model (80 bytes, one per loaded file, in bmload's bm_models[]):
;   +0  base     host physical address of byte 0 (identity-mapped in boot
;                services; one AllocatePages(EfiLoaderData) range)
;   +8  size     GGUF bytes: ENV_GGUF_SIZE for the qwen35 engine, rsi for
;                dense gg_parse
;   +16 pages    4 KiB pages allocated
;   +24 flags    BM_F_*
;   +28 parser   BM_PARSER_*
;   +32 sha256   digest as computed over [base, base+size)
;   +64 xfer_ms  transfer time, +68 hash_ms  sha256 time, +72 reserved
; ============================================================================
%define BM_BASE         0
%define BM_SIZE         8
%define BM_PAGES        16
%define BM_FLAGS        24
%define BM_PARSER       28
%define BM_SHA256       32
%define BM_XFER_MS      64
%define BM_HASH_MS      68
%define BM_MODEL_SIZE   80

%define BM_F_RECEIVED   1
%define BM_F_SHA_OK     2
%define BM_F_PARSED     4

%define BM_PARSER_NONE   0
%define BM_PARSER_DENSE  1               ; kernels/sm86/dense/gguf_loader.asm gg_parse
%define BM_PARSER_QWEN35 2               ; kernels/sm86/qwen35-moe/gguf_qwen35.asm gg_open

; Manifest entry (tests/bmload_manifest.py writes manifest.inc):
;   +0 bytes (u64), +8 sha256 (32 B), +40 parser (u32), +44 reserved,
;   +48 name (NUL-terminated, 80 B)
%define LM_BYTES        0
%define LM_SHA256       8
%define LM_PARSER       40
%define LM_NAME         48
%define LM_NAME_CAP     80
%define LM_SIZE         128
