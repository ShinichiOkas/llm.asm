%ifndef R610_STRUCTS
%define R610_STRUCTS
%define MCTP_HEADER 0xc0000001
%define NVDM_HEADER 0x2510de7e
%define RPC_VERSION 0x03000000
%define RPC_SIGNATURE 0x43505256
%define RPC_CONTINUATION 71
%define RPC_ALLOC 103
%define RPC_CONTROL 76
%define RPC_SET_PD 54
%define PERF_BOOST_2X 0x20800a9a
%define HS_BINARY 0x1027
%define WPR_MAGIC 0xdc3aae21371a60b3
%define WPR_BYTES 256
%define LIBOS_BYTES 32
%define ARGS_BYTES 152
%define SYSTEM_BYTES 952
%define STATIC_BYTES 1600
%define CHANNEL_BYTES 376
%define SET_PD_BYTES 48
; Native layout view used by transport, decoders and external NASM callers.
struc R610_TX
    .version: resd 1
    .size: resd 1
    .msg_size: resd 1
    .count: resd 1
    .write: resd 1
    .flags: resd 1
    .rx_offset: resd 1
    .entries: resd 1
endstruc
struc R610_MCTP
    .mctp: resd 1
    .nvdm: resd 1
    .checksum: resd 1
    .seq: resd 1
endstruc
struc R610_RPC
    .version: resd 1
    .signature: resd 1
    .length: resd 1
    .function: resd 1
    .result: resd 1
    .private_result: resd 1
    .seq: resd 1
    .gfid: resd 1
endstruc
struc R610_WPR
    .magic: resq 1
    .revision: resq 1
    .radix_dma: resq 1
    .fw_size: resq 1
    .boot_dma: resq 1
    .boot_size: resq 1
    .code: resq 1
    .data: resq 1
    .manifest: resq 1
    .signature_dma: resq 1
    .signature_size: resq 1
    .reserved_start: resq 1
    .non_wpr: resq 1
    .non_wpr_size: resq 1
    .wpr_start: resq 1
    .heap: resq 1
    .heap_size: resq 1
    .image: resq 1
    .boot: resq 1
    .frts: resq 1
    .frts_size: resq 1
    .end: resq 1
    .fb_size: resq 1
    .vga: resq 1
    .vga_size: resq 1
    .boot_count: resq 1
    .boot_union: resb 32
    .vf_count: resb 1
    .flags: resb 1
    .pad: resw 1
    .pmu_reserved: resd 1
    .verified: resq 1
endstruc
%define STATIC_REGION_COUNT 320
%define STATIC_REGION_ARRAY 328
%define STATIC_REGION_BYTES 56
%define STATIC_FB_LENGTH 1344
%define STATIC_BAR1_PDE 1504
%define STATIC_BAR2_PDE 1512
%define STATIC_CLIENT 1544
%define STATIC_DEVICE 1548
%define STATIC_SUBDEVICE 1552
%define STATIC_WPR_LAYOUT 1576
%macro api 1
%ifndef GUEST
    global %1
%endif
%1:
%endmacro
%endif
%ifndef GUEST
bits 64
default rel
section .text
%endif
