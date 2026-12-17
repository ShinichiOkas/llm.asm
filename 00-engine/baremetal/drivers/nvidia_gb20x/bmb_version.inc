; BM-B version table: every value that depends on the GSP firmware release.
; BMB_FW=610 (primary, 610.43.02) or BMB_FW=570 (fallback, 570.144), chosen at
; build time. Sources: 09-bmb-design sections 1.3, 1.5, 3.2, 3.4; sizes and
; offsets measured with tests/bmb_blobs.py and the Clang oracle.

%ifndef BMB_FW
%define BMB_FW 610
%endif

%if BMB_FW == 610
%define FW_NAME '610.43.02'
%define FW_VERSION_BYTES 10             ; .fwversion "610.43.02",0
%define GSP_ELF_BYTES 84277400
%define FWIMAGE_BYTES 84226048          ; .fwimage, file offset FWIMAGE_OFF
%define FMC_BYTES 287304
%define RMBOOT_BYTES 290816
%define RMDESC_BYTES 92                 ; RM_RISCV_UCODE_DESC v6
; OG610 kern_fsp_gh100.c:1404-1446: ALIGN(0x220000 + pmuReserved, 128 KiB).
%define FRTS_VIDMEM_OFFSET 0x1BC0000
; OG610 pmu/kern_pmu.c:66-127: ALIGN(0x950000 + 0x1040000 + 0x1000, 128 KiB).
%define PMU_RESERVED 0x19A0000
; OG610 g_kernel_gsp_nvoc.h:1881-1882 (kgspGetNonWprHeapSize_b5d989).
%define NONWPR_HEAP 0x300000
%define FMC_PARAMS_BYTES 88             ; GSP_FMC_BOOT_PARAMS, oracle 610
%define RMARGS_BYTES 152                ; GSP_ARGUMENTS_CACHED, oracle 610
; The CMDQ is pre-filled with SET_SYSTEM_INFO and SET_REGISTRY before the COT
; (NV r535/gsp.c:2216-2220). Only the 610 transport (16-byte element) exists here.
%define QUEUE_PREFILL 1
%elif BMB_FW == 570
%define FW_NAME '570.144'
%define FW_VERSION_BYTES 8              ; .fwversion "570.144",0
%define GSP_ELF_BYTES 63571696
%define FWIMAGE_BYTES 63541248
%define FMC_BYTES 199240
%define RMBOOT_BYTES 200704
%define RMDESC_BYTES 84                 ; RM_RISCV_UCODE_DESC v5
; NV fsp/gh100.c:227 ALIGN(0x220000 + 0x1820000, 2 MiB); TG ip.py:347.
%define FRTS_VIDMEM_OFFSET 0x1C00000
%define PMU_RESERVED 0x1820000          ; NV r570/rm.c:42-50
%define NONWPR_HEAP 0x220000            ; NV r570/rm.c:42-50
%define FMC_PARAMS_BYTES 80             ; GSP_FMC_BOOT_PARAMS, oracle 570
%define RMARGS_BYTES 72                 ; GSP_ARGUMENTS_CACHED, oracle 570
; 570 uses an 80-byte queue element (oracle); its transport is not written,
; so the 570 build leaves the CMDQ empty and stops before GSP-RM RPCs.
%define QUEUE_PREFILL 0
%if BMB_STEP >= 6
%error "BMB_FW=570 has no 570 RPC transport yet: build S2, S3 or S4 only"
%endif
%else
%error "BMB_FW must be 610 or 570"
%endif

; Synthetic blob sizes for blob-free QEMU CI (strictly gated on BMB_SIM).
%ifdef BMB_SIM_BLOBS
%ifndef BMB_SIM
%error "BMB_SIM_BLOBS is a QEMU simulation test seam and requires BMB_SIM"
%endif
%define GSP_ELF_BYTES 16384
%define FWIMAGE_BYTES 8192
%define FMC_BYTES 4096
%define RMBOOT_BYTES 4096
%endif

; Release-independent values (both 570 and 610).
%define FWIMAGE_OFF 0x40                ; .fwimage file offset in both ELFs
%define SIG_BYTES 4096                  ; .fwsignature_gb20x
%define GSP_FW_HEAP 0x8700000           ; OG610 kernel_gsp.c:6417-6470; TG ip.py:473
%define FRTS_BYTES 0x100000             ; NV gsp/gh100.c:163; TG ip.py:474
%define VGA_WORKSPACE 0x20000           ; OG610 kernel_gsp_gh100.c:326
%define COT_VERSION 2                   ; GB202: NV fsp/gb202.c:32; TG ip.py:347
%define WPR_MAGIC_VALUE 0xdc3aae21371a60b3 ; gsp_fw_wpr_meta.h:212 (570 and 610)
%define WPR_REVISION 1                  ; gsp_fw_wpr_meta.h:211
; RM_RISCV_UCODE_DESC fields read from RMDESC.BIN (oracle, same in 570/610).
%define DESC_APP_VERSION 28
%define DESC_MANIFEST_OFFSET 32
%define DESC_MONITOR_DATA_OFFSET 40
%define DESC_MONITOR_CODE_OFFSET 48

; Page counts of the GPU-visible buffers (section 1.2).
%define FRAMES ((FWIMAGE_BYTES + 4095) / 4096)
%define RADIX_LEAF ((FRAMES + 511) / 512)
%define RADIX_MID ((RADIX_LEAF + 511) / 512)
%define RADIX_PAGES (1 + RADIX_MID + RADIX_LEAF)
; GSP.ELF is read at host+ELF_SHIFT so that .fwimage starts on a page.
%define ELF_SHIFT (4096 - FWIMAGE_OFF)
%define ELF_PAGES ((ELF_SHIFT + GSP_ELF_BYTES + 4095) / 4096)
