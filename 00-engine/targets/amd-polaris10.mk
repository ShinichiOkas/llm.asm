# Target profile: AMD Polaris 10/20/30 (Ellesmere, GCN4, gfx803)
# Target SKUs: RX 470/480/570/580/590 (67DF), RX 580 2048SP (6FDF), Pro WX 7100 (67C4), WX 5100 (67C7)
# Status: BARE-METAL BRING-UP (UEFI): one card at its boot clocks, HAL and the gfx803 kernel test pack.
#   No Linux-static userland and no engine yet.
# Notes:
#   - The UEFI GOP option ROM posts the ASIC; the driver direct-loads RLC + MEC microcode,
#     programs one MEC HQD (no KIQ/HWS, VMID 0) and runs a hand-encoded gfx803 smoke kernel.
#   - Microcode comes from linux-firmware: $(AMD_FW_DIR)/polaris10_{rlc,mec}.bin[.zst|.xz]
#   - See 00-engine/PORTING_POLARIS.md.

TARGET_NAME       := amd-polaris10
GPU_VENDOR        := amd
GPU_ISA           := gfx803
GPU_DRIVER        := amd_polaris10
GSP_FIRMWARE      ?=
AMD_FW_DIR        ?= /lib/firmware/amdgpu
BAREMETAL_DEFINES := -DGPU_TARGET_POLARIS
BAREMETAL_EFI     := 1
UNPORTED_BINS     := asm-llm-gpu qwen35 multi-arch asm-llm-server llm-asm asm-llm-gpu-os
