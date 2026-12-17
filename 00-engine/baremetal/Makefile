SHELL := /bin/bash
export TMPDIR := $(CURDIR)/build

TARGET ?= nvidia-ga10x
include ../targets/$(TARGET).mk

# Ada (AD10x) shares the Ampere driver sources; only its PCI table lives in drivers/nvidia_ad10x.
GPU_DRIVER_SRC ?= $(GPU_DRIVER)
GSP_CHIP ?= GA102
TARGET_DEFINES := $(filter -DGPU_TARGET_%,$(BAREMETAL_DEFINES))
DRV_DIR := drivers/$(GPU_DRIVER_SRC)
# SASS kernel pack directory; Ada (sm89) runs the binary-compatible sm86 pack.
KERNEL_DIR := $(or $(GPU_KERNEL_DIR),$(GPU_ISA))
GPU := r610_rpc radix3 vbios_fwsec gmmu_v2
OBJECTS := $(addprefix build/,$(addsuffix .o,$(GPU)))
FIRMWARE ?= $(GSP_FIRMWARE)
MODEL ?= /mnt/ssd/models/qwen3-0.6b/asm-q8_0/qwen3-0.6b-q8_0-fp16s.asmbin
GGUF ?=
ISO_OUT ?= build/llm-asm-$(TARGET).iso
USB_OUT ?= build/llm-asm-$(TARGET)-usb.img
NVIDIA ?= build/open-gpu-kernel-modules-610.43.02
NVPROBE := build/nvprobe

.PHONY: all qwen35-efi iso usb-img media boot verify test-net clean fuzz fuzz-replay nvprobe nvprobe-audit bmnet bmnet-test netprobe netprobe-test bmload test-bmload bmload-test bmb-media bmb-blobs-test bmb bmb-audit bmb-audit-all bmb-sim-m1 bmb-sim-m2 ehsim ehsim-test m3blob m3sim m3hw m3hw-audit m5blob m5sim m5sim-test m5hw m5hw-audit

NET_DEPS := $(wildcard hal/*.inc drivers/net_*/*.inc drivers/usb_xhci/*.inc net/*.inc)

ifeq ($(GPU_DRIVER),amd_polaris10)
# AMD Polaris: one EFI image with the RLC/MEC/SDMA/SMC microcode linked in, no ESP payloads.
AMD_FW_DIR ?= /lib/firmware/amdgpu
POLARIS_FW := $(addprefix build/polaris10_,$(addsuffix .bin,rlc mec ce pfp me sdma sdma1 smc smc_sk k_smc k2_smc))

all: build/BOOTX64.EFI

build/polaris10_%.bin: | build
	@src="$(AMD_FW_DIR)/polaris10_$*.bin"; \
	if [ -f "$$src" ]; then cp -f "$$src" $@; \
	elif [ -f "$$src.zst" ]; then zstd -q -d -f "$$src.zst" -o $@; \
	elif [ -f "$$src.xz" ]; then xz -d -c "$$src.xz" > $@; \
	else echo "missing $$src[.zst|.xz]: install linux-firmware or set AMD_FW_DIR"; exit 1; fi

# gfx803 kernel pack (llvm-mc with the AMDGPU target)
GFX803_SRC := ../kernels/gfx803/decode_base.s ../kernels/gfx803/decode_qwen35.s
# One run writes both files: the .bin owns the recipe and the .inc follows it,
# so make -j never starts build_gfx803.py twice.
build/gfx803_kernels.bin: $(GFX803_SRC) ../tools/build_gfx803.py | build
	python3 ../tools/build_gfx803.py $(GFX803_SRC) build/
build/gfx803_kernels.inc: build/gfx803_kernels.bin ;

build/gfx803_tests.bin: build/gfx803_kernels.inc ../tools/gfx803_testpack.py
	python3 ../tools/gfx803_testpack.py build/gfx803_kernels.inc $@

build/BOOTX64.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* drivers/nvidia_ga10x/*.asm tests/*.inc) $(NET_DEPS) $(POLARIS_FW) build/gfx803_kernels.bin build/gfx803_kernels.inc build/gfx803_tests.bin build/nasm.flags
	nasm -Wall -Werror $(EFI_RELOC_FLAGS) $(BAREMETAL_DEFINES) $(NASMFLAGS) -f bin $< -o $@
else
all: build/BOOTX64.EFI build/libgpu.so
endif

build:
	mkdir -p $@

build/manifest.inc: tests/fixtures.py $(MODEL) $(FIRMWARE) | build
	python3 $< "$(MODEL)" "$(FIRMWARE)"

# Stamp so that switching TARGET (GA102 <-> AD102 bindata) regenerates the blobs and the EFI.
build/.gsp-chip-$(GSP_CHIP): | build
	rm -f build/.gsp-chip-*
	touch $@

build/ga102_blobs.inc: tests/extract_ga102_blobs.py build/.gsp-chip-$(GSP_CHIP) | build
	python3 $< "$(NVIDIA)" $@ $(GSP_CHIP)

OS_DEPS := $(wildcard os/*.inc)

.PHONY: build/nasm.flags.force
build/nasm.flags: build/nasm.flags.force | build
	@printf '%s\n' '$(TARGET) $(BAREMETAL_DEFINES) $(NASMFLAGS)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

# The flat EFI loader uses intentional absolute relocations, including in its PE fixups.
EFI_RELOC_FLAGS := -w-reloc-abs-dword -w-reloc-abs-qword

ifneq ($(GPU_DRIVER),amd_polaris10)
build/BOOTX64.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* drivers/$(GPU_DRIVER)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc build/nasm.flags
	nasm -Wall -Werror $(EFI_RELOC_FLAGS) $(TARGET_DEFINES) $(NASMFLAGS) -f bin $< -o $@
endif

qwen35/build/qwen35_bm.bin: qwen35/Makefile qwen35/bm_qwen35_main.asm qwen35/bm_qwen35.ld \
		../../shared/tokenizer.asm ../../shared/constants.inc \
		gpu_strings.inc build/.gsp-chip-$(GSP_CHIP) \
		$(wildcard ../kernels/$(KERNEL_DIR)/qwen35-moe/*.asm ../kernels/$(KERNEL_DIR)/qwen35-moe/*.inc)
	$(MAKE) -C qwen35 GPU_ISA=$(KERNEL_DIR) TARGET_DEFINES="$(TARGET_DEFINES)"

build/BOOTX64_QWEN35.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* drivers/$(GPU_DRIVER)/* tests/*.inc) $(NET_DEPS) $(OS_DEPS) qwen35/build/qwen35_bm.bin build/manifest.inc build/ga102_blobs.inc build/nasm.flags
	nasm -Wall -Werror $(EFI_RELOC_FLAGS) $(BAREMETAL_DEFINES) $(NASMFLAGS) -f bin $< -o $@

qwen35-efi: build/BOOTX64_QWEN35.EFI

iso: build/BOOTX64_QWEN35.EFI
	@if [ -z "$(GGUF)" ]; then echo "Usage: make iso GGUF=/path/to/model.gguf [PLE_GGUF=/path/to/ple.gguf] [TARGET=nvidia-ga10x] [ISO_OUT=out.iso]"; exit 1; fi
	bash qwen35/pack_iso.sh "$(GGUF)" "$(ISO_OUT)" build/BOOTX64_QWEN35.EFI build/GSP.DAT "$(PLE_GGUF)"

usb-img: build/BOOTX64_QWEN35.EFI
	@if [ -z "$(GGUF)" ]; then echo "Usage: make usb-img GGUF=/path/to/model.gguf [PLE_GGUF=/path/to/ple.gguf] [TARGET=nvidia-ga10x] [USB_OUT=out-usb.img]"; exit 1; fi
	bash qwen35/pack_usb.sh "$(GGUF)" "$(USB_OUT)" build/BOOTX64_QWEN35.EFI build/GSP.DAT "$(PLE_GGUF)"

# TARGET_DEFINES selects the target's GSP signature section in radix3.asm; the chip stamp
# rebuilds these objects when TARGET switches between GA102 and AD102.

# Read-only GPU probe. One FAT image boots as El Torito media and as a GPT USB
# disk, laid out like tests/media.sh. Per-directory nasm.flags tracks NASMFLAGS
# so switching e.g. -DPROBE_VENDOR=... always rebuilds the EFI and images.
nvprobe: $(NVPROBE)/nvprobe.iso $(NVPROBE)/nvprobe.img nvprobe-audit

.PHONY: $(NVPROBE)/nasm.flags.force
$(NVPROBE)/nasm.flags: $(NVPROBE)/nasm.flags.force
	mkdir -p $(NVPROBE)
	@printf '%s\n' '$(NASMFLAGS)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(NVPROBE)/BOOTX64.EFI: tests/nvprobe.asm efi_header.inc $(NVPROBE)/nasm.flags
	mkdir -p $(NVPROBE)/optical
	nasm -Werror $(NASMFLAGS) -f bin $< -o $@

nvprobe-audit: $(NVPROBE)/BOOTX64.EFI tests/test_nvprobe_ro.py
	python3 tests/test_nvprobe_ro.py $(NVPROBE)/BOOTX64.EFI "$(NASMFLAGS)"

$(NVPROBE)/optical/esp.img: $(NVPROBE)/BOOTX64.EFI
	rm -f $@
	truncate -s 4M $@
	mkfs.fat -F 12 -n NVPROBE $@ >/dev/null
	mmd -i $@ ::/EFI ::/EFI/BOOT
	mcopy -i $@ $< ::/EFI/BOOT/

$(NVPROBE)/nvprobe.iso: $(NVPROBE)/optical/esp.img
	xorriso -as mkisofs -quiet -V NVPROBE -e esp.img -no-emul-boot -o $@ $(NVPROBE)/optical

$(NVPROBE)/nvprobe.img: $(NVPROBE)/optical/esp.img
	rm -f $@
	truncate -s 6M $@
	sgdisk -o -n 1:2048:+4M -t 1:ef00 -c 1:NVPROBE $@ >/dev/null
	dd if=$< of=$@ bs=1M seek=1 conv=notrunc status=none


# Bare-metal network images (firmware UEFI SNP by default; IPXE_EFI is strictly opt-in for AQC113/I225-V).
IPXE_EFI ?=

.PHONY: build/ipxe.flag.force
build/%/optical/ipxe.flag: build/ipxe.flag.force
	mkdir -p $(@D)
	@printf '%s\n' '$(IPXE_EFI)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

build/%/optical/esp.img: build/%/BOOTX64.EFI build/%/optical/ipxe.flag $(IPXE_EFI)
	mkdir -p $(@D)
	rm -f $@
	truncate -s 4M $@
	mkfs.fat -F 12 -n LLMASM $@ >/dev/null
	mmd -i $@ ::/EFI ::/EFI/BOOT
	mcopy -i $@ $< ::/EFI/BOOT/
	@if [ -n "$(IPXE_EFI)" ]; then mmd -i $@ ::/EFI/NET && mcopy -i $@ $(IPXE_EFI) ::/EFI/NET/IPXE.EFI; fi

build/%/boot.iso: build/%/optical/esp.img
	xorriso -as mkisofs -quiet -V LLMASM -e esp.img -no-emul-boot -o $@ $(<D)

build/%/boot.img: build/%/optical/esp.img
	rm -f $@
	truncate -s 6M $@
	sgdisk -o -n 1:2048:+4M -t 1:ef00 -c 1:LLMASM $@ >/dev/null
	dd if=$< of=$@ bs=1M seek=1 conv=notrunc status=none


# M0a standalone UEFI SNP/PCI network diagnostic (tests/netprobe.asm); IPXE_EFI is strictly opt-in.
NETPROBE_DEFS ?=
NETPROBE_TAG ?=
NETPROBE := build/netprobe$(NETPROBE_TAG)

netprobe: $(NETPROBE)/boot.iso $(NETPROBE)/boot.img

netprobe-test: $(NETPROBE)/boot.iso
	python3 tests/net_qemu.py $< $(NETPROBE)/qemu.log --nic e1000 --rom --until "Hold: any key" --timeout 180
	grep -q 'VERDICT fw_snp=[1-9].*fw_rxtx=8086:100E' $(NETPROBE)/qemu.log

.PHONY: $(NETPROBE)/nasm.flags.force
$(NETPROBE)/nasm.flags: $(NETPROBE)/nasm.flags.force
	mkdir -p $(NETPROBE)
	@printf '%s\n' '$(NETPROBE_DEFS)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(NETPROBE)/BOOTX64.EFI: tests/netprobe.asm efi_header.inc $(NETPROBE)/nasm.flags
	mkdir -p $(@D)
	nasm -Werror $(NETPROBE_DEFS) -f bin $< -o $@

# M4a LAN API, network slice (bmnet.asm): net/ on a UEFI SNP, mock engine.
BMNET_DEFS ?=
BMNET_TAG ?=
BMNET := build/bmnet$(BMNET_TAG)

bmnet: $(BMNET)/boot.iso $(BMNET)/boot.img

bmnet-test: $(BMNET)/boot.iso
	python3 tests/net_qemu.py $< $(BMNET)/qemu.log --nic e1000 --rom --fwd 18080 \
	  --on "Serving on port 8080" --run "python3 tests/bmnet_check.py http://127.0.0.1:18080 --log $(BMNET)/qemu.log" \
	  --send q --until "ResetSystem(cold)" --timeout 180

.PHONY: $(BMNET)/nasm.flags.force
$(BMNET)/nasm.flags: $(BMNET)/nasm.flags.force
	mkdir -p $(BMNET)
	@printf '%s\n' '$(BMNET_DEFS)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(BMNET)/BOOTX64.EFI: bmnet.asm efi_header.inc hal/net_ops.inc $(wildcard drivers/net_snp/*.inc net/*.inc) $(BMNET)/nasm.flags
	mkdir -p $(@D)
	nasm -Werror $(BMNET_DEFS) -f bin $< -o $@

.PRECIOUS: build/%/optical/esp.img build/%/optical/ipxe.flag

# M4b model loader (bmload.asm): GGUF over HTTP into RAM, sha256, upstream parser.
BMLOAD_SERVER ?= 10.0.2.2:8471
BMLOAD_FILES ?= $(HOME)/models/Qwen3-0.6B-Q8_0.gguf $(HOME)/models/Qwen3.5-35B-A3B-Q4_K_M.gguf
BMLOAD_DEFS ?=
BMLOAD_TAG ?=
BMLOAD := build/bmload$(BMLOAD_TAG)
GEN := build/bmload-gen
SPLIT := awk -f load/split_sections.awk

bmload: $(BMLOAD)/boot.iso $(BMLOAD)/boot.img

$(GEN)/q35_text.inc: ../kernels/sm86/qwen35-moe/gguf_qwen35.asm load/split_sections.awk
	mkdir -p $(@D)
	$(SPLIT) -v text=$@ -v bss=$(GEN)/q35_bss.inc $<

$(GEN)/dense_text.inc: ../kernels/sm86/dense/gguf_loader.asm load/split_sections.awk
	mkdir -p $(@D)
	$(SPLIT) -v text=$@ -v bss=$(GEN)/dense_bss.inc $<
	sed -i.bak 's/^    dq %5, 0$$/    dq PREFERRED_BASE+%5-image, 0 ; [bmload] rebased/' $@ && rm -f $@.bak
	grep -q 'bmload\] rebased' $@

.PHONY: $(BMLOAD)/manifest.force $(BMLOAD)/nasm.flags.force
$(BMLOAD)/manifest.key: $(BMLOAD)/manifest.force
	mkdir -p $(@D)
	@echo '$(BMLOAD_SERVER) $(BMLOAD_FILES)' | cmp -s - $@ || echo '$(BMLOAD_SERVER) $(BMLOAD_FILES)' > $@

$(BMLOAD)/nasm.flags: $(BMLOAD)/nasm.flags.force
	mkdir -p $(BMLOAD)
	@printf '%s\n' '$(BMLOAD_DEFS)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(BMLOAD)/manifest.inc: $(BMLOAD)/manifest.key $(BMLOAD_FILES) tests/bmload_manifest.py
	python3 tests/bmload_manifest.py $@ $(BMLOAD_SERVER) $(BMLOAD_FILES)

$(BMLOAD)/BOOTX64.EFI: bmload.asm efi_header.inc hal/net_ops.inc $(wildcard drivers/net_snp/*.inc net/*.inc load/*.inc) $(GEN)/q35_text.inc $(GEN)/dense_text.inc $(BMLOAD)/manifest.inc $(BMLOAD)/nasm.flags
	nasm -Werror -I$(BMLOAD)/ -I$(GEN)/ -I../kernels/sm86/dense/ -I../../shared/ $(BMLOAD_DEFS) -f bin $< -o $@

build/libbmload_test.so: tests/native_bmload_test.asm load/sha256.inc load/sha256_data.inc load/http_get.inc load/gguf_check.inc load/load_bss.inc load/bm_model.inc $(GEN)/q35_text.inc $(GEN)/dense_text.inc | build
	nasm -Werror -f elf64 -I. -I$(GEN)/ -I../kernels/sm86/dense/ -I../../shared/ $< -o build/native_bmload_test.o
	ld -shared -Bsymbolic -z noexecstack -o $@ build/native_bmload_test.o

test-bmload: build/libbmload_test.so tests/test_bmload.py
	python3 tests/test_bmload.py build/libbmload_test.so

bmload-test: tests/bmload_qemu_test.py
	python3 tests/bmload_qemu_test.py

# BM-B firmware inputs (GB202 GSP boot + M1 RM objects, see drivers/nvidia_gb20x).
# Firmware blobs come from local user downloads and are written under build/ only.
BMB_FW ?= 610
BMB_OGKM ?= $(NVIDIA)
BMB_GSP ?= $(GSP_FIRMWARE)
BMB_RUN ?=
BMB_MEDIA := build/bmb-media-$(BMB_FW)

bmb-media: $(BMB_MEDIA)/stamp

$(BMB_MEDIA)/stamp: tests/bmb_blobs.py
	rm -rf $(BMB_MEDIA)
	python3 $< media $(BMB_FW) "$(BMB_OGKM)" "$(BMB_GSP)" $(BMB_MEDIA) $(BMB_RUN)
	touch $@

BMB_PINS_DIR ?= build/bmb-fw-$(BMB_FW)

build/bmb-fw-$(BMB_FW)/bmb-pins.inc: tests/bmb_blobs.py
	mkdir -p $(@D)
	python3 $< pins $(BMB_FW) $@

build/bmb-media-sim/stamp: tests/bmb_blobs.py
	rm -rf build/bmb-media-sim
	python3 $< synth build/bmb-media-sim build/bmb-fw-sim/bmb-pins.inc
	touch $@

build/bmb-fw-sim/bmb-pins.inc: build/bmb-media-sim/stamp
	@:

# BM-B M1 UEFI app, one image per step: make bmb BMB_STEP=<2|3|4|6|7|8> [BMB_FW=570].
BMB_STEP ?= 2
BMB_DEFS ?=
BMB_TAG ?=
BMB_PROBE ?=
ifeq ($(BMB_PROBE),1)
BMB_PROBE_DEF := -DBMB_PROBE=1
BMB_PROBE_TAG := -probe
BMB_AUDIT_FLAGS := --probe
endif
BMB_OUT := build/bmb-$(BMB_FW)-s$(BMB_STEP)$(BMB_PROBE_TAG)$(BMB_TAG)
BMB_SRC := drivers/nvidia_gb20x/bmb.asm $(wildcard drivers/nvidia_gb20x/*.inc) efi_header.inc \
	drivers/nvidia_ga10x/r610_rpc.asm drivers/nvidia_ga10x/radix3.asm drivers/nvidia_ga10x/r610_structs.inc ../kernels/sm86/dense/hello_kernel.inc ../kernels/sm86/dense/nvrm_consts.inc ../kernels/sm86/dense/sass_sm86.inc ../kernels/sm86/dense/qmd_v5_table.inc

bmb: $(BMB_OUT)/bmb.iso $(BMB_OUT)/bmb.img

.PHONY: $(BMB_OUT)/nasm.flags.force
$(BMB_OUT)/nasm.flags: $(BMB_OUT)/nasm.flags.force
	mkdir -p $(BMB_OUT)
	@printf '%s\n' '$(BMB_STEP) $(BMB_FW) $(BMB_PROBE_DEF) $(BMB_DEFS)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(BMB_OUT)/BOOTX64.EFI: $(BMB_SRC) $(BMB_PINS_DIR)/bmb-pins.inc $(BMB_OUT)/nasm.flags
	mkdir -p $(@D)
	nasm -Werror -I$(BMB_PINS_DIR)/ -I../kernels/sm86/dense/ -DBMB_STEP=$(BMB_STEP) -DBMB_FW=$(BMB_FW) $(BMB_PROBE_DEF) $(BMB_DEFS) -f bin $< -o $@

$(BMB_OUT)/optical/esp.img: $(BMB_OUT)/BOOTX64.EFI $(BMB_MEDIA)/stamp
	mkdir -p $(@D)
	rm -f $@
	truncate -s 100M $@
	mkfs.fat -F 32 -n BMB $@ >/dev/null
	mmd -i $@ ::/EFI ::/EFI/BOOT ::/BMB
	mcopy -i $@ $< ::/EFI/BOOT/
	mcopy -i $@ $(BMB_MEDIA)/BMB/* ::/BMB/

$(BMB_OUT)/bmb.iso: $(BMB_OUT)/optical/esp.img
	xorriso -as mkisofs -quiet -V BMB -e esp.img -no-emul-boot -o $@ $(BMB_OUT)/optical

$(BMB_OUT)/bmb.img: $(BMB_OUT)/optical/esp.img
	rm -f $@
	truncate -s 102M $@
	sgdisk -o -n 1:2048:+100M -t 1:ef00 -c 1:BMB $@ >/dev/null
	dd if=$< of=$@ bs=1M seek=1 conv=notrunc status=none

bmb-audit: $(BMB_OUT)/BOOTX64.EFI
	python3 tests/bmb_audit.py $(BMB_STEP) $< $(BMB_AUDIT_FLAGS)

# Build and binary-audit every BM-B M1 hardware step (no firmware blobs needed)
bmb-audit-all:
	@set -e; for s in 2 3 4 6 7 8 9; do \
		$(MAKE) build/bmb-$(BMB_FW)-s$$s/BOOTX64.EFI BMB_STEP=$$s BMB_FW=$(BMB_FW); \
		python3 tests/bmb_audit.py $$s build/bmb-$(BMB_FW)-s$$s/BOOTX64.EFI --fw $(BMB_FW); \
	done
	$(MAKE) build/bmb-$(BMB_FW)-s7-probe/BOOTX64.EFI BMB_STEP=7 BMB_FW=$(BMB_FW) BMB_PROBE=1
	python3 tests/bmb_audit.py 7 build/bmb-$(BMB_FW)-s7-probe/BOOTX64.EFI --fw $(BMB_FW) --probe

# Run M1 QEMU/OVMF simulation suite (normal boot, IOMMU, RM allocs, timeout & fault unloads; zero proprietary blobs)
BMB_SIM_JOBS ?= 4
bmb-sim-m1: build/bmb-media-sim/stamp build/bmb-fw-sim/bmb-pins.inc
	python3 tests/bmb_sim_suite.py --fw 610 --synth --jobs $(BMB_SIM_JOBS) --only nogpu-iso s2 s3 iommu-s3 s4 s6 s7 fault-8 fault-10 s8 s8-fault-24 s8-fault-25 s8-fault-26

# Run M2 QEMU/OVMF simulation suite (S9 channels/hello/DMA + fault/unload paths; zero proprietary blobs)
bmb-sim-m2: build/bmb-media-sim/stamp build/bmb-fw-sim/bmb-pins.inc
	python3 tests/bmb_sim_suite.py --fw 610 --synth --jobs $(BMB_SIM_JOBS) --only s9 s9-fault-26 s9-fault-27 s9-fault-28 s9-fault-30

bmb-blobs-test:
	python3 tests/test_bmb_blobs.py "$(BMB_OGKM)" $(BMB_OGKM620) $(BMB_OGKM570)

build/%.o: $(DRV_DIR)/%.asm $(DRV_DIR)/r610_structs.inc build/.gsp-chip-$(GSP_CHIP) | build
	nasm -Wall -Werror $(TARGET_DEFINES) -f elf64 $< -o $@

build/libgpu.so: $(OBJECTS)
	ld -shared -z noexecstack -o $@ $^

media: build/BOOTX64.EFI
	bash tests/media.sh

boot: media
	python3 tests/boot.py iso
	python3 tests/boot.py img
	python3 tests/boot.py img reboot
	python3 tests/boot.py img corrupt

# The native harness intentionally uses RIP-relative references from .text to .bss.
build/native: tests/native.asm tests/shared.inc crc32.inc $(OBJECTS)
	nasm -Wall -Werror -w-reloc-rel-dword -f elf64 $< -o build/native.o
	ld -z noexecstack -o $@ build/native.o $(OBJECTS)

build/test_tiny_c: tests/native_tiny_c.asm os/tiny_c.inc os/tiny_c_state.inc | build
	nasm -Werror -f elf64 $< -o build/native_tiny_c.o
	ld -z noexecstack -o $@ build/native_tiny_c.o

build/test_mouse: tests/native_mouse.asm mouse.inc os/wm_split.inc os/app_fs.inc os/tiny_c.inc os/theme.inc os/os_data.inc state.inc | build
	nasm -Werror -f elf64 $< -o build/native_mouse.o
	ld -z noexecstack -o $@ build/native_mouse.o

build/native_http_sec: tests/native_http_sec.asm net/http_openai.inc net/net_data.inc net/net_state.inc net/tcp_layout.inc net/web_ui.inc hal/net_layout.inc state.inc os/tiny_c_state.inc build/nasm.flags | build
	nasm -Werror $(NASMFLAGS) -f elf64 $< -o build/native_http_sec.o
	ld -z noexecstack -o $@ build/native_http_sec.o

build/native_json_gate: tests/native_json_gate.asm qwen35/json_gate.inc | build
	nasm -Werror -f elf64 $< -o build/native_json_gate.o
	ld -z noexecstack -o $@ build/native_json_gate.o

SAMPLER_DIR := ../kernels/sm86/qwen35-moe
build/native_sample_gate: tests/native_sample_gate.asm $(SAMPLER_DIR)/host_sampling.asm ../../shared/math.asm | build
	nasm -Werror -f elf64 -I$(SAMPLER_DIR)/ $< -o build/native_sample_gate.o
	nasm -Werror -f elf64 -I../../shared/ ../../shared/math.asm -o build/native_sample_math.o
	ld -z noexecstack -o $@ build/native_sample_gate.o build/native_sample_math.o

build/test_rtl8168h: tests/native_rtl8168h.asm $(NET_DEPS) | build
	nasm -Werror -f elf64 $< -o build/native_rtl8168h.o
	ld -z noexecstack -o $@ build/native_rtl8168h.o

build/test_arp: tests/native_arp.asm $(NET_DEPS) | build
	nasm -Werror -f elf64 $< -o build/native_arp.o
	ld -z noexecstack -o $@ build/native_arp.o

test-net: build/test_rtl8168h build/test_arp
	build/test_rtl8168h
	build/test_arp

verify: build/libgpu.so build/native build/test_tiny_c build/test_mouse build/native_http_sec build/native_json_gate build/native_sample_gate test-net
	build/native "$(FIRMWARE)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/verify.py "$(FIRMWARE)" "$(NVIDIA)" "$(TARGET)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_tiny_c.py build/test_tiny_c
	build/test_mouse
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_http_security.py build/native_http_sec
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_json_gate.py build/native_json_gate
	build/native_sample_gate

# ---- Parser fuzzers (host libFuzzer; see tests/fuzz/README.md) ------------------
# Build the REAL HTTP and DHCP parsers host-side and drive them with a PROT_NONE guard-page
# oracle. `fuzz-replay` is the deterministic CI gate (committed corpus must run clean);
# `fuzz` adds a short bounded libFuzzer run. Both need clang; neither needs a model.
FUZZ_CC      ?= clang
FUZZ_DIR     := tests/fuzz
FUZZ_SECONDS ?= 30
HTTP_FUZZ_DEPS := net/http_openai.inc net/net_data.inc net/net_state.inc net/tcp_layout.inc net/web_ui.inc hal/net_layout.inc state.inc os/tiny_c_state.inc
DHCP_FUZZ_DEPS := net/udp_dhcp.inc

build/http_shim.o: $(FUZZ_DIR)/http_shim.asm $(HTTP_FUZZ_DEPS) | build
	nasm -Werror $(NASMFLAGS) -f elf64 -I. $< -o $@
build/dhcp_shim.o: $(FUZZ_DIR)/dhcp_shim.asm $(DHCP_FUZZ_DEPS) | build
	nasm -Werror $(NASMFLAGS) -f elf64 -I. $< -o $@

build/replay_http: $(FUZZ_DIR)/fuzz_http.c build/http_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -DREPLAY_MAIN -fsanitize=address -I$(FUZZ_DIR) $< build/http_shim.o -Wl,-z,noexecstack -o $@
build/replay_json: $(FUZZ_DIR)/fuzz_json.c build/http_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -DREPLAY_MAIN -fsanitize=address -I$(FUZZ_DIR) $< build/http_shim.o -Wl,-z,noexecstack -o $@
build/replay_dhcp: $(FUZZ_DIR)/fuzz_dhcp.c build/dhcp_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -DREPLAY_MAIN -fsanitize=address -I$(FUZZ_DIR) $< build/dhcp_shim.o -Wl,-z,noexecstack -o $@
build/fuzz_selftest: $(FUZZ_DIR)/fuzz_selftest.c $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -I$(FUZZ_DIR) $< -o $@

build/http_get_shim.o: $(FUZZ_DIR)/http_get_shim.asm load/http_get.inc load/load_bss.inc load/bm_model.inc | build
	nasm -Werror $(NASMFLAGS) -f elf64 -I. $< -o $@
build/replay_http_get: $(FUZZ_DIR)/fuzz_http_get.c build/http_get_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -DREPLAY_MAIN -fsanitize=address -I$(FUZZ_DIR) $< build/http_get_shim.o -Wl,-z,noexecstack -o $@
build/fuzz_http_get: $(FUZZ_DIR)/fuzz_http_get.c build/http_get_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -fsanitize=fuzzer,address -I$(FUZZ_DIR) $< build/http_get_shim.o -Wl,-z,noexecstack -o $@

fuzz-replay: build/fuzz_selftest build/replay_http build/replay_json build/replay_dhcp build/replay_http_get
	./build/fuzz_selftest
	./build/replay_http $(FUZZ_DIR)/corpus/http/*
	./build/replay_json $(FUZZ_DIR)/corpus/json/*
	./build/replay_dhcp $(FUZZ_DIR)/corpus/dhcp/*
	./build/replay_http_get $(FUZZ_DIR)/corpus/http_get/*

build/fuzz_http: $(FUZZ_DIR)/fuzz_http.c build/http_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -fsanitize=fuzzer,address -I$(FUZZ_DIR) $< build/http_shim.o -Wl,-z,noexecstack -o $@
build/fuzz_json: $(FUZZ_DIR)/fuzz_json.c build/http_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -fsanitize=fuzzer,address -I$(FUZZ_DIR) $< build/http_shim.o -Wl,-z,noexecstack -o $@
build/fuzz_dhcp: $(FUZZ_DIR)/fuzz_dhcp.c build/dhcp_shim.o $(FUZZ_DIR)/fuzz_guard.h | build
	$(FUZZ_CC) -O1 -g -fsanitize=fuzzer,address -I$(FUZZ_DIR) $< build/dhcp_shim.o -Wl,-z,noexecstack -o $@

# Fuzz into a scratch copy so the committed corpus stays pristine.
fuzz: build/fuzz_http build/fuzz_json build/fuzz_dhcp build/fuzz_http_get
	rm -rf build/corpus && cp -r $(FUZZ_DIR)/corpus build/corpus
	./build/fuzz_http -max_total_time=$(FUZZ_SECONDS) -max_len=24576 -dict=$(FUZZ_DIR)/http.dict build/corpus/http
	./build/fuzz_json -max_total_time=$(FUZZ_SECONDS) -max_len=24576 -dict=$(FUZZ_DIR)/json.dict build/corpus/json
	./build/fuzz_dhcp -max_total_time=$(FUZZ_SECONDS) -max_len=1200  -dict=$(FUZZ_DIR)/dhcp.dict build/corpus/dhcp
	./build/fuzz_http_get -max_total_time=$(FUZZ_SECONDS) -max_len=8192 -dict=$(FUZZ_DIR)/http.dict build/corpus/http_get

clean:
	rm -rf build
	$(MAKE) -C qwen35 clean

# QEMU proof of the GB20x engine HAL (tests/eh_sim.asm, SIM only, edu device)
ehsim: build/ehsim/boot.iso

ehsim-test: build/ehsim/boot.iso
	python3 tests/bmb_qemu.py $< build/ehsim/qemu.log --edu --timeout 120
	grep -q 'EHSIM PASS 9/9' build/ehsim/qemu.log
	grep -q 'sim errors: 00' build/ehsim/qemu.log
	@set -e; for feature in avx2 fma; do \
		python3 tests/bmb_qemu.py $< build/ehsim/no-$$feature.log --edu --cpu max,-$$feature --timeout 60; \
		grep -q 'EHSIM: unsupported engine CPU' build/ehsim/no-$$feature.log; \
	done

build/ehsim/BOOTX64.EFI: tests/eh_sim.asm tests/eh_simgpu.inc efi_header.inc drivers/nvidia_gb20x/gb20x_eh.inc drivers/nvidia_ga10x/r610_rpc.asm
	mkdir -p $(@D)
	nasm -Werror -f bin $< -o $@

# M3 engine blob (m3/): unmodified dense engine (SASS_SM120) linked
# position-independent with m3/bm_dense_main.asm on the GB20x engine HAL.
M3B := build/m3blob
M3_DENSE := ../kernels/sm86/dense
M3_SHARED := ../../shared
M3_NASM := nasm -Werror -f elf64 -DSASS_SM120 -DSSE2=0 -I$(M3_DENSE)/ -I$(M3_SHARED)/ -I../runtime/http-server/ -Im3/
ifeq ($(shell uname -s),Linux)
M3_LD ?= ld
M3_OBJCOPY ?= objcopy
M3_NM ?= nm
M3_SHA256 ?= sha256sum
else
M3_DOCKER ?= docker run --rm -v $(HOME):$(HOME) -w $(CURDIR) llmasm-audit
M3_LD ?= $(M3_DOCKER) x86_64-linux-gnu-ld
M3_OBJCOPY ?= $(M3_DOCKER) x86_64-linux-gnu-objcopy
M3_NM ?= $(M3_DOCKER) x86_64-linux-gnu-nm
M3_SHA256 ?= shasum -a 256
endif
M3_ENGINE := sampling nvrm kernels_sm86 gguf_loader tokenizer_gguf gpu_model
M3_SHARED_OBJS := syscalls tokenizer pretok math
M3_WEAK := gpu_init gpu_alloc gpu_submit_compute gpu_submit_copy gpu_wait_u64 gpu_dma_copy

m3blob: $(M3B)/m3_blob.bin

$(M3B)/%.o: $(M3_DENSE)/%.asm m3/bm_syscall.mac
	mkdir -p $(@D)
	$(M3_NASM) -P m3/bm_syscall.mac $< -o $@
$(M3B)/%.o: $(M3_SHARED)/%.asm m3/bm_syscall.mac
	mkdir -p $(@D)
	$(M3_NASM) -P m3/bm_syscall.mac $< -o $@
$(M3B)/bm_dense_main.o: m3/bm_dense_main.asm m3/m3_env.inc
	mkdir -p $(@D)
	$(M3_NASM) $< -o $@
$(M3B)/nvrm_weak.o: $(M3B)/nvrm.o
	$(M3_OBJCOPY) $(addprefix -W ,$(M3_WEAK)) $< $@

M3_OBJS := $(M3B)/bm_dense_main.o $(M3B)/nvrm_weak.o $(addprefix $(M3B)/,$(addsuffix .o,$(filter-out nvrm,$(M3_ENGINE)) $(M3_SHARED_OBJS)))

$(M3B)/m3_blob.elf: $(M3_OBJS)
	$(M3_LD) -static -nostdlib -q -z noexecstack -z max-page-size=4096 \
		-e bm_dense_entry -o $@ $(M3_OBJS)

$(M3B)/m3_blob.bin: $(M3B)/m3_blob.elf m3/m3_blob.py
	python3 m3/m3_blob.py $< $@
	$(M3_OBJCOPY) -O binary -j .rodata $(M3B)/kernels_sm86.o $(M3B)/kernels_rodata.bin
	$(M3_SHA256) $(M3B)/kernels_rodata.bin | sed 's#  .*# kernels_sm86.o .rodata#'

# M3 in QEMU (tests/m3_sim.inc, SIM only)
M3SIM_SERVER ?= 10.0.2.2:8472
m3sim: m3blob
	$(MAKE) bmload BMLOAD_TAG=-m3sim BMLOAD_SERVER=$(M3SIM_SERVER) BMLOAD_FILES=$(HOME)/models/Qwen3-0.6B-Q8_0.gguf \
		BMLOAD_DEFS="-DBM_M3SIM -DWD_RUN_S=1800"
build/bmload-m3sim/BOOTX64.EFI: $(M3B)/m3_blob.bin tests/m3_sim.inc tests/eh_simgpu.inc drivers/nvidia_gb20x/gb20x_eh.inc drivers/nvidia_gb20x/gb20x_m3.inc m3/m3_env.inc

# M3 hardware image: BM-B S9 + GB20x HAL + dense engine + OpenAI HTTP API
M3HW_SERVER ?= 10.0.2.2:8471
M3HW_SERVE_S ?= 1800
M3HW_MODEL ?= $(HOME)/models/Qwen3-0.6B-Q8_0.gguf
M3HW_BMB_ARGS = BMB_STEP=9 BMB_FW=610 BMB_TAG=$(1) \
	BMB_DEFS="-DBMB_ENGINE -DM3_SERVE_S=$(M3HW_SERVE_S) -Ibuild/bmload$(1)/"

m3hw: m3blob
	grep -q bm_engine_fetch drivers/nvidia_gb20x/bmb.asm || { echo 'missing bm_engine_fetch hook'; exit 1; }
	grep -q 'call bm_engine_run' drivers/nvidia_gb20x/bmb_rm.inc || { echo 'missing bm_engine_run call in bmb_rm.inc'; exit 1; }
	grep -q 'call bm_engine_end' drivers/nvidia_gb20x/bmb_rm.inc || { echo 'missing bm_engine_end call in bmb_rm.inc'; exit 1; }
	$(MAKE) build/bmload-m3hw/manifest.inc BMLOAD_TAG=-m3hw BMLOAD_SERVER=$(M3HW_SERVER) \
		BMLOAD_FILES=$(M3HW_MODEL)
	rm -f build/bmb-610-s9-m3hw/BOOTX64.EFI
	$(MAKE) bmb $(call M3HW_BMB_ARGS,-m3hw)
	python3 tests/bmb_audit.py 9 build/bmb-610-s9-m3hw/BOOTX64.EFI --engine build/bmload-m3hw --serve-s $(M3HW_SERVE_S)
	@if [ -n "$(IPXE_EFI)" ]; then \
	  mmd -i build/bmb-610-s9-m3hw/optical/esp.img ::/EFI/NET && \
	  mcopy -i build/bmb-610-s9-m3hw/optical/esp.img $(IPXE_EFI) ::/EFI/NET/IPXE.EFI && \
	  rm -f build/bmb-610-s9-m3hw/bmb.iso build/bmb-610-s9-m3hw/bmb.img && \
	  $(MAKE) bmb $(call M3HW_BMB_ARGS,-m3hw); \
	fi
	$(M3_SHA256) build/bmb-610-s9-m3hw/BOOTX64.EFI build/bmb-610-s9-m3hw/bmb.iso $(IPXE_EFI)

# Audit the hardware EFI with a synthetic dense GGUF (no firmware media).
M3HW_AUDIT_TAG := -m3hw-audit
M3HW_AUDIT_LOAD := build/bmload$(M3HW_AUDIT_TAG)
M3HW_AUDIT_EFI := build/bmb-610-s9$(M3HW_AUDIT_TAG)/BOOTX64.EFI
M3HW_AUDIT_MODEL := $(M3HW_AUDIT_LOAD)/tiny.gguf

$(M3HW_AUDIT_MODEL): tests/test_bmload.py
	mkdir -p $(@D)
	PYTHONPATH=tests python3 -B -c 'import sys; from pathlib import Path; from test_bmload import make_min_dense_gguf; Path(sys.argv[1]).write_bytes(make_min_dense_gguf())' "$@"

# Regenerate both manifest includes and force the EFI, whose rule does not track the manifest or blob.
m3hw-audit: m3blob
	grep -q bm_engine_fetch drivers/nvidia_gb20x/bmb.asm || { echo 'missing bm_engine_fetch hook'; exit 1; }
	grep -q 'call bm_engine_run' drivers/nvidia_gb20x/bmb_rm.inc || { echo 'missing bm_engine_run call in bmb_rm.inc'; exit 1; }
	grep -q 'call bm_engine_end' drivers/nvidia_gb20x/bmb_rm.inc || { echo 'missing bm_engine_end call in bmb_rm.inc'; exit 1; }
	$(MAKE) -B $(M3HW_AUDIT_LOAD)/manifest.inc BMLOAD_TAG=$(M3HW_AUDIT_TAG) BMLOAD_SERVER=$(M3HW_SERVER) \
		BMLOAD_FILES=$(M3HW_AUDIT_MODEL)
	rm -f $(M3HW_AUDIT_EFI)
	$(MAKE) $(M3HW_AUDIT_EFI) $(call M3HW_BMB_ARGS,$(M3HW_AUDIT_TAG))
	python3 tests/bmb_audit.py 9 $(M3HW_AUDIT_EFI) --engine $(M3HW_AUDIT_LOAD) --serve-s $(M3HW_SERVE_S)

# M5 engine blob (m5/): unmodified qwen35-moe engine (SASS_SM120) with our
# VRAM-resident SM120 device layer (m5/m5_device.asm) + Blackwell QMD v5 PDL.
M5B := build/m5blob
M5_Q35 := ../kernels/sm86/qwen35-moe
M5_NASM := nasm -Werror -f elf64 -DSASS_SM120 -DSSE2=0 -I$(M5B)/ -I$(M5_Q35)/ -I$(M3_DENSE)/ -I$(M3_SHARED)/ -I../runtime/http-server/ -Im3/ -Im5/
M5_SHARED_OBJS := syscalls tokenizer math

m5blob: $(M5B)/m5_blob.bin

$(M5B)/q8_imma.inc: $(M5_Q35)/base_kernels/kernels_prefill_sm86.asm
	mkdir -p $(@D)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' $< > $@

$(M5B)/decode_quant.inc: $(M5_Q35)/base_kernels/kernels_q4k_dp4a_sm86.asm
	mkdir -p $(@D)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" } /^%endmacro/ { macro = 0 }' $< > $@

$(M5B)/swiglu_q8.inc: $(M3_DENSE)/kernels_prefill_sm86.asm
	mkdir -p $(@D)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "4:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' $< > $@

$(M5B)/kernels.o: $(M5_Q35)/kernels.asm $(wildcard $(M5_Q35)/kernels_*.asm $(M5_Q35)/*.inc) $(M5B)/swiglu_q8.inc $(M5B)/q8_imma.inc $(M5B)/decode_quant.inc $(M3_DENSE)/sass_sm86.inc
	mkdir -p $(@D)
	$(M5_NASM) $< -o $@

$(M5B)/k_externs.inc: $(M5B)/kernels.o
	$(M3_NM) -g --defined-only $< | awk '{print "extern " $$3}' > $@

$(M5B)/nvrm.o: $(M3_DENSE)/nvrm.asm $(M3_DENSE)/nvrm_consts.inc $(M3_DENSE)/qmd_v5_table.inc m3/bm_syscall.mac
	mkdir -p $(@D)
	$(M5_NASM) -P m3/bm_syscall.mac $< -o $@

$(M5B)/nvrm_weak.o: $(M5B)/nvrm.o
	$(M3_OBJCOPY) $(addprefix -W ,$(M3_WEAK)) $< $@

$(M5B)/%.o: $(M3_SHARED)/%.asm $(M3_SHARED)/constants.inc $(M3_SHARED)/isa.inc m3/bm_syscall.mac
	mkdir -p $(@D)
	$(M5_NASM) -P m3/bm_syscall.mac $< -o $@

$(M5B)/pretok.o: $(M3_SHARED)/pretok.asm $(M3_SHARED)/unicode.inc $(M3_SHARED)/constants.inc m3/bm_syscall.mac
	mkdir -p $(@D)
	(cd $(M3_SHARED) && nasm -Werror -f elf64 -P $(CURDIR)/m3/bm_syscall.mac pretok.asm -o $(CURDIR)/$@)

$(M5B)/bm_qwen35_main.o: m5/bm_qwen35_main.asm m5/m5_device.asm m3/m3_env.inc $(M5B)/k_externs.inc \
		$(M3_SHARED)/constants.inc $(M3_DENSE)/nvrm_consts.inc $(M3_DENSE)/qmd_v5_table.inc \
		$(wildcard $(M5_Q35)/host_*.asm $(M5_Q35)/gguf_*.asm $(M5_Q35)/*.inc)
	mkdir -p $(@D)
	$(M5_NASM) $< -o $@

M5_OBJS := $(M5B)/bm_qwen35_main.o $(M5B)/kernels.o $(M5B)/nvrm_weak.o $(addprefix $(M5B)/,$(addsuffix .o,$(M5_SHARED_OBJS))) $(M5B)/pretok.o

$(M5B)/m5_blob.elf: $(M5_OBJS)
	$(M3_LD) -static -nostdlib -q -z noexecstack -z max-page-size=4096 \
		-e bm_qwen35_entry -o $@ $(M5_OBJS)

$(M5B)/m5_blob.bin: $(M5B)/m5_blob.elf m3/m3_blob.py
	python3 m3/m3_blob.py $< $@
	$(M3_OBJCOPY) -O binary -j .rodata $(M5B)/kernels.o $(M5B)/kernels_rodata.bin
	$(M3_SHA256) $(M5B)/kernels_rodata.bin | sed 's#  .*# qwen35-moe kernels.o .rodata#'

# M5 in QEMU (SIM only): synthetic 2-layer hybrid qwen35moe GGUF served over slirp
M5SIM_SERVER ?= 10.0.2.2:8473
M5SIM_SYNTH := build/m5sim/synth-qwen35-moe.gguf
M5SIM_GGUF ?= $(M5SIM_SYNTH)
$(M5SIM_SYNTH): tests/mk_synth_qwen35.py
	python3 $< $@
m5sim-test: m5blob tests/m5sim_qemu_test.py
	python3 tests/m5sim_qemu_test.py

m5sim: m5blob $(M5SIM_GGUF)
	$(MAKE) bmload BMLOAD_TAG=-m5sim BMLOAD_SERVER=$(M5SIM_SERVER) BMLOAD_FILES=$(M5SIM_GGUF) \
		BMLOAD_DEFS="-DBM_M3SIM -DBM_M5 -DSIM_FB=0x20000000 -DWD_RUN_S=1800"
build/bmload-m5sim/BOOTX64.EFI: $(M5B)/m5_blob.bin tests/m3_sim.inc tests/eh_simgpu.inc drivers/nvidia_gb20x/gb20x_eh.inc drivers/nvidia_gb20x/gb20x_m3.inc m3/m3_env.inc

# M5 hardware image: BM-B S9 + PERF_BOOST + VRAM-resident qwen35-moe (35B-A3B).
M5HW_SERVER ?= $(M3HW_SERVER)
M5HW_SERVE_S ?= $(M3HW_SERVE_S)
M5HW_MODEL ?= $(HOME)/models/Qwen3.5-35B-A3B-Q4_K_M.gguf
M5HW_BMB_ARGS = BMB_STEP=9 BMB_FW=610 BMB_TAG=$(1) BMB_DEFS="-DBMB_ENGINE -DBM_M5 -DM3_SERVE_S=$(M5HW_SERVE_S) -Ibuild/bmload$(1)/"
m5hw: m5blob
	grep -q bm_engine_fetch drivers/nvidia_gb20x/bmb.asm || { echo 'missing bm_engine_fetch hook'; exit 1; }
	grep -q 'call bm_engine_run' drivers/nvidia_gb20x/bmb_rm.inc || { echo 'missing bm_engine_run call in bmb_rm.inc'; exit 1; }
	grep -q 'call bm_engine_end' drivers/nvidia_gb20x/bmb_rm.inc || { echo 'missing bm_engine_end call in bmb_rm.inc'; exit 1; }
	$(MAKE) -B build/bmload-m5hw/manifest.inc BMLOAD_TAG=-m5hw BMLOAD_SERVER=$(M5HW_SERVER) \
		BMLOAD_FILES=$(M5HW_MODEL)
	rm -f build/bmb-610-s9-m5hw/BOOTX64.EFI
	$(MAKE) bmb $(call M5HW_BMB_ARGS,-m5hw)
	python3 tests/bmb_audit.py 9 build/bmb-610-s9-m5hw/BOOTX64.EFI --engine build/bmload-m5hw --serve-s $(M5HW_SERVE_S) \
		--blob $(M5B)/m5_blob.bin $(M5B)/m5_blob.elf bm_qwen35_entry
	@if [ -n "$(IPXE_EFI)" ]; then \
	  mmd -i build/bmb-610-s9-m5hw/optical/esp.img ::/EFI/NET && \
	  mcopy -i build/bmb-610-s9-m5hw/optical/esp.img $(IPXE_EFI) ::/EFI/NET/IPXE.EFI && \
	  rm -f build/bmb-610-s9-m5hw/bmb.iso build/bmb-610-s9-m5hw/bmb.img && \
	  $(MAKE) bmb $(call M5HW_BMB_ARGS,-m5hw); \
	fi
	$(M3_SHA256) build/bmb-610-s9-m5hw/BOOTX64.EFI build/bmb-610-s9-m5hw/bmb.iso $(IPXE_EFI)

# Audit the M5 hardware EFI and qwen35-moe blob with a synthetic 2-layer GGUF (no firmware media).
M5HW_AUDIT_TAG := -m5hw-audit
M5HW_AUDIT_LOAD := build/bmload$(M5HW_AUDIT_TAG)
M5HW_AUDIT_EFI := build/bmb-610-s9$(M5HW_AUDIT_TAG)/BOOTX64.EFI
m5hw-audit: m5blob $(M5SIM_SYNTH)
	grep -q bm_engine_fetch drivers/nvidia_gb20x/bmb.asm || { echo 'missing bm_engine_fetch hook'; exit 1; }
	grep -q 'call bm_engine_run' drivers/nvidia_gb20x/bmb_rm.inc || { echo 'missing bm_engine_run call in bmb_rm.inc'; exit 1; }
	grep -q 'call bm_engine_end' drivers/nvidia_gb20x/bmb_rm.inc || { echo 'missing bm_engine_end call in bmb_rm.inc'; exit 1; }
	$(MAKE) -B $(M5HW_AUDIT_LOAD)/manifest.inc BMLOAD_TAG=$(M5HW_AUDIT_TAG) BMLOAD_SERVER=$(M5HW_SERVER) \
		BMLOAD_FILES=$(M5SIM_SYNTH)
	rm -f $(M5HW_AUDIT_EFI)
	$(MAKE) $(M5HW_AUDIT_EFI) $(call M5HW_BMB_ARGS,$(M5HW_AUDIT_TAG))
	python3 tests/bmb_audit.py 9 $(M5HW_AUDIT_EFI) --engine $(M5HW_AUDIT_LOAD) --serve-s $(M5HW_SERVE_S) \
		--blob $(M5B)/m5_blob.bin $(M5B)/m5_blob.elf bm_qwen35_entry
