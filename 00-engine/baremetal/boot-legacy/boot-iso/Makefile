# Phase 09: Bootable Zero-Userspace GPU ISO (Pure x86-64 NASM PID 1 + SM86 SASS)
# Zero libc. Zero libcuda.so. Zero bash/busybox/systemd. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
SHARED    := ../../../../shared
GPU_SASS  := ../../../kernels/sm86/dense
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I$(GPU_SASS) -I$(SHARED)
NASMFLAGS += $(SASS_DEFINES)
# verify-sass disassembles the pack for the ISA it was encoded for.
SASS_ARCH := $(if $(filter -DSASS_SM120,$(SASS_DEFINES)),SM120,SM86)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

OBJS := \
	$(BUILD)/sampling.o \
	$(BUILD)/nvrm.o \
	$(BUILD)/kernels_sm86.o \
	$(BUILD)/gguf_loader.o \
	$(BUILD)/tokenizer_gguf.o \
	$(BUILD)/gpu_model.o \
	$(BUILD)/pid1_gpu_os.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/math.o

MODEL     ?= /mnt/ssd/models/qwen3-0.6b/gguf/Qwen3-0.6B-Q8_0.gguf
ISO_OUT   ?= out/asm-llm-gpu-qwen3-0.6b-gguf.iso
GPU_IDX   ?= 2

.PHONY: all iso verify-static verify-sass clean FORCE

all: $(BUILD)/asm-llm-gpu-os

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/sampling.o: $(GPU_SASS)/sampling.asm $(GPU_SASS)/nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

# Rebuild the SASS-dependent objects when SASS_DEFINES (e.g. -DSASS_SM120) changes.
$(BUILD)/sass.flags: FORCE | $(BUILD)
	@echo '$(SASS_DEFINES)' | cmp -s - $@ || echo '$(SASS_DEFINES)' > $@

$(BUILD)/nvrm.o: $(GPU_SASS)/nvrm.asm $(BUILD)/sass.flags $(GPU_SASS)/nvrm_consts.inc $(GPU_SASS)/qmd_v5_table.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/kernels_sm86.o: $(GPU_SASS)/kernels_sm86.asm $(BUILD)/sass.flags $(GPU_SASS)/kernels_prefill_sm86.asm $(GPU_SASS)/sass_sm86.inc $(GPU_SASS)/matvec_128.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_loader.o: $(GPU_SASS)/gguf_loader.asm $(GPU_SASS)/gguf_consts.inc $(GPU_SASS)/nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(GPU_SASS)/tokenizer_gguf.asm $(GPU_SASS)/gguf_consts.inc $(GPU_SASS)/pretokenizer.inc $(GPU_SASS)/unicode_categories.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gpu_model.o: $(GPU_SASS)/gpu_model.asm $(BUILD)/sass.flags $(GPU_SASS)/gguf_consts.inc $(GPU_SASS)/nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pid1_gpu_os.o: pid1_gpu_os.asm $(BUILD)/sass.flags os_consts.inc $(GPU_SASS)/nvrm_consts.inc $(GPU_SASS)/gguf_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-gpu-os: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

verify-static: $(BUILD)/asm-llm-gpu-os
	@file $(BUILD)/asm-llm-gpu-os
	@ldd $(BUILD)/asm-llm-gpu-os 2>&1 || true
	@! readelf -lW $(BUILD)/asm-llm-gpu-os | grep -q INTERP
	@readelf -lW $(BUILD)/asm-llm-gpu-os | grep GNU_STACK
	@! readelf -lW $(BUILD)/asm-llm-gpu-os | grep GNU_STACK | grep -q RWE

verify-sass: $(BUILD)/kernels_sm86.o
	objcopy -O binary -j .rodata $(BUILD)/kernels_sm86.o $(BUILD)/kernels_sm86.bin
	nvdisasm -b $(SASS_ARCH) $(BUILD)/kernels_sm86.bin > /dev/null
	@echo "[OK] nvdisasm -b $(SASS_ARCH) verified 0 errors ($$(stat -c %s $(BUILD)/kernels_sm86.bin) bytes)"

iso: $(BUILD)/asm-llm-gpu-os
	./build_iso.sh --binary $(BUILD)/asm-llm-gpu-os --model "$(MODEL)" --output "$(ISO_OUT)"

clean:
	rm -rf $(BUILD) staging out
