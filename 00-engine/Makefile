# 00-engine (llm.asm) — Pure x86-64 NASM + Hand-Assembled GPU Machine-Code Engine
# Zero C. Zero C++. Zero libc. Zero libcuda.so. Zero nvcc/ptxas. Built ONLY with nasm + ld.

TARGET  ?= nvidia-ga10x
include targets/$(TARGET).mk

BIN     := $(or $(TARGET_BIN),bin)
GPU_KERNEL_DIR ?= $(GPU_ISA)
SASS_ARCH      ?= $(shell echo $(GPU_ISA) | tr a-z A-Z)
KERNELS := kernels/$(GPU_KERNEL_DIR)
RUNTIME := runtime
CLI_BUILD := $(or $(TARGET_CLI_BUILD),build)
# SSE2=1 builds the host programs without AVX (targets/nvidia-gk210.mk sets it).
SSE2    ?= 0

# Linux-static userland exists only for ISAs that have a kernel pack (NVIDIA SM86/SM89).
ifneq ($(wildcard $(KERNELS)),)
LINUX_BINS := \
	$(BIN)/asm-llm-gpu \
	$(BIN)/qwen35 \
	$(BIN)/multi-arch \
	$(BIN)/asm-llm-server \
	$(BIN)/llm-asm \
	$(BIN)/asm-llm-gpu-os
LINUX_BINS := $(filter-out $(addprefix $(BIN)/,$(UNPORTED_BINS)),$(LINUX_BINS))
else
LINUX_BINS :=
endif

# Only targets backed by the loader.asm/r610_rpc.asm bare-metal driver build bin/BOOTX64.EFI
# (GB20x uses its separate bmb/m3hw/m5hw targets in baremetal/Makefile). A target whose
# own driver builds loader.asm without r610_rpc.asm sets BAREMETAL_EFI := 1 (amd-polaris10).
HAS_BAREMETAL := $(or $(BAREMETAL_EFI),$(wildcard baremetal/drivers/$(or $(GPU_DRIVER_SRC),$(GPU_DRIVER))/r610_rpc.asm))
CORE_BINS := $(LINUX_BINS) $(if $(HAS_BAREMETAL),$(BIN)/BOOTX64.EFI)

# The SASS that verify-sass checks. A target whose kernel pack has its own
# Makefile names it in KERNEL_PACK (nvidia-gk210); the others check the SASS
# objects of the engines.
ifdef KERNEL_PACK
SASS_OBJECTS := $(KERNELS)/build/$(KERNEL_PACK)
SASS_DEPS    := kernel-pack
else
SASS_OBJECTS ?= $(KERNELS)/dense/build/kernels_sm86.o $(KERNELS)/qwen35-moe/build/kernels.o
SASS_DEPS    ?= $(BIN)/asm-llm-gpu $(BIN)/qwen35
endif

.PHONY: all engine linux extra iso kernel-pack verify-static verify-sass verify-sse2 test-cpu clean help FORCE

all: engine

engine: $(CORE_BINS) $(if $(KERNEL_PACK),kernel-pack)
	@ls -lh $(CORE_BINS)

kernel-pack:
	$(MAKE) -C $(KERNELS)

linux: $(LINUX_BINS)
	@ls -lh $(LINUX_BINS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/asm-llm-gpu: FORCE | $(BIN)
	$(MAKE) -C $(KERNELS)/dense SASS_DEFINES="$(SASS_DEFINES)"
	cp -f $(KERNELS)/dense/build/asm-llm-gpu $@

$(BIN)/qwen35: FORCE | $(BIN)
	$(MAKE) -C $(KERNELS)/qwen35-moe SASS_DEFINES="$(SASS_DEFINES)"
	cp -f $(KERNELS)/qwen35-moe/build/qwen35 $@

$(BIN)/multi-arch: FORCE | $(BIN)
	$(MAKE) -C $(KERNELS)/multi-arch
	cp -f $(KERNELS)/multi-arch/build/multi-arch $@

$(BIN)/asm-llm-server: FORCE | $(BIN)
	$(MAKE) -C $(RUNTIME)/http-server
	cp -f $(RUNTIME)/http-server/build/asm-llm-server $@

$(BIN)/llm-asm: FORCE | $(BIN)
	$(MAKE) -C $(RUNTIME)/cli BUILD=$(CLI_BUILD) $(if $(TARGET_CLI_BUILD),SSE2=$(SSE2))
	cp -f $(RUNTIME)/cli/$(CLI_BUILD)/llm-asm $@

$(BIN)/asm-llm-gpu-os: FORCE | $(BIN)
	$(MAKE) -C baremetal/boot-legacy/boot-iso SASS_DEFINES="$(SASS_DEFINES)"
	cp -f baremetal/boot-legacy/boot-iso/build/asm-llm-gpu-os $@

$(BIN)/BOOTX64.EFI: FORCE | $(BIN)
	$(MAKE) -C baremetal TARGET=$(TARGET)
	cp -f baremetal/build/BOOTX64.EFI $@

ifdef KERNEL_PACK
iso extra:
	@echo "$(TARGET) does not support $@ (kernel pack and host helpers only)" >&2; exit 2
else
# Prevent CLI MODEL=<file.gguf> from leaking via MAKEFLAGS/env into baremetal/Makefile's .asmbin MODEL.
iso: MAKEOVERRIDES := $(filter-out MODEL=%,$(MAKEOVERRIDES))
iso:
	env -u MODEL $(MAKE) -C baremetal iso TARGET=$(TARGET) GGUF="$(MODEL)" $(if $(OUT),ISO_OUT="$(OUT)",)

extra: engine
	$(MAKE) -C $(KERNELS)/dense/q4k SASS_DEFINES="$(SASS_DEFINES)"
	$(MAKE) -C $(RUNTIME)/scheduler
	$(MAKE) -C $(KERNELS)/quant-lab
	$(MAKE) -C baremetal/boot-legacy/boot-studio
endif

verify-static: linux
	@set -e; for b in $(LINUX_BINS); do \
		echo "Checking $$b"; \
		headers=$$(readelf -lW "$$b"); \
		if echo "$$headers" | grep -q INTERP; then exit 1; fi; \
		echo "$$headers" | grep -Eq 'GNU_STACK.* RW '; \
	done

verify-sass: $(SASS_DEPS)
	python3 tools/sass-toolchain/sass.py verify --arch $(SASS_ARCH) $(if $(NVDISASM),--nvdisasm "$(NVDISASM)",) \
		$(SASS_OBJECTS)

# For SSE2=1 builds: fail on any instruction newer than SSE2 in the Linux binaries.
verify-sse2: linux
	python3 ../scripts/check_isa.py --profile sse2 $(LINUX_BINS)

test-cpu: engine
	$(MAKE) -C $(RUNTIME)/http-server test
	$(MAKE) -C $(RUNTIME)/cli BUILD=$(CLI_BUILD) $(if $(TARGET_CLI_BUILD),SSE2=$(SSE2)) test
	$(MAKE) -C $(RUNTIME)/scheduler test

clean:
	rm -rf $(BIN)
ifdef KERNEL_PACK
	rm -rf $(RUNTIME)/cli/$(CLI_BUILD)
	$(MAKE) -C $(KERNELS) clean
else
	for d in $(KERNELS)/dense $(KERNELS)/dense/q4k $(KERNELS)/qwen35-moe $(KERNELS)/multi-arch $(KERNELS)/quant-lab $(RUNTIME)/http-server $(RUNTIME)/cli $(RUNTIME)/scheduler baremetal baremetal/boot-legacy/boot-iso baremetal/boot-legacy/boot-studio; do \
		$(MAKE) -C $$d clean 2>/dev/null || rm -rf $$d/build; \
	done
endif

help:
	@echo "00-engine (llm.asm) targets [TARGET=$(TARGET), GPU_ISA=$(GPU_ISA), KERNELS=$(KERNELS)]:"
	@echo "  make                                   - Build this target into 00-engine/$(BIN)/"
	@echo "  make linux                             - Build Linux-static pure-NASM binaries only (skip BOOTX64.EFI)"
	@echo "  make iso MODEL=<file.gguf> [TARGET=..] - Build Zero-Linux bootable UEFI ISO with llm.asm TUI + nvtop HUD"
	@echo "  make extra                             - Also build q4k, scheduler, quant-lab, boot-studio"
	@echo "  make verify-static                     - Verify zero libc / zero dynamic loader / RW GNU_STACK"
	@echo "  make verify-sass [TARGET=nvidia-ad10x] - Verify SASS encodings against nvdisasm (--arch $(SASS_ARCH))"
	@echo "  make verify-sse2                       - Check the Linux binaries use nothing beyond SSE2 (SSE2=1 builds)"
	@echo "  make kernel-pack                       - Build a separately built kernel pack (TARGET=nvidia-gk210)"
	@echo "  make test-cpu                          - Run CPU test suites (http-server, cli, scheduler)"
	@echo "  make clean                             - Remove bin/ and all build/ artifacts"
