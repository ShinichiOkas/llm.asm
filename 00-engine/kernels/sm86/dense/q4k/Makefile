# Pure x86-64 NASM + Hand-Assembled Ampere SM86 SASS Q4_K / Q6_K Kernel Suite
# Zero libcuda.so. Zero libc. Zero nvcc. Zero ptxas. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
PARENT    := ..
SHARED    := ../../../../../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I$(PARENT) -I$(SHARED)
NASMFLAGS += $(SASS_DEFINES)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

OBJS := \
	$(BUILD)/nvrm.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/kernels_q4k_sm86.o \
	$(BUILD)/test_q4k_bench.o

.PHONY: all clean verify-disasm FORCE

all: $(BUILD)/test_q4k_bench

$(BUILD):
	mkdir -p $(BUILD)

# Rebuild when SASS_DEFINES (e.g. -DSASS_SM120) changes.
$(BUILD)/sass.flags: FORCE | $(BUILD)
	@echo '$(SASS_DEFINES)' | cmp -s - $@ || echo '$(SASS_DEFINES)' > $@

$(BUILD)/nvrm.o: $(PARENT)/nvrm.asm $(BUILD)/sass.flags $(PARENT)/nvrm_consts.inc $(PARENT)/qmd_v5_table.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/kernels_q4k_sm86.o: kernels_q4k_sm86.asm $(BUILD)/sass.flags kernels_q4k_prefill_sm86.asm kernels_q4k_imma_sm86.inc sass_q4k_ext.inc $(PARENT)/sass_sm86.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_q4k_bench.o: test_q4k_bench.asm $(BUILD)/sass.flags $(PARENT)/nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_q4k_bench: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

# Optional offline verification against NVIDIA nvdisasm -b SM86 (not used at build/runtime)
verify-disasm: $(BUILD)/kernels_q4k_sm86.o
	objcopy -O binary -j .rodata $(BUILD)/kernels_q4k_sm86.o $(BUILD)/kernels_q4k_sm86.bin
	nvdisasm -b SM86 $(BUILD)/kernels_q4k_sm86.bin > $(BUILD)/kernels_q4k_sm86.dis
	@echo "[OK] nvdisasm -b SM86 passed with 0 errors ($$(stat -c%s $(BUILD)/kernels_q4k_sm86.bin) bytes)"

clean:
	rm -rf $(BUILD)
