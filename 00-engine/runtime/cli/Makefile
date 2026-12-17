NASM ?= nasm
LD ?= ld
BUILD := build
BASE := ../../kernels/sm86/dense
SHARED := ../../../shared
# SSE2=1: no AVX in the GGUF loader linked in here (see kernels/sm86/dense).
SSE2 ?= 0
ASMFLAGS := -Werror -f elf64 -I$(SHARED)/ -I$(BASE)/ -DSSE2=$(SSE2)

.PHONY: all test FORCE
all: $(BUILD)/llm-asm

$(BUILD):
	mkdir -p $@
$(BUILD)/main.o: main.asm gguf.inc plan.inc tui.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<
# Rebuild what SSE2 changes when it changes.
$(BUILD)/isa.flags: FORCE | $(BUILD)
	@echo 'SSE2=$(SSE2)' | cmp -s - $@ || echo 'SSE2=$(SSE2)' > $@
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc $(SHARED)/sse2_compat.inc $(BUILD)/isa.flags | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<
$(BUILD)/weight_layout.o: $(BASE)/gguf_loader.asm $(BASE)/gguf_consts.inc $(SHARED)/constants.inc $(SHARED)/sse2_compat.inc $(SHARED)/f16_sse2.inc $(BUILD)/isa.flags | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<
$(BUILD)/llm-asm: $(addprefix $(BUILD)/,main.o syscalls.o weight_layout.o)
	$(LD) -static -nostdlib -z noexecstack -o $@ $^
test: all
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_cli.py $(BUILD)/llm-asm
