# Phase 07: Pure x86-64 NASM + Hand-Assembled Ampere SM86 SASS GPU Engine
# Zero libcuda.so. Zero libc. Zero nvcc. Zero ptxas. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
SHARED    := ../../../../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I../../../runtime/http-server -I$(SHARED)
NASMFLAGS += $(SASS_DEFINES)
# SM86 decode GEMVs with 128-bit loads and the Q4_K header plane (A10G: faster
# than llama.cpp CUDA decode). Q4K_VEC=0 builds the previous kernels.
Q4K_VEC ?= 1
Q4K_DEFINES :=
ifeq ($(Q4K_VEC),1)
ifeq ($(findstring SASS_SM120,$(SASS_DEFINES)),)
Q4K_DEFINES := -DQ4K_VEC -DQ4K_COMPACT
endif
endif
NASMFLAGS += $(Q4K_DEFINES)
# test_gguf_loader.py checks the Q4_K row layout the loader was built with.
Q4K_TEST_FLAGS := $(if $(findstring Q4K_COMPACT,$(Q4K_DEFINES)),--q4k-compact)
# SSE2=1: x86-64 baseline host code (no AVX, AVX2, FMA, F16C or BMI), for hosts
# such as Westmere-EP. The GPU kernels are the same; `make verify-sse2` builds
# with SSE2=1 and fails on any instruction newer than SSE2.
SSE2      ?= 0
NASMFLAGS += -DSSE2=$(SSE2)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

OBJS := \
	$(BUILD)/sampling.o \
	$(BUILD)/nvrm.o \
	$(BUILD)/kernels_sm86.o \
	$(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o \
	$(BUILD)/gpu_model.o \
	$(BUILD)/main.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/math.o

.PHONY: all clean test-hello test-gguf-cpu test-sampling test-prompt-file test-audit test-f16-sse2 test-sse2-parity test-sse2-westmere verify-sse2 test-prefill-repeat test-fusion test-splitk FORCE

all: $(BUILD)/asm-llm-gpu

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: nvrm.asm $(BUILD)/sass.flags $(BUILD)/isa.flags nvrm_consts.inc qmd_v5_table.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/sampling.o: sampling.asm $(BUILD)/isa.flags | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

# Rebuild the kernel pack when SASS_DEFINES (e.g. -DSASS_SM120) changes.
$(BUILD)/sass.flags: FORCE | $(BUILD)
	@echo '$(SASS_DEFINES)' | cmp -s - $@ || echo '$(SASS_DEFINES)' > $@

# Rebuild the host objects when SSE2 changes.
$(BUILD)/isa.flags: FORCE | $(BUILD)
	@echo 'SSE2=$(SSE2)' | cmp -s - $@ || echo 'SSE2=$(SSE2)' > $@

# Rebuild the objects that read the Q4K_* defines when Q4K_VEC changes.
$(BUILD)/q4k.flags: FORCE | $(BUILD)
	@echo '$(Q4K_DEFINES)' | cmp -s - $@ || echo '$(Q4K_DEFINES)' > $@

$(BUILD)/kernels_sm86.o: kernels_sm86.asm $(BUILD)/sass.flags kernels_sample_sm86.inc kernels_prefill_sm86.asm matvec_128.inc sass_sm86.inc q4k/sass_q4k_ext.inc q4k/kernels_q4k_sm86.asm q4k/kernels_q4k_prefill_sm86.asm q4k/kernels_q4k_dp4a_sm86.asm q4k/kernels_q4k_vec_sm86.inc q4k/kernels_kq_imma_sm86.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_loader.o: gguf_loader.asm gguf_consts.inc $(SHARED)/constants.inc $(SHARED)/sse2_compat.inc $(SHARED)/f16_sse2.inc $(BUILD)/isa.flags $(BUILD)/q4k.flags | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer_gguf.o: tokenizer_gguf.asm pretokenizer.inc unicode_categories.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gpu_model.o: gpu_model.asm $(BUILD)/sass.flags $(BUILD)/isa.flags $(BUILD)/q4k.flags gguf_consts.inc nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/main.o: main.asm $(BUILD)/sass.flags $(BUILD)/isa.flags prompt_file.inc chat_io.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc $(BUILD)/isa.flags | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc $(BUILD)/isa.flags | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-gpu: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

$(BUILD)/test_gguf_loader.o: test_gguf_loader.asm $(SHARED)/constants.inc $(BUILD)/isa.flags | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gguf_loader: $(BUILD)/test_gguf_loader.o $(BUILD)/math.o $(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/syscalls.o
	$(LD) $(LDFLAGS) -o $@ $^

test-gguf-cpu: $(BUILD)/test_gguf_loader
	python3 test_gguf_loader.py $< $(Q4K_TEST_FLAGS)

test-sampling: $(BUILD)/sampling.o $(BUILD)/math.o $(BUILD)/syscalls.o
	$(LD) -shared -Bsymbolic -z noexecstack -o $(BUILD)/test-sampling.so $^
	python3 test_sampling.py $(BUILD)/test-sampling.so

$(BUILD)/test_prompt_file.o: test_prompt_file.asm prompt_file.inc $(SHARED)/constants.inc $(BUILD)/isa.flags | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

test-prompt-file: $(BUILD)/test_prompt_file.o $(BUILD)/syscalls.o $(BUILD)/asm-llm-gpu
	$(LD) -shared -Bsymbolic -z noexecstack -o $(BUILD)/test-prompt-file.so $(BUILD)/test_prompt_file.o $(BUILD)/syscalls.o
	python3 test_prompt_file.py $(BUILD)/test-prompt-file.so $(BUILD)/asm-llm-gpu

test-audit:
	python3 test_audit_sass.py
	python3 test_check_sm120.py

# binary16 conversions of the SSE2 build against F16C (all inputs when the CPU
# has F16C; F16_SSE2_FULL=1 adds every one of the 2^32 binary32 inputs).
$(BUILD)/test_f16_sse2.o: test_f16_sse2.asm $(SHARED)/f16_sse2.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

test-f16-sse2: $(BUILD)/test_f16_sse2.o
	$(LD) -shared -Bsymbolic -z noexecstack -o $(BUILD)/test-f16-sse2.so $^
	python3 test_f16_sse2.py $(BUILD)/test-f16-sse2.so

# Each validation goal owns its objects: concurrent recursive makes must not
# change one another's ISA stamp or reuse objects built for a different ISA.
PARITY_AVX2_BUILD := $(BUILD)/parity-avx2
PARITY_SSE2_BUILD := $(BUILD)/parity-sse2
WESTMERE_BUILD    := $(BUILD)/westmere
VERIFY_SSE2_BUILD := $(BUILD)/verify-sse2

# The SSE2 loader must stage the same bytes as the AVX2 one (needs an AVX2 + F16C CPU).
test-sse2-parity:
	$(MAKE) BUILD=$(PARITY_AVX2_BUILD) SSE2=0 $(PARITY_AVX2_BUILD)/test_gguf_loader
	$(MAKE) BUILD=$(PARITY_SSE2_BUILD) SSE2=1 $(PARITY_SSE2_BUILD)/test_gguf_loader
	python3 test_sse2_parity.py $(PARITY_AVX2_BUILD)/test_gguf_loader $(PARITY_SSE2_BUILD)/test_gguf_loader

# The SSE2 tests natively, then on an emulated Westmere CPU (no AVX), where any
# AVX instruction is an illegal-instruction fault. Needs qemu-user, and a host
# whose own C library runs on that CPU: the sampler and binary16 tests run the
# host's python3 under emulation. GitHub's Ubuntu 26.04 runner image fails
# that (its dynamic loader uses AVX); Ubuntu 24.04 passes.
QEMU ?= qemu-x86_64 -cpu Westmere
test-sse2-westmere:
	@$(QEMU) /bin/true || { echo "test-sse2-westmere: this host's own programs (/bin/true) cannot run under '$(QEMU)': its C library needs a newer CPU. Run this target on a host with a baseline x86-64 userspace, such as Ubuntu 24.04." >&2; exit 1; }
	$(MAKE) BUILD=$(WESTMERE_BUILD) SSE2=1 test-gguf-cpu test-sampling test-f16-sse2
	printf '#!/bin/sh\nexec $(QEMU) %s "$$@"\n' "$(abspath $(WESTMERE_BUILD))/test_gguf_loader" > $(WESTMERE_BUILD)/test_gguf_loader.westmere
	chmod +x $(WESTMERE_BUILD)/test_gguf_loader.westmere
	python3 test_gguf_loader.py $(WESTMERE_BUILD)/test_gguf_loader.westmere $(Q4K_TEST_FLAGS)
	$(QEMU) $$(command -v python3) test_sampling.py $(WESTMERE_BUILD)/test-sampling.so
	$(QEMU) $$(command -v python3) test_f16_sse2.py $(WESTMERE_BUILD)/test-f16-sse2.so

# Build the x86-64 baseline engine and scan it: no instruction newer than SSE2.
verify-sse2:
	$(MAKE) BUILD=$(VERIFY_SSE2_BUILD) SSE2=1 $(VERIFY_SSE2_BUILD)/asm-llm-gpu
	python3 ../../../../scripts/check_isa.py --profile sse2 $(VERIFY_SSE2_BUILD)/asm-llm-gpu

test-hello: $(BUILD)/nvrm.o | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $(BUILD)/test_hello.o test_hello.asm
	$(LD) $(LDFLAGS) -o $(BUILD)/test_hello $(BUILD)/nvrm.o $(BUILD)/test_hello.o
	$(BUILD)/test_hello

# SM120 decode fusions against the unfused path on synthetic data (RTX 50xx), a few seconds:
#   make test-fusion SASS_DEFINES=-DSASS_SM120 [GPU=0]
test-fusion: $(BUILD)/nvrm.o $(BUILD)/kernels_sm86.o $(BUILD)/syscalls.o | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $(BUILD)/test_fusion.o test_fusion.asm
	$(LD) $(LDFLAGS) -o $(BUILD)/test_fusion $(BUILD)/nvrm.o $(BUILD)/kernels_sm86.o $(BUILD)/syscalls.o $(BUILD)/test_fusion.o
	$(BUILD)/test_fusion $(GPU)

# GPU smoke test: repeats the prompts behind PORTING_SM120.md 3.4-3.7, about 80 seconds:
#   make test-prefill-repeat SASS_DEFINES=-DSASS_SM120 MODEL=Qwen3-4B-Q4_K_M.gguf [RUNS=40 TURNS=1000]
test-prefill-repeat: RUNS ?= 40
test-prefill-repeat: TURNS ?= 1000
test-prefill-repeat: $(BUILD)/asm-llm-gpu
	./test_prefill_repeat.sh $(BUILD)/asm-llm-gpu "$(MODEL)" $(RUNS) $(TURNS)

# SM120 split-K prefill GEMMs against the unsplit kernels on synthetic data (RTX 50xx), a few seconds:
#   make test-splitk SASS_DEFINES=-DSASS_SM120 [GPU=0]
test-splitk: $(BUILD)/nvrm.o $(BUILD)/kernels_sm86.o $(BUILD)/syscalls.o | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $(BUILD)/test_splitk.o test_splitk.asm
	$(LD) $(LDFLAGS) -o $(BUILD)/test_splitk $(BUILD)/nvrm.o $(BUILD)/kernels_sm86.o $(BUILD)/syscalls.o $(BUILD)/test_splitk.o
	$(BUILD)/test_splitk $(GPU)

# Offline SM120 decode comparison (NumPy and nvdisasm, no GPU).
.PHONY: test-rms-pack
test-rms-pack: pack_dir = $(BUILD)/rms-pack
test-rms-pack:
	$(MAKE) BUILD=$(pack_dir) SASS_DEFINES="-DSASS_SM120 -DRMS_PACK_1024" all
	objcopy -O binary -j .rodata $(pack_dir)/kernels_sm86.o $(pack_dir)/k.bin
	nvdisasm -b SM120 -raw $(pack_dir)/k.bin > $(pack_dir)/k.dis
	nm -n $(pack_dir)/kernels_sm86.o > $(pack_dir)/k.nm
	python3 -B check_rms_pack.py $(pack_dir)/k.dis $(pack_dir)/k.nm

clean:
	rm -rf $(BUILD)
