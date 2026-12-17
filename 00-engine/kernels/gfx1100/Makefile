# AMD RDNA3 (gfx1100, RX 7900 XTX) Linux-static bring-up over raw amdkfd ioctls.
# Pure NASM + ld; llvm-mc is used only by verify-isa to check encodings.
#
# Two engines: asm-llm-rdna3 (dense Qwen3) and asm-llm-qwen4 (Qwen4-35B-A3B).
# Host sources are shared from gfx1032 via -DGFX1100 (CONTRIBUTING.md: no fork-copies).

NASM      ?= nasm
LD        := ld
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I.
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

.PHONY: all clean test-hello test-gemv test-gemv-k bench-bw verify-isa

# Full engine: the sm86/dense host (CLI, GGUF loader, tokenizer, sampler) with
# the shared gfx1032 gpu_model.asm compiled for the selected ISA.
GFX1032   := ../gfx1032
GFX1100   := ../gfx1100
MCPU      ?= gfx1100
ISA       ?= rdna3.inc
GFXFLAGS  ?= -DGFX1100
ENGINE    ?= asm-llm-rdna3
ISA_DEPS  := $(GFX1032)/rdna_target.inc $(GFX1100)/rdna3.inc $(ISA)
HOSTFLAGS := -I$(GFX1100)/ -I$(GFX1032)/ $(GFXFLAGS)
DENSE     := ../sm86/dense
SHARED    := ../../../shared
ENGFLAGS  := $(NASMFLAGS) -I$(DENSE)/ -I../../runtime/http-server/ -I$(SHARED)/
# Kernel .inc files: the four K-quant GEMVs (rows interleaved, tools/ilp_rows.py) and bw are gfx1100's own;
# the others are gfx1032's, assembled with the selected ISA macros.
SHARED_K  := $(addprefix $(GFX1032)/,gemv_q8_kernel.inc rmsnorm_kernel.inc qkrope_kernel.inc attn_kernel.inc swiglu_kernel.inc \
             argmax_kernel.inc copy_kernel.inc)
KQUANTS   := $(addprefix $(GFX1100)/,gemv_q4k_kernel.inc gemv_q5k_kernel.inc gemv_q6k_kernel.inc gemv_iq4xs_kernel.inc)
KERNELS   := $(KQUANTS) $(SHARED_K)
ENG_OBJS  := $(BUILD)/kfd.o $(BUILD)/gpu_model.o $(BUILD)/kquant_host.o $(BUILD)/main.o $(BUILD)/gguf_loader.o \
             $(BUILD)/tokenizer_gguf.o $(BUILD)/sampling.o $(BUILD)/syscalls.o \
             $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/math.o

all: $(BUILD)/test_hello $(BUILD)/test_bw $(BUILD)/test_gemv $(BUILD)/test_gemv_k $(BUILD)/$(ENGINE)

# Qwen4-35B-A3B: gfx1032's qwen4_model.asm backend and kernels, assembled with rdna3.inc (gemv_q5k and
# gemv_q6k are gfx1100's interleaved ones). gfx1201 includes this Makefile but has no Qwen4 target yet.
ifeq ($(MCPU),gfx1100)
# Every kernel that qwen4_model.asm includes
Q4_REFS := $(shell sed -n 's/^%include "\(.*_kernel\)\.inc"$$/\1/p' $(GFX1032)/qwen4_model.asm)
Q4_OBJS := $(BUILD)/kfd_q4.o $(BUILD)/qwen4_model.o $(BUILD)/cpu_moe.o $(BUILD)/kquant_host.o $(BUILD)/main_q4.o \
           $(BUILD)/gguf_loader_q4.o $(BUILD)/tokenizer_gguf.o $(BUILD)/sampling.o $(BUILD)/syscalls.o \
           $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/math.o
Q4_DEFS ?=

all: $(BUILD)/asm-llm-qwen4

$(BUILD)/kfd_q4.o: $(GFX1032)/kfd.asm $(GFX1032)/kfd_consts.inc $(KFD_DEPS) | $(BUILD)
	$(NASM) $(NASMFLAGS) $(HOSTFLAGS) -DQWEN4 -o $@ $<

$(BUILD)/qwen4_model.o: $(GFX1032)/qwen4_model.asm $(wildcard $(GFX1032)/*.inc) $(ISA_DEPS) $(KQUANTS) | $(BUILD)
	$(NASM) $(ENGFLAGS) $(HOSTFLAGS) -DQWEN4 $(Q4_DEFS) -o $@ $<

$(BUILD)/cpu_moe.o: $(GFX1032)/cpu_moe.asm $(GFX1032)/cpu_q8_kernels.inc | $(BUILD)
	$(NASM) $(ENGFLAGS) -I$(GFX1032)/ -o $@ $<

$(BUILD)/main_q4.o: $(DENSE)/main.asm $(DENSE)/prompt_file.inc $(DENSE)/serve_abi.inc | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 $(GFXFLAGS) -DQWEN4 -o $@ $<

$(BUILD)/gguf_loader_q4.o: $(DENSE)/gguf_loader.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 $(GFXFLAGS) -DQWEN4 -o $@ $<

$(BUILD)/asm-llm-qwen4: $(Q4_OBJS)
	$(LD) $(LDFLAGS) -o $@ $(Q4_OBJS)
endif

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/kfd.o: $(GFX1032)/kfd.asm $(GFX1032)/kfd_consts.inc $(KFD_DEPS) | $(BUILD)
	$(NASM) $(NASMFLAGS) $(HOSTFLAGS) -o $@ $<

$(BUILD)/test_hello.o: $(GFX1032)/test_hello.asm $(GFX1032)/kfd_consts.inc $(ISA_DEPS) $(GFX1032)/hello_kernel.inc $(GFX1032)/copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(HOSTFLAGS) -o $@ $<

$(BUILD)/test_hello: $(BUILD)/kfd.o $(BUILD)/test_hello.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_bw.o: $(GFX1032)/test_bw.asm $(GFX1032)/kfd_consts.inc $(ISA_DEPS) $(GFX1100)/bw_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(HOSTFLAGS) -o $@ $<

$(BUILD)/test_bw: $(BUILD)/kfd.o $(BUILD)/test_bw.o
	$(LD) $(LDFLAGS) -o $@ $^


$(BUILD)/test_gemv.o: $(GFX1032)/test_gemv.asm $(GFX1032)/kfd_consts.inc $(ISA_DEPS) $(GFX1032)/gemv_q8_kernel.inc $(GFX1032)/copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(HOSTFLAGS) -o $@ $<

$(BUILD)/test_gemv: $(BUILD)/kfd.o $(BUILD)/test_gemv.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_gemv_k.o: $(GFX1032)/test_gemv_k.asm $(GFX1032)/kfd_consts.inc $(ISA_DEPS) $(KQUANTS) $(GFX1032)/copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) $(HOSTFLAGS) -o $@ $<

$(BUILD)/test_gemv_k: $(BUILD)/kfd.o $(BUILD)/test_gemv_k.o
	$(LD) $(LDFLAGS) -o $@ $^

test-gemv-k: $(BUILD)/test_gemv_k
	$(BUILD)/test_gemv_k $(TEST_ARGS)

test-gemv: $(BUILD)/test_gemv
	$(BUILD)/test_gemv $(TEST_ARGS)

bench-bw: $(BUILD)/test_bw
	$(BUILD)/test_bw $(TEST_ARGS)

test-hello: $(BUILD)/test_hello
	$(BUILD)/test_hello $(TEST_ARGS)

verify-isa:
	KDIR=$(GFX1100) INC_DIR=$(GFX1032) MCPU=$(MCPU) MACROS=$(ISA) SHARED_REFS="$(Q4_REFS)" $(GFX1032)/verify_isa.sh

clean:
	rm -rf $(BUILD)/* 2>/dev/null || true

$(BUILD)/gpu_model.o: $(GFX1032)/gpu_model.asm $(GFX1032)/rdna2_common.inc $(GFX1032)/kfd_consts.inc $(ISA_DEPS) $(KERNELS) | $(BUILD)
	$(NASM) $(ENGFLAGS) $(HOSTFLAGS) -o $@ $<

$(BUILD)/main.o: $(DENSE)/main.asm $(DENSE)/prompt_file.inc | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 $(GFXFLAGS) -o $@ $<

$(BUILD)/kquant_host.o: $(GFX1032)/kquant_host.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/gguf_loader.o: $(DENSE)/gguf_loader.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 $(GFXFLAGS) -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(DENSE)/tokenizer_gguf.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/sampling.o: $(DENSE)/sampling.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/$(ENGINE): $(ENG_OBJS)
	$(LD) $(LDFLAGS) -o $@ $(ENG_OBJS)