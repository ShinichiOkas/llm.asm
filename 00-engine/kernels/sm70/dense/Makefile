# Volta SM70 (GV100 / Tesla V100): Pure x86-64 NASM + Hand-Assembled SM70 SASS GPU Engine
# Zero libcuda.so. Zero libc. Zero nvcc. Zero ptxas. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
BASE      := ../../sm86/dense
SHARED    := ../../../../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I$(BASE) -I../../../runtime/http-server -I$(SHARED)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

OBJS := \
	$(BUILD)/sampling.o \
	$(BUILD)/nvrm.o \
	$(BUILD)/kernels_sm70.o \
	$(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o \
	$(BUILD)/gpu_model.o \
	$(BUILD)/main.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/math.o

.PHONY: all clean audit test-hello test-gguf-cpu test-sampling

all: $(BUILD)/asm-llm-gpu

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: nvrm.asm nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/sampling.o: $(BASE)/sampling.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/kernels_sm70.o: kernels_sm70.asm kernels_sample_sm70.inc kernels_prefill_sm70.asm $(BASE)/matvec_128.inc sass_sm70.inc q4k/kernels_q4k_sm70.asm q4k/kernels_q4k_prefill_sm70.asm q4k/kernels_q4k_dp4a_sm70.asm q4k/kernels_gqa_hmma_sm70.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_loader.o: gguf_loader.asm $(BASE)/gguf_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(BASE)/tokenizer_gguf.asm $(BASE)/pretokenizer.inc $(BASE)/unicode_categories.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gpu_model.o: gpu_model.asm $(BASE)/gguf_consts.inc nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/main.o: main.asm $(BASE)/chat_io.inc serve_abi.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-gpu: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

audit: $(BUILD)/kernels_sm70.o $(BUILD)/asm-llm-gpu
	python3 audit_sass_sm70.py $(BUILD)/kernels_sm70.o $(BUILD)/asm-llm-gpu

$(BUILD)/test_gguf_loader.o: test_gguf_loader.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gguf_loader: $(BUILD)/test_gguf_loader.o $(BUILD)/math.o $(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/syscalls.o
	$(LD) $(LDFLAGS) -o $@ $^

test-gguf-cpu: $(BUILD)/test_gguf_loader
	python3 $(BASE)/test_gguf_loader.py $<

test-sampling: $(BUILD)/sampling.o $(BUILD)/math.o $(BUILD)/syscalls.o
	$(LD) -shared -Bsymbolic -z noexecstack -o $(BUILD)/test-sampling.so $^
	python3 $(BASE)/test_sampling.py $(BUILD)/test-sampling.so

test-hello: $(BUILD)/nvrm.o | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $(BUILD)/test_hello.o test_hello.asm
	$(LD) $(LDFLAGS) -o $(BUILD)/test_hello $(BUILD)/nvrm.o $(BUILD)/test_hello.o
	$(BUILD)/test_hello

clean:
	rm -rf $(BUILD)
