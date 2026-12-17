DENSE := ../dense
MOE := ../qwen35-moe
SHARED := ../../../../shared
vpath %.asm ./base_kernels:$(DENSE):$(SHARED)
ASM := nasm -Werror -f elf64 -I./ -I./base_kernels/ -I../../../runtime/http-server/ -I$(DENSE)/ -I$(SHARED)/ -I$(MOE)/
OBJS := $(addprefix build/,main.o gpu_model.o gguf_loader.o tokenizer_gguf.o nvrm.o kernels_sm86.o kernels_moe.o syscalls.o tokenizer.o pretok.o math.o)
.PHONY: all clean audit
all: build/multi-arch
build:
	mkdir -p $@
build/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc
	@mkdir -p $(dir $@)
	nasm -Werror -f elf64 -I$(SHARED)/ -MD $(@:.o=.d) -o $@ $<
build/%.o: %.asm
	@mkdir -p $(dir $@)
	$(ASM) -MD $(@:.o=.d) -o $@ $<
build/multi-arch: $(OBJS)
	ld -static -nostdlib -s -z noexecstack -o $@ $^
audit: all
	python3 audit.py
clean:
	rm -rf build
-include $(OBJS:.o=.d)
