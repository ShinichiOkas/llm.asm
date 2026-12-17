NASM ?= nasm
NVDISASM ?= nvdisasm
PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: all check check-cpu check-sass check-model
all: build/dequant.so build/kernels.o

build:
	mkdir -p $@

build/dequant.o: dequant.asm | build
	$(NASM) -Wall -Werror -f elf64 $< -o $@

build/dequant.so: build/dequant.o
	$(CC) -shared -nostdlib -Wl,-z,noexecstack -o $@ $<

build/kernels.o: kernels.asm quant_sm86.inc attention_sm86.inc ../dense/sass_sm86.inc ../dense/q4k/sass_q4k_ext.inc | build
	$(NASM) -Wall -Werror -I../dense/ -f elf64 $< -o $@

check: check-cpu check-sass check-model

check-cpu: build/dequant.so
	$(PYTHON) check_cpu.py $(if $(GGML),--ggml "$(GGML)")
	readelf -lW $< | awk '/GNU_STACK/{print; ok=($$7=="RW")} END{exit !ok}'

check-sass: build/kernels.o
	$(PYTHON) check_sass.py --nvdisasm "$(NVDISASM)" $<

check-model:
	$(PYTHON) test_roofline.py
