# Kepler GK210 (SM37, Tesla K80) kernel pack. Built only with NASM.
# `make test` checks it against the SASS toolchain on the CPU: no GPU, no CUDA.
# See README.md.

NASM      := nasm
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I.

.PHONY: all test clean

all: $(BUILD)/kernels_sm37.o

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: %.asm sass_sm37.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

test: $(BUILD)/kernels_sm37.o $(BUILD)/test_sass_sm37.o
	NASM="$(NASM)" python3 -B test_kernels_sm37.py

clean:
	rm -rf $(BUILD)
