NASM ?= nasm
LD ?= ld
BINARY := build/asm-llm-server

.PHONY: all test
all: $(BINARY)

build/server.o: server.asm $(wildcard *.inc)
	mkdir -p build
	$(NASM) -Werror -f elf64 -o $@ $<

$(BINARY): build/server.o
	$(LD) -nostdlib -static -z noexecstack -o $@ $<

test: all
	python3 test_server.py $(BINARY)
