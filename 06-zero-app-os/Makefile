NASM    := nasm
LD      := ld
OBJCOPY := objcopy

SRC_DIR := src
BUILD   := build
AFLAGS  := -f elf64 -I$(SRC_DIR)/
LDFLAGS := -m elf_x86_64 -T linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

ELF64   := $(BUILD)/zero-app-os.elf64
ELF     := $(BUILD)/zero-app-os.elf
ISO     := $(BUILD)/zero-app-os.iso
MODEL   ?= minicpm5-2b-zeroapp-v21-q8_0.zappm

OBJS := \
	$(BUILD)/boot.o \
	$(BUILD)/avx_asm.o \
	$(BUILD)/ap_trampoline.o \
	$(BUILD)/drivers.o \
	$(BUILD)/usb2ps2.o \
	$(BUILD)/xhci.o \
	$(BUILD)/xhci_drivers_hid.o \
	$(BUILD)/sandbox.o \
	$(BUILD)/uasm.o \
	$(BUILD)/demos.o \
	$(BUILD)/frame160.o \
	$(BUILD)/zapp_smp.o \
	$(BUILD)/zapp_llm.o \
	$(BUILD)/zapp_ai.o \
	$(BUILD)/kernel.o

RAM     ?= 256M
VNC     ?= :1
CMDLINE ?=

.PHONY: all iso iso-full check run vnc test smoke clean

all: $(ELF)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: $(SRC_DIR)/%.asm $(SRC_DIR)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/usb2ps2.o $(BUILD)/xhci.o $(BUILD)/xhci_drivers_hid.o: $(BUILD)/%.o: ../shared/usb/%.asm ../shared/usb/xhci.inc | $(BUILD)
	$(NASM) $(AFLAGS) -I../shared/usb/ $< -o $@

$(ELF64): $(OBJS) linker.ld
	$(LD) $(LDFLAGS) $(OBJS) -o $@

$(ELF): $(ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@
	@ls -lh $@

iso: $(ELF) scripts/mkiso.sh
	bash scripts/mkiso.sh $(ELF) $(ISO)

iso-full: $(ELF) scripts/mkiso.sh
	bash scripts/mkiso.sh $(ELF) $(ISO) $(MODEL)

check: $(ELF)
	ls -la $(ELF)
	file $(ELF)
	readelf -S $(ELF)
	readelf -d $(ELF) || true

run: $(ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp 1 \
		-vga std -display none -serial stdio \
		-kernel $(ELF) -append "$(CMDLINE)"

vnc: $(ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp 1 \
		-vga std -vnc $(VNC) -serial stdio \
		-kernel $(ELF) -append "$(CMDLINE)"

test: $(ELF)
	python3 scripts/verify_qemu.py --kernel $(ELF)

smoke: $(ELF)
	python3 scripts/smoke_qemu.py --kernel $(ELF)

clean:
	rm -rf $(BUILD)

$(BUILD)/demos.o: apps/*.uasm apps160/*.uasm
$(BUILD)/zapp_ai.o: $(SRC_DIR)/zapp_demos_broken.inc
