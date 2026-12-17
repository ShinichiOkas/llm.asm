SHELL := /bin/sh
.DEFAULT_GOAL := all
.DELETE_ON_ERROR:
NASM ?= nasm
LD ?= ld
WIDTH ?= 1024
HEIGHT ?= 768
MODE := build/$(WIDTH)x$(HEIGHT)
DIMS := -DWIDTH=$(WIDTH) -DHEIGHT=$(HEIGHT)
LINUX := build/fb_ui.o build/scene.o build/backends.o
GUEST := build/fb_ui.o build/scene.o build/guest.o
EFI := build/fb_ui.obj build/scene.obj build/guest.obj
FLAGS := -Wall -Werror
export SOURCE_DATE_EPOCH := 1577836800
export TZ := UTC

.PHONY: all images image test capture
all: build/libfb_ui.a build/boot_ui_demo images
images: $(GUEST) $(EFI) build/cdboot
	$(MAKE) image WIDTH=1024 HEIGHT=768
	$(MAKE) image WIDTH=1280 HEIGHT=720
image: $(MODE)/boot_ui_demo.iso

build $(MODE):
	mkdir -p $@
build/%.o: %.asm fb_abi.inc | build
	$(NASM) $(FLAGS) -f elf64 -o $@ $<
build/%.obj: %.asm fb_abi.inc | build
	$(NASM) $(FLAGS) -f win64 -o $@ $<
build/fb_ui.o build/fb_ui.obj: text.inc fonts/8x16.fnt fonts/16x32.fnt
build/guest.o: boot/guest.asm fb_abi.inc | build
	$(NASM) $(FLAGS) -f elf64 -o $@ $<
build/guest.obj: boot/guest.asm fb_abi.inc | build
	$(NASM) $(FLAGS) -f win64 -o $@ $<
build/backends.o: linux/backends.asm fb_abi.inc | build
	$(NASM) $(FLAGS) -f elf64 -o $@ $<
build/demo.o: linux/demo.asm fb_abi.inc | build
	$(NASM) $(FLAGS) -f elf64 -o $@ $<
build/boot_ui_demo: build/demo.o $(LINUX)
	$(LD) -static -z noexecstack --build-id=none -s -o $@ $^
build/libfb_ui.a: build/fb_ui.o
	$(AR) rcsD $@ $^
build/libtest.so: $(LINUX)
	$(LD) -shared -Bsymbolic -z noexecstack -o $@ $^

$(MODE)/bios.o: boot/bios.asm fb_abi.inc | $(MODE)
	$(NASM) $(FLAGS) -f elf64 $(DIMS) -o $@ $<
$(MODE)/boot_ui_kernel.elf: $(MODE)/bios.o $(GUEST) boot/bios.ld
	$(LD) -T boot/bios.ld -z noexecstack --build-id=none -o $@ $(filter %.o,$^)
build/cdboot: boot/cdboot.asm | build
	$(NASM) $(FLAGS) -f bin -o $@ $<
$(MODE)/bios.img: build/cdboot $(MODE)/boot_ui_kernel.elf
	objcopy -O binary $(MODE)/boot_ui_kernel.elf $(MODE)/payload
	cat build/cdboot $(MODE)/payload > $@
$(MODE)/gop.obj: boot/gop.asm fb_abi.inc | $(MODE)
	$(NASM) $(FLAGS) -f win64 $(DIMS) -o $@ $<
$(MODE)/BOOTX64.EFI: $(MODE)/gop.obj $(EFI)
	$(LD) -mi386pep --subsystem 10 -e efi_main --image-base 0x400000 --no-insert-timestamp -s -o $@ $^
$(MODE)/esp.img: $(MODE)/BOOTX64.EFI
	truncate -s 0 $@
	truncate -s 1440K $@
	mkfs.fat --invariant -n STUDIO $@ >/dev/null
	mmd -i $@ ::/EFI ::/EFI/BOOT
	mcopy -i $@ $< ::/EFI/BOOT/BOOTX64.EFI
$(MODE)/boot_ui_demo.iso: $(MODE)/bios.img $(MODE)/esp.img
	mkdir -p $(MODE)/iso
	cp $^ $(MODE)/iso/
	xorriso -as mkisofs -quiet -V BOOT_STUDIO --modification-date=2020010100000000 \
	    --set_all_file_dates 2020010100000000 -b bios.img -no-emul-boot \
	    -boot-load-size 4 -boot-info-table -eltorito-alt-boot -e esp.img \
	    -no-emul-boot -o $@ $(MODE)/iso

test: build/boot_ui_demo build/libtest.so
	python3 -m unittest discover -s tests -v
capture: all
	python3 tools/capture.py
