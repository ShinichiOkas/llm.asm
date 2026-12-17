# ARMv8-A system emulation on QEMU virt. No Linux runtime in the guest.
ifneq ($(shell uname -m),aarch64)
CROSS_COMPILE ?= aarch64-linux-gnu-
endif
PHASE1 := ../../01-qwen3-inference/arm64
SHARED := ../../shared/arm64
OBJECTS := boot kernel main transformer syscalls attention math matmul
vpath %.S $(PHASE1) $(SHARED)

.PHONY: all run test
all: build/kernel.elf

build:
	mkdir -p $@

build/%.o: %.S $(PHASE1)/constants.inc | build
	$(CROSS_COMPILE)as -march=armv8-a --fatal-warnings --defsym BAREMETAL=1 -I$(PHASE1) -o $@ $<

TEST_KERNELS := build/stalled.elf build/fault.elf build/zero.elf build/zero-stalled.elf
build/zero-smp.o: smp.S | build
	$(CROSS_COMPILE)as -march=armv8-a --fatal-warnings --defsym TEST_ZERO_FREQ=1 -o $@ $<

build/kernel.elf build/fault.elf build/stalled.elf: build/smp.o
build/zero.elf build/zero-stalled.elf: build/zero-smp.o
build/fault.elf: build/test_fault.o
build/fault.elf: EXTRA_LDFLAGS := --wrap=kernel_main
build/stalled.elf build/zero-stalled.elf: build/test_stall.o
build/stalled.elf build/zero-stalled.elf: EXTRA_LDFLAGS := --wrap=worker_main
build/kernel.elf $(TEST_KERNELS): $(OBJECTS:%=build/%.o) linker.ld
	$(CROSS_COMPILE)ld --fatal-warnings -T linker.ld --wrap=matmul_q8_0_range $(EXTRA_LDFLAGS) -o $@ $(filter %.o,$^)

MODEL ?= ../../models/qwen3-0.6b-q8_0.asmbin
CPUS ?= 1
TOKENS ?= 1,2
COUNT ?= 8
run: build/kernel.elf
	python3 run.py "$(MODEL)" --cpus "$(CPUS)" --tokens "$(TOKENS)" -n "$(COUNT)"

test: build/kernel.elf $(TEST_KERNELS)
	$(MAKE) -C $(PHASE1) all
	cd ../.. && NM=$(CROSS_COMPILE)nm python3 -B 02-baremetal-os/arm64/test_boot.py
