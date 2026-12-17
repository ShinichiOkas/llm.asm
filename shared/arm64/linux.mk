# Linux AArch64, native or cross-assembled and run with qemu-user.
# Keep ISA variants separate so switching back never reuses a DotProd object.
ARM_BUILD := build
ARM_ASFLAGS := -march=armv8-a
QEMU_CPU := cortex-a72
ifeq ($(DOTPROD),1)
ARM_BUILD := build/dotprod
ARM_ASFLAGS := -march=armv8-a+dotprod --defsym DOTPROD=1
QEMU_CPU := max
endif

ifneq ($(shell uname -m),aarch64)
CROSS_COMPILE ?= aarch64-linux-gnu-
RUNNER ?= qemu-aarch64 -cpu $(QEMU_CPU)
endif
