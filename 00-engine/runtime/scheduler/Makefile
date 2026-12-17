NASM ?= nasm
LD ?= ld
BUILD := build
ASMFLAGS := -Werror -f elf64 -I./
.PHONY: all test
all: $(BUILD)/test-native $(BUILD)/libscheduler.so

$(BUILD):
	mkdir -p $@

$(BUILD)/scheduler.o: scheduler.asm scheduler_abi.inc radix.inc batch.inc verify.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/native.o: test_native.asm scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test-native: $(BUILD)/native.o $(BUILD)/scheduler.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/libscheduler.so: $(BUILD)/scheduler.o
	$(LD) -shared -Bsymbolic-functions -z defs -z noexecstack -o $@ $<

test: all
	$(BUILD)/test-native
	python3 test_reference.py $(BUILD)/libscheduler.so
	python3 -c "import subprocess; files=['$(BUILD)/test-native','$(BUILD)/libscheduler.so']; assert all(any('GNU_STACK' in line and ' RW ' in line for line in subprocess.check_output(['readelf','-lW', f],text=True).splitlines()) for f in files)"
