# Radeon AI PRO R9700. Reuse the gfx1100 kernel schedule and build rules.
MCPU      := gfx1201
ISA       := ../gfx1201/rdna4.inc
GFXFLAGS  := -DGFX1201
ENGINE    := asm-llm-rdna4
KFD_DEPS  := vm_sync.inc
GPU       ?= 0
TEST_ARGS := "$(GPU)"

include ../gfx1100/Makefile

# Missing shared reference files must fail verification, not reduce coverage.
REF_KERNELS := $(notdir $(KERNELS)) hello_kernel.inc bw_kernel.inc
verify-isa: $(addprefix $(GFX1100)/,$(REF_KERNELS:.inc=.s))

.PHONY: verify-static test-model test-model-long
verify-static: all
	@set -e; for b in $(BUILD)/$(ENGINE) $(BUILD)/test_hello $(BUILD)/test_bw $(BUILD)/test_gemv $(BUILD)/test_gemv_k; do \
		headers=$$(readelf -lW "$$b"); \
		if echo "$$headers" | grep -Eq 'INTERP|DYNAMIC'; then exit 1; fi; \
		echo "$$headers" | grep -Eq 'GNU_STACK.* RW '; \
		echo "[PASS] $$b static with non-executable stack"; \
	done

test-model test-model-long: $(BUILD)/$(ENGINE)
	python3 test_model.py "$<" "$(MODEL)" --gpu "$(GPU)" $(if $(filter test-model-long,$@),--long)
