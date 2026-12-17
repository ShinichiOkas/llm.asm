# Makefile for SPEC-SASS (RTX 3090 SM86)
NVCC      ?= /usr/local/cuda/bin/nvcc
CXX       ?= g++
CUDA_INC  ?= /usr/local/cuda/include
BUILD     := build
ARCH      := sm_86

.PHONY: all clean test-abba-host

all: $(BUILD)/libspec_sass.so \
     $(BUILD)/q4k_gemm_sm86_O3.cubin \
     $(BUILD)/q4k_gemm_sm86_O1.cubin \
     $(BUILD)/qwen3_ops_sm86.cubin \
     $(BUILD)/potts_mcmc_sm86.cubin

$(BUILD):
	mkdir -p $(BUILD)

# Target SM86 Q4_K Dequant+GEMM CUBINs (both -O3 and unscheduled -O1 baselines)
$(BUILD)/q4k_gemm_sm86_O3.cubin: kernels/q4k_gemm_sm86.cu | $(BUILD)
	$(NVCC) -O3 -arch=$(ARCH) -Xptxas=-O3,-v -cubin $< -o $@

$(BUILD)/q4k_gemm_sm86_O1.cubin: kernels/q4k_gemm_sm86.cu | $(BUILD)
	$(NVCC) -O3 -arch=$(ARCH) -Xptxas=-O1,-v -cubin $< -o $@

# Supporting Qwen3-0.6B ops & GPU Parallel Tempering MCMC kernels
$(BUILD)/qwen3_ops_sm86.cubin: kernels/qwen3_ops_sm86.cu | $(BUILD)
	$(NVCC) -O3 -arch=$(ARCH) -cubin $< -o $@

$(BUILD)/potts_mcmc_sm86.cubin: kernels/potts_mcmc.cu | $(BUILD)
	$(NVCC) -O3 -arch=$(ARCH) -cubin $< -o $@

# CUDA Driver API Runtime shared library
$(BUILD)/libspec_sass.so: csrc/spec_sass_runtime.cu csrc/abba_output.h | $(BUILD)
	$(CXX) -O3 -shared -fPIC -std=c++17 -x c++ -I$(CUDA_INC) $< -o $@ -lcuda -lpthread

test-abba-host: $(BUILD)/test_abba_output_host
	$<

$(BUILD)/test_abba_output_host: tests/test_abba_output_host.cpp csrc/abba_output.h | $(BUILD)
	$(CXX) -O3 -std=c++17 -Wall -Wextra $< -o $@

clean:
	rm -rf $(BUILD)
