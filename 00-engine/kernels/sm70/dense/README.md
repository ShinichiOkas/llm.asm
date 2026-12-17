# Volta `SM70` (`GV100` / Tesla V100) Pure-NASM Single-GPU Engine

Pure Linux x86-64 NASM + hand-assembled NVIDIA Volta `SM70` SASS LLM inference engine for **Tesla V100 (SXM2 / PCIe) and Titan V** — built with **only `nasm` and `ld`** (zero C/C++, zero `libc`, zero `libcuda.so`, zero `cuBLAS`, zero `nvcc`/`ptxas` at runtime).

## Key Capabilities Beyond `SM86`

- **Volta `GV100` (`SM70`) Direct NVRM/UVM Driver (`nvrm.asm`, `nvrm_consts.inc`):**
  - Talks directly to `/dev/nvidiactl`, `/dev/nvidia<N>`, and `/dev/nvidia-uvm` on proprietary NVIDIA `580.x` drivers (`368`-byte `NV_CHANNEL_ALLOC_PARAMS`).
  - Uses Volta hardware classes: `VOLTA_USERMODE_A (0xC361)`, `VOLTA_CHANNEL_GPFIFO_A (0xC36F)`, `VOLTA_COMPUTE_A (0xC3C0)`, `VOLTA_DMA_COPY_A (0xC3B5)`, and hardware-chained `QMDv02_02` (`DEPENDENT_QMD`) launch graphs.
  - Supports single-GPU device selection (`--gpu N`, validated `0..63`) and cached sysmem staging (`GPU_ALLOC_CACHED`).
  - Propagates GPU wait timeouts (`GPU_ERR_TIMEOUT = -110`, distinct from `-1` bounds errors) with sticky channel poisoning (`g_gpu_poisoned` / `abi_poisoned`) through initialization, DMA uploads, batched/serial prefill, decode, and the `--serve-abi` protocol (`ABI_ERROR` + KV cache invalidation).
- **52 Real Hand-Assembled Volta `SM70` SASS Kernels (`14,208` real-kernel slots; `14,352` total slots including `9` `EXIT`-only SM86-compat stubs and `2` symbol aliases — `0` errors vs `nvdisasm -b SM70`):**
  - **Decode:** `Q8_0`, `Q4_K`, and `Q6_K` `IDP.4A.S8.S8` (`dp4a`) MatVecs with Volta evict-first streaming hints (`LDG.E.*.EF.SYS`), split-K `4w` dispatch, compacted 64-register SwiGLU (`+33%` SM70 occupancy), and fused 8-lane sub-warp Q8_1 epilogue in `k_fused_qk_rope_gqa`.
  - **VRAM-Resident Execution:** Decode QMD chains, `cbuf0` slabs, and decode/prefill dynamic state (`pos`, `batch_B`, `start_pos`) are mirrored in HBM2 to eliminate per-kernel PCIe host-sysmem reads.
  - **Volta `HMMA.884.F32.F32` Tensor Core Prefill:** Pipelined 4-slice `K8` double-buffered `HMMA.884` GEMMs (`Q8_0`, `Q4_K`, `Q6_K`) with Gray-code `STEP0..3` `.reuse` scheduling, plus a hand-assembled **Volta `HMMA.884` FlashAttention-2** kernel (`k_causal_gqa_hmma_batch_f16_outf16`, `Br=16, Bc=32, D=128`, direct coalesced `LDG.E.64` row-major `V` into `HMMA.884.F32.F32.ROW.ROW`, self-addressed `LDS.128`, zero `V` transpose).
  - **Audit transparency (`audit_sass_sm70.py`):** Explicitly separates the `52` real implemented kernels from the `9` unreachable `EXIT`-only SM86-compat stubs (`k_rmsnorm_quant_q8_batch`, `k_quant_q8_batch`, `k_swiglu_quant_q8_batch`, `k_gemm_imma_q8_0`, `k_gemm_imma_64x128_q8_0`, `k_gemm_imma_16x16_sk4_q8_0`, `k_causal_gqa_hmma_batch`, `k_causal_gqa_hmma_batch_f16`, `k_causal_gqa_hmma_batch_outf16`) and `2` symbol aliases (`k_gemm_q4_k_hmma_sm86 -> k_gemm_q4_k_hmma_64x128`, `k_gemm_q6_k_hmma_sm86 -> k_gemm_q6_k_hmma_64x128`).
- **Standalone `tools/sass-toolchain` `--arch SM70` Support:** Full encode, decode, scoreboard hazard audit, and differential `nvdisasm -b SM70` verification. Shared host helpers (`sampling.asm`, `tokenizer_gguf.asm`, `chat_io.inc`, `gguf_consts.inc`, `matvec_128.inc`, `pretokenizer.inc`, `unicode_categories.inc`) and verifiers (`test_gguf_loader.py`, `test_sampling.py`, `verify_gguf.py`) are reused directly from `../../sm86/dense` via `BASE`.

> **Scope note:** Linux Static ELF engine (`bin/asm-llm-gpu`, `bin/asm-llm-server`, `bin/llm-asm`). Bare-metal UEFI (`BOOTX64.EFI`) is excluded because Volta `GV100` predates NVIDIA's GSP-RM firmware architecture. Multi-GPU NVLink (`--pp 2` / `--tp 2`) is rejected explicitly in this single-GPU build.

## Build & Verify

```bash
cd 00-engine

# Build and verify static zero-libc ELF binaries
make TARGET=nvidia-gv100 verify-static

# Run SM70 SASS audit, hardware smoke tests, and CPU tests
# (Set NVDISASM to a CUDA 12.x nvdisasm binary; CUDA 13.x dropped SM70)
make -C kernels/sm70/dense audit test-hello test-gguf-cpu test-sampling
python3 -m unittest discover -s tools/sass-toolchain -v
make TARGET=nvidia-gv100 verify-sass NVDISASM="${NVDISASM:-nvdisasm}"
make TARGET=nvidia-gv100 test-cpu

# Run shared GGUF integration verification against llama.cpp
python3 kernels/sm86/dense/verify_gguf.py /path/to/Qwen3-4B-Q4_K_M.gguf /path/to/llama-bin --engine ./bin/asm-llm-gpu
```

## Run

```bash
# Single V100
./bin/asm-llm-gpu -m Qwen3-4B-Q4_K_M.gguf --gpu 0 --kv-fp16 -p "Explain Volta Tensor Cores in one sentence." -n 64

# OpenAI-compatible HTTP server backed by single V100
./bin/asm-llm-server --engine ./bin/asm-llm-gpu --engine-arg -m --engine-arg Qwen3-4B-Q4_K_M.gguf --engine-arg --serve-abi --model qwen3-4b --template qwen3 --host 127.0.0.1 --port 8080
```
