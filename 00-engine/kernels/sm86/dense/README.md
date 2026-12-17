# Phase 07: Pure x86-64 NASM + Hand-Assembled NVIDIA Ampere SM86 SASS

A static Linux x86-64 executable for dense Qwen3 text generation on Ampere SM86. The engine reads GGUF v2/v3 and ASMBIN v2, issues commands through NVRM/UVM, and runs hand-assembled SM86 kernels for decode and batched prefill.

```sh
make
build/asm-llm-gpu -m Qwen3-8B-Q8_0.gguf --gpu 0 --chat --kv-fp16 --max-seq 16384
build/asm-llm-gpu -m Qwen3-8B-Q8_0.gguf -f prompt.txt -n 128
```

Use `-f FILE` instead of `-p TEXT` to load prompts from a regular file (useful for long prompts above Linux's 128 KiB single-argument limit).

For seeded generation, add `--temp 0.7 --top-k 40 --top-p 0.9 --seed 42` to either a prompt or a chat command. Use `--repeat-penalty 1.1` to penalize tokens seen in the last 64 positions. The default `--temp 0` runs GPU argmax.

The GPU index follows PCI domain, bus, slot and function order. For CUDA reference runs on this rig, use `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` to select the same card as `--gpu 0`.

Chat retains the KV cache across turns. Use `/stats` to inspect occupancy and the last turn's throughput, `/clear` to start an empty conversation, and `/quit`, `/exit`, or EOF to leave. FP32 KV remains the default for compatibility. FP16 KV halves cache storage. The verification commands, native tensor ABI, measured performance and model coverage are in [the engineering report](ENGINEERING.md).

- **Zero `libcuda.so`** / zero `libcudart.so` / zero CUDA driver API
- **Zero `libc`** (direct Linux x86-64 `openat` / `ioctl` / `mmap` / `write` syscalls)
- **Zero `nvcc` / zero `ptxas`** (every 128-bit Ampere `SM86` SASS instruction, including `IMMA.16832.S8.S8`, `HMMA.16816.F32.F16`, `LDSM.16.M88/MT88`, `F2FP.PACK_AB`, and `I2IP.S8.S32.SAT`, is assembled directly by NASM macros in `sass_sm86.inc` and verified clean by `nvdisasm -b SM86` with 0 errors)
- **Zero C / C++ / Rust / Python** at build or runtime - built strictly with `nasm` + `ld`

---

## Original ASMBIN baseline (`Qwen3-0.6B Q8_0`, Same Physical GPU)

Measured back-to-back on the exact same NVIDIA GeForce RTX 3090 (`GA102`, PCI `0000:C5:00.0`, driver `610.43.02`, `P0 2130 / 9751 MHz` max clocks):
- `llama.cpp` CUDA: `llama-bench -ngl 99 -p 32,128,512 -n 64,128,512 -r 5` (5 in-process iterations on `Qwen3-0.6B-Q8_0.gguf`, build `9cde3321`).
- `asm-llm-gpu`: fresh process per run (5 runs for `pp32/128/512` including final LM-head logits, 3 runs for `tg64/128/512`).

| Metric | `llama.cpp` CUDA (`llama-bench -r 5`) | `asm-llm-gpu` (`83 KB` NASM + SM86 SASS) | Speedup vs `llama-bench` avg |
|---|---:|---:|---:|
| **`pp32`** (32 prompt tokens) | `7,204.1 +/- 2,302.0 tok/s` | **`7,937.6 +/- 186.3 tok/s`** (median `4.03 ms`, best `8,133.8`) | **+10.2%** |
| **`pp128`** (128 prompt tokens) | `15,003.3 +/- 2,613.2 tok/s` | **`20,974.3 +/- 127.5 tok/s`** (median `6.10 ms`, best `21,114.1`) | **+39.8%** |
| **`pp512`** (512 prompt tokens) | `28,508.2 +/- 5,169.6 tok/s` | **`35,000.0 +/- 56.2 tok/s`** (median `14.63 ms`, best `35,076.9`) | **+22.8%** |
| **`tg64`** (64 decode tokens) | `519.3 +/- 5.9 tok/s` | **`747.0 +/- 14.6 tok/s`** (median `754.2 tok/s`) | **+43.8%** |
| **`tg128`** (128 decode tokens) | `520.0 +/- 2.2 tok/s` | **`736.0 +/- 1.2 tok/s`** (`1.36 ms/tok`) | **+41.5%** |
| **`tg512`** (512 decode tokens) | `508.6 +/- 0.9 tok/s` | **`656.5 +/- 0.7 tok/s`** (`1.52 ms/tok`) | **+29.1%** |
| **Load + VRAM upload + graph bake** | - | **`~305 ms`** (ReBAR WC copy, DMA CE fallback) | - |
| **Binary size / deps** | dynamic ELF + `libcuda.so` + `libc` | **`83 KB` static ELF** (`not a dynamic executable`) | - |

> Note on steady-state warm `llama-bench` samples (runs 2-5 excluding cold run 1): `llama-bench` sustains `8,258 / 16,177 / 30,617 tok/s` on `pp32 / pp128 / pp512`. Even against warm in-process `llama-bench` runs, cold-start `asm-llm-gpu` leads by **+29.7% on `pp128`** and **+14.3% on `pp512`**, while beating `llama.cpp` by **+29% to +44%** across all decode lengths.

### Batched Prefill Per-Kernel Profile (`pp32 / pp128 / pp512`, 28 Layers)

| Stage (28 layers total) | `pp32` (`4.25 ms`) | `pp128` (`6.07 ms`) | `pp512` (`14.62 ms`) |
|---|---:|---:|---:|
| `k_rmsnorm_quant_q8_batch` (x56) | `0.30 ms` | `0.38 ms` | `0.46 ms` |
| `QKV` Tensor GEMM (x28) | `0.40 ms` | `0.71 ms` | `2.31 ms` |
| `k_qk_norm_rope_kv_batch` (x28) | `0.16 ms` | `0.10 ms` | `0.62 ms` |
| `GQA` FlashAttention-2 + fused Q8 (x28) | `0.25 ms` (FP32) | `0.57 ms` (`HMMA`) | `2.32 ms` (`HMMA`) |
| `O-proj` Tensor GEMM (x28) | `0.43 ms` | `0.69 ms` | `1.58 ms` |
| `Gate+Up` Tensor GEMM (x28) | `0.62 ms` | `0.91 ms` | `3.40 ms` |
| `k_swiglu_quant_q8_batch` (x28) | `0.21 ms` | `0.26 ms` | `0.61 ms` |
| `Down-proj` Tensor GEMM (x28) | `0.52 ms` | `0.94 ms` | `2.06 ms` |
| Embed + LM-head tail + 258-QMD chain | `1.36 ms` | `1.51 ms` | `1.26 ms` |

At `pp512`, the four layer projections (`451.0 GOP`) complete in `9.35 ms`, sustaining **48.2 effective INT8 TOP/s** end-to-end including per-32-block FP32 scale dequantization, shared-memory epilogue transpose, and residual addition. Hand-assembled `HMMA.16816.F32.F16` FlashAttention-2 cut `pp512` attention from `8.57 ms` (FP32 CUDA cores) down to **`2.32 ms` (3.7x speedup)**.

---

## Numerical Parity & Determinism

Verified 3-run bitwise determinism (`det=True`) and greedy token parity against `--pp-serial` (exact FP32-activation token-by-token reference) across short, medium, long, and multi-chunk prompts:

- **Short prompt (`23` tok, `16x16_sk4` + FP32 GQA):** `"Explain x86 assembly language in one sentence."` -> **100% deterministic, exact token-for-token match with `--pp-serial`**
- **Primes (`20` tok):** `"List the first 5 prime numbers."` -> **100% deterministic, exact token-for-token match**
- **Medium prompt (`55` tok, `64x64` + `16x16_sk4` + `HMMA.16816` FlashAttention-2):** -> **100% deterministic, exact token-for-token match**
- **Multi-chunk long prompt (`599` tok = `512 + 87` chunks, `HMMA` + KV-cache continuation):** -> **100% deterministic, exact token-for-token match**
- **Boundary length sweep:** verified clean with zero hangs on lengths `12, 16, 31, 32, 33, 64, 127, 128, 129, 192, 256, 511, 512, 513`.
- **Single-token decode (`--pp-serial`) Layer-0 parity (`scripts/verify_ref.py`):** `embed` max_abs_diff `0.0000000`, `rmsnorm` `0.0000000`, `qkv` `0.0000019` (`cosine = 1.00000000`).

---

## Architecture

### 1. Pure-NASM NVRM / UVM User-Space Driver (`nvrm.asm`, `nvrm_consts.inc`)
- Opens `/dev/nvidiactl`, the selected card’s `/dev/nvidia<minor>`, and `/dev/nvidia-uvm` directly via `SYS_openat` and `SYS_ioctl`.
- Allocates `NV01_ROOT_CLIENT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`, `FERMI_VASPACE_A` (UVM), `KEPLER_CHANNEL_GROUP_A`, `FERMI_CONTEXT_SHARE_A`, `TURING_USERMODE_A` (BAR0 doorbell at `+0x90`), `AMPERE_CHANNEL_GPFIFO_A (0xC56F)`, `AMPERE_COMPUTE_B (0xC7C0)`, and `AMPERE_DMA_COPY_B (0xC7B5)`.
- Maps GDDR6X VRAM and coherent low-VA sysmem directly into GPU + CPU address spaces via UVM external ranges (identity VA: CPU pointer == GPU VA).
- Uploads `.asmbin` v2 weights over PCIe Gen4 ReBAR Write-Combining BAR1 (~300 ms), with automatic 16 MiB staging + Ampere Copy Engine (`0xC7B5`) DMA fallback for 256 MB BAR1 systems.

### 2. Dual Hardware-Chained `DEPENDENT_QMD0` Execution Graphs (`gpu_model.asm`)
- **Decode graph (`chain_decode`, 145 QMDs):** 5 fused QMDs/layer + embed + final norm + tied LM-head + 2-stage argmax. Uniform `32 KB SMEM / 96 KB L1` carveout (`smem_cfg=9`) and `4 KB` I-cache prefetch. Submitted via a 6-dword (24-byte) pushbuffer and ONE BAR0 doorbell write.
- **Batched prefill graphs (`chain_bp`: 253 QMDs intermediate, `chain_bpl`: 258 QMDs final with logits):** 9 QMDs/layer in chunks of up to 512 tokens, writing directly into the exact same persistent FP32 KV cache used by decode. Uniform `64 KB SMEM / 64 KB L1` carveout (`smem_cfg=17`) for 3-6 CTAs/SM occupancy.
- **Dynamic kernel & grid patching (~3 us per chunk):** `gpu_prefill_batch` patches grid dims and selects optimal kernel variants directly in the live packed QMD chain, invalidates `SKED` QMD cache (`0x0298`) + global L1 (`0x1698`) in an 8-dword pushbuffer, rings the BAR0 doorbell ONCE, and spins on the tail QMD `RELEASE0` flag:
  - `QKV` & `Gate+Up`: `16x16_sk4` for `B <= 32`, `64x64` for `B > 32`
  - `O-proj` & `Down-proj`: `16x16_sk4` for `B <= 192`, `64x64` for `B > 192`
  - `GQA`: FP32 FlashAttention-2 V2 for `B <= 32`, `HMMA.16816.F32.F16` FlashAttention-2 for `B > 32`

### 3. Hand-Assembled Ampere SM86 SASS Kernels (`sass_sm86.inc`, `kernels_sm86.asm`, `kernels_prefill_sm86.asm`)
The original baseline kernels (19 exported kernel symbols, `58,112` bytes of raw SM86 machine code, `nvdisasm -b SM86` clean with 0 errors) are encoded directly in NASM:

**Decode Kernels (`kernels_sm86.asm`, 8 kernels):**
1. **`k_embed_dequant`**: Q8_0 FP16-scale token embedding lookup + dequantization.
2. **`k_rmsnorm`**: Vectorized `LDG.E.128` / `STG.E.128` RMSNorm (0-reload register fast path for `dim <= 1024`).
3. **`k_rmsnorm_matvec_q8_0`** *(fused)*: Fuses `in_norm` RMSNorm into `QKV` projection (`4 KB` shared memory, `LDG.E.64` 256 cols/iter).
4. **`k_fused_qk_rope_gqa`** *(mega-fused)*: Fuses Q/K RMSNorm + split-half NeoX RoPE + KV-cache store + 16-warp Flash-Decoding GQA attention (`block=512`).
5. **`k_matvec_q8_0_4w`**: 4-warp-per-row (`grid=M`, `block=128`) `LDG.E.64` Q8_0 matvec with fused residual add (`O-proj` and `Down-proj`).
6. **`k_rmsnorm_matvec_swiglu_q8_0`** *(triple-fused)*: Fuses `post_norm` RMSNorm + `Gate` & `Up` projections + `SwiGLU` activation.
7. **`k_matvec_q8_0`**: 1-warp-per-row Q8_0 matvec for tied LM-head (`151936 x 1024`, sustained 872 GB/s).
8. **`k_argmax_p1` + `k_argmax_p2`**: 2-stage 64-block `LDG.E.128` parallel argmax + 1-warp zero-`BAR.SYNC` final reduction into sysmem.

**Batched Tensor Core Prefill Kernels (`kernels_prefill_sm86.asm`, 9 active kernels):**
1. **`k_embed_batch`**: Batch token embedding lookup directly from sysmem prompt IDs into `PX[B, dim]`.
2. **`k_rmsnorm_quant_q8_batch`**: Fused batch RMSNorm + dynamic per-32-element activation Q8_0 quantization (`PX -> PX_Q8, PX_SC`).
3. **`k_gemm_imma_q8_0`**: 2-stage software-pipelined **`IMMA.16832.S8.S8`** INT8 Tensor Core GEMM (`BM=64, BN=64, BK=32`, 8 warps = 256 threads, `LDSM.16.M88.4/.2` with XOR bank-conflict-free swizzle, 1 `BAR.SYNC`/K-step, 64B-padded SMEM transpose epilogue + optional fused residual).
4. **`k_gemm_imma_16x16_sk4_q8_0`**: 2-stage software-pipelined in-CTA **Split-K=4 `IMMA.16832.S8.S8`** GEMM (`BM=16, BN=16`, 4 warps = 128 threads, 4x weight MLP, 4x fewer K iterations, zero wasted `A` predication, 68B-stride 4-warp SMEM reduction epilogue).
5. **`k_qk_norm_rope_kv_batch`**: 1 warp per `(head, token)` Q/K RMSNorm + NeoX RoPE + direct store into persistent FP32 KV cache.
6. **`k_causal_gqa_batch`**: 8-warp 4x-unrolled FP32 tiled FlashAttention-2 (`BKV=16`, `16 KB` SMEM, 4 CTAs/SM) with **fused Q8_0 quantization epilogue** (`SHFL_BFLY` + 3x `PRMT` -> coalesced `STG.E`), eliminating a separate quantize QMD.
7. **`k_causal_gqa_hmma_batch`**: Hand-assembled Ampere **`HMMA.16816.F32.F16` FP16 Tensor Core FlashAttention-2** (`Br=16, Bc=16, D=128`, 2 GQA Q-heads/CTA = 64 threads, `regs=128`, `16 KB` SMEM = 4 CTAs/SM). Keeps all `O[16, 128]` FP32 accumulators in `R60..R123`, stages `Q*scale`, `K`, `V` in 8x `[16, 32B]` XOR-swizzled FP16 subtiles via `F2FP.PACK_AB`, loads `Q`/`K` via `LDSM.16.M88.4`, packs softmax probabilities `P` straight into `HMMA` `A`-fragment registers with zero SMEM roundtrip, loads transposed `V` via `LDSM.16.MT88.4`, and runs a fused `I2IP.S8.S32.SAT` + `STS.U16` -> coalesced `STG.E.128` Q8_0 epilogue.
8. **`k_swiglu_quant_q8_batch`**: Fused batch `SwiGLU` activation + Q8_0 activation quantization (`PGU -> PX_Q8, PX_SC`).
9. **`k_copy_last_x`**: Copies `PX[B-1]` into decode `buf_x` for seamless handoff to `k_rmsnorm -> lm_head -> argmax -> decode`.

### Key Ampere `SM86` Silicon Rules Verified on Hardware
- **`IMAD`-class latency is 5 cycles (not 4):** `S_MOV_C0`, `S_MOV_I`, `S_IMAD_*`, `S_SHL_I`, and `S_IMAX_S32_I` all execute on the IMAD pipeline; use `stall >= 5` (`CTRL_ALU(6)`) before any dependent consumer.
- **`IMMA` / `HMMA` fixed latency & `yield` encoding:** `IMMA.16832.S8.S8` and `HMMA.16816.F32.F16` have ~24-cycle fixed latency (no `wr_bar`), require 4-register-aligned `Rd/Ra/Rc` and 2-register-aligned `Rb`, and max `stall` with `yield=1` is `11` (`stall >= 12` must encode `yield=0` via `CTRL_YLD` / `CTRL_WAIT_YLD`).
- **Variable-latency pipe barriers:** `S2R`, `LDG`, `LDS`, `LDSM`, `SHFL`, `MUFU`, and `F2I.NTZ` require scoreboard barriers; never share one `wr_bar` across multiple concurrent `S2R` or `F2I.NTZ` producers.
- **`LDG` / `STG` address-register WAR hazard:** Under high occupancy (3-6 CTAs/SM), the LSU queue can lag by 15+ cycles; always wait on the op's `wr_bar` or `rd_bar` before mutating its 64-bit address registers.
- **`ISETP` / `FSETP` guard latency:** 13 cycles with `yield=0` (`opex = 0x0d`). Branches before `BAR.SYNC` must be warp-uniform under `SM70+` Independent Thread Scheduling.
- **`QMD.REGISTER_COUNT_V`:** Reserves top registers for hardware margin; declare `max_reg + 4..8` (rounded to 8).

---

## Build & Run

Requirements: Linux x86-64, `nasm`, GNU `ld`, NVIDIA Ampere `sm_86` GPU (RTX 3090 / 3080 Ti / A40 / RTX A6000) with NVIDIA open kernel driver (`610.x` / `595.x`), and a supported GGUF or ASMBIN v2 model.

```bash
cd 07-gpu-sass
make

# Verify zero dynamic dependencies
file build/asm-llm-gpu
ldd build/asm-llm-gpu        # -> not a dynamic executable

# Verify the assembled instruction stream
objcopy -O binary -j .rodata build/kernels_sm86.o build/kernels.bin
nvdisasm -b SM86 build/kernels.bin > /dev/null

# Run Qwen3-0.6B on GPU (batched IMMA+HMMA prefill + 740+ tok/s decode)
./build/asm-llm-gpu -m /path/to/qwen3-0.6b-q8_0-fp16s.asmbin \
  -p "Explain x86-64 assembly language in one sentence." -n 128

# Optional: compare against token-by-token FP32-activation serial prefill
./build/asm-llm-gpu -m /path/to/qwen3-0.6b-q8_0-fp16s.asmbin \
  --pp-serial -p "Explain x86-64 assembly language in one sentence." -n 128
```

Use `--raw` for a preformatted prompt, `--think` to leave reasoning enabled, and `--tokens` for prompt and generated IDs. `--bench-pp N -n 0` times N synthetic input tokens. `--bench-pp 1 --bench-tg N` times N decode forwards independently of EOS. `--gpu N` selects the physical device.

### SM120 decode RMSNorm and Q8_1

Use `make SASS_DEFINES="-DSASS_SM120 -DRMS_PACK_1024"` for the 1024-wide
decode path with 16-byte aligned norm weights. A block of 256 threads keeps
four inputs per thread through normalization and quantization. Other widths
and unaligned weights use the generic kernel. Run `make test-rms-pack` with
NumPy and nvdisasm to compare the FP32 output, packed bytes and scales
against that kernel without a GPU.

### Host CPUs without AVX

The host code uses AVX2 and F16C by default. `make SSE2=1` builds it for the x86-64 baseline instead, for older hosts such as Westmere-EP Xeons. The GPU kernels are unchanged, and the weights it stages for the GPU are byte-identical to the default build's. So far the SSE2 build has been run only under emulation (qemu-user with a Westmere CPU model), not on a physical pre-AVX host with a GPU.

```bash
make verify-sse2          # build with SSE2=1; fail on any instruction newer than SSE2
make test-sse2-westmere   # loader, sampler and binary16 tests, natively and on an emulated Westmere CPU (qemu-user)
make test-sse2-parity     # the SSE2 and AVX2 loaders stage identical bytes (needs an AVX2 + F16C CPU)
```

`test-sse2-westmere` runs the host's own `python3` on the emulated CPU, so the host's C library must run there too. Ubuntu 24.04's does; the C library on GitHub's Ubuntu 26.04 runner image uses AVX, and the target stops with an error there. CI runs it on `ubuntu-24.04`.

---

## Files

| File | Purpose |
|---|---|
| `nvrm.asm`, `nvrm_consts.inc` | Linux driver interface, allocation, command submission, DMA, and QMD construction |
| `sass_sm86.inc` | Ampere instruction and scheduling encodings |
| `kernels_sm86.asm`, `matvec_128.inc` | Decode and single-token prefill |
| `kernels_prefill_sm86.asm` | Batched embedding, quantization, IMMA projections and causal attention |
| `q4k/` | Q4_K and Q6_K decode, HMMA and IMMA kernels, and a standalone GPU test suite |
| `sampling.asm`, `kernels_sample_sm86.inc` | Seeded sampling, repeat history and GPU candidate selection |
| `gguf_loader.asm`, `gguf_consts.inc` | Bounded GGUF reader, tensor descriptors, codecs and upload |
| `tokenizer_gguf.asm`, `pretokenizer.inc`, `unicode_categories.inc` | Byte-level BPE vocabulary, Unicode-aware splitting, ranked merges and ChatML |
| `gpu_model.asm` | GPU memory layout, RoPE initialization and QMD graphs |
| `main.asm`, `prompt_file.inc`, `chat_io.inc` | CLI, `-f FILE` prompt loader, persistent chat, performance counters and input handling |
| `test_prompt_file.asm`, `test_prompt_file.py` | Unit tests for `-f FILE` (`load_text_file` and CLI error paths) |
| `test_gguf_loader.asm`, `test_gguf_loader.py`, `verify_gguf.py` | Host layout fixtures and GPU differential checks |
| `test_sampling.py`, `audit_sass.py`, `profile_qmd.py` | Sampler reference tests, SM86 scoreboard audit and per-stage GPU timings |
| `test_f16_sse2.asm`, `test_f16_sse2.py`, `test_sse2_parity.py` | `SSE2=1` build: binary16 conversions against F16C, and loader parity with the AVX2 build |
| `test_hello.asm` | Standalone NVRM compute smoke test |
