# SPEC-SASS - Dual-GPU Live Self-Optimizing SM86 SASS + 1/64 Speculative Judge + Active-Prefix Mind-Git Rollback

Live runtime SM86 binary SASS optimizer with hardware-isolated verification and sub-millisecond KV-cache rollback, built and verified on **2x NVIDIA GeForce RTX 3090 (Ampere SM86 / GA102, `CUDA_VISIBLE_DEVICES=0,1`, 48.2 GiB VRAM, 164 SMs)** inside `alesha-pro/llm.asm`.

## Dual-GPU Hardware Architecture (`CUDA_VISIBLE_DEVICES=0,1`)

| Card | PCI Bus | SM Partition | Dedicated Role |
|---|---|---|---|
| **GPU 0** (`device_id=0`) | `0000:41:00.0` | **78/82 SMs Primary + 4/82 SMs Green Context Judge** (`cuGreenCtxCreate`) | Live **Qwen3-8B** (36 layers, 252 Q4_K projections) / **Qwen3-0.6B** (28 layers) `B=8` decode, 1/64 Randomized-Phase Reference Judge (`%smids=[0,1,2,3]`), Active-Prefix Mind-Git DMA rollback (`< 4 ms`), lock-free `< 0.1 us` hot-swap consumer |
| **GPU 1** (`device_id=1`) | `0000:81:00.0` | **82/82 SMs Dedicated Evolution** | 24-feature Potts/Ising Surrogate + **2,048-Replica GPU Parallel Tempering MCMC** (`~0.95M proposals/s`) + ABBA evaluator running **simultaneously** with GPU 0 live decode and streaming verified SM86 `.cubin` champions live over a thread-safe queue |

## Subsystems

1. **SM86 Binary SASS Mutator & Multi-GPU Jail (`spec_sass/sass_mutator.py`, `csrc/spec_sass_runtime.cu`)**
   - Directly parses & rewrites real SM86 ELF `.cubin` binaries for `kernels/q4k_gemm_sm86.cu` (native GGML `Q4_K`, 144 B / 256 weights).
   - Bit-exact SM86 23-bit `ControlWord` encoder verified against `00-engine/tools/sass-toolchain/codec.py`.
   - 4 legal binary mutation classes inside the `378`-instruction inner compute BB: DAG-legal instruction reordering (`M1`), split `LDG` (`B1..B2`) vs `LDS` (`B3..B5`) scoreboard barriers (`M2`), verified SM86 cross-pipe fixed-latency stalls/yield/`.reuse` (`M3`), and bijective BB-local register-bank swizzling across `10` live-local registers (`M4`).
   - Multi-GPU per-device handle runtime (`spec_sass_create(device_ordinal, ...)`) with separate Sandbox `CUcontext` + optional process-isolated GMMU smoke testing, `cuModuleLoadData` (`~0.07–0.18 ms`), and lock-free atomic dispatch pointer hot-swap (`0.020–0.030 us`).
2. **Hardware-Grounded Potts/Ising Surrogate + 2,048-Replica GPU Parallel Tempering MCMC (`kernels/potts_mcmc.cu`, `spec_sass/potts_surrogate.py`)**
   - 24-feature SM86 Potts/Ising Hamiltonian fitted with 5-fold cross-validated auto-$\lambda$ ridge regression directly on RTX 3090 CUDA events & `%clock64` measurements (`calib CV Spearman rho = +0.645..+0.660`, `Pearson r = +0.863..+0.865`, `MAE = 1.67–1.71 us`).
   - Runs **2,048 Parallel Tempering replicas** across a geometric temperature ladder on dedicated GPU 1 (`~0.95M proposals/s`, `~57,000` PT replica swaps per run) with online active HIL refinement and live champion streaming to GPU 0.
3. **1/64 Randomized-Phase 4/82-SM Hardware Reference Judge + Active-Prefix Mind-Git (`spec_sass/qwen3_q4k.py`, `kernels/qwen3_ops_sm86.cu`)**
   - Hardware SM isolation via `cuDevSmResourceSplitByCount` + `cuGreenCtxCreate`: **78 SMs Primary** / **4 SMs Judge** (`%smids=[0, 1, 2, 3]` verified directly on silicon).
   - Position-major contiguous KV-cache `[max_seq, n_layers, 2, B, n_kv_heads, head_dim]` (FP16) so Active-Prefix Mind-Git snapshots and restores **only `[0..pos]`** in ONE contiguous PCIe DMA (`3.32–3.36 ms` for `41.6 MB` on 36-layer Qwen3-8B; `2.59–2.61 ms` for `32.4 MB` on 28-layer Qwen3-0.6B — **5.4×–6.9× faster** than full-buffer rollback!).
   - Streaming single-file & sharded safetensors -> native GGML `Q4_K` quantizer supporting both **Qwen3-8B** (`/mnt/ssd/models/Qwen3-8B/bf16`) and **Qwen3-0.6B** (`/mnt/ssd/models/qwen3-0.6b/bf16`), plus batched `half2` `qwen3_lm_head_f16` (`8×` DRAM reduction).
4. **Live Fault Injection & Cross-Card Silicon Transferability (`demo_spec_sass.py`)**
   - Verifies evolved SM86 binaries across BOTH physical GA102 dies (6-round ABBA on GPU 1 + 6-round inverted BAAB on GPU 0 + warmed A/A noise floors on both cards).
   - Live pure-LDS-barrier fault injection (`strip_lds_wait` preserving fixed-latency address stalls -> `ZERO` CUDA traps, pure silent FP RAW corruption) caught by the 4/82-SM Judge, banned, rolled back in `2.61–3.36 ms`, replayed cleanly, and proven **100% BIT-EXACT** on both Token Stream SHA-256 and Active KV-Cache SHA-256.

## Build & Run (2× RTX 3090 SM86, `CUDA_VISIBLE_DEVICES=0,1`)

```bash
cd 07-spec-sass
make clean && make -j4

# Full 7-test Dual-GPU verification suite (~7.2 s)
CUDA_VISIBLE_DEVICES=0,1 python3 -m unittest -v tests/test_spec_sass.py

# Full Live Dual-GPU Qwen3-8B Demo (36 layers, B=8, ~30 s)
CUDA_VISIBLE_DEVICES=0,1 python3 demo_spec_sass.py --model 8b --plain

# Full Live Dual-GPU Qwen3-0.6B Demo (28 layers, B=8, ~14 s)
CUDA_VISIBLE_DEVICES=0,1 python3 demo_spec_sass.py --model 0.6b --plain
```

The demo reads `config.json` and `tokenizer.json` from the preset model
directory or `--model-dir`. With the weights present, the Q4_K cache key hashes
the model configuration, tensor-to-shard map, and each shard's size and
safetensors header, including the 8-byte header length. It also hashes the
first and last 1 MiB of each shard's data, covering all data up to 2 MiB.
The loader rejects safetensors headers larger than 16 MiB.
The key survives a byte-for-byte copy to another machine. Changes outside
the sampled bytes can go undetected if the headers and sizes stay the same.

Use `--q4k-full-hash` to hash every byte of each source shard on each load.
The first full check rebuilds any pack without a matching full fingerprint.
This option requires all source weights. A pack built in this mode can still
be loaded with the default sampling check.

If a weight file is missing, the default mode can use a valid pack.
Keep the pack at the preset path or point `--q4k-cache` to it. Keep the
matching configuration and tokenizer. The demo reports that the source
binding was not re-verified.
It still checks the pack's tensor layout and length against the configuration.
These checks do not checksum the pack's weight data. Older packs without a
fingerprint still work without source weights when their layout matches the
configuration. They are rebuilt with a fingerprint once all weight files
are available. Keep the source and pack files stable while loading. Cache
writers publish by atomic replacement, and an upload keeps using the pack
it opened if the path is replaced.

When rebuilding a pack, choose a cache path separate from the model
configuration, tokenizer, shard index, and weight files.

With NumPy installed, run the pack cache tests without CUDA using
`python3 -B -m unittest discover -s tests -p test_qwen3_pack_host.py -v`.

## File Map

| Path | Role |
|---|---|
| `Makefile` | Builds `libspec_sass.so`, `q4k_gemm_sm86_O3.cubin`, `q4k_gemm_sm86_O1.cubin`, `qwen3_ops_sm86.cubin`, `potts_mcmc_sm86.cubin` |
| `kernels/q4k_gemm_sm86.cu` | Branchless inner-loop SM86 native GGML `Q4_K` Dequant+GEMM (`B=8`, `B=16`) with optional `%clock64` and `%smid` probes |
| `kernels/qwen3_ops_sm86.cu` | Supporting Qwen3 (`0.6B` & `8B`) ops: position-major KV-cache, QK-RMSNorm+RoPE, causal GQA, SwiGLU, batched `half2` FP16 LM head, argmax, Judge comparator |
| `kernels/potts_mcmc.cu` | 24-feature SM86 Potts/Ising Hamiltonian + batched GPU Parallel Tempering MCMC kernels |
| `csrc/spec_sass_runtime.cu` | Multi-GPU handle CUDA Driver API runtime: Green Context SM split, GPU Jail, ABBA/BAAB + `%clock64`, Qwen3 decode, Active-Prefix Mind-Git DMA, Potts PT bridge |
| `spec_sass/sass_mutator.py` | SM86 ELF `.cubin` parser, bit-exact `ControlWord`, DAG scheduler, register-bank swizzler, `nvdisasm` verifier, pure-LDS fault injector |
| `spec_sass/runtime_bridge.py` | Typed multi-GPU `ctypes` bridge (`SpecSassRuntime(build_dir, device_id=...)`) |
| `spec_sass/potts_surrogate.py` | Auto-$\lambda$ 5-fold CV ridge Potts trainer + 2,048-replica GPU PT-MCMC loop with live champion callback |
| `spec_sass/qwen3_q4k.py` | Streaming single-file & sharded safetensors -> GGML `Q4_K` quantizer, BPE tokenizer, live Dual-GPU hot-swap + Judge + Active-Prefix Mind-Git decoder |
| `demo_spec_sass.py` | Full concurrent Dual-GPU live demo (Qwen3-8B default & Qwen3-0.6B preset) saving JSON reports |
| `tests/test_spec_sass.py` | 7 Dual-GPU unit/integration/isolation/cross-card/concurrency/bit-exactness tests |

## Verified Dual-GPU RTX 3090 Measurements (`CUDA_VISIBLE_DEVICES=0,1`)

Measured on **2× NVIDIA GeForce RTX 3090 (SM86, 82 SMs each)** with both cards 100% dedicated (`report.json` artifacts: `/mnt/nvme/projects/spec-sass/runs/20261208T063114Z-dualgpu-8b/report.json` and `/mnt/nvme/projects/spec-sass/runs/20261208T063144Z-dualgpu-0.6b/report.json`).

### 1. Cross-Card Physical Transferability (`Q4_K` GEMM `4096x4096`, `B=8`)

| Comparison (6 rounds × 80 iters) | GPU 1 `0000:81:00.0` (ABBA, A/A = `0.000%`) | GPU 0 `0000:41:00.0` (BAAB, A/A = `0.000%`) | Bit-Exact |
|---|---|---|---|
| **Evolved SM86 vs Conservative SM86 SASS** | `86.35 -> 64.70 us` (**`+25.08%`**, `clk +24.31%`) | `88.36 -> 66.73 us` (**`+24.48%`**, `clk +25.59%`) | `True` (`0.0`) |
| **Evolved SM86 vs `ptxas -O1` (77r)** | `77.75 -> 66.28 us` (**`+14.75%`**, `clk +18.14%`) | `80.38 -> 68.13 us` (**`+15.24%`**, `clk +18.85%`) | `True` (`0.0`) |
| **Evolved SM86 vs stock `nvcc 12.8 -O3` (94r)** | `68.20 -> 67.00 us` (**`+1.76%`**) | `71.12 -> 69.48 us` (**`+2.30%`**) | `True` (`0.0`) |

### 2. Live Concurrent Dual-GPU & End-to-End Qwen3 Decode (`B=8`)

| Metric | **Qwen3-8B** (36 layers, 252 Q4_K proj.) | **Qwen3-0.6B** (28 layers, 196 Q4_K proj.) |
|---|---|---|
| **Simultaneous GPU 0 ∥ GPU 1 Overlap** | **`6.36 s`** (`98.3%` overlapped, `2` live hot-swaps, mid-stream `216.9 -> 228.8 tok/s`, **`+5.49%`**) | **`2.12 s`** (`2` live hot-swaps, zero pause) |
| **End-to-End Conservative SM86 SASS** | `206.8 tok/s` (`3714.2 ms`) | `1457.8 tok/s` (`702.4 ms`) |
| **End-to-End Golden (`ptxas -O3`)** | `231.9 tok/s` (`3311.7 ms`) | `1653.1 tok/s` (`619.4 ms`) |
| **End-to-End Evolved + 1/64 4/82-SM Judge** | **`233.4 tok/s`** (**`+12.88%`** vs Cons, **`+0.65%`** vs `-O3`) | **`1661.0 tok/s`** (**`+13.94%`** vs Cons, **`+0.48%`** vs `-O3`) |
| **1/64 Judge Overhead (`%smids=[0,1,2,3]`)** | **`0.210%`** (`3451 us`/check on `4/82` hw SMs) | **`0.111%`** (`227 us`/check on `4/82` hw SMs) |
| **Potts Surrogate (2,048-Replica PT-MCMC)** | `1.835M` props @ `0.95M/s`, `57,121` swaps, **calib CV $\rho=+0.660$, $r=+0.863$** | `1.835M` props @ `0.95M/s`, `57,044` swaps, **calib CV $\rho=+0.645$, $r=+0.865$, post-HIL $\rho=+0.654$** |
| **Hot-Swap (`cuModuleLoadData` / pointer flip)** | `0.07–0.18 ms` / **`0.020–0.030 us`** | `0.07–0.16 ms` / **`0.020–0.030 us`** |
| **Active-Prefix Mind-Git Commit / Rollback** | **`3.32 ms` / `3.36 ms`** (`41.6 MB` active prefix) | **`2.59 ms` / `2.61 ms`** (`32.4 MB` active prefix) |
| **Live Fault Injection (`strip_lds_wait`)** | Caught at step 95 (`nan=64`, zero CUDA traps), banned, 69 steps replayed | Caught at step 122 (`nan=64`, zero CUDA traps), banned, 96 steps replayed |
| **Final Token Stream SHA-256 == Golden** | **MATCH (`100%` BIT-EXACT)** | **MATCH (`100%` BIT-EXACT)** |
| **Final KV-Cache SHA-256 == Golden** | **MATCH (`100%` BIT-EXACT)** | **MATCH (`100%` BIT-EXACT)** |
| **Unit / Isolation / Concurrency Suite** | **`7/7` tests passed in `7.21 s`** | **`7/7` tests passed in `7.21 s`** |

### Honest Engineering Notes
- **Where the `+1.76%`–`+2.30%` over stock `nvcc 12.8 -O3` comes from:** Splitting `LDG` (`B1..B2`) and `LDS` (`B3..B5`) onto dedicated scoreboard channels, verified SM86 fixed-latency stall synthesis, and BB-local register-bank swizzling + `.reuse` recomputation inside the 378-insn compute BB consistently beat both Conservative SM86 SASS (`+24.5–25.1%`) and stock `ptxas -O3` (`+1.76–2.30%`) across both physical GA102 dies. Because the structured calibration presets already land near the Pareto floor of this single 378-insn BB, the 1.835M-proposal PT-MCMC rounds primarily confirm optimality (and occasionally beat the calibration champion by another ~0.2–0.5% depending on seed).
- **Attention scaling in Stage-1 mid-stream metric:** On Qwen3-8B, `Q4_K` GEMM dominates step time (`~33 ms`), so Stage-1 mid-stream throughput rises `+5.49%` even as KV length grows from pos 10 to 160; on tiny Qwen3-0.6B (`~4.8 ms`/step), naive `O(pos)` GQA attention grows slightly across 240 steps, while the apples-to-apples Stage-3 fixed-length benchmark cleanly isolates the **`+13.94%` vs Conservative / `+0.48%` vs `-O3`** end-to-end gain.
- **Process isolation for hard SM traps:** Linux CUDA poisons in-process contexts on SM `ILLEGAL_INSTRUCTION` / `ILLEGAL_ADDRESS` traps; `sandbox_smoke_test(..., isolate_process=True)` spawns a dedicated child process with its own GMMU (`test_07` verified), while live numeric/scoreboard hazards (`strip_lds_wait`) are caught zero-downtime by the 4/82-SM Green Context Judge.
