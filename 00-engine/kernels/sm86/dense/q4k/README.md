# Hand-Assembled Ampere SM86 SASS Kernels for Native GGML Q4_K and Q6_K

100% pure x86-64 NASM and hand-assembled NVIDIA Ampere SM86 (GA102) machine code kernels operating directly on native `GGML_TYPE_Q4_K` (4.5 bpw, 144 bytes per 256-weight super-block) and `GGML_TYPE_Q6_K` (6.5625 bpw, 210 bytes per 256-weight super-block) weight layouts in VRAM with zero weight expansion, zero `libc`, zero `libcuda.so`, and zero `nvcc`/`ptxas` at build or runtime.

## Overview

`Q4_K_M` GGUF models store most linear projections in `GGML_TYPE_Q4_K` (`type=12`) and sensitive tensors (`attn_v`, `ffn_down`, `token_embd`, `output.weight`) in `GGML_TYPE_Q6_K` (`type=14`). Executing directly against these native quantized formats keeps 32B/35B-class `Q4_K_M` models within a single 24 GB RTX 3090 and 14B `Q4_K_M` models within a single 12 GB RTX 3080 Ti.

### Exported Kernels (11 Total)

All kernels live inside `.rodata` between `sass_q4k_kernels_start` and `sass_q4k_kernels_end` (256-byte aligned, **46,592 bytes** total machine code, **0 errors** under offline `nvdisasm -b SM86`). See [ABI.md](ABI.md) for the exact `cbuf0` argument offsets and launch parameters.

| Category | Kernel | Grid / Block / Regs / SMEM | Description |
|---|---|---|---|
| Embedding | `k_embed_q4_k` | `(dim/256)` / `256` / `32` / `0x400` | Q4_K token embedding row lookup and FP32 dequantization |
| Embedding | `k_embed_q6_k` | `(dim/256)` / `256` / `32` / `0x400` | Q6_K token embedding row lookup and FP32 dequantization |
| Decode GEMV | `k_matvec_q4_k` | `((M+3)/4)` / `128` / `48` / `0x400` | 1-warp/row (4 rows/CTA) 2-stage pipelined Q4_K GEMV + optional `add_res` |
| Decode GEMV | `k_matvec_q4_k_4w` | `(M)` / `128` / `48` / `0x400` | 4-warp/row cooperative 2-stage pipelined Q4_K GEMV + optional `add_res` |
| Decode FFN | `k_matvec_swiglu_q4_k` | `((M+3)/4)` / `128` / `64` / `0x400` | Fused `SiLU(W_gate @ x) * (W_up @ x)` reading `x` once |
| Decode GEMV | `k_matvec_q6_k` | `((M+3)/4)` / `128` / `48` / `0x400` | 1-warp/row (4 rows/CTA) alignment-safe Q6_K GEMV + optional `add_res` |
| Decode GEMV | `k_matvec_q6_k_4w` | `(M)` / `128` / `48` / `0x400` | 4-warp/row cooperative alignment-safe Q6_K GEMV + optional `add_res` |
| MoE Decode | `k_matvec_q4_k_indexed` | `(M)` / `128` / `48` / `0x400` | Zero-CPU-roundtrip Q4_K GEMV reading `expert_id` and `expert_weight` from VRAM |
| MoE Decode | `k_matvec_q6_k_indexed` | `(M)` / `128` / `48` / `0x400` | Zero-CPU-roundtrip Q6_K GEMV reading `expert_id` and `expert_weight` from VRAM |
| Prefill GEMM | `k_gemm_q4_k_hmma_sm86` | `(M/64, ceil(B/64))` / `128` / `128` / `0x4000` | Batched `HMMA.16816.F32.F16` Q4_K Tensor Core GEMM + optional `add_res` |
| Prefill GEMM | `k_gemm_q6_k_hmma_sm86` | `(M/64, ceil(B/64))` / `128` / `128` / `0x4000` | Batched `HMMA.16816.F32.F16` Q6_K Tensor Core GEMM + optional `add_res` |

## Architecture and Micro-Optimizations

1. **Exact GGML Dequantization Formulae**:
   - `Q4_K`: `w = d * sc * q4 - dmin * m`, with bit-exact 6-bit packed `scales[12]` extraction across all 8 sub-blocks and 4 chunks of 32-byte nibble pairs.
   - `Q6_K`: `w = d * sc[sub] * (q6 - 32)`, combining 4-bit `ql[128]` and 2-bit `qh[64]` across 16 signed `int8` sub-block scales.
2. **Zero-`I2FP` IEEE-754 Magic-Float Unpacking**:
   - On SM86 (GA102), `I2FP.F32.S32` executes on the quarter-rate conversion pipe. All decode inner loops replace `I2FP` and `PRMT` with full-rate `LOP3.LUT` + `FADD` exponent insertion (`0x4b000000` / `0x49000000` / `0x47000000` / `0x45000000`, plus fused `-32` constants for Q6_K and biased signed `int8` scale conversion).
   - Both Tensor Core prefill GEMMs perform packed FP16x2 dequantization directly in registers via `PRMT` + `LOP3.LUT` + `HADD2` + `HFMA2`/`HMUL2` (`0x64006400` / `0x54005400` for Q4_K low/high nibbles without shifting; `0x64006400` / `0xe420e420` for fused `q6 - 32` in Q6_K), bypassing both `I2FP` and `F2FP.PACK_AB`.
3. **2-Stage GDDR6X Software Pipelining in Q4_K Decode**:
   - `k_matvec_q4_k`, `k_matvec_q4_k_4w`, and `k_matvec_q4_k_indexed` overlap GDDR6X fetches of super-block `i + 1` (`hdr` + `qs`) with FP32 dot-product and header arithmetic for super-block `i` inside 48 registers (40 warps/SM, 288 bytes/warp in flight).
4. **Alignment-Safe 210-Byte Q6_K Access**:
   - Because `sizeof(block_q6_K) = 210` (`210 % 4 == 2`), odd super-blocks and odd-`K/256` rows are only 2-byte aligned. Decode Q6_K uses coalesced `LDG.E.U16` and `LDG.E.S8`. Prefill `k_gemm_q6_k_hmma_sm86` uses masked 8-byte-aligned `3x LDG.E.64` (`ptr & ~7`) with `SEL` + `SHF.R.U32` extraction, cutting weight load instructions by 2.67x while staying strictly within the 210-byte block bounds on every block.
5. **Ampere Tensor Core Prefill Pipeline (`BM=64, BN=64, BK=32`)**:
   - 2-stage double-buffered `16 KB` XOR-swizzled FP16 shared memory (`c_swiz = c ^ ((r >> 1) & 3)`) gives zero bank conflicts on `STS.128` and `LDSM.16.M88.4` and achieves 4 CTAs/SM (16 warps/SM) at 64 KB carveout (`smem_cfg=17`, `regs=128`).
   - Bank-conflict-free `16 KB` XOR-swizzled SMEM epilogue transpose (`m_swiz = m ^ (((b >> 1) & 3) * 8)`) writes outputs via 128-bit coalesced `LDS.128` + `STG.E.128`.

## Files

- `sass_q4k_ext.inc` - Verified SM86 instruction encoding macros supplementing `../sass_sm86.inc` (`LOP3` 3-input LUT, `SHF.R.U32` funnel shift, negated `FFMA`, `HADD2`/`HFMA2`/`HMUL2`, `LDG.E.U8`, `LDS.64`/`STS.64`).
- `kernels_q4k_sm86.asm` - 9 decode, embedding, fused SwiGLU, and indexed MoE SM86 SASS kernels (includes `kernels_q4k_prefill_sm86.asm`).
- `kernels_q4k_prefill_sm86.asm` - 2 batched `HMMA.16816.F32.F16` Tensor Core prefill GEMM kernels (`k_gemm_q4_k_hmma_sm86`, `k_gemm_q6_k_hmma_sm86`).
- `test_q4k_bench.asm` - Standalone pure-NASM verification and benchmark binary with an embedded GGUF v3 parser, exact GGML FP64 CPU reference, 31 numerical parity tests, and chained `DEPENDENT_QMD0` throughput benchmarks.
- `ABI.md` - Complete `cbuf0` and QMD launch contract for engine integration.
- `Makefile` - Pure `nasm` + `ld -static -nostdlib` build plus offline `nvdisasm -b SM86` verification target.

## Build and Verification

```sh
make clean && make
make verify-disasm
./build/test_q4k_bench --gpu 1 --gguf /path/to/model-q4_k_m.gguf
```

Optional flags: `--test-only`, `--bench-only`, `--gpu N`.

### Binary and Disassembly Audit

- Executable: `build/test_q4k_bench` = **78 KB** (`ELF 64-bit LSB executable, x86-64, statically linked, stripped`, `ldd` reports `not a dynamic executable`).
- Raw SM86 SASS `.rodata` image: **46,592 bytes** across all 11 kernels.
- Offline disassembly check: `nvdisasm -b SM86` passes with **0 errors**.

## Numerical Parity Results (RTX 3090, Physical GPU 1, PCI `0000:41:00.0`)

All **31/31 tests pass** against the exact GGML FP64 CPU reference on synthetic inputs (including odd-`K/256` 210-byte Q6_K strides, `n_blks < 4` cooperative warps, `add_res = 1`, and non-tile-aligned `B = 73`) and on real `Q4_K_M` GGUF tensors loaded verbatim to VRAM.

### Synthetic Suite (23/23 Passed)

| Kernel | Test Case | `max_abs` | `rel_l2` |
|---|---|---|---|
| `k_embed_q4_k` | `dim=1024, tok=7` | `0.000000` | `0.000000` |
| `k_embed_q6_k` | `dim=768, tok=5 (odd 210B)` | `0.000000` | `0.000000` |
| `k_matvec_q4_k` | `M=131, K=1024, res=0 / res=1` | `0.000019` / `0.000031` | `0.000000` |
| `k_matvec_q4_k_4w` | `M=128, K=768 (nblk=3<4) / K=1536 (res=1)` | `0.000017` / `0.000031` | `0.000000` |
| `k_matvec_swiglu_q4_k` | `M=128, K=1024` | `0.001953` | `0.000000` |
| `k_matvec_q6_k` | `M=131, K=768 (odd 210B), res=0 / res=1` | `0.000061` / `0.000061` | `0.000000` |
| `k_matvec_q6_k_4w` | `M=128, K=768 (nblk=3<4) / K=1536 (res=1)` | `0.000076` / `0.000122` | `0.000000` |
| `k_matvec_q4_k_indexed` | `E=8, id=5, M=128, K=1024 (weight+res)` | `0.000008` | `0.000000` |
| `k_matvec_q6_k_indexed` | `E=8, id=6, M=128, K=768 (weight+res)` | `0.000061` | `0.000000` |
| `k_gemm_q4_k_hmma_sm86` | `B=16, 32, 73(res=1), 128, 512; M=192, K=768` | `0.0997..0.1308` | `0.000306..0.000365` |
| `k_gemm_q6_k_hmma_sm86` | `B=16, 32, 73(res=1), 128, 512; M=192, K=768` | `0.4075..0.5698` | `0.000353..0.000357` |

### Real GGUF Tensors (8/8 Passed per Model)

| Model (`Q4_K_M` GGUF) | Tensor | `k_embed` (`max_abs`/`rel_l2`) | `k_matvec` / `_4w` (`max_abs`/`rel_l2`) | `k_gemm_hmma` `B=32` (`max_abs`/`rel_l2`) |
|---|---|---|---|---|
| `minicpm5-2b-q4_k_m.gguf` | Real `Q4_K` (`K=2048`) | `0.000000` / `0.000000` | `0.000000` / `0.000000` | `0.001820` / `0.000734` |
| `minicpm5-2b-q4_k_m.gguf` | Real `Q6_K` (`K=2048`) | `0.000000` / `0.000000` | `0.000000` / `0.000000` | `0.000681` / `0.000328` |
| `Qwen3-VL-32B-...-Q4_K_M.gguf` | Real `Q4_K` (`K=5120`) | `0.000000` / `0.000000` | `0.000001` / `0.000000` | `0.004386` / `0.000694` |
| `Qwen3-VL-32B-...-Q4_K_M.gguf` | Real `Q6_K` (`K=5120`) | `0.000000` / `0.000000` | `0.000000` / `0.000000` | `0.001843` / `0.000338` |

## RTX 3090 Benchmarks (Physical `nvidia-smi` GPU 1, PCI `0000:41:00.0`)

Measured via chained `DEPENDENT_QMD0` launches on an NVIDIA GeForce RTX 3090 (GA102, 82 SMs, 936 GB/s GDDR6X peak, 71.2 TFLOP/s dense `HMMA.16816.F32.F16` peak at 1695 MHz, 300 W chassis power cap).

> Note on GPU index mapping: On multi-GPU hosts where NVRM `CARD_INFO` minor numbering is reversed relative to `nvidia-smi` PCI bus order (`PCI 0000:41:00.0` = `nvidia-smi` GPU 1 = NVRM minor 2), the baseline `../nvrm.asm` maps `--gpu 2` to physical `nvidia-smi` GPU 1 (`0000:41:00.0`), while PCI-sorted `nvrm.asm` maps `--gpu 1` directly to `0000:41:00.0`. Sustained long-running sweeps on the larger 14B/32B shapes trigger the 300 W software power cap (clocks throttle from 1695 MHz down to 1050-1590 MHz while GDDR6X stays at 9751 MHz).

### Decode GEMV Effective Bandwidth (GB/s)

| Shape (`M x K`, Qwen3 Layer) | `k_matvec_q4_k` | `k_matvec_q4_k_4w` | `k_matvec_swiglu_q4_k` | `k_matvec_q6_k` | `k_matvec_q6_k_4w` |
|---|---|---|---|---|---|
| `4096 x 4096` (8B Q/O) | `544.56 GB/s` (17.4 us) | `615.21 GB/s` (15.4 us) | - | `635.52 GB/s` (21.7 us) | `726.61 GB/s` (19.0 us) |
| `12288 x 4096` (8B Gate/Up) | **`740.61 GB/s`** (38.3 us) | `693.27 GB/s` (40.9 us) | **`807.19 GB/s`** (70.2 us) | **`820.16 GB/s`** (50.4 us) | `809.69 GB/s` (51.1 us) |
| `4096 x 12288` (8B Down) | `463.44 GB/s` (61.2 us) | **`734.57 GB/s`** (38.6 us) | - | `664.73 GB/s` (62.2 us) | **`818.54 GB/s`** (50.5 us) |
| `5120 x 5120` (14B/32B Q/O) | `591.20 GB/s` (25.0 us) | `650.39 GB/s` (22.7 us) | - | `681.93 GB/s` (31.6 us) | `698.74 GB/s` (30.8 us) |
| `17408 x 5120` (14B Gate/Up) | `642.19 GB/s` (78.2 us) | `606.29 GB/s` (82.8 us) | `716.34 GB/s` (140.1 us) | `787.31 GB/s` (93.0 us) | `761.33 GB/s` (96.2 us) |
| `5120 x 17408` (14B Down) | `563.87 GB/s` (89.1 us) | `639.54 GB/s` (78.5 us) | - | `630.18 GB/s` (116.2 us) | `676.07 GB/s` (108.3 us) |
| `25600 x 5120` (32B Gate/Up) | `523.69 GB/s` (141.0 us) | `488.67 GB/s` (151.1 us) | `583.41 GB/s` (253.0 us) | `724.48 GB/s` (148.6 us) | `675.60 GB/s` (159.3 us) |
| `5120 x 25600` (32B Down) | `538.37 GB/s` (137.2 us) | `449.76 GB/s` (164.2 us) | - | `609.79 GB/s` (176.5 us) | `476.73 GB/s` (225.8 us) |

### Tensor Core Prefill GEMM Effective Throughput (TFLOP/s)

| Shape (`M x K`) | Q4_K `B=32` | Q4_K `B=128` | Q4_K `B=512` | Q6_K `B=32` | Q6_K `B=128` | Q6_K `B=512` |
|---|---|---|---|---|---|---|
| `4096 x 4096` | `9.51` | `28.19` | `34.88` | `8.82` | `24.10` | `39.73` |
| `12288 x 4096` | `24.87` | `42.44` | **`56.70`** | `20.54` | `35.61` | `43.22` |
| `4096 x 12288` | `10.13` | `33.62` | `46.10` | `9.27` | `30.36` | `43.28` |
| `5120 x 5120` | `13.56` | `41.41` | **`56.15`** | `12.51` | `36.76` | **`48.78`** |
| `17408 x 5120` | **`29.32`** | `45.63` | `50.81` | **`22.77`** | `40.23` | `35.63` |
| `5120 x 17408` | `12.30` | `38.55` | `55.66` | `11.39` | `37.08` | `38.56` |
| `25600 x 5120` | `21.55` | `43.41` | `44.06` | `18.63` | **`41.32`** | `34.15` |
| `5120 x 25600` | `12.41` | `44.38` | `52.36` | `11.99` | `39.72` | `34.96` |
