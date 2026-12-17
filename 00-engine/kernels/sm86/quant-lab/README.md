# SM86 quant kernel lab

This CPU-only lab contains GGML block decoders, eight SM86 quantized matrix microkernels, two causal GQA skeletons and an RTX 3090 roofline calculator. NASM emits the instruction words using the existing `07-gpu-sass` encoding includes.

## Reproduce the checks

Run from this directory on little-endian x86-64 Linux with F16C, NASM, a C linker driver, GNU binutils, Python 3, NumPy and NVIDIA's offline disassembler.

```sh
make check
# Compare each output word directly with a locally built GGML C reference
make check-cpu GGML=/path/to/libggml-base.so
# Select a particular CUDA toolkit
make check-sass NVDISASM=/usr/local/cuda/bin/nvdisasm
```

`quant.dequantize(format, data)` takes consecutive packed blocks and returns little-endian FP32 bytes. The callable NASM ABI is `void dq_FORMAT(const void *src, float *dst, int64_t nblocks)`. Supply a nonnegative block count, distinct input and output buffers and finite GGML half scales. Zero blocks permits null pointers.

| Format | Weights/block | Bytes/block | CPU output words checked |
|---|---:|---:|---:|
| Q2_K | 256 | 84 | 131,072 |
| Q3_K | 256 | 110 | 131,072 |
| Q5_K | 256 | 176 | 131,072 |
| IQ4_NL | 32 | 18 | 16,384 |
| IQ4_XS | 256 | 136 | 131,072 |

The 2026-12-01 rig run compared Python and NASM with the GGML C functions across 512 blocks per format. All 540,672 outputs matched bit for bit, including signed zero. Fixtures cover each repeated byte value, randomized packed fields, signed scales, subnormals and the largest finite half values. Offline checks use SHA-256 digests of the C outputs. Rig oracle `libggml-base.so` SHA-256 was `7815f9d72b912fd82e33ea3d4513e517e6bd8fd900709ec00905a5ff66fa0bf9`. [GGML dequantizers](https://github.com/ggml-org/llama.cpp/blob/fc35562ba46fbbf8e30cac85edbb39642c37d248/ggml/src/ggml-quants.c) · [Block layouts and IQ codebook](https://github.com/ggml-org/llama.cpp/blob/fc35562ba46fbbf8e30cac85edbb39642c37d248/ggml/src/ggml-common.h)

## SASS tile ABI

The relocatable ELF section `.sass` holds raw 16-byte SM86 instructions. Each symbol names a 256-byte-aligned entry. Matrix kernels take three 64-bit addresses in constant buffer 0 at `0x160` (output), `0x168` (packed weights) and `0x170` (activation). Launch one 32-thread CTA per independent tile along grid X, with zero shared bytes. Arrays below are contiguous, row-major and prefixed by a tile dimension. Allocate at least 8-byte-aligned base addresses.

| Entry | Weights per tile | Activation per tile | FP32 output per tile |
|---|---|---|---|
| `gemv_FORMAT` | 8 GGML rows of 256 | 256 signed bytes, common FP32 scale in `0x178` | 8 dots |
| `gemm_FORMAT` | 16 GGML rows of 256 | 8 rows of 256 FP16 values | 16 × 8 matrix |

Matrix entries cover Q2_K, Q3_K, Q5_K and IQ4_XS. GEMV uses LOP3 unpacking and signed DP4A, including the activation-sum correction for Q2_K and Q5_K. GEMM rounds decoded weights to FP16, loads activation pairs and accumulates sixteen K=16 HMMA tiles into FP32. Callers tile larger matrices and combine partial outputs along K. [NVIDIA MMA fragment layouts](https://docs.nvidia.com/cuda/archive/11.5.2/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float)

`gqa_decode` and `gqa_prefill` implement the online-softmax recurrence over four keys at a time. A warp owns one query row and its unnormalized FP32 output. FP16 Q/O use `[queries,Hq,64]`, K/V use `[keys,Hkv,64]`. The grid is `(Hkv, ceil(queries/warp_rows), group)`, where `group = Hq/Hkv`. Use 32 threads and one warp row for decode, 128 threads and four warp rows for prefill. Both use zero shared bytes. The scalar dot-product skeleton handles partial key tiles, short query tiles and the causal prefix. Its optimized Tensor Core and shared-memory staging paths are open work. [FlashAttention-2 algorithm](https://arxiv.org/abs/2307.08691)

| cbuf0 offsets | GQA parameters in order |
|---|---|
| `0x160, 0x168, 0x170, 0x178` | 64-bit O, Q, K, V addresses |
| `0x180, 0x184, 0x188, 0x18c, 0x190` | uint32 Hkv, group, queries, keys, absolute position of query 0 |

Use positive head counts and shapes whose linear token-head indices, KV byte stride and inclusive causal endpoints fit uint32. An empty history produces zero. The caller allocates each complete input and output tile.

## Validation on the rig

NASM 2.15.05 assembled 196,096 bytes. Both `nvdisasm -b SM86` 11.5.119 and 12.8.90 decoded every one of the 12,256 slots with zero errors. All ten entries passed the alignment and control-word checks. Every variable producer and store drains its scoreboard slot before reuse. The checker also rejects reserved barrier indices, out-of-entry branches and stalls ≥12 with bit 45 set. `dequant.so` has an RW GNU stack. SASS payload SHA-256 was `af0ddbfc1fd16c875128ab73b223d6c01ae7ca48551bbd0198264eaf9ccf10a8`.

The CPU tile oracle reads the decoded instructions. It checks address bounds/alignment, lane shuffles, integer unpacking and the HMMA register-to-matrix mapping. All eight matrix entries matched dense CPU products on two distinct dyadic-input tiles each. Both GQA entries passed comparison with a dense FP64 causal softmax, including grouped heads, empty histories and tails. Attention tolerance was `rtol=5e-4, atol=2e-6` after FP16 storage. The interpreter uses host math for MUFU and tensor products. Hardware scheduling, GPU numerical accuracy and measured performance remain unverified.

## RTX 3090 roofline

```sh
python3 roofline.py
python3 roofline.py --mode gemm --format Q5_K --tokens 64 --repeat-hit 0.9
python3 roofline.py --mode gemm --tokens 32 --threads 128 --registers 160 --smem 32768
```

The default sweep covers 0.6B, 1.7B, 4B, 8B, 14B, 32B and 35B active dense parameters. The output estimates a sweep of uniformly quantized linear weights. KV traffic, activations, elementwise operators, unpack/issue overhead and host dispatch lie outside that estimate. Weight footprint alone drives the 24 GiB capacity flag.

Occupancy includes 256-register warp allocation, four register partitions, 48 warp slots, 16 CTA slots, a 100 KiB shared carveout, 128-byte allocation increments and a 1 KiB per-CTA reservation. Resource overrides describe hypothetical launches. The default registers reflect the selected matrix entry, with a hypothetical equivalent for the CPU-only IQ4_NL format. [Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#occupancy)

The memory model counts a cold weight scan followed by reuse across token tiles. It assumes a repeated whole-model scan hits only when it fits the 6 MiB L2. Set `--repeat-hit` to model tile-local reuse. The estimated forward time is the maximum of DRAM, L2 and compute times. Each ceiling scales linearly with active warps until the configurable saturation threshold. Defaults use 936 GB/s DRAM, an assumed 3 TB/s L2, 71 dense TFLOP/s for FP16 HMMA with FP32 accumulation, and an assumed 32 DP4A lane instructions per SM per cycle. All ceilings can be overridden. [NVIDIA GA102 architecture, RTX 3090 specifications](https://www.nvidia.com/content/dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)

For the 8B case, the default one-token Q3_K sweep yields a 3.673 ms DRAM bound. Q5_K at 64 tokens and 90% repeat hits yields 14.667 ms, limited by the assumed L2 bandwidth. These are analytical estimates.
