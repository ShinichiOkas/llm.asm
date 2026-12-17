# Native GGUF inference on Ampere SM86

## Model loading

The executable maps the input file once. The first four bytes select the ASMBIN v2 layout or the little-endian GGUF v2/v3 reader. Both end in the same decode and prefill graphs. GGUF loading requires no intermediate weight file.

GGUF tensor dimensions, types and data extents are checked before GPU initialization. The loader reads the declared data alignment, model dimensions, head counts, RMS epsilon, RoPE base and training context. It derives the head dimension from the embedding dimension and head count if the key length is absent. The attention kernels use 128 dimensions per head. An absent output tensor ties the head to the embeddings. Q/K normalization and QKV bias are selected from tensor presence.

The device layouts preserve the quantized values in the GGUF file. For a row of width `K` and `N = K / 256` K-quant blocks, the layouts are

| Format | File block | Device row |
|---|---:|---|
| Q8_0 | 34 bytes per 32 values | K signed bytes followed by K/32 FP16 scales |
| Q4_K | 144 bytes per 256 values | 128N nibble bytes followed by 32N bytes of metadata. Four aligned 8-byte groups per block each hold the original FP16 deltas and a pair of scales and minima. Total 160N bytes. |
| Q6_K | 210 bytes per 256 values | 192N quant bytes, 16N signed scale bytes and 2N FP16 delta bytes. Round the total row stride up to 32 bytes. |

The loader can write directly through a CPU-mapped BAR or split the upload into groups of whole rows through the 16 MiB DMA staging allocation. Float vectors retain FP32 precision on device. F16 and F32 matrices are quantized to the Q8 execution format at load time. The Llama path reverses the GGUF Q/K row permutation for split-half RoPE. The K-quant layouts allow 14B and 32B `Q4_K_M` models to run on a single 24 GiB GPU alongside an FP16 KV-cache.

The tokenizer builds its byte-to-ID map, decoded token offsets, special-token index and ranked merge table from the GGUF vocabulary. Byte-level pretokenization recognizes Unicode letters, numbers, whitespace, contractions and control tokens. The decoder streams the bytes associated with each generated ID. The engine supports dense byte-BPE models. SentencePiece models, sliding-window attention and extended RoPE scaling require additional architecture-specific handling.

## Kernel and loader interfaces

- `gguf_consts.inc` defines the `gt` tensor view. `src` is the checked CPU address, `cols` and `rows` are the logical dimensions, `type` is the source `ggml_type`, `rank` records presence, `dst` is the offset from the VRAM weight base, and `bytes` is the device extent. `src_stride` and `dst_stride` record bytes per row.
- `gg_emb`, `gg_fn` and `gg_out` describe the global weights. Index a layer tensor at `gg_layer_tensors + (layer * GG_LAYER_SLOTS + slot) * gt_size`. The `GG_*` slot names cover the two residual norms, Q/K norms, seven projections and three biases. Both graph builders use these offsets.
- `gg_matrix_formats[type]` is a 32-byte `gf` record with source and device block element counts and byte sizes, the row packer address, and a reserved word. Extent validation and both upload paths use these fields. A row packer receives the source in RSI, the destination in RDI and the logical width in R15. It advances both pointers and preserves RDX, R10 and callee-saved registers. `Q8_0` uses `32/34`, `Q4_K` uses `256/144` (`pack_q4k_row`), and `Q6_K` uses `256/210` (`pack_q6k_row`). These sizes describe the file. The device extents follow the table above. Unsupported matrix codecs return initialization error 8.
- Mixed-quant per-tensor dispatch in `gpu_model.asm` inspects each tensor's `gt.type` individually (`Q8_0`, `Q4_K` or `Q6_K`), supporting real `Q4_K_M` checkpoints that mix `Q4_K` and `Q6_K` inside the same transformer block (for example `Q/K/O/Gate/Up` in `Q4_K` with `V`, `Down`, embeddings and LM head in `Q6_K`). When `Q`, `K` and `V` share the same quant class (`Q8_0` or `Q4_K`), they execute as a fused QKV projection. When `V` differs from `Q` and `K`, the graph splits `Q+K` and `V` cleanly and writes directly into `PQKV` via the optional `ldY` output stride (`c0[0x190]`). Likewise, `Gate+Up` fuses when both share `Q8_0` or `Q4_K` and dispatches separate projections plus SwiGLU (`k_swiglu_vec` in decode, `k_swiglu_batch_f32` in prefill) on mixed layers.
- `Q8_0` decode uses the fused 1024-wide norm path for the small model and standalone RMSNorm ahead of QKV/SwiGLU matvec at other widths. Four-warp matvec covers 1024-column tiles and a 128-column kernel covers half tiles.
- K-quant decode rounds the Q8_1 activation delta and sum to FP16, then carries the delta and one eighth of the block sum in FP32 registers. Each warp covers the eight contributions to the affine correction. Projections with up to 5,120 output rows split K across four warps. Building with `-DQ4K_DISPATCH_BY_K` instead gives Q4_K projections four warps only when K is at least 4,096 and M at least 1,536 (measured on GA106 only). The fused Q4_K Gate and Up kernel uses eight warps per CTA and 80 registers per thread. The main loop processes four 256-weight super-blocks, fetching two at a time. The same Q8_1 activation loads feed independent Gate and Up accumulators. Each DP4A integer dot is multiplied by its sub-block scale before exact conversion to FP32. Each fused RMSNorm CTA computes the same norm and quantizes its own 1,024-element output slice. SwiGLU consumes both accumulators in the same kernel. Quantization interleaves the four-byte words of adjacent 32-value activation groups. Q4_K reads both operands with a single aligned 64-bit load. Q6_K reads the same layout using its own lane mapping. Q4_K forms the affine minimum terms with byte permutations. Q6_K seeds each four-term dot with -32 times the sum of its four input bytes, then accumulates the six-bit weights directly.
- `Q8_0` batched prefill (`kernels_prefill_sm86.asm`) runs IMMA (`IMMA.16832.S8.S8`) Tensor Core kernels with a dynamic patch table (`bp_patches`, 2,048 entries). The tile selector chooses `k_gemm_imma_16x16_sk4_q8_0` for `B <= 32` or `(M <= 1024 && B <= 192)`, `k_gemm_imma_64x128_q8_0` (`BM=64, BN=128, BK=64`, 30 KiB 2-stage shared memory, 128 registers, hybrid Magic-Float + `I2F_S32` epilogue, 16 KiB XOR-swizzled `STG.E.128` store) for `B > 64 && (M/64)*(B_pad/128) >= 40`, and L2-swizzled `k_gemm_imma_q8_0` (`64x64`, `ctaid.x=bn, ctaid.y=bm`) otherwise. For widths outside the 256-column batched activation quantizer, prefill falls back to serial decode kernels.
- K-quant batched prefill uses `HMMA.16816.F32.F16` with FP32 accumulation. The tile has 64 output channels, 32 K columns and 64 or 128 tokens. The 128-token tile uses eight warps when there are at least 160 wide tiles. The CTA grid advances across tokens first. Cooperative loaders expand the weight tile into double-buffered, XOR-swizzled shared memory. RMSNorm, attention and SwiGLU write FP16 pairs in HMMA B operand order, grouped by 16 tokens. Each warp prefetches four 128-bit activation fragments while expanding the next weight tile. Adjacent Gate and Up matrices of the same K-quant format share one GEMM when their output feeds a K-quant Down projection.
- The QMD arena reserves `14 * layers + 8` decode slots and `18 * layers + 8` batched slots, plus space for two packed chains of each kind. This covers 40-layer (14B, 385 QMDs) and 64-layer (32B, 613 QMDs) models with split mixed-quant projections. Each slot has a 256-byte descriptor and a 768-byte constant buffer. Decode QMDs use 8 KiB instruction prefetch and batched QMDs use 16 KiB prefetch. The code allocation extends 16 KiB beyond the last kernel to cover the maximum prefetch window before the next 2 MiB-aligned RoPE allocation.

## Persistent context

The cache allocation in bytes is `2 * layers * kv_heads * max_seq * head_dim * element_bytes`. Both attention paths use the same head-major memory layout. FP16 cache entries occupy two bytes and FP32 entries four. Accumulation remains FP32. Tensor Core prefill loads FP16 keys and values directly into its shared-memory tile.

`gpu_prefill_batch(ids, n, start_pos, logits)` updates only the specified sequence interval. Each chunk advances the absolute position. RoPE and KV writes use the absolute token index, while query activations use the local chunk index. The query-dependent causal mask includes the existing prefix and the valid portion of the current chunk. Invalid positions and token IDs are rejected before submission.

Chat advances the cache after each user fragment, each emitted assistant token, and the turn terminator. A ChatML turn reserves two positions for the end token and newline. A rejected input turn leaves the KV position intact. Clearing the context resets the visible sequence length. Entries beyond that length are excluded by the causal mask.

## Sampling

One-shot generation and chat accept the same options. The default `--temp 0` selects the two-stage GPU argmax graph. A positive temperature selects the sampled graph and initializes xoshiro256** from a 64-bit SplitMix64 seed. Defaults are `--top-k 40 --top-p 0.9 --seed 42 --repeat-penalty 1`. Set K to zero to consider the whole vocabulary and P to one to keep the full top-K distribution. The repeat penalty applies once per distinct token among the last 64 prompt and generated positions. Chat carries that history across turns. `/clear` resets the history and the KV position.

Each of 64 disjoint vocabulary partitions provides a candidate maximum. Their minimum is a lower bound on the 64th largest score. For K up to 64, the GPU can publish only surviving scores and one membership bit per vocabulary entry. A repeat penalty above one lowers the bound conservatively. Larger K, unrestricted K, reward factors below one and partial vector partitions use a full scan. The host selects the K largest scores with token ID as the tie breaker. It applies temperature, accumulates the nucleus mass in FP64, and draws from that prefix with a 53-bit uniform variate.

## Verification

Build with NASM and GNU `ld` on x86-64 Linux. The following commands run the independent format/layout test, disassemble the complete instruction stream, verify standalone K-quant kernels, and compare GPU output with llama.cpp. Python and the reference tools are test dependencies.

```sh
make clean && make
make test-gguf-cpu test-sampling
python3 audit_sass.py build/kernels_sm86.o build/asm-llm-gpu
ldd build/asm-llm-gpu
stat -c %s build/asm-llm-gpu
make -C q4k clean && make -C q4k && make -C q4k verify-disasm
python3 audit_sass.py q4k/build/kernels_q4k_sm86.o q4k/build/test_q4k_bench
# SM120 build (SASS_DEFINES=-DSASS_SM120): add --sm120 to both audit commands
./q4k/build/test_q4k_bench --gpu 0 --test-only
python3 verify_gguf.py MODEL.gguf /path/to/llama.cpp/build/bin --long
python3 verify_gguf.py MODEL.gguf /path/to/llama.cpp/build/bin --only sampling
python3 verify_gguf.py MODEL.gguf /path/to/llama.cpp/build/bin --only warp
```

For the sparse filter differential test, build a second executable that publishes every logit.

```sh
make BUILD=build-dense NASMFLAGS="-Werror -f elf64 -I. -I../shared -DVERIFY_DENSE_SAMPLING"
python3 verify_gguf.py MODEL.gguf /path/to/llama.cpp/build/bin --only sampling \
    --dense-engine build-dense/asm-llm-gpu
```

## Wave 3 measurements

The comparison used GPU 0, a 24 GiB RTX 3090 at PCI `0000:01:00.0` with driver 610.43.02 and a 300 W limit. Each cell is the arithmetic mean in tokens per second from five runs. Each native run started a fresh process. The CUDA reference used llama.cpp build 10635 (`fc35562ba`), 99 offloaded layers, FP16 KV, batch 2048 and microbatch 512. Native Q8_0 runs used the default FP32 KV cache. Native K-quant runs used `--kv-fp16 --max-seq 4096`. Model loading is outside both throughput intervals. Prefill excludes the last vocabulary projection. Decode uses a one-token prompt and times exactly 64 or 128 subsequent forward passes.

| Qwen3 GGUF | Engine | pp128 | pp512 | tg64 | tg128 |
|---|---|---:|---:|---:|---:|
| 0.6B Q8_0 | Native | 24,568.42 | 44,632.96 | 777.99 | 757.73 |
| | llama.cpp CUDA | 13,813.48 | 27,961.78 | 526.51 | 524.37 |
| 4B Q8_0 | Native | 7,023.07 | 9,354.41 | 168.28 | 167.02 |
| | llama.cpp CUDA | 5,706.37 | 8,109.38 | 147.64 | 147.76 |
| 8B Q8_0 | Native | 4,491.72 | 4,935.04 | 98.06 | 94.66 |
| | llama.cpp CUDA | 3,662.28 | 4,695.04 | 91.24 | 91.19 |
| 14B Q4_K_M | Native | 2,517.41 | 2,824.69 | 79.05 | 75.74 |
| | llama.cpp CUDA | 2,231.56 | 2,659.33 | 72.88 | 72.37 |
| 32B Q4_K_M | Native | 1,069.63 | 1,203.31 | 33.03 | 32.53 |
| | llama.cpp CUDA | 1,021.20 | 1,164.61 | 32.10 | 31.96 |

Native throughput exceeded the four CUDA reference means on each of the five models. Both K-quant models exceeded their pp512 targets. The five 32B tg128 measurements ranged from 32.45 to 32.62 tok/s for the native engine and from 31.89 to 32.06 for CUDA. Against a fresh build of the exact Wave 2 executable, Q8_0 means changed by -0.27% to +4.26%. Four lower means were within one run-to-run standard deviation. All 25 compared Q8_0 instruction streams for FP32-KV inference, including the GEMMs, matvecs, attention and argmax, matched Wave 2 byte for byte.

### K-quant timing by stage

Entries give baseline and optimized GPU time in milliseconds. RMSNorm includes Q8_1 output when fused. Activation packing covers standalone quantization. The profiling build writes a four-word release record for each QMD to file descriptor 3. `profile_qmd.py` maps code offsets to the matching object file and subtracts consecutive completion timestamps. Decode averages the initial one-token forward and eight generated-token forwards. Each prefill column covers a single prompt. CPU sampling durations in nanoseconds are available on file descriptor 4 in the same profiling build. Embedding has no preceding timestamp. Prefill does activation packing inside its producers and omits the LM head in these throughput runs. Timings include the overhead of timestamp releases. The throughput table uses release builds.

| Stage | 14B decode | 14B pp128 | 14B pp512 | 32B decode | 32B pp128 | 32B pp512 |
|---|---:|---:|---:|---:|---:|---:|
| RMSNorm | 0.669 / 0.341 | 0.579 / 0.600 | 3.194 / 2.508 | 1.166 / 0.601 | 0.956 / 1.015 | 5.135 / 4.037 |
| Q, K and V | 1.389 / 1.393 | 9.611 / 6.695 | 34.061 / 20.571 | 3.220 / 2.998 | 19.034 / 13.988 | 73.175 / 46.355 |
| Attention and RoPE | 0.336 / 0.295 | 1.720 / 1.603 | 11.894 / 11.038 | 0.688 / 0.612 | 3.178 / 3.045 | 18.219 / 16.913 |
| Activation packing | 0.200 / 0.191 |  |  | 0.342 / 0.335 |  |  |
| O projection | 1.010 / 0.949 | 5.779 / 4.395 | 21.342 / 13.673 | 2.529 / 2.257 | 14.429 / 12.079 | 55.422 / 35.228 |
| Gate, Up and SwiGLU | 5.097 / 5.125 | 35.873 / 21.727 | 147.895 / 89.382 | 12.568 / 12.024 | 88.221 / 52.361 | 348.488 / 215.923 |
| Down projection | 3.249 / 3.347 | 19.348 / 15.731 | 78.038 / 44.556 | 8.626 / 8.158 | 47.408 / 37.300 | 186.933 / 107.059 |
| LM head | 0.771 / 0.730 |  |  | 0.835 / 0.738 |  |  |
| Select token | 0.007 / 0.007 |  |  | 0.009 / 0.007 |  |  |

Gate, Up and SwiGLU fell from 148 to 89 ms on 14B and from 348 to 216 ms on 32B at pp512. Down projection fell from 78 to 45 ms and from 187 to 107 ms, respectively. The standalone benchmark also compared signed INT8 IMMA with FP16 HMMA for 17,408 and 25,600 output rows, K=5,120 and batches 128 and 512. At two operations per MAC, the 64-row by 8-token IMMA tile reached 7.38 to 8.63 TOP/s for Q4_K and 2.04 to 2.40 TOP/s for Q6_K. The tested 64 by 128 HMMA tile reached 33.77 to 41.41 TFLOP/s for Q4_K and 32.60 to 39.09 TFLOP/s for Q6_K. IMMA applies the affine correction at each 32-element Q4_K group or the signed scale at each 16-element Q6_K group. The integrated graph uses HMMA and packs activations into operand order before the GEMM. Both IMMA variants remain available in the standalone kernel suite.

### Accuracy and sampling

All five models matched the reference tokenizer on seven prompts, matched the capital-of-France greedy answer through serial and batched prefill with FP16 and FP32 KV, and matched three turns of incremental chat against full-transcript replay. All five recovered `7349` at prompt lengths 4,115 and 8,210 tokens. Both 14B and 32B matched all 32 generated IDs from `llama-cli` on the GPU-warp prompt. The 14B checkpoint produced 10 matching prefix tokens on that prompt in Wave 2.

| Model | 4,115-token prefill, tok/s | 8,210-token prefill, tok/s | Recalled code |
|---|---:|---:|---|
| 0.6B | 20,573.07 | 14,482.64 | 7349 |
| 4B | 5,974.05 | 4,578.38 | 7349 |
| 8B | 3,729.65 | 3,167.81 | 7349 |
| 14B | 2,069.42 | 1,674.14 | 7349 |
| 32B | 954.27 | 820.92 | 7349 |

For all five models, two one-shot runs with `--temp 0.7 --top-k 40 --top-p 0.9 --seed 42` returned identical output. Seed 43 produced a different completion. With 14B, seed 42 suggested "Tidebound Pages" for a seaside bookstore and seed 43 suggested "The Salty Quill". Sampled top-1 matched greedy and the three-turn sampled chat with repeat penalty 1.1 reproduced across restarts. On 0.6B and 14B, the sparse repeat-penalty filter also matched the dense scan with a 64-token generation limit at penalties 0.8, 1.1 and 2.0. The CPU sampler matched 384 reference PRNG words, 11 argument cases and 512 reference categorical draws. The independent loader suite passed 14 byte comparisons, eight sparse layouts and three malformed inputs.

With K=40, P=0.9 and repeat penalty 1, sampling added 0.089 ms/token on 0.6B and 0.074 ms/token on 14B. Each estimate sums the mean additional GPU selection time and host selection time across 129 draws. The host portions were 0.037 and 0.035 ms. Median end-to-end differences over five paired tg128 runs were +0.085 and +0.044 ms/token. The unrestricted full-vocabulary path transfers and ranks every logit.

### Binary verification and raw measurements

The clean release build produced a 315,920-byte static ELF (SHA-256 `eef6811d33204956c47a8d3ee91eeabcf703136051a4178095b7321994e7b369`). Its 62 SM86 kernels occupy 256,768 bytes in 16,048 instruction slots. The standalone executable contains 15 kernels and 6,592 slots (105,472 SASS bytes). Both executables have an explicit RW GNU stack and no dynamic interpreter. NVIDIA nvdisasm decoded every slot in both linked streams, with zero illegal stall/yield combinations and zero static XU write-barrier reuses.

The standalone GPU suite passed 25/25 scalar-reference comparisons, including both IMMA formats and a partial token tile. The release evidence is in `/mnt/nvme/projects/asm-llm/w3-q4k-imma/runs/wave3/release/` on the rig. It includes the five native and CUDA measurements for each workload, the Wave 2 Q8_0 repeats, test transcripts, the IMMA/HMMA comparison, the ELF audit and both profiling objects. From the engine directory, run the following to compare a stage trace against the corresponding instruction stream.

```sh
runs=../runs/wave3/release
python3 profile_qmd.py "$runs/baseline-kernels.o" "$runs/p-32-512.bin" --layers 64
python3 profile_qmd.py "$runs/optimized-kernels.o" "$runs/optimized-32-512.bin" --layers 64
```

## Wave 2 measurements

The Wave 2 Linux x86-64 executable was 270,992 bytes (SHA-256 `42291fd62342ab83261e3ca35ec18f6083ee0bfb74383f772b400ddf1681af6a`). GNU `ldd` reports `not a dynamic executable`, and `readelf -lW` confirms `PT_GNU_STACK` is explicit `RW` (`-z noexecstack`) on both `build/asm-llm-gpu` and `q4k/build/test_q4k_bench`. NVIDIA `nvdisasm` 11.5.119 decoded all 220,160 bytes of integrated kernel code (13,760 instruction slots, including Q8_0, Q4_K, Q6_K, dp4a and HMMA/IMMA prefill kernels) for SM86 with zero errors. Static scans across all 13,760 instruction slots found zero occurrences of stall values 12 through 15 combined with the no-yield bit and zero unwaited XU (`MUFU`/`I2F`/`F2I`) write-barrier reuses. The standalone `q4k/test_q4k_bench --gpu 0 --test-only` suite passed 23/23 kernel parity checks against FP64 GGML references (`nvdisasm -b SM86` 0 errors across 47,104 bytes).

The CPU fixture covers both GGUF versions, tied and untied heads, optional norms and biases, F32/F16/Q8_0/Q4_K/Q6_K source matrices, Llama Q/K reordering, direct and staged uploads, and malformed metadata or data extents. Fourteen native weight images matched the expected bytes. Three malformed inputs were rejected. Eight sparse GGUF fixtures exercise 28, 36, 40 and 64 layers (both uniform Q8_0 and mixed Q4_K/Q6_K) at embedding widths from 1024 to 5120. Their calculated device extents matched independent totals, including tensors with file offsets above 4 GiB. With the model RoPE base of 1,000,000, the maximum absolute error against double-precision sine and cosine was 2.97e-8 across all 64 frequencies at positions 4095, 8191, 16383 and 32767.

All final GPU checks used the RTX 3090 (24 GiB VRAM, 300 W power cap) at PCI `0000:01:00.0`, UUID `GPU-87547215-f876-fd2b-9970-f899e1cb5dd5`, with driver 610.43.02. The PCI-sorted NVRM selector opens `/dev/nvidia3` for `--gpu 0`. CUDA reference processes used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`.

All five GGUF models (`0.6B Q8_0`, `4B Q8_0`, `8B Q8_0`, `14B Q4_K_M`, `32B Q4_K_M`) matched `llama-tokenize` on seven prompts covering UTF-8, code, digits, whitespace and ChatML. For the greedy question "What is the capital of France?", serial and batched prefill produced the exact same ID sequence as `llama-cli` in both FP16 and FP32 cache modes. `Qwen3-0.6B` ASMBIN v2 produced the same IDs with both prefill paths.

| Qwen3 model | Quant | Greedy answer | Generated IDs |
|---|---|---|---|
| 0.6B, 4B and 32B | Q8_0 / Q4_K_M | `The capital of France is **Paris**.` | `785 6722 315 9625 374 3070 59604 334 13` |
| 8B and 14B | Q8_0 / Q4_K_M | `The capital of France is Paris.` | `785 6722 315 9625 374 12095 13` |

On a 32-token greedy prompt ("Explain in two sentences what a GPU warp is.") with FP16 KV-cache:

- `Qwen3-32B-Q4_K_M` matched `llama-cli` on 32/32 generated tokens verbatim.
- `Qwen3-14B-Q4_K_M` matched 10/32 prefix tokens before a phrasing divergence and generated a coherent 32-token technical explanation.

Each of the five models matched full-transcript replay token for token on three incremental turns with FP16 KV. Each turn prefilled only its new fragment (29, 43 and 28 prompt tokens). `0.6B` answered `OK.`, `OK.` and `7349` (positions 33, 80 and 114). `4B`, `8B`, `14B Q4_K_M` and `32B Q4_K_M` answered `OK`, `OK` and `7349` (positions 32, 78 and 112). In all cases `/clear` returned the position to zero.

Long-context needle retrieval with FP16 KV-cache recovered the exact access code `7349`:

| Model | FP16 KV capacity | Actual prompt | Prefill ms | Prefill tok/s | Decode ms (3 tok) | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B Q8_0 | 8,192 | 4,115 | 1,975.97 | 2,082.52 | 59.07 | 50.78 |
| Qwen3-8B Q8_0 | 16,384 | 8,210 | 4,369.19 | 1,879.06 | 75.88 | 39.53 |
| Qwen3-14B Q4_K_M | 8,192 | 4,115 | 2,883.22 | 1,427.22 | 69.01 | 43.47 |
| Qwen3-14B Q4_K_M | 16,384 | 8,210 | 6,712.06 | 1,223.17 | 89.07 | 33.68 |
| Qwen3-32B Q4_K_M | 4,608 | 4,061 | 6,208.41 | 654.11 | 150.47 | 19.94 |

Peak GPU 0 VRAM usage measured via `nvidia-smi` at `--kv-fp16 --max-seq 4096`:

- `Qwen3-14B-Q4_K_M.gguf` (8.38 GiB file, 40 layers, 385-QMD graph): **9,364 MiB** peak VRAM.
- `Qwen3-32B-Q4_K_M.gguf` (18.40 GiB file, 64 layers, 613-QMD graph): **20,060 MiB** peak VRAM (leaving >4.4 GiB headroom inside 24,576 MiB).

### Timing method

The engine reports total model initialization time, including metadata and tokenizer processing, device initialization, upload, RoPE tables and graph construction. Prefill-only tests skip the final vocabulary projection. Decode-only tests prefill a single seed token and time exactly N subsequent forward calls with output streaming and EOS stopping disabled. Reference throughput uses `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 llama-bench -ngl 99 -r 5 -p 128,512 -n 64,128` (plus `-p 32 -n 512` for `0.6B`).

Serial prefill uses FP32 activations. Batched Q8_0 projections quantize activations to Q8; batched K-quant projections convert FP32 activations to FP16 on the fly inside HMMA GEMMs. Greedy ID parity is an empirical property of the tested prompts; arbitrary prompts can diverge near tied logits.

### Five-repeat measurements on physical GPU 0

Each entry is the arithmetic mean across five runs in tokens per second. Native Q8_0 throughput used `--kv-fp32` (default) and native Q4_K_M throughput used `--kv-fp16 --max-seq 4096`. `llama-bench` build 10635 (`fc35562ba`) used its default FP16 KV, 99 offloaded layers, batch 2048, microbatch 512 and five iterations per setting.

| Engine and model | pp32 | pp128 | pp512 | tg64 | tg128 | tg512 |
|---|---:|---:|---:|---:|---:|---:|
| Native 0.6B Q8_0 GGUF | 8,193.68 | 22,738.73 | 44,747.26 | 780.71 | 757.74 | 670.95 |
| Native 0.6B Q8_0 ASMBIN | 8,585.87 | 22,778.94 | 44,740.63 | 775.47 | 756.69 | 670.22 |
| llama.cpp 0.6B Q8_0 GGUF | 7,234.19 | 15,128.58 | 28,630.45 | 521.74 | 518.65 | 507.43 |
| Native 4B Q8_0 GGUF | | 6,839.73 | 9,680.88 | 168.15 | 166.83 | |
| llama.cpp 4B Q8_0 GGUF | | 5,719.39 | 7,999.85 | 147.28 | 147.17 | |
| Native 8B Q8_0 GGUF | | 4,555.30 | 4,846.76 | 98.03 | 94.71 | |
| llama.cpp 8B Q8_0 GGUF | | 3,660.15 | 4,645.98 | 90.97 | 91.00 | |
| Native 14B Q4_K_M GGUF | | 1,740.59 | 1,729.27 | 70.94 | 68.89 | |
| llama.cpp 14B Q4_K_M GGUF | | 2,227.50 | 2,641.21 | 71.70 | 71.37 | |
| Native 32B Q4_K_M GGUF | | 733.44 | 733.79 | 30.29 | 29.75 | |
| llama.cpp 32B Q4_K_M GGUF | | 1,016.01 | 1,160.62 | 31.85 | 31.76 | |

Highlights versus `llama.cpp` CUDA on GPU 0:

- **Q8_0 models (0.6B, 4B, 8B):** The native engine beats `llama.cpp` on every measured prefill and decode setting. With `k_gemm_imma_64x128_q8_0` and L2-swizzled `64x64`, `0.6B pp512` increased to 44,747 tok/s (+56.3% vs `llama.cpp`), `4B pp128`/`pp512` increased 1.80x/1.95x to 6,840 / 9,681 tok/s (+19.6% / +21.0% vs `llama.cpp`), and `8B pp128`/`pp512` increased 2.48x/2.02x to 4,555 / 4,847 tok/s (+24.5% / +4.3% vs `llama.cpp`). Decode remains ahead across all three models (+46.1% on `0.6B`, +13.4% on `4B`, +4.1% on `8B` at `tg128`).
- **Q4_K_M models (14B, 32B):** Native `dp4a` decode reaches 70.94 / 68.89 tok/s on `14B` (98.9% / 96.5% of `llama.cpp`) and 30.29 / 29.75 tok/s on `32B` (95.1% / 93.7% of `llama.cpp`). Batched `HMMA.16816.F32.F16` prefill sustains ~51 TFLOP/s on `14B` (1,729 tok/s `pp512`, 65.5% of `llama.cpp` INT8-tc/dp4a) and ~48 TFLOP/s on `32B` (734 tok/s `pp512`, 63.2% of `llama.cpp`).

| Native model | Fresh processes | Mean initialization, ms | Minimum, ms | Maximum, ms |
|---|---:|---:|---:|---:|
| 0.6B Q8_0 GGUF | 30 | 324.95 | 296.43 | 524.26 |
| 0.6B Q8_0 ASMBIN | 30 | 315.04 | 281.92 | 647.36 |
| 4B Q8_0 GGUF | 20 | 1,076.45 | 1,055.60 | 1,102.97 |
| 8B Q8_0 GGUF | 20 | 2,034.08 | 2,010.99 | 2,070.48 |
| 14B Q4_K_M GGUF | 20 | 2,282.12 | 2,242.41 | 2,380.64 |
| 32B Q4_K_M GGUF | 20 | 5,187.73 | 4,958.18 | 5,280.38 |

To reproduce a native Q8_0 prefill sample, run `build/asm-llm-gpu --gpu 0 -m MODEL --kv-fp32 --bench-pp 512 -n 0`. For K-quant models with 4K FP16 KV-cache, run `build/asm-llm-gpu --gpu 0 -m MODEL --kv-fp16 --max-seq 4096 --bench-pp 512 -n 0` (or `--bench-pp 1 --bench-tg 128` for decode). Raw per-process samples and `llama-bench` JSON output are saved on the rig under `/mnt/nvme/projects/asm-llm/w2-dense-q4k/runs/20261201-final-gpu0/`.
