# Qwen3.5 on SM86

This directory builds a static x86-64 Linux inference executable for single-file Qwen3.5 dense and sparse MoE GGUF v3 text models. The host uses NASM and Linux syscalls. The GPU kernels use hand-assembled SM86 instructions. Phase 07 supplies the NVIDIA driver transport, instruction definitions and shared math kernels. The build and runtime require no CUDA compiler, CUDA runtime or C library.

```sh
make
make verify DISASM=/usr/bin/nvdisasm
build/qwen35 -m "$MODEL" --inspect
build/qwen35 -m "$MODEL" --gpu 1 -p "Name the capital of France." --no-think -n 24
build/qwen35 -m "$MODEL" --gpu 1 --kv-fp16 --max-seq 65536 --chat
build/qwen35 -m "$MODEL" --gpu 1 -p "Invent a flower name." -n 20 \
  --temp 0.7 --top-k 40 --top-p 0.9 --seed 42 --repeat-penalty 1.1
```

On one RTX 3090 the 35B model averaged 5,609.52 tok/s at pp512 and 224.55 tok/s at tg64, compared with 5,111 and 154 tok/s for the pinned CUDA build. The 0.8B model averaged 28,936 tok/s at pp512.

The GPU ordinal follows PCI bus order. On the test rig, GPU 1 is the RTX 3090 at `0000:41:00.0`. NASM, GNU ld and awk build the executable. The verification target also uses binutils, Python 3 and `nvdisasm`. The same-device throughput, per-stage timings and numerical results are in [REPORT.md](REPORT.md).

## Inference

The loader uploads the native GGUF blocks and builds an aligned signed-byte view of supported Q8 layer weights once. Prefill processes up to 512 tokens per chunk. Dense Q8 projections use `IMMA.16832.S8.S8` with per-block activation scales. The dispatcher chooses 64x128, 64x64 or 16x16 split-K tiles according to the available work. The scaled shared-expert residual and small batches can use FP16 HMMA or GEMV.

A three-pass GPU router groups selected tokens into compact expert descriptors. For Q4_K Gate and Up, two groups of four warps share an activation tile, accumulate both projections in FP32 and combine their results with SwiGLU in shared memory. The grouped Q5_K Down kernel applies router weights. A separate scatter adds the outputs in rank order. Expert tiles with up to 16 assigned tokens use a narrower HMMA path.

Gated DeltaNet prefill keeps eight state columns per warp in registers. Convolution and recurrent state remain FP32. Full attention stores FP16 K and V by default. The 256-channel FP16 attention kernel evaluates complete aligned 16-query tiles with causal HMMA and online softmax. The vector path handles offsets and tails outside that geometry. Both apply the model's partial RoPE and sigmoid gate. For a single query at position 1,024 or later, eight CTAs split the FP16 cache across 32 warps per head, then merge their online softmax results.

Decode reuses a persistent on-device graph with a single submission per token. Compatible Q8 projections, routed Q4_K Gate and Up, and the Q6_K output head consume per-block Q8 activations with signed DP4A. The router preserves lower expert IDs on ties.

## Options

| Option | Behavior |
| --- | --- |
| `--kv-fp16`, `--kv-fp32` | Select the precision of the attention cache. FP16 is the default. |
| `--max-seq N` | Allocate up to 65,536 positions. The default is 4,096. If the attention cache does not fit, the error names the largest `--max-seq` that fits in the free VRAM. |
| `--prefill-chunk N` | Set the maximum prompt chunk from 1 to 512 tokens. |
| `--prefill-imma`, `--prefill-hmma` | Select the default packed Q8 path or the original floating-point projection path. |
| `--no-kq-gemm` | SM86/SM89: run K-quant projections on the previous kernels, without the int8 GEMMs and GEMVs on the stored GGUF blocks, the combined alpha and beta projection, or the Q8_1 copy from general-width norms. For comparisons. |
| `--temp T` | Zero selects device greedy argmax. Positive values enable sampling. |
| `--top-k K`, `--top-p P` | Keep the highest K logits, then the shortest prefix whose mass reaches P. Defaults are 40 and 1. K=0 includes the entire vocabulary. |
| `--seed N` | Repeat a sampling stream with a seed from 0 to 4,294,967,295. The unseeded sampler uses Linux `getrandom`. |
| `--repeat-penalty R` | Apply a positive sign-aware penalty once per distinct ID in the last 64 committed tokens, including the prompt. The default is 1. |

Chat accepts one user message per line. `/stats` prints the position, capacity, layer counts and allocated state bytes. `/clear` resets the conversation and recurrent state. `/quit` exits. The default template opens a reasoning block. `--no-think` closes it before generation. `--raw` accepts preformatted text and Qwen control tokens.

## Repeat a raw serving prompt

Build with `make BUILD=build/replay SASS_DEFINES=-DSERVE_REPLAY` and use
`--serve-abi`. An identical, nonempty BEGIN reuses the last prompt's token
IDs after an exact byte comparison. Temperature and generation limits are
read on every request. This saves tokenization only: the model still runs
prefill and READY reports zero cached KV tokens.

The process retains up to 128 KiB of raw prompt data. Use one process per
trust boundary. Run `python3 -B tests/test_serve_replay.py` without a GPU
to compare prefill IDs, encoder calls and reply bytes with the default path.

## Optional SM120 DeltaNet tails

Build with `make BUILD=build/wy-tail SASS_DEFINES="-DSASS_SM120 -DWY_MASK_TAIL"`
to keep WY prefill for eligible batches of at least 64 tokens that end
between 32-token records. For batches of 64–127 tokens, C2 resumes from the
WY state for 1–6 leftover rows; for 128–255 tokens it takes 1–9 rows.
Otherwise the last WY record masks missing rows. These cutoffs were measured
on an RTX 5060 Ti. The default build still uses C2 for the entire partial batch.

Run `make test-wy-tail` with NumPy and nvdisasm to check the assembled kernels
against the reference recurrence and verify the paired gate projection without a GPU.

## Diagnostics

```sh
build/qwen35 -m "$MODEL" --tokenize --raw -p "Hello"
build/qwen35 -m "$MODEL" --gpu 1 --input-ids prompt.u32 --dump-logits > logits.f32
build/qwen35 -m "$MODEL" --input-ids response.u32 --detokenize
build/qwen35 -m "$MODEL" --gpu 1 --bench
python3 tests/test_model.py build/qwen35 --gpu 1
python3 tests/test_parity.py build/qwen35 "$MODEL" --gpu 1 --kv-fp16 --dense "$DENSE_MODEL"
python3 tests/test_chat.py build/qwen35 "$MODEL" --gpu 1 --kv-fp16 --long-tokens 8192
python3 tests/test_sampling.py build/qwen35 "$MODEL" --gpu 1
make test-long-prefill MODEL="$MODEL" GPU=1 [PLE="$PLE"]
make SASS_DEFINES=-DSASS_SM120 test-mtp MODEL="$QWEN4" PLE="$PLE" GPU=1
```

`--tokenize` emits decimal IDs. Token-ID files use little-endian unsigned 32-bit integers. `--tokens` prints generated IDs and `--dump-logits` writes the final full-vocabulary FP32 vector. Tokenization and detokenization run on the host. `--bench` times prompt processing at 128 and 512 tokens and generation at 64 and 128 tokens after warmup. The report includes the commands for hardware timestamps and pinned CUDA reference checks.

## Qwen4 resident prompt checkpoint

Build with `make BUILD=build/prefix SASS_DEFINES=-DSERVE_PREFIX` and launch
`build/prefix/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --serve-abi`.
The last successful BEGIN owns one checkpoint. NEXT and CANCEL preserve it.
READY reports the reused token count. An identical prompt skips prefill;
an extension reuses the previous prompt only if it ended at a prefill chunk
boundary. Other inputs take the cold path to preserve reduction order.

The checkpoint keeps the original KV rows in place. It requires an extra
`nlinear * (conv_bytes + ssm_bytes) + 40 * hc_dim` bytes of VRAM before
allocator rounding for DeltaNet, PLE history and the final residual.
Allocation failure disables reuse. The engine still runs the head on a hit.
Use one process per trust boundary: timings and cached counts reveal reuse.

Run the controller test without a GPU:

```sh
mkdir -p build
nasm -Werror -felf64 -I./ tests/test_serve_prefix.asm -o build/prefix-test.o
ld -z noexecstack build/prefix-test.o -o build/prefix-test
build/prefix-test
```

For hardware verification, send the same greedy BEGIN twice in one process,
consuming NEXT through END each time. Check the second READY for a full hit
and compare every TOKEN frame with a stock cold run using identical MTP,
context and prefill options.
