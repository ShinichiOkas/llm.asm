# Qwen3 token inference on ARM64 Linux and macOS

This single-threaded baseline runs greedy decoding on Q8_0 Qwen3
`.asmbin` v1 and v2 models with tied or separate output weights.
It takes pre-tokenized input and writes a single `GEN_TOKENS:` line to
stderr. It stops before either model EOS token. The optional text build
adds prompt encoding and byte output. Sampling and v3 models are
outside this target. The optional Q4 build
also accepts Qwen3 v4 models with Q4_0 weights.

## Optional text prompts on Linux and macOS

Build with `TEXT=1` to append `text/` to the build directory. Use
`-p TEXT` for one Qwen3 user turn with an empty thinking block. Add
`--raw` for plain completion. The engine writes decoded token bytes to
stdout as they arrive, followed by a newline. Use trusted models when
writing to a terminal. The token CSV interface is unchanged.

```sh
phase=01-qwen3-inference/arm64
# macOS
make -C "$phase" -f Makefile.macos TEXT=1 all build/macos/text/test_logits
python3 "$phase/test_text.py" "$phase/build/macos/text/asm-llm"
"$phase/build/macos/text/asm-llm" -m model.asmbin -p 'Привет!' -n 64
# Linux AArch64
make -C "$phase" TEXT=1 all build/text/test_logits
python3 "$phase/test_text.py" "$phase/build/text/asm-llm"
```

Like the default x86-64 encoder, this uses byte-pair encoding over the
whole message without regex pre-tokenization. It scans for the lowest
ranked adjacent pair, breaking ties on the left. This simple algorithm
can take quadratic time. The input must contain 1–8180 bytes (8192 raw).
The arena uses a byte-count upper bound capped at the model context.
After encoding, the actual prompt and generation must fit the context.

## Optional Q4_0 inference

Build with `Q4=1` for Qwen3 `.asmbin` v4. This build retains Q8_0 v1/v2
support. A v4 file needs FP16 scales. The build accepts Q4_0 for any
combination of QKV, O, gate/up and down projection groups and for a tied
embedding/LM head. Untied heads stay Q8_0. Each Q4_0 input width must be
a multiple of 64. Q4_K and Q1 are unsupported. The Q4 build uses
single-token projections and cannot be combined with tiled prefill.

```sh
python3 scripts/export_weights.py --model-dir "$MODEL_DIR" --quant q4_0 --out model.asmbin
make -C 01-qwen3-inference/arm64 Q4=1
01-qwen3-inference/arm64/build/q4/asm-llm -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

With `DOTPROD=1 Q4=1` the binary is in `build/dotprod/q4/`.
On an x86-64 host with the reference engine and cross tools described
below, run `make -C 01-qwen3-inference/arm64 Q4=1 test-q4`. It generates
four small models, compares all prefill logits and generated token IDs,
and checks invalid headers and tensor bounds.

## Run on 64-bit Raspberry Pi OS

Use GNU make and binutils. For a self-contained check, install Python 3
and NumPy, then run these commands from the repository root.

```sh
make -C shared/arm64 test
make -C 01-qwen3-inference/arm64 smoke
```

The smoke test builds two small synthetic models in a temporary directory
and checks 56 generated token IDs against recorded x86-64 results.
The original 32-wide heads cover a 40-token RMSNorm regression.
A 257-token prompt checks the last usable KV position and one-token overflow.
The second model uses Qwen3-0.6B's 16 query heads, 8 KV heads and
128 values per head with a reduced embedding, MLP and layer count.
Prompts of 32 and 65 tokens exercise prefill and subsequent decoding.
The x86-64 CI test below also verifies those reference IDs.

The same smoke run checks both EOS fields, CLI limits, malformed headers,
tensor and tokenizer bounds, and truncated files. An untied output matrix
must occupy a separate range from the input embedding.

### Native verification (2026-12-13)

Raspberry Pi 4 Model B Rev 1.2, Cortex-A72, Debian 13, Linux
6.18.65+rpt-rpi-v8 (aarch64), GNU binutils 2.44, Python 3.15.2 and
NumPy 2.5.5. The two commands above ran natively and reported

```text
ALL PURE-ASM MATH & SIMD KERNEL UNIT TESTS PASSED!
PASS: short input, large angles, Q8 rounding and FP32/FP16 scale edges
PASS prompt and generation bounds
PASS exact context and one-token overflow
PASS both EOS tokens
PASS malformed headers, tensor ranges, context and truncated files
PASS 7 prompts / 56 token IDs
```

`readelf -d 01-qwen3-inference/arm64/build/asm-llm` reported
`There is no dynamic section in this file.`

To run your own model, use

```sh
make -C 01-qwen3-inference/arm64
01-qwen3-inference/arm64/build/asm-llm -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

Supply a comma-separated list of 1–8192 unsigned decimal IDs and a
generation limit of 1–8192. The prompt length plus the limit minus one
must fit the model context. Invalid input or a load failure exits with
status 2. The loader maps the model read-only and sizes the KV cache
for the requested context. Keep the model file unchanged while in use.

## Optional four-token prefill

Build with `PREFILL=1` to process up to four prompt positions per layer.
Each projection packs each input once and applies the same tile of weight
rows to all active positions. Q/K normalization, RoPE and attention run
in position order so that no token can read a future KV entry. The final
prompt position alone produces logits. Decode uses one active lane.

The build reserves four copies of the per-token scratch buffers. The KV
cache, attention scores, inverse frequencies and logits remain shared.
The existing ARMv8-A and DotProd kernels keep their reduction order.

```sh
phase=01-qwen3-inference/arm64
make -C "$phase" all build/test_logits
make -C "$phase" PREFILL=1 smoke build/prefill/test_logits
python3 "$phase/test_prefill.py" "$phase/build" "$phase/build/prefill"
```

These commands run natively on Linux AArch64. For emulation, insert
`qemu-aarch64 -cpu cortex-a72` before the two directories in the last
command. Adding `DOTPROD=1` places both builds under `build/dotprod/`.

## Optional Arm DotProd build

On AArch64 Linux with `asimddp` in `/proc/cpuinfo`, use `DOTPROD=1` to
compute the Q8_0 integer dot products with `SDOT`. The FP32 accumulation
order stays the same for both FP16 and FP32 weight scales.

```sh
make -C shared/arm64 DOTPROD=1 test
make -C 01-qwen3-inference/arm64 DOTPROD=1 smoke
01-qwen3-inference/arm64/build/dotprod/asm-llm -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

The choice is made at build time. The DotProd binary will fault on CPUs
without the extension. The default `build/asm-llm` still targets ARMv8-A
and works on Cortex-A72. Both builds can coexist. For the x86-64 tests
below, adding `DOTPROD=1` to the ARM64 make command selects QEMU's
`-cpu max` instead of `-cpu cortex-a72`.

## Native macOS on Apple Silicon

Use Xcode Command Line Tools on an arm64 Mac. The native target accepts
the same pre-tokenized Qwen3 Q8_0 models and token CLI as Linux. Run these
commands from the repository root with Python 3 and NumPy available.

```sh
phase=01-qwen3-inference/arm64
make -C "$phase" -f Makefile.macos smoke
make -C "$phase" -f Makefile.macos DOTPROD=1 smoke
"$phase/build/macos/asm-llm" -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

The optional DotProd executable is in `build/macos/dotprod/`.
Use `Q4=1` for Q4_0 and mixed v4 models or `PREFILL=1` for tiled Q8_0
prefill. These mutually exclusive options append `q4/` or `prefill/` to
either output directory. For example, from the repository root run

```sh
phase=01-qwen3-inference/arm64
make -C "$phase" -f Makefile.macos Q4=1
python3 "$phase/test_q4.py" --smoke "$phase/build/macos/q4/asm-llm"
make -C "$phase" -f Makefile.macos DOTPROD=1 PREFILL=1 smoke
```

Both baseline and DotProd
targets use the existing attention, transformer, math and matrix kernels.
The Mach-O entry point receives argv from dyld. Apple’s linker requires
libSystem for launch. The assembly calls Darwin directly for file I/O,
memory mapping and exit. These system call numbers and the arm64 stat
layout are platform-specific and may change with macOS releases.
Both smoke commands above passed on an Apple M4 running macOS 26.6.2
(25G83) with Apple Clang 17.0.0, including all 7 prompts and 56 token IDs.

### Optional parallel projections on macOS

Build with `THREADS=1` and pass `-t N` (1–16, default 1) to split Q8_0
matrix projections into up to N independent row ranges. Ranges smaller
than 32 rows per partition fall back to serial evaluation. The system
chooses how many threads to schedule. Only this build calls
`dispatch_apply_f` from the existing libSystem dependency. It waits for
all partitions before the packed input is reused. Linux workers are
unchanged.

```sh
phase=01-qwen3-inference/arm64
make -C "$phase" -f Makefile.macos THREADS=1 all build/macos/threads/test_logits
python3 "$phase/test_threads.py" "$phase/build/macos/threads/asm-llm"
"$phase/build/macos/threads/asm-llm" -t 4 -m model.asmbin --tokens 9707 -n 12 --print-tokens
```

With `DOTPROD=1`, use `build/macos/dotprod/threads/`.

## Compare with x86-64 on Linux

Use an x86-64 host with NASM, GNU make, AArch64 binutils, qemu-user,
Python 3 and NumPy. Run these commands from the repository root.

```sh
make inference
python3 scripts/test_export.py --work build/export-test --engine build/asm-llm
make -C 01-qwen3-inference/arm64 test
readelf -d 01-qwen3-inference/arm64/build/asm-llm
```

The default cross runner is `qemu-aarch64 -cpu cortex-a72`. The test
compares each generated token ID with the local x86-64 build using
synthetic models. For a 17-token prompt it compares all 151,936 FP32
prefill logits byte for byte against the default x86-64 AVX2/FMA build
on three fixtures (FP32 scales, 128-wide heads and the four-layer model).
The test links the same objects with a wrapper that writes the scores
before greedy selection. Only the test executable includes this wrapper.

It also checks early EOS, malformed headers, tensor
and tokenizer bounds, and invalid command-line inputs. These fixtures
require no model downloads.

## Optional Linux workers

Build with `THREADS=1` and pass `-t N` to use 1–16 threads including the
caller. Omitting `-t` selects one thread. The two build options compose.

```sh
make -C 01-qwen3-inference/arm64 THREADS=1 test-threads
make -C 01-qwen3-inference/arm64 THREADS=1 DOTPROD=1 test-threads
01-qwen3-inference/arm64/build/threads/asm-llm -t 4 -m model.asmbin --tokens 1,2 -n 8 --print-tokens
```

With both options the executable is in `build/dotprod/threads/`.
The caller quantizes the input once and partitions whole output rows.
Projections with fewer than 32 rows per thread stay serial. Each worker
uses a private 16 KiB stack with an inaccessible 64 KiB guard below it
and sleeps on a futex between bursts of work. Startup requires anonymous
`mmap` and `mprotect` for each worker. A failed allocation or protection
change aborts the request before that worker starts.
The single-request process exits as a group, including on startup failure.
Thread creation requires Linux clone support. Use fewer threads if the
host is oversubscribed or memory bandwidth limits throughput.

### Linux worker benchmark

Run from the repository root with a local Qwen3-0.6B snapshot. The script
checks identical generated IDs, warms each configuration once and alternates
the order of seven timed runs. Each measurement includes process startup,
model mapping, prompt token 9707, 12 generated tokens and teardown.

```sh
phase=01-qwen3-inference/arm64
python3 scripts/export_weights.py --model-dir "$MODEL_DIR" --out model.asmbin
make -C "$phase" THREADS=1 DOTPROD=1
python3 "$phase/bench_threads.py" "$phase/build/dotprod/threads/asm-llm" model.asmbin
```

On an Apple M4 with a four-vCPU Ubuntu 24.04 AArch64 guest, Qwen3-0.6B
(revision `c1899de289a04d12100db370d81485cdf75e47ca`, Q8_0 v2), one run
reported median end-to-end rates of 23.32, 35.40 and 31.78 tokens/s for
1, 2 and 4 threads. Guest scheduling and host load affect these numbers.
