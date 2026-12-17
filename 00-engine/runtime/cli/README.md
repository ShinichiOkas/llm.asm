# llm-asm

`llm-asm` is a static Linux x86-64 front end for the dense and hybrid NASM inference engines. The inspector and VRAM planner run entirely on the CPU. Model inspection opens the file read-only and walks its metadata and tensor directory.

```sh
make -C 14-unified-cli
CLI=14-unified-cli/build/llm-asm
"$CLI" inspect model.gguf
"$CLI" vram-plan model.gguf --context 8192
"$CLI" vram-plan model.gguf --context 32768 --cards 12,24 --reserve-mib 768
"$CLI" run model.gguf -- --gpu 1 -p "Name the capital of France." -n 16
"$CLI" chat model.gguf -- --gpu 1 -n 64
"$CLI" bench model.gguf -- --gpu 1
"$CLI" serve model.gguf -- --engine /opt/llm/bin/phase12-adapter --port 8080
"$CLI" serve model.gguf -- --mock --port 0
```

Build dependencies are NASM and GNU ld. The runtime uses Linux syscalls. The ELF has an explicit read/write GNU stack, a fixed executable image, and zero dynamic dependencies.

## Backend ABI

| Command | Executable | Arguments supplied by the facade |
| --- | --- | --- |
| `run` | Dense or hybrid | `-m MODEL` |
| `chat` with redirected stdin or stdout | Dense or hybrid | `-m MODEL --chat` |
| `chat` on a terminal | Dense or hybrid | One invocation per turn with `-m MODEL --raw -p TRANSCRIPT` |
| `bench`, dense | `asm-llm-gpu` | `-m MODEL --bench-pp 128 --bench-tg 32` |
| `bench`, hybrid | `qwen35` | `-m MODEL --bench` |
| `serve` | Phase 12 `asm-llm-server` | `--model MODEL --template TEMPLATE` followed by server options |

The model can also be specified as `-m MODEL`. Use `--` before backend arguments to preserve their exact boundaries, including values that look like facade options. An invocation can forward up to 512 arguments. The hybrid backend receives its required `--gpu 0` default before passthrough options, so an explicit backend ordinal takes precedence.

Architecture comes from `general.architecture`. `qwen2`, `qwen3` and `llama` select `asm-llm-gpu`. `qwen35` and `qwen35moe` select `qwen35`. The executable lookup tries `--backend PATH`, the applicable environment variable (`LLM_ASM_DENSE`, `LLM_ASM_HYBRID` or `LLM_ASM_SERVER`), and a sibling executable relative to `/proc/self/exe`. All three backends also support their in-tree build locations. An explicit backend path allows routing additional architectures.

Serving requires phase 12's `asm-llm-server`. Use `--engine PATH` for an adapter that implements its framed stdin/stdout protocol, or `--mock` for the server's CPU echo engine. The default HTTP template is `qwen3` for Qwen3, `llama3` for Llama, and `chatml` for the other models. Passthrough arguments can override the advertised model ID and template.

Batch commands replace the facade with `execve`. The backend inherits stdin, stdout, stderr, the environment, and signal/exit-status semantics. No shell interprets arguments. A missing executable exits 126.

## Inspection and memory planning

Inspection handles GGUF v2 and v3 metadata scalars, strings, arrays, nested arrays, little- and big-endian fields and unordered tensor directories. It validates arithmetic, offsets, row block divisibility, alignment and extents. `tensor_bytes` is the exact sum of recognized GGML block payloads. `data_region_bytes` includes their alignment gaps and any trailing bytes. A future quantization type still permits header inspection and produces `tensor_bytes=unknown`. A split model reports the supplied shard's directory and shard count. Memory plans require a complete single-file model. [GGUF format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)

The planner identifies its weight accounting with `weight_layout`.

| Layout | Resident weight accounting |
| --- | --- |
| `phase07-native` | Calls phase 07's CPU layout parser. Counts native Q8/K-quant rows, FP32 vectors, reserved Q/K norm slots, tied embeddings and conversion of FP16/FP32 matrices. |
| `phase08-padded-gguf` | Counts the whole data region that phase 08 uploads, including padding. |
| `packed-tensors` | Gives the exact packed tensor payload for a known dense architecture outside the phase 07 loader's supported shapes or codecs. It describes a backend that retains those tensors in their source format. |

For each full-attention layer, KV bytes per token equal `kv_heads × (key_width + value_width) × bytes_per_element`. The planner accepts per-layer arrays as well as scalar geometry. For Qwen3.5 it honors `attention.recurrent_layers` or the full-attention interval. Each recurrent layer reserves `4 × (Hvalue × D² + (conv_kernel − 1) × (2 × Hkey + Hvalue) × D)` bytes for FP32 DeltaNet and convolution state. Phase 08 uses FP32 attention KV. Its FP16 figures describe a prospective FP16 cache.

With no `--cards` option, the planner prints one 12 GiB, one 24 GiB and two 24 GiB scenarios. A custom list accepts up to 64 capacities in GiB. Layer `i` is assigned to card `floor(i × cards / layers)`. Card zero holds global tensors. Phase 08's inter-tensor padding follows the preceding tensor. Each card receives its own `--reserve-mib` allowance for activations, workspace, allocator rounding, and driver overhead. The allowance defaults to zero. Multi-card output models a contiguous layer split. The two inference backends in this base revision each execute on one GPU.

`required_fp16_bytes` and `required_fp32_bytes` report each card's weights, recurrent state, reserve and requested KV cache. `max_context_*` is the minimum of the training context and every card's capacity for that placement. `fits_*` checks the requested context against this ceiling. For a single-card hybrid plan, `native_context_ceiling_fp32` also applies phase 08's compiled 32,768-token cap. Measured peak VRAM depends on the backend's workspace and allocator.

## Interactive chat

The ANSI editor supports left/right arrows, Home/End, forward delete, UTF-8 backspace, Ctrl-A/E/U, suspend/resume and Ctrl-C/D. The terminal returns to its original mode during generation and on exit.

| Command | Effect |
| --- | --- |
| `/reset` | Clears the conversation and turn-rate history, preserving the current system prompt and temperature. |
| `/sys TEXT` | Starts a fresh transcript with a system role. `/sys` shows the current value. |
| `/temp N` | Sets the next backend's `--temp` argument. The phase 07/08 binaries at this base support greedy temperature zero. A sampling-capable custom backend can accept other temperatures. `/temp` shows the current value. |
| `/quit` | Restores the terminal and exits. |

The prototype replays the transcript using ChatML or Llama role markers. This makes system prompts and per-turn settings work with the existing one-shot backend ABI. Each interactive turn incurs a model startup and prefill. Piped `chat` uses the backend's persistent chat process. A failed turn rolls back the transcript. The editor accepts 4 KiB lines and keeps up to 120 KiB of replay text within Linux's single-argument limit.

Token bytes stream through a Linux packet pipe. Compatible backends emit each nonempty decoded token in a single stdout write of at most 4,096 bytes, and send diagnostics to stderr. The facade computes the observed rate from the first to the latest token write, excludes the hybrid backend's final presentation newline, and refreshes the inline rate at up to five samples per second. The final sparkline covers the latest eight turns. A backend that batches multiple tokens into a write changes what this meter can measure.

## CPU verification

```sh
make -C 14-unified-cli test
cd 14-unified-cli
PYTHONDONTWRITEBYTECODE=1 python3 tests/test_cli.py build/llm-asm --server ../12-http-server/build/asm-llm-server --real /path/to/Qwen3-0.6B-Q8_0.gguf /path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf
```

The standard suite uses Python's standard library and GNU readelf. It covers malformed inputs, native FP16/FP32 repacking, heterogeneous card limits, exact argv/status forwarding and actual PTYs. The optional server case starts phase 12's real HTTP executable with its CPU mock on an ephemeral loopback port and requests a completion. The optional real-model cases use the independent `gguf` Python reader. On the Linux rig the following checkpoints agreed on tensor payload and KV geometry at 8,192 tokens.

| Checkpoint | Resident weight bytes | FP16 KV bytes/token | FP32 recurrent state bytes |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B Q8_0 | 633,495,552 | 114,688 | 0 |
| Qwen3-4B Q8_0 | 4,274,448,384 | 147,456 | 0 |
| Qwen3-14B Q4_K_M | 8,995,793,920 | 163,840 | 0 |
| Qwen3.5-0.8B Q8_0 | 800,881,920 | 12,288 | 20,201,472 |
| Qwen3.5-35B-A3B Q4_K_M | 22,005,033,472 | 20,480 | 65,863,680 |

On 2026-12-01 all 17 integration tests passed on Linux x86-64 with NASM 2.15.05, GNU ld 2.38 and the phase 12 server at `41942af`. A process-tree syscall trace recorded zero opens of NVIDIA or DRM device nodes. The verified ELF was 53,264 bytes with SHA-256 `ff91681d9996a138d501ae3ae9a8f7176e6b6e76bcaad521d8a67750080e82f1`.
