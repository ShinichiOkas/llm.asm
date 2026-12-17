# Qwen3.5 on one RTX 3090

## Wave 3 results, 1 December 2026

Qwen3.5-35B-A3B processed a 512-token prompt at **5,609.52 tok/s** and a 128-token prompt at **3,089.37 tok/s**. These are 9.8% and 5.3% faster than the pinned CUDA build on the same card. Decode averaged **224.55 tok/s** over 64 tokens and **222.84 tok/s** over 128. Both exceed 220 tok/s. The 225 to 240 tok/s stretch target remains open. The 0.8B model also exceeded the CUDA mean in all four workloads.

### Throughput

All runs used physical GPU 1, an RTX 3090 at `0000:41:00.0`. The native column gives the mean and sample standard deviation of three independent release processes with default FP16 KV. The CUDA column gives the mean and standard deviation reported by three repeats of the pinned `llama-bench`. Both exclude loading and warm up before timing. Native prefill uses deterministic tokens drawn across the vocabulary and includes the output head and greedy choice. The programs use their own benchmark input generators.

| Model | Workload | Wave 2 tok/s | Wave 3 tok/s | CUDA tok/s | Wave 3 vs CUDA |
| --- | --- | ---: | ---: | ---: | ---: |
| 35B-A3B | pp128 | 2,436.09 | 3,089.37 ± 2.94 | 2,933.36 ± 136.63 | +5.3% |
| 35B-A3B | pp512 | 4,150.91 | 5,609.52 ± 29.00 | 5,110.55 ± 43.38 | +9.8% |
| 35B-A3B | tg64 | 210.86 | 224.55 ± 0.22 | 153.51 ± 0.56 | +46.3% |
| 35B-A3B | tg128 | 205.99 | 222.84 ± 0.47 | 154.91 ± 0.09 | +43.9% |
| 0.8B | pp128 | 13,877.35 | 16,679.62 ± 204.79 | 12,580.94 ± 2,048.77 | +32.6% |
| 0.8B | pp512 | 21,756.86 | 28,935.61 ± 76.76 | 26,585.97 ± 820.94 | +8.8% |
| 0.8B | tg64 | 688.90 | 696.83 ± 0.59 | 417.86 ± 0.56 | +66.8% |
| 0.8B | tg128 | 683.54 | 684.89 ± 0.76 | 423.02 ± 0.44 | +61.9% |

### Prefill GPU time

Each cell is milliseconds summed over all layers during one instrumented prompt. The hardware writes a timestamp at each QMD completion. A leading marker establishes the start time. In the profiling build the host tags operations belonging to the shared expert. The table measures embedding through the final layer residual. The throughput table includes the output head, argmax and host work as well. The two tables come from separate runs.

| Stage | 35B pp128 Wave 2 | 35B pp128 Wave 3 | 35B pp512 Wave 2 | 35B pp512 Wave 3 | 0.8B pp128 Wave 3 | 0.8B pp512 Wave 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense Q8 projections and activation packing | 12.196 | 9.124 | 35.143 | 20.993 | 5.108 | 8.699 |
| Grouped Q4_K Gate and Up, including SwiGLU | 15.889 | 12.844 | 28.568 | 21.512 | n/a | n/a |
| Grouped Q5_K Down | 8.095 | 6.482 | 16.078 | 12.257 | n/a | n/a |
| Router projection, selection and normalization | 2.684 | 2.633 | 3.125 | 3.077 | n/a | n/a |
| Expert bucketing | 0.829 | 0.838 | 2.693 | 2.641 | n/a | n/a |
| DeltaNet gates and recurrence | 4.321 | 3.833 | 18.126 | 15.407 | 1.316 | 4.953 |
| Conv4 and Q/K normalization | 0.428 | 0.439 | 1.385 | 1.380 | 0.211 | 0.633 |
| Full attention and KV | 0.878 | 0.404 | 5.612 | 3.147 | 0.189 | 0.993 |
| Shared expert | 4.879 | 2.977 | 5.746 | 5.612 | n/a | n/a |
| Expert scatter and residual | 0.492 | 0.508 | 1.968 | 1.953 | n/a | n/a |
| Embedding, other norms and elementwise work | 0.544 | 0.529 | 1.560 | 1.620 | 0.453 | 1.502 |
| **All forward stages** | **51.235** | **40.611** | **120.003** | **89.599** | **7.277** | **16.780** |

The 35B pp512 forward pass saved 30.404 ms, or 0.760 ms per layer. Signed-byte tensor cores and packed Q8 weights saved 14.150 ms in dense projections. Grouped Gate/Up and Down saved another 10.877 ms. The eight-column FP32 DeltaNet recurrence reduced the gate and recurrence stage by 2.719 ms. Full attention and KV saved 2.465 ms.

### Implementation

- At upload, the loader builds aligned planar weight and scale views of supported Q8 tensors. Prefill quantizes each activation block once and dispatches `IMMA.16832.S8.S8` 64x128, 64x64 or split-K tiles by shape. Small batches and incompatible formats retain their floating-point paths.
- The MoE router compacts occupied expert tiles. Short expert lists use a narrow HMMA schedule. Four warps project Gate and another four project Up in the same CTA. They share the gathered input, transpose the two outputs into shared memory and apply SwiGLU before the global store. Q5_K Down consumes the activation and applies its routing weight. The final scatter adds in top-k rank order.
- The 256-channel attention kernel processes 16 queries against 16 keys at a time, using HMMA for scores and weighted values, a causal mask and online softmax. Each CTA accumulates a 64-channel output panel. Partial RoPE is applied before caching. The FP16 vector path handles other offsets, tail geometry and short decode. Starting at position 1,024, eight CTAs per head partition a single query across 32 independent key stripes. A second kernel rescales the FP32 numerators by their maxima, combines their normalizers and applies the gate. A single-token invocation reuses the V projection arena for its partial sums. Crossing the threshold rebuilds the persistent graph once. An independent FP32 NumPy replay of the first full-attention layer gave relative L2 error of 0.0000783 at pp128 and 0.0000810 at pp512 across its output elements. No hardware stall-counter measurement was taken.
- The single-submit decode graph packs the RMS-normalized activation for DP4A projections. A fixed-width router streams each FP32 row and ranks all 256 experts with lower-ID tie breaking. One warp normalizes the winning scores during the Q4_K expert projection. Q8 shared Gate/Up and the Q6_K vocabulary head also use DP4A. Routed Q5_K Down retains the existing pipelined accumulation.
- Greedy generation selects its loop once per turn. Positive temperatures select a host sampler that applies a 64-token repetition penalty, temperature, top-k, top-p and a seeded draw. Greedy decode uses the device argmax and performs no per-token sampling work.

### Numerical and capacity checks

The 35B and 0.8B models each matched the first 16 greedy token IDs in thinking and no-think mode. In each case the FP16 run matched the pinned live CUDA adapter on the same input IDs. FP32 KV matched the same four reference sequences. Six additional independent launches of the 35B thinking prompt also matched all 16 IDs. The small no-think Moon prompt produces a full 16-token answer segment. Its shorter France answer reaches the end-of-turn token after eight visible tokens. The synthetic model suite covered four expert tensor format combinations with a maximum absolute logit error of 0.00000145.

Each value below compares all 248,320 final logits against CUDA. The formatted test repeats the prime-number question and ends with the assistant's reasoning prefix.

| Prompt length | 35B cosine | 0.8B cosine |
| ---: | ---: | ---: |
| 21 | 0.99908981 | 0.99855156 |
| 197 | 0.99843196 | 0.99831309 |
| 835 | 0.99848500 | 0.99807132 |

**Accuracy limit.** All six formatted cases passed 0.998. Two exploratory 35B inputs cut the same repetitive user message off mid-sentence. At exactly 128 and 512 IDs their cosines were **0.88517239** and **0.81512204**, with matching argmax IDs on both engines. The Wave 2 executable also fell below 0.998 on these prefixes (0.87908 and 0.87637). Running Wave 3 one token at a time gave 0.89423 and 0.89137. Replacing the last seven IDs with the complete chat terminator and assistant prefix, at the same total lengths, yielded 0.99809054 and 0.99851315. The cause of the raw-prefix discrepancy remains unresolved. To reproduce the failing assertions, append `--prefix 128 --prefix 512` to the 35B `test_logits.py` command below.

The three-turn chat replay gave `cobalt orchid` and positions 27, 53 and 86. `/clear` restored position zero and the initial response. Three independent prompts placed the phrase at the beginning, middle and end of 8,231 tokens. All three recovered it. Temperature 0.7, top-k 40, top-p 0.9 and seed 42 reproduced all 20 tokens. Seed 43 changed the output. The suite also checked top-k 1, unrestricted top-k, top-p 0, greedy decoding, repetition penalty and invalid arguments.

At 65,536 positions the ten full-attention layers reserve 1,280 MiB of FP16 keys and values (640 MiB at 32K). The FP32 DeltaNet and convolution state add 62.8125 MiB. The 64K allocation occupied **23,970 of 24,576 MiB** on GPU 1. A separate full-window pass consumed all 65,536 supplied token IDs and returned 248,320 finite logits with argmax 10033. It took 49.43 s including model load and output.

At position 8,192, splitting the FP16 decode query across the cache reduced the combined attention time by **7.13x**. All forward layers together improved by **2.65x**. The table gives three independent instrumented runs in milliseconds. The FP16 attention row includes the stripe merge, and the full forward row excludes the output head.

| Stage for one new token | FP16 KV, split query | FP32 KV, four warps per head |
| --- | ---: | ---: |
| Ten full-attention layers, including the FP16 merge | 1.465 ± 0.001 | 10.443 ± 0.094 |
| All 40 forward layers | 5.418 ± 0.003 | 14.364 ± 0.109 |

At 1,025 visible positions the first full-attention layer's relative L2 error against a NumPy float64 replay of the captured Q, FP16 K/V and gate was 1.35e-7. At 8,193 positions the split and original FP16 decoders chose the same next ID, 3559, with full-vocabulary cosine 0.999300. The dynamic and persistent split graphs produced identical logit vectors on this input.

### Build and SASS validation

The clean release is a 417,872-byte static x86-64 ELF. `ldd` reported `not a dynamic executable`. `readelf -lW` showed a read/write GNU stack and no interpreter. NASM and GNU ld built the engine. The verification step disassembled all 302,624 bytes of the SM86 image with `nvdisasm -b SM86`.

The independent toolchain at commit `607b2e5` audited 93 kernels and 18,914 instruction slots. It found **0 errors**, **0 illegal stall/yield combinations**, and **0 unwaited XU/SFU write-barrier reuses**. This clears all 61 sites reported in the original Q4_K, scatter and attention kernels. The broader verifier also emitted 476 advisory warnings, including 272 untracked results, 202 register scoreboard warnings and two tensor latency warnings. The 360 register-bank notes are informational.

| Release file | SHA-256 |
| --- | --- |
| `build/qwen35` | `d44b7d44ea5983f6f3a242eecd873aa5a257fcbcf5d1885a32457a64ec7364ea` |
| `build/sm86.bin` | `86b2de022915149dad9305e31b6844caed643d8824a70e51e120da5f27062431` |

### Reproduction

Run from this directory on Linux with the two model paths in `M35` and `M08`, and the pinned llama.cpp source directory in `LLAMA`. The rig's corresponding binary directory is `$LLAMA/build/bin`. Only the reference adapter uses the C++ toolchain and llama.cpp libraries.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
make clean && make verify
ldd build/qwen35
readelf -lW build/qwen35
# SASS_TOOLCHAIN points to 13-sass-toolchain at commit 607b2e5.
python3 "$SASS_TOOLCHAIN/sass.py" verify --arch SM86 --nvdisasm /usr/bin/nvdisasm build/kernels.o
for model in "$M35" "$M08"; do
  for run in 1 2 3; do build/qwen35 --gpu 1 -m "$model" --bench; done
  "$LLAMA/build/bin/llama-bench" -m "$model" -ngl 99 -p 128,512 -n 64,128 -r 3
done
make BUILD=build/profile ASMFLAGS=-DPROFILE_QMD
build/profile/qwen35 --gpu 1 -m "$M35" --bench 2>build/profile/35b.trace
python3 tests/profile_prefill.py build/profile/qwen35 build/profile/35b.trace --stages
c++ -std=c++17 -O2 -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  tests/reference_logits.cpp -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" \
  -lllama -lggml -lggml-base -o build/reference
python3 tests/test_model.py build/qwen35 --gpu 1
python3 tests/test_parity.py build/qwen35 "$M35" --gpu 1 --kv-fp16 --dense "$M08" --reference build/reference
python3 tests/test_parity.py build/qwen35 "$M35" --gpu 1 --dense "$M08"
for model in "$M35" "$M08"; do
  python3 tests/test_logits.py build/qwen35 build/reference "$model" --gpu 1
done
python3 tests/test_chat.py build/qwen35 "$M35" --gpu 1 --kv-fp16 --long-tokens 8192
python3 tests/test_sampling.py build/qwen35 "$M35" --gpu 1
```

For the 8K decode timing, the input contained 8,193 IDs. The first 8,192 filled 16 complete chunks, and the last token ran as a single-query forward pass. To reproduce the geometry with the same text, run the following from the same environment. The final chunk in each trace gives the single-token stage times.

```sh
make BUILD=build/profile-single ASMFLAGS="-DPROFILE_QMD -DPROFILE_SINGLE"
python3 - "$M35" <<'PY'
import array
import pathlib
import subprocess
import sys
question = " List the prime numbers below twenty and explain your method."
encoded = subprocess.check_output(["build/qwen35", "-m", sys.argv[1], "--tokenize", "-p", question * 75])
ids = array.array("I", map(int, encoded.split()))
pathlib.Path("build/long.u32").write_bytes((ids * 10)[:8193].tobytes())
PY
for precision in fp16 fp32; do
  build/profile-single/qwen35 --gpu 1 -m "$M35" --kv-"$precision" --max-seq 8200 \
    --input-ids build/long.u32 --dump-logits >/dev/null 2>"build/$precision.trace"
  python3 tests/profile_prefill.py build/profile-single/qwen35 "build/$precision.trace"
done
```

The rig's dedicated directory retains the raw CUDA benchmark in `runs/reference.log`, the Wave 2 profile in `runs/baseline-stages.log` and the release logs and GPU timestamps in `runs/release/`.

---

<details>
<summary>Archived Wave 1 and Wave 2 report</summary>

## Models and Reference

The reference build on the rig is `/mnt/nvme/engines/llama-cpp/llama.cpp-inkling2-b12590-mix-d0b2b99`. Graph and math verification used `src/models/qwen35moe.cpp`, `src/models/qwen35.cpp`, `src/models/models.h`, and `ggml/src/ggml-cuda/gated_delta_net.cu`.

Both GGUF models live in `/mnt/ssd2/models/asm-llm-bench/qwen35/`:

| File | Hugging Face repository | Download revision |
| --- | --- | --- |
| Qwen3.5-35B-A3B-Q4_K_M.gguf | unsloth/Qwen3.5-35B-A3B-GGUF | bc014a17be43adabd7066b7a86075ff935c6a4e2 |
| Qwen3.5-0.8B-Q8_0.gguf | unsloth/Qwen3.5-0.8B-GGUF | 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0 |

The 35B file (`20.49 GiB`, `34.66B` parameters) contains 733 tensors: 301 `F32`, 311 `Q8_0`, 80 `Q4_K`, 40 `Q5_K`, and 1 `Q6_K`. Its embedding width is `2048`, expert count is `256` with `8` active routed experts plus `1` shared expert, FFN width is `512`, and layer schedule is `30` Gated DeltaNet + `10` Full Gated Attention layers. The 0.8B file (`763.78 MiB`, `752.39M` parameters) contains 320 tensors (`18` Gated DeltaNet + `6` Full Gated Attention layers). Both models use `64` rotary channels in a `256`-element attention head.

All Wave 2 verification and benchmarks ran on dedicated physical GPU 1 (`PCI 0000:41:00.0`, RTX 3090 24 GiB). Live `strace` confirmed `build/qwen35 --gpu 1` opened `/dev/nvidia2` exclusively. Reference CUDA runs used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`.

## Same-Device Throughput (Wave 1 vs Wave 2 vs `llama.cpp` CUDA)

All measurements use three runs on the exact same RTX 3090 (`PCI 0000:41:00.0`), excluding model loading. Native `qwen35 --bench` includes on-device greedy argmax once per prompt for prefill and once per token for generation. Reference command: `llama-bench -ngl 99 -p 128,512 -n 64,128 -r 3`.

### Qwen3.5-35B-A3B-Q4_K_M (34.66B MoE + Gated DeltaNet)

| Workload | Wave 1 NASM/SM86 (tok/s) | `llama.cpp` CUDA (tok/s, 3 runs) | Wave 2 NASM/SM86 (tok/s, 3 runs) | Speedup vs Wave 1 | Ratio vs CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 44.66 ± 0.22 | 2,922.88 ± 112.62 | **2,436.09 ± 9.23** | **54.5x** | 0.83x |
| `pp512` | 43.82 ± 0.08 | 5,091.18 ± 30.74 | **4,150.91 ± 22.89** | **94.7x** | 0.82x |
| `tg64` | 23.49 ± 0.01 | 152.74 ± 0.19 | **210.86 ± 0.26** | **8.98x** | **1.38x (+38%)** |
| `tg128` | 22.72 ± 0.01 | 154.09 ± 0.30 | **205.99 ± 0.71** | **9.07x** | **1.34x (+34%)** |

### Qwen3.5-0.8B-Q8_0 (752.39M Dense + Gated DeltaNet)

| Workload | Wave 1 NASM/SM86 (tok/s) | `llama.cpp` CUDA (tok/s, 3 runs) | Wave 2 NASM/SM86 (tok/s, 3 runs) | Speedup vs Wave 1 | Ratio vs CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 311 | 12,588.13 ± 1,928.59 | **13,877.35 ± 71.96** | **44.6x** | **1.10x (+10%)** |
| `pp512` | 308 | 26,257.45 ± 689.43 | **21,756.86 ± 138.86** | **70.6x** | 0.83x |
| `tg64` | 81 | 415.53 ± 1.28 | **688.90 ± 15.38** | **8.5x** | **1.66x (+66%)** |
| `tg128` | 80 | 421.62 ± 0.10 | **683.54 ± 0.47** | **8.5x** | **1.62x (+62%)** |

## Wave 2 Architecture and Key Optimizations

### 1. Single-Token Decode (`23.5 -> 210.9 tok/s` on 35B, `81 -> 689 tok/s` on 0.8B)

- **Persistent Single-Submit Decode Graph (`host_device.asm`, `host_graph.asm`):** Pre-bakes all `515` chained QMDs on 35B (`215` on 0.8B) into BAR-mapped VRAM (`dec_pool`) once at initialization. Each decode step writes `token_id` and `start_pos` into mapped control state, streams 256 bytes of RoPE angles to WC VRAM, and rings BAR0 once with `INV_GLOBAL_DATA + INV_SKED` (`0` host syncs per layer).
- **Zero-`I2FP` Magic-Float Dequantization (`kernels_decode.asm`):** Replaces SM86 quarter-rate `I2FP` instructions across `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` with `LOP3.LUT` exponent insertion and `FADD` bias subtraction.
- **High-Occupancy 128-Thread Pipelined GEMV & Projection Fusion:**
  - `k_gemv_q8_1w` / `k_gemv_q8_4w`: 2-stage software-pipelined `Q8_0` GEMV fusing all 4 DeltaNet input projections (`QKV + Z + Alpha + Beta`) into 1 QMD and all 3 Full Attention projections (`Q + K + V`) into 1 QMD, achieving `~783 GB/s` aggregate across 120 QMDs.
  - `k_gemv_q6k_1w`: 2-stage pipelined `Q6_K` LM head (`248,320 x 2048` = `416.6 MB`) completing in `468.0 us` (`890.2 GB/s`, 95% of RTX 3090 peak memory bandwidth).
  - `k_gemv_q8_swiglu_1w/4w`: Fused shared-expert `Gate + Up + SwiGLU` reading `sx_norm` once.
- **Parallel Multi-Expert MoE Dispatch:** Single-QMD `k_moe_router_topk_256` top-8 selection + softmax normalization (`5.1 us`), single-QMD `k_moe_gate_up_swiglu_q4k` (`grid_y = 8`, `16.2 us/layer`, `583 GB/s`), and single-QMD `k_moe_down_q5k_accum` (`11.6 us/layer`, `497 GB/s`, direct weighted accumulation into residual `sx`).
- **Fused DeltaNet and Attention Decode Kernels:** `k_delta128_fast` (4 warps/CTA, 128-bit `LDG.E.128`/`STG.E.128`, exact Kahan softplus, `4.5 us/layer`, `889 GB/s`), `k_conv4_l2_fused` (`2.7 us/layer`), `k_qk_norm_rope_kv` (`4.6 us/layer`), `k_attn_gate_256` 4-warp FlashDecoding + sigmoid gate (`5.4 us/layer`), and 2-stage `k_argmax_fast_p1/p2` (`6.1 us`).

### 2. Batched Tensor Core Prefill (`43.8 -> 4,151 tok/s` on 35B, `308 -> 21,757 tok/s` on 0.8B)

- **Compact `CHUNK = 512` Activation Arena (`host_graph.asm`):** Allocates exact per-buffer token-major slots for `512`-token chunks while holding total 35B VRAM with 32K hybrid state to `22.00 GiB` (0.4 GiB less than Wave 1's `22.4 GiB`).
- **4-Step 8B-Aligned `Q8_0` Tensor Core GEMM (`k_gemm_q8_0_hmma_sm86`):** `64x64x32` `HMMA.16816.F32.F16` tiles, 16 KiB 2-stage XOR-swizzled double-buffered SMEM (`smem_cfg = 17`, `64 KiB` SMEM/SM, `4` CTAs/SM), and a 4-step unrolled loop (`K % 128 == 0`, `W_va % 8 == 0`) using 8-byte aligned `LDG.E.64` + 1-cycle `SHFL.BFLY` scale sharing (cutting weight loads from `10` predicated scalar/U16 `LDG`s to `3.0` `LDG`s per 32 K-cols with zero `PRMT` repack on odd steps).
- **Parallel 64-CTA `VOTE.ANY` + `POPC` Expert Bucketing (`k_moe_bucket_p1_cnt`, `k_moe_bucket_p2_scan`, `k_moe_bucket_p3_scatter`):** Atomic-free deterministic 3-stage bucketing with 1 warp per expert across 64 CTAs, warp-uniform skip when ballot mask is zero, exact 1-instruction `IMAD.WIDE` magic division for `slot // topk`, and Kogge-Stone exclusive prefix scan (`2.73 ms` total across 40 layers at `pp512`, down from `9.08 ms`).
- **Grouped MoE `Q4_K` & `Q5_K` Tensor Core GEMMs (`k_moe_grouped_q4k_hmma`, `k_moe_grouped_q5k_hmma`, `k_moe_scatter_add`):** Zero-`I2FP` FP16x2 2-stage pipelined HMMA kernels with parallel `grid_z = ceil(B/64)` token tiles, fused `silu(sgate)` in Up mode, zero-shift high-nibble `PRMT` (`0x1404`/`0x3424`) for `Q5_K` Down with fused routing-weight multiply, and deterministic 128-bit rank-ordered `k_moe_scatter_add`.
- **Prefill DeltaNet, Conv4, Full Attention, and RoPE:**
  - `k_delta_gates_precompute` + `k_delta128_prefill`: Precomputes `g` and `beta_sig` once per layer (`1.8 us/layer`), eliminating `MUFU` instructions from the `T`-loop, and processes 4 `v_cols`/warp (`16`/CTA) with 4-way batched `SHFL.BFLY` and 128-bit `v`/`out` transfers (`22.16 ms -> 18.39 ms`).
  - `k_conv4_l2_fused` 2D chunking: Splits `T` into 16-token parallel chunks (`grid_y = ceil(T/16)`) with race-free `conv_state` ownership on chunk 0 (`8.54 ms -> 1.39 ms`, 6.1x faster).
  - `k_attn_gate_256_prefill`: 4-query-per-warp shared-KV FlashAttention with 4-way batched `SHFL.BFLY`, causal fast-path bypass, and 128-bit coalesced gate/output I/O (`10.66 ms -> 5.40 ms` on 35B; `3.60 ms -> 1.92 ms` on 0.8B).
  - Cached host `rope_host` streamed via non-temporal `movntdq` to BAR-mapped WC VRAM `rope_va`, eliminating uncached sysmem stores and speeding up `k_qk_norm_rope_kv` by `3.9x` (`1.09 ms -> 0.28 ms`).

## Hardware GPU Per-Stage Latency Profiles

Measured directly via hardware 4-word 64-bit GPU nanosecond timestamps on `RELEASE0` across every QMD on GPU 1 (`PCI 0000:41:00.0`).

### 35B Single-Token Decode (`515` QMDs, `4.604 ms` GPU = `217.2 tok/s`)

| Kernel | Calls | Total GPU Time | Share | Avg / Call |
| --- | ---: | ---: | ---: | ---: |
| `k_gemv_q8_1w` | 120 | 1.902 ms | 41.3% | 15.8 us |
| `k_moe_gate_up_swiglu_q4k` | 40 | 0.647 ms | 14.1% | 16.2 us |
| `k_gemv_q6k_1w` (LM head) | 1 | 0.468 ms | 10.2% | 468.0 us |
| `k_moe_down_q5k_accum` | 40 | 0.464 ms | 10.1% | 11.6 us |
| `k_gemv_f32_4w` (router) | 40 | 0.206 ms | 4.5% | 5.1 us |
| `k_moe_router_topk_256` | 40 | 0.206 ms | 4.5% | 5.1 us |
| `k_gemv_q8_swiglu_4w` (shared) | 40 | 0.188 ms | 4.1% | 4.7 us |
| `k_rmsnorm_256` | 81 | 0.147 ms | 3.2% | 1.8 us |
| `k_delta128_fast` | 30 | 0.135 ms | 2.9% | 4.5 us |
| `k_conv4_l2_fused` | 30 | 0.082 ms | 1.8% | 2.7 us |
| `k_attn_gate_256` | 10 | 0.054 ms | 1.2% | 5.4 us |
| `k_rmsnorm_swiglu_heads` | 30 | 0.052 ms | 1.1% | 1.7 us |
| `k_qk_norm_rope_kv` | 10 | 0.046 ms | 1.0% | 4.6 us |
| `k_argmax_fast_p1` + `p2` | 2 | 0.006 ms | 0.1% | 3.0 us |

### 35B Batched Prefill `pp512` (`971` QMDs, `121.67 ms` GPU = `4,208.0 tok/s`)

| Kernel | Calls | Total GPU Time | Share | Avg / Call |
| --- | ---: | ---: | ---: | ---: |
| `k_gemm_q8_0_hmma_sm86` | 250 | 39.51 ms | 32.5% | 158.1 us |
| `k_moe_grouped_q4k_hmma` | 80 | 28.95 ms | 23.8% | 361.8 us |
| `k_delta128_prefill` | 30 | 18.39 ms | 15.1% | 613.1 us |
| `k_moe_grouped_q5k_hmma` | 40 | 16.18 ms | 13.3% | 404.6 us |
| `k_attn_gate_256_prefill` | 10 | 5.40 ms | 4.4% | 540.0 us |
| `k_gemm_f32_hmma_sm86` | 40 | 2.38 ms | 2.0% | 59.6 us |
| `k_moe_scatter_add` | 40 | 2.02 ms | 1.7% | 50.5 us |
| `k_gemv_q8_1w` (`alpha`/`beta`) | 60 | 1.87 ms | 1.5% | 31.2 us |
| `k_moe_bucket_p3_scatter` | 40 | 1.55 ms | 1.3% | 38.8 us |
| `k_conv4_l2_fused` | 30 | 1.39 ms | 1.1% | 46.4 us |
| `k_moe_bucket_p1_cnt` | 40 | 1.10 ms | 0.9% | 27.4 us |
| `k_rmsnorm_swiglu_heads` | 30 | 0.92 ms | 0.8% | 30.7 us |
| `k_rmsnorm_256` | 80 | 0.57 ms | 0.5% | 7.1 us |
| `k_moe_router_topk_256` | 40 | 0.52 ms | 0.4% | 13.1 us |
| Other (`swiglu`, `qk_rope`, `f32_4w`, `p2_scan`, `delta_gates`) | 150 | 0.91 ms | 0.7% | 6.1 us |

## Correctness, Parity, Logit Cosine, and Persistent State Verification

### Greedy Token Parity (`tests/test_parity.py`)

Exact 16/16 greedy token parity with pinned `llama.cpp` CUDA on all three reference prompts:

- `Qwen3.5-35B-A3B-Q4_K_M.gguf` (thinking): matched `16/16` input IDs and `16/16` output IDs (`Thinking Process:\n\n1.  **Identify the core question:** The user`).
- `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`--no-think`): matched `18/18` input IDs and `16/16` output IDs (`The capital of France is **Paris**.`).
- `Qwen3.5-0.8B-Q8_0.gguf` (thinking): matched `16/16` input IDs and `16/16` output IDs.

### Full-Vocabulary FP32 Logit Cosine Similarity (`248,320` logits)

Compared Wave 2 (`--prefill-chunk 512`) against pinned `llama.cpp` CUDA, single-token Wave 2 decode (`--prefill-chunk 1`), and Wave 1 baseline across short (`21` tokens), medium (`172` tokens), and multi-chunk (`718` tokens) prompts:

| Model | Prompt (tokens) | Wave 2 vs `llama.cpp` CUDA | Wave 2 chunk-512 vs chunk-1 | Top-1 Argmax Match |
| --- | --- | ---: | ---: | --- |
| 0.8B Q8_0 | `chat_21` (21) | `0.998819` | `0.999999` | `90700 == 90700` (exact) |
| 0.8B Q8_0 | `raw_172` (172) | `0.999918` | `1.000000` (`0.9999997`) | `3299 == 3299` (exact) |
| 0.8B Q8_0 | `raw_718` (718) | `0.999924` | `1.000000` (`0.9999997`) | `9341 == 9341` (exact) |
| 35B Q4_K_M | `chat_21` (21) | `0.999509` | `1.000000` (`0.9999995`) | `90700 == 90700` (exact) |
| 35B Q4_K_M | `raw_172` (172) | `0.998584` | `0.999525` | `3299 == 3299` (exact) |
| 35B Q4_K_M | `raw_718` (718) | `0.999001` | `0.999271` | `9341 == 9341` (exact) |

Wave 2 vs Wave 1 baseline on `chat_21`: `0.9999985` on 0.8B and `0.9999995` on 35B.

### Synthetic Multi-Format Tests (`tests/test_model.py`)

All four quantization mixtures and GGUF/BPE/raw-control checks passed on GPU 1:

| Expert gate, up, down types | Maximum absolute logit error vs CPU |
| --- | ---: |
| `Q4_K, Q4_K, Q5_K` | `3.35e-7` |
| `Q6_K, Q8_0, Q6_K` | `1.45e-6` |
| `F32, F32, F16` | `6.27e-7` |
| `F16, F16, Q8_0` | `4.60e-7` |

### Persistent 32K Hybrid State and Peak VRAM (`tests/test_chat.py`)

- Three-turn `"cobalt orchid"` recall and replay matched all 4 output tokens at positions `[27, 53, 86, 0]`, with `/clear` properly resetting recurrent and KV state.
- Long-context prefill processed `4,137` tokens with `--max-seq 32768` and recalled `"cobalt orchid"`. Entire test (two 35B loads, multi-turn chat, replay, and 4,137-token recall) completed in `18.20 s`.
- Sampled peak VRAM on GPU 1 during the 4,137-token 32K run: **`22,524 MiB` (`22.00 GiB`)**, well under the `23.5 GiB` ceiling.

## Build and Binary Verification

- Static ELF `build/qwen35`: `304,176` bytes (`SHA-256: f18279273d63bf6020d9dcf2c5b6f4b732c14df7e8fa1ebb338fa470173f9bd0`).
- SM86 machine code image `build/sm86.bin`: `211,792` bytes (`13,237` SASS instructions, `SHA-256: 0831f5c5191a9162428394db6e1377150339c003d890a0905b785163e686c655`).
- `ldd build/qwen35`: `not a dynamic executable`; `readelf -l` confirms no `INTERP` segment.
- `/usr/local/cuda/bin/nvdisasm -b SM86 build/sm86.bin`: `0` errors.
- Static SM86 control-word scan: `0` illegal `stall >= 12 & yield == 1` instruction slots across all `13,237` instructions.

## Reproduction Commands

```sh
make clean && make verify DISASM=/usr/local/cuda/bin/nvdisasm
python3 tests/test_model.py build/qwen35 --gpu 1
python3 tests/test_parity.py build/qwen35 "$M35" --gpu 1 --dense "$M08"
python3 tests/test_chat.py build/qwen35 "$M35" --gpu 1 --long-tokens 4096
build/qwen35 --gpu 1 -m "$M35" --bench
build/qwen35 --gpu 1 -m "$M08" --bench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
"$LLAMA_BIN/llama-bench" -m "$M35" -ngl 99 -p 128,512 -n 64,128 -r 3
"$LLAMA_BIN/llama-bench" -m "$M08" -ngl 99 -p 128,512 -n 64,128 -r 3
```

</details>
