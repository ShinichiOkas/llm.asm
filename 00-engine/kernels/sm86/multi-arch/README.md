# Multi-architecture inference on Ampere

`build/multi-arch` is a static Linux x86-64 inference executable for the RTX 3090. It reads GGUF weights and byte-level BPE vocabulary directly, opens the selected NVIDIA device, uploads the weights, and submits prebuilt chains of compute descriptors to the Ampere command queue. Model loading, tokenization, chat, sampling and GPU submission run in NASM. The device programs are hand-encoded SM86 instructions. The build needs NASM and GNU binutils. The audit also uses Python 3 and NVIDIA's `nvdisasm`.

## Build and run

Run these commands on Linux from this directory in the repository. Set `MODEL` to the GGUF path. Keep the adjacent `07-gpu-sass`, `08-qwen35-moe` and `shared` source directories available at build time.

```sh
make clean && make
make audit
build/multi-arch --gpu 2 -m "$MODEL" -p 'Count from one to twenty.' -n 32
build/multi-arch --gpu 2 -m "$MODEL" --max-seq 32768 --chat -n 128
```

`--gpu` uses PCI bus order. On the measurement rig, index 2 is `0000:81:00.0` and opens `/dev/nvidia1`. The executable also opens the NVIDIA control and UVM devices. A compatible installed NVIDIA kernel driver is required.

| GGUF architecture | Checkpoint features |
| --- | --- |
| `llama` | Llama 3.2 and MiniCPM5. The loader restores Q/K row order for split-half RoPE and reads optional per-frequency `rope_freqs.weight` factors. Both checkpoints omit Q/K RMSNorm. The vocabulary distinguishes Llama 3 headers from the MiniCPM ChatML vocabulary. |
| `qwen2` | Qwen2.5. Both attention paths add the checkpoint's Q/K/V projection biases before RoPE and KV storage. The default system message and turn delimiters follow its ChatML template. |
| `qwen3` | Dense Qwen3. Query and key heads use the checkpoint's RMSNorm vectors before RoPE. Layer count, GQA shape, FFN width, vocabulary and weight tying come from the GGUF. |
| `qwen3moe` | Classic Qwen3-30B-A3B. All 48 layers use grouped-query attention and a sparse FFN. Each token routes to 8 of 128 experts. The router keeps FP32 weights, normalizes the selected weights, applies the optional expert scale and reduces the eight projected outputs in rank order. |

Decode launches the active experts in parallel along the second grid dimension. Batches of up to 32 tokens use the indexed expert kernels. Larger batches build a stable table of token/rank pairs for each expert. Grouped 64 by 64 Tensor Core tiles gather the routed rows for Q4_K gate and up projections, fuse SwiGLU, and perform the Q4_K or Q6_K down projection with its routing weight. Dense projections use HMMA or IMMA according to the weight format.

Matrix support covers Q8_0, Q4_K and Q6_K for the tested dense projections. The classic MoE accepts Q4_K gate/up and Q4_K or Q6_K down tensors. Embeddings, output weights, projection shapes and supported tensor extents are validated during loading. Q4_K_M is a checkpoint-level mix of tensor types. KV storage defaults to FP16 with capacity for 4,096 positions. The context limit controls the allocation at startup. For the 48-layer MoE each position consumes 96 KiB for keys and values, or 3 GiB at 32,768 positions.

## Chat and sampling

`--chat` reads one user turn per line. Subsequent turns append to the existing GPU cache. `/stats` prints cache occupancy and the last prompt and generation rates. `/clear` resets the logical position for a new conversation. `/quit` exits. When the context fills, start a new conversation with `/clear`.

Greedy generation is the default. Use `--temp 0.7 --top-k 40 --top-p 0.95 --seed 42` for reproducible sampling. A zero top-k retains the whole vocabulary. With a positive temperature the host reads the logits, selects the top-k candidates, truncates the normalized cumulative probability and draws with SplitMix64. A zero temperature keeps selection on the GPU.

`--raw` encodes a document without chat formatting. `--think` selects the checkpoint's thinking-enabled generation prefix where available. `--tokens` writes prompt and generated IDs to stderr. `--tokenize-only` returns after encoding the prompt and runs without opening the GPU. The engine implements the text-only user/assistant templates used in these tests. Tool calling and arbitrary Jinja execution are outside this interface.

## Reproduce the measurements

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
MODEL=/mnt/ssd2/models/asm-llm-bench/multi-arch/Qwen3-30B-A3B-Q4_K_M.gguf
ref=/mnt/nvme/engines/llama-cpp/llama.cpp/build/bin
python3 verify.py tokenizer "$MODEL" --llama-bin "$ref"
python3 verify.py generation "$MODEL" --llama-bin "$ref"
python3 verify.py recall "$MODEL" --context 32768 --llama-bin "$ref"
python3 verify.py recall "$MODEL" --context 32768 --filler-sentences 4400 --llama-bin "$ref"
python3 verify.py sampling "$MODEL" --llama-bin "$ref"
python3 verify.py native-bench "$MODEL" --llama-bin "$ref"
python3 verify.py cuda-bench "$MODEL" --llama-bin "$ref"
```

The verification program writes JSON lines to stdout. Its tokenizer check renders the GGUF chat template with Jinja2 and compares IDs with `llama-tokenize`. Throughput tests time prompt evaluation and token generation independently. See [BENCHMARKS.md](BENCHMARKS.md) for results and differences in the generated text.
