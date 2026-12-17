# RTX 3090 verification

Measurements were collected on 1 December 2026 on GPU 2, PCI `0000:81:00.0`. The native process opened `/dev/nvidia1`. The CUDA reference ran with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2` and `-ngl 99`. Native runs used FP16 KV. The final GPU check showed 4 MiB, 0% utilization and an empty compute process list. The reference benchmark reported FP16 K and V, batch 2,048, microbatch 512 and build `fc35562ba` (10635).

## Throughput

Each cell gives **native / llama.cpp CUDA** in tokens per second, using the median of three runs. PP is prompt evaluation. TG is generation at short context. Native PP uses a deterministic sequence of token IDs and omits the output projection. Native TG runs exactly the indicated number of decode forwards after one prompt token. The timed sections exclude weight loading. The reference uses `llama-bench -ngl 99 -p 128,512 -n 64,128 -r 3 -o json`. The individual samples are in [evidence.json](evidence.json).

| Checkpoint | PP128 | PP512 | TG64 | TG128 |
| --- | ---: | ---: | ---: | ---: |
| Llama-3.2-3B Q8_0 | 9,598.9 / 7,531.2 | 12,383.7 / 10,377.7 | 215.4 / 190.7 | 213.8 / 190.9 |
| MiniCPM5-2B Q4_K_M | 7,182.5 / 7,051.8 | 9,850.0 / 11,834.7 | 324.9 / 285.6 | 320.3 / 283.6 |
| MiniCPM5-2B Q8_0 | 7,637.4 / 7,686.7 | 15,560.2 / 12,293.6 | 267.3 / 224.3 | 264.5 / 223.4 |
| Qwen2.5-7B Q4_K_M | 3,481.4 / 4,349.2 | 3,394.3 / 5,228.6 | 151.1 / 141.4 | 147.2 / 141.3 |
| Qwen3-0.6B Q8_0 | 24,112.1 / 16,369.5 | 41,692.9 / 31,345.8 | 775.6 / 531.6 | 756.3 / 531.2 |
| Qwen3-14B Q4_K_M | 1,770.4 / 2,291.2 | 1,811.0 / 2,781.9 | 75.8 / 76.2 | 74.0 / 76.5 |
| Qwen3-30B-A3B Q4_K_M | 3,115.3 / 1,802.2 | 4,575.3 / 4,057.1 | 210.5 / 198.2 | 209.3 / 199.2 |
| Qwen3-32B Q4_K_M | 747.4 / 1,058.4 | 770.2 / 1,200.2 | 32.2 / 34.3 | 32.0 / 34.0 |
| Qwen3-4B Q8_0 | 6,934.1 / 5,987.2 | 9,844.7 / 8,527.5 | 168.6 / 149.1 | 167.8 / 149.0 |
| Qwen3-8B Q8_0 | 4,424.6 / 3,825.1 | 5,027.2 / 4,925.0 | 98.4 / 91.7 | 96.2 / 91.7 |

On Qwen3-30B-A3B, grouped expert prefill raised native PP512 from 467.1 to 4,575.3 tok/s. Final PP512 was 12.8% above the CUDA median. Native TG128 was 5.1% above CUDA.

## Tokenization and greedy generation

The tokenizer cases cover English, Cyrillic, accented text, CJK, emoji, source code, mixed digit scripts, contractions, spaces and newlines. Each checkpoint also has two independently rendered template cases, covering thinking enabled and disabled, plus padded user text. The oracle is `llama-tokenize` applied to the original strings and the GGUF Jinja renderer output.

All 70 token sequences matched across 10 checkpoints.

The table reports common leading token counts. Each cell gives **batched / serial** prefill against the same greedy `llama-cli` answer. The comparison records the emitted bytes and tokenizes the reference text without adding BOS. A full match can be shorter than 32 when the reference stops early. Each prompt used a 32-token generation limit.

| Checkpoint | Count prompt | Copy prompt |
| --- | ---: | ---: |
| Llama-3.2-3B Q8_0 | 32 / 32 (of 32) | 30 / 30 (of 30) |
| MiniCPM5-2B Q4_K_M | 32 / 0 (of 32) | 30 / 30 (of 30) |
| MiniCPM5-2B Q8_0 | 18 / 23 (of 23) | 30 / 30 (of 30) |
| Qwen2.5-7B Q4_K_M | 32 / 32 (of 32) | 30 / 30 (of 30) |
| Qwen3-0.6B Q8_0 | 32 / 32 (of 32) | 32 / 32 (of 32) |
| Qwen3-14B Q4_K_M | n/a | 32 / 32 (of 32) |
| Qwen3-30B-A3B Q4_K_M | 32 / 0 (of 32) | 32 / 32 (of 32) |
| Qwen3-32B Q4_K_M | n/a | 32 / 32 (of 32) |
| Qwen3-4B Q8_0 | n/a | 32 / 32 (of 32) |
| Qwen3-8B Q8_0 | n/a | 32 / 32 (of 32) |

Prompts used in the comparison

- Count from one to twenty.
- Repeat this sentence exactly three times, with one sentence per line: The quick brown fox jumps over the lazy dog.

Every checkpoint matched the entire copy response in both modes. On the count prompt, MiniCPM5 Q8_0 matched all 23 reference tokens with serial prefill and diverged after 18 with batched prefill. MiniCPM5 Q4_K_M and Qwen3-30B-A3B matched all 32 with batched prefill and chose a different first token with serial prefill. Full continuations and token IDs are in the evidence file.

## Persistent chat and sampling

The 8,192-position runs used the earlier indexed expert implementation. The 32,768-position runs used the final executable. The first user turn supplied the access code 7349 followed by 700 unrelated filler sentences in the 4.9K tests and 4,400 sentences in the longer MoE test. The second turn asked for the code. The table shows the position reported by `/stats` after each turn and after `/clear`.

| Model | Allocated positions | After first turn | After recall | After clear | Recalled 7349 |
| --- | ---: | ---: | ---: | ---: | --- |
| Llama-3.2-3B Q8_0 | 8,192 | 4,957 | 4,982 | 0 | yes |
| Qwen2.5-7B Q4_K_M | 8,192 | 4,953 | 4,980 | 0 | yes |
| Qwen3-30B-A3B Q4_K_M | 8,192 | 4,936 | 4,967 | 0 | yes |
| Llama-3.2-3B Q8_0 | 32,768 | 4,957 | 4,982 | 0 | yes |
| Qwen2.5-7B Q4_K_M | 32,768 | 4,953 | 4,980 | 0 | yes |
| Qwen3-30B-A3B Q4_K_M | 32,768 | 4,936 | 4,967 | 0 | yes |
| Qwen3-30B-A3B Q4_K_M | 32,768 | 30,836 | 30,867 | 0 | yes |

On Qwen3-0.6B, zero temperature and top-k 1 produced identical IDs. Two 24-token runs with seed 0, temperature 1, top-k 30 and top-p 0.9 reproduced the same sample. Seed 1 produced different IDs.

## Executable and device code

The clean NASM 2.15.05 and GNU ld 2.38 build produced a 315,960-byte executable. Its SHA-256 is `86efd88fa79400efbfcb22f1abec94ea35346515c6316eb8d5a23a3fa853d481`. GNU `ldd` reported `not a dynamic executable`. The ELF has no interpreter or dynamic dependencies and its GNU stack segment is RW.

`nvdisasm -b SM86` version 11.5.119 decoded all 67 kernels and 16,256 instruction slots with zero errors. The static control-field audit found zero illegal long-stall/yield combinations and zero outstanding XU write-barrier reuses. The audit also verified that the linked executable contains the same bytes as the audited objects.
