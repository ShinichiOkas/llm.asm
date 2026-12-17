# Wave 3 GPU verification

Engine revision `97b99449601555b91e99fa3aa78bd336a18f40af`, tested December 1, 2026. All native and CUDA comparisons use one RTX 3090 at PCI `0000:c5:00.0`, physical GPU 3 and NVIDIA minor 0. The two guest boots use KVM, OVMF and standard VGA.

**223 of 235 checks passed.** The four Wave 2 fixes held on their regression checks. All four binaries had an RW stack, the 07 kernels had zero static XU write-barrier reuses, 08 used GPU 3 directly, and 09 handled the VRAM probe and overlong input correctly. The remaining failures comprise one 08 static audit with 60 reuse sites, nine exact greedy-output differences, and two delimiter-policy comparisons. Both supplied ISOs rebooted with zero writes to their attached disks. [Complete QA records](results_v3.jsonl)

All 75 format-rejection cases passed. All 26 raw tokenizer cases matched the reference. In wrapped user text, 07 treats the embedded ChatML delimiter as special, matching the reference CLI. Phase 08 treats it as literal user content. Each engine therefore passes one of the two policy comparisons for this fixture.

## Static binaries and kernels

| Executable | ELF bytes | SASS bytes | 16-byte slots | Kernel entries | XU reuse sites |
|---|---:|---:|---:|---:|---:|
| 07 Qwen3 | 270,992 | 220,160 | 13,760 | 58 | 0 |
| 07 Q4_K/Q6_K kernel suite | 79,952 | 47,104 | 2,944 | 11 | 0 |
| 08 Qwen3.5 | 304,176 | 211,792 | 13,237 | 71 | **60** |
| 09 GPU OS | 288,336 | 220,160 | 13,760 | 58 | 0 |

All four rebuilds are static `ET_EXEC` executables with an explicit RW GNU stack, zero interpreter segments, zero needed libraries and zero dynamic symbols. Every extracted SASS payload appeared exactly once in the linked executable. All slots decoded with `nvdisasm -b SM86` without diagnostics. Every kernel entry was 256-byte aligned in the object and the executable. No slot encoded stall ≥12 with the yield bit set, or reserved read/write barrier index 6.

**Phase 08 fails the explicit XU write-barrier reuse check at 60 instruction addresses.** The base kernels occupy 97,024 bytes and the decode addition occupies 54,784 bytes. Both had zero findings. The 59,984-byte prefill addition contains all 60. The grouped Q4_K HMMA epilogue has six sites, including a run of four `MUFU.EX2` writers on barrier 3 starting at object offset `0x2c4e0`. Its four reciprocals repeat the pattern. The 256-wide gated attention prefill kernel has 54 sites on barriers 3 and 4 in the softmax and output-gate paths. The checker follows branches and loop backedges for explicit waits. These findings establish a scheduling pattern. The numerical tests below measure its surrounding program independently. [Prefill source](../../08-qwen35-moe/kernels_prefill.asm) · [Per-address evidence](results_v3.jsonl)

The register audit includes vector memory operands, 64-bit addresses and matrix fragments. The highest used registers and immediate shared-memory extents fit each recovered launch configuration. The audit evaluated the linked accumulator-transpose instructions for all 128 lanes in each of the Q8_0, F32, grouped Q4_K and grouped Q5_K HMMA kernels. Each kernel issued 4,096 aligned FP32 stores to 4,096 unique addresses spanning exactly its 16,384-byte shared allocation. The 08 executable contains 12 kernel symbols with no recovered launch configuration, including the superseded single-pass MoE bucket kernel. For the exercised split-half RoPE kernel, 128 lanes write FP32 at byte offsets `4*tid` and `512+4*tid`, occupying exactly 1,024 bytes at head dimension 256. The 256-expert scan uses two 1,024-byte regions within its 2,048-byte allocation. The four-warp attention merge uses up to 4,352 bytes of its 5,120-byte allocation. Other indexed shared-memory addresses are counted separately in the evidence. Static disassembly alone cannot establish their runtime range for arbitrary inputs.

## Independent UEFI boots

Each supplied ISO booted from a read-only AHCI optical drive, alongside a separately initialized writable 80 MiB GPT disk with a FAT32 ESP. The guest found `/mnt/model.gguf` on `/dev/sr0`, reported the exact source GGUF size, entered its diagnostic console, answered `/mem`, and rebooted on `/reboot`. QEMU exited 0 both times. The initial and final SHA-256 of the whole writable disk matched for each boot. At the guest shutdown event, QEMU's block counters for the writable disk recorded zero write operations, zero written bytes and zero unmap operations in both runs.

| Optical image | ISO bytes | GGUF bytes seen by guest | Writable disk SHA-256 before and after |
|---|---:|---:|---|
| Qwen3-0.6B GGUF | 773,816,320 | 639,446,688 | `7be068fb428f470dadfeb2f0d2e16de61ddfcaeb15a2570380b236b478b7a295` |
| Qwen3-4B GGUF | 4,414,775,296 | 4,280,404,704 | `a97b0545c73ca4602fe346149dd4e495c1f6c6b367e9dffc4f580eaeaf239f59` |

The 4B image exceeds 4 GiB. Its model fits in one ISO9660 extent, as confirmed by `xorriso -find / -name model.gguf -exec report_lba`. The project's builder selects ISO level 3. The ISO SHA-256 values were `fc54ed3845be6ded954d06cf306e6de392f65e1073f933f6c30718c5cc08c67c` (0.6B) and `ef73d44a55f18a8c4f7670f282c14e8c570dc183b376d0285f1d5ac9f8d72eff` (4B).

## Device isolation and context admission

The native guard exposes `/dev/nvidiactl`, `/dev/nvidia-uvm` and `/dev/nvidia0`. The PCI ordinal remains 3. Successful opens and denied attempts are both checked by `strace`. The shipped 08 executable opened minor 0 eight times and generated a token. The 09 ASMBIN run opened it five times, printed the physical PCI address and 24,576 MiB, and performed a 13-token prefill. The 07 run also generated using only minor 0. No other numbered node was attempted in these traces.

A 21-token ChatML prompt exercised capacities 20, 21 and 24. Phases 07 and 08 reported the limit at 20. Phase 09's live ASMBIN chat reported the limit and accepted `/quit`. Each engine generated exactly zero IDs at capacity 21 and exactly three at capacity 24. The separate simulation cases exercise the GGUF one-shot path with a prompt one token over the automatic capacity.

## Standalone 12 GiB budget

Each GGUF was loaded with `--sim-vram-mb 12288` and automatic FP16 KV sizing. Each session generated a reply, reported its nonzero position, cleared it to zero, ran both built-in benchmarks and reported zero again. A fresh one-shot process then rejected an independently tokenized prompt one token over its automatically selected limit with exit 1, before printing the output banner. Peak board memory was sampled every 100 ms on the physical 24 GiB 3090. These measurements exercise the software budget, with real hardware validation on a 12 GiB card still open.

| Model | Auto max_seq | Peak MiB | Live pp128 tok/s | Live tg64 tok/s | Rejected tokens |
|---|---:|---:|---:|---:|---:|
| 0.6B Q8_0 | 16,384 | 2,464 | 21,658 | 690 | 16,385 |
| 4B Q8_0 | 8,192 | 5,334 | 6,076 | 165 | 8,193 |
| 8B Q8_0 | 4,096 | 8,994 | 3,967 | 97 | 4,097 |
| 14B Q4_K_M | 2,048 | 9,043 | 1,556 | 75 | 2,049 |

## Greedy token differential

**57 of 66** native outputs matched all reference token IDs to EOS or the 32-token cap. Each pair used the same GGUF, greedy sampling and matched cache types. The reference CLI reported the expected wrapped prompt length and the native prompt IDs matched the independently tokenized ChatML in all 66 cases. Each Qwen3 row covers five prompts in each cache precision. Each Qwen3.5 row covers four prompts in each reasoning mode.

| Native model | First configuration | Exact | Second configuration | Exact |
|---|---|---:|---|---:|
| Qwen3-0.6B Q8_0 | FP16 KV | 4/5 | FP32 KV | 4/5 |
| Qwen3-4B Q8_0 | FP16 KV | 5/5 | FP32 KV | 5/5 |
| Qwen3-8B Q8_0 | FP16 KV | 4/5 | FP32 KV | 4/5 |
| Qwen3-14B Q4_K_M | FP16 KV | 4/5 | FP32 KV | 4/5 |
| Qwen3-32B Q4_K_M | FP16 KV | 5/5 | FP32 KV | 5/5 |
| Qwen3.5-0.8B Q8_0 | Reasoning off | 2/4 | Reasoning on | 4/4 |
| Qwen3.5-35B-A3B Q4_K_M | Reasoning off | 4/4 | Reasoning on | 3/4 |

| Model and prompt | First differing output position (1-based) | Native / reference ID | Single-token prefill control |
|---|---:|---|---|
| 0.6B, two paragraphs, both KV types | 4 | 387 / 2058 | Both matched all 32 |
| 8B, Russian, both KV types | 14 | 3070 / 137200 | Both matched all 32 |
| 14B, code, both KV types | 22 | 1477 / 1156 | FP16 matched all 32. FP32 first differed at 22 |
| 0.8B, factual, reasoning off | 27 | 14103 / 14995 | First differed at 27 |
| 0.8B, Russian, reasoning off | 12 | 159079 / 21441 | First differed at 12 |
| 35B-A3B, code, reasoning on | 4 | 728 / 264 | First differed at 4 |

The native Q4_K/Q6_K numerical suite passed 31/31 checks on MiniCPM5-2B and 31/31 on the Qwen3-VL-32B fixture. Both traces opened only minor 0. The real-tensor HMMA relative L2 errors were 0.000734 and 0.000328 on MiniCPM, and 0.000694 and 0.000338 on Qwen3-VL, in Q4_K and Q6_K order. [Per-case IDs and trace evidence](results_v3.jsonl)

## Logit agreement and persistent state

For each Qwen3.5 model, the factual, math, code and Russian prompts were tested in both reasoning modes. Native and reference received identical ChatML token IDs. Each cosine uses all 248,320 final-prompt FP32 logits, accumulated in FP64. The reference executable links against the pinned CUDA build and verifies layer offload and PCI identity. All 16 top-1 IDs matched. The cosine ranges were 0.998793 to 0.999782 on 0.8B and 0.997929 to 0.999760 on 35B-A3B. The runner's minimum cosine is 0.99. [Full vectors' comparison statistics](results_v3.jsonl)

All five persistent sessions recalled Lima, ibis and tin after three setup turns, answered the follow-up, cleared their state, and reproduced both answers and both cache positions from a fresh process. The final answer named Oslo. The Qwen3.5 run includes convolution, DeltaNet and attention state.

| Session | Positions after five turns | Position after clear | Two positions matching fresh replay |
|---|---|---:|---|
| 07 / 8B, FP16 KV | 26, 54, 80, 119, 148 | 0 | 43, 72 |
| 07 / 14B, FP16 KV | 26, 54, 80, 119, 147 | 0 | 54, 83 |
| 07 / 32B, FP16 KV | 26, 54, 80, 119, 147 | 0 | 65, 94 |
| 08 / 35B-A3B, hybrid | 23, 50, 75, 113, 141 | 0 | 62, 91 |
| 09 / 0.6B ASMBIN | 26, 54, 80, 123, 151 | 0 | 73, 102 |

## Long-context recall

Every placement returned exactly `7349`. Both tokenizers confirmed each full prompt length, and each native launch reserved 64 additional context slots. A placement is the number of tokens preceding the needle. The 35B-A3B runs used the shipped default 512-token prefill chunks for 16 consecutive chunks. The board-wide peak is the maximum observed in the three placements at 100 ms sampling intervals.

| Model | Prompt tokens | Beginning / middle / end placement | Peak VRAM MiB | Correct |
|---|---:|---|---:|---:|
| Qwen3-8B | 8,192 | 3 / 4,077 / 8,151 | 9,584 | 3/3 |
| Qwen3-8B | 16,384 | 3 / 8,172 / 16,348 | 10,740 | 3/3 |
| Qwen3-14B Q4_K_M | 8,192 | 3 / 4,077 / 8,151 | 10,018 | 3/3 |
| Qwen3-32B Q4_K_M | 4,096 | 3 / 2,026 / 4,056 | 20,078 | 3/3 |
| Qwen3.5-35B-A3B Q4_K_M | 8,192 | 3 / 4,077 / 8,151 | 21,604 | 3/3 |

## Seven-model benchmark method

Both backends use the same GGUF and physical board for each pair. The tables report tokens per second as the arithmetic mean ± sample standard deviation across five repetitions, excluding model loading. Prefill uses 128 and 512 input tokens. Decode uses 64 and 128 single-token steps. Each backend block begins at a reported 60 °C. Native and reference run first on alternating models. The sampler records temperature, SM clocks, power draw and the enforced power limit at 100 ms intervals. A concurrent-compute check discards a benchmark block if it sees an unrelated process on GPU 3. All 16 backend blocks, including the FP32 controls, started at 60 °C and kept the 300 W power limit. Board temperatures ranged from 58 to 72 °C during execution.

Qwen3 uses FP16 KV on both backends. Qwen3.5 has FP32 native KV. The supplied CUDA benchmark accepts FP16 KV and rejects the FP32 spelling at argument parsing. The main tables use the supplied binaries. A separate Qwen3.5 control adds the FP32 spelling to a private copy of the pinned benchmark parser. It links the same CUDA libraries and uses the original timing loops. Native 07 times a synthetic prefill with the final LM head enabled and an EOS-independent decode from a one-token seed. Each native 07 sample uses a fresh process. Native 08 warms up, resets its cache before each timed phase and includes greedy selection. Its synthetic tokens exercise expert routing. The CUDA baseline uses `llama-bench -ngl 99 -r 5 -p 128,512 -n 64,128` with the matched cache types, its built-in warmup and random token workloads. The measured decode paths differ in token selection and host synchronization. Ratios describe these executable benchmarks. [Five samples per cell and board telemetry](showcase_benchmarks.json)

### Prompt processing

| Model | Native pp128 | CUDA pp128 | Native/CUDA | Native pp512 | CUDA pp512 | Native/CUDA |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B-Q8_0 | 22,839.1 ± 718.3 | 13,894.3 ± 2,745.9 | 1.64x | 43,950.1 ± 1,456.8 | 28,083.0 ± 5,226.7 | 1.57x |
| Qwen3-4B-Q8_0 | 6,504.8 ± 280.9 | 5,900.6 ± 638.7 | 1.10x | 9,629.4 ± 214.9 | 8,184.7 ± 687.9 | 1.18x |
| Qwen3-8B-Q8_0 | 4,343.2 ± 24.8 | 3,835.4 ± 296.2 | 1.13x | 4,960.7 ± 58.1 | 4,821.8 ± 223.6 | 1.03x |
| Qwen3-14B-Q4_K_M | 1,740.9 ± 9.4 | 2,280.9 ± 68.9 | 0.76x | 1,803.4 ± 12.9 | 2,723.1 ± 72.8 | 0.66x |
| Qwen3-32B-Q4_K_M | 744.3 ± 4.0 | 1,044.2 ± 33.0 | 0.71x | 772.0 ± 5.3 | 1,199.7 ± 20.5 | 0.64x |
| Qwen3.5-0.8B-Q8_0 | 14,080.5 ± 21.9 | 13,223.8 ± 1,488.2 | 1.06x | 22,027.3 ± 136.8 | 26,980.8 ± 893.6 | 0.82x |
| Qwen3.5-35B-A3B-Q4_K_M | 2,467.5 ± 3.6 | 2,985.0 ± 77.5 | 0.83x | 4,238.6 ± 15.9 | 5,156.7 ± 28.2 | 0.82x |

### Token generation

| Model | Native tg64 | CUDA tg64 | Native/CUDA | Native tg128 | CUDA tg128 | Native/CUDA |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B-Q8_0 | 773.8 ± 11.9 | 529.5 ± 5.4 | 1.46x | 755.4 ± 8.3 | 529.9 ± 1.6 | 1.43x |
| Qwen3-4B-Q8_0 | 169.3 ± 0.2 | 149.4 ± 0.4 | 1.13x | 168.3 ± 0.2 | 149.3 ± 0.1 | 1.13x |
| Qwen3-8B-Q8_0 | 98.5 ± 0.1 | 91.7 ± 0.3 | 1.07x | 96.4 ± 0.1 | 91.8 ± 0.0 | 1.05x |
| Qwen3-14B-Q4_K_M | 77.3 ± 0.1 | 76.6 ± 0.4 | 1.01x | 75.1 ± 0.1 | 76.5 ± 0.2 | 0.98x |
| Qwen3-32B-Q4_K_M | 32.7 ± 0.1 | 34.5 ± 0.2 | 0.95x | 32.4 ± 0.1 | 34.1 ± 0.1 | 0.95x |
| Qwen3.5-0.8B-Q8_0 | 704.0 ± 0.6 | 424.2 ± 2.6 | 1.66x | 691.1 ± 0.5 | 430.5 ± 1.0 | 1.61x |
| Qwen3.5-35B-A3B-Q4_K_M | 214.2 ± 0.7 | 154.9 ± 0.2 | 1.38x | 209.8 ± 0.6 | 156.6 ± 0.3 | 1.34x |

### Precision-matched CUDA control

The two native Qwen3.5 rows above also provide the native side of this comparison. With FP32 caches, native 35B-A3B produced 214.2 tok/s at tg64 against 153.0 tok/s in CUDA. At pp512 the rates were 4,238.6 and 5,184.6 tok/s respectively.

| Qwen3.5 FP32 CUDA control | pp128 | pp512 | tg64 | tg128 |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B-Q8_0 | 13,124.6 ± 1,462.3 | 26,894.0 ± 763.5 | 413.7 ± 1.0 | 419.0 ± 0.1 |
| Qwen3.5-35B-A3B-Q4_K_M | 2,996.2 ± 76.3 | 5,184.6 ± 27.0 | 153.0 ± 0.7 | 154.5 ± 0.2 |

## Reproducing the matrix

Use the seven GGUF files and both prebuilt optical images at the paths in [rig.py](rig.py) and [boot.py](boot.py). The run used NASM 2.15.05, GNU ld 2.38, nvdisasm 11.5.119, QEMU 6.2.0, Linux 5.15.0-185-generic and NVIDIA driver 610.43.02. Native executables receive `--gpu 3`. CUDA references inherit `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3`. The Qwen3 CLI SHA-256 is `1da0f3be6ee76639045c7d5d32a5d709a15751dfd0548cb7851cd81ef24f1d35`. The pinned Qwen3.5 CLI SHA-256 is `4a9e983ec0f39c33abed51787ec6a09f3175f65c3f310b3efc62844d9138c406`.

From the repository root, build into the private QA directory and run the shipped executables. The matrix emits one JSON line per case and returns a nonzero status if any check fails. Use `--section` and `--match` for individual cases. The benchmark writes all raw samples to its JSON output and prints the Markdown comparison table.

```sh
qa="$PWD/tests/qa-v2"
mkdir -p "$qa/build"
make -C 07-gpu-sass -j4 BUILD="$qa/build/07"
make -C 07-gpu-sass/q4k -j4 BUILD="$qa/build/q4k"
make -C 08-qwen35-moe -j4 BUILD="$qa/build/08"
make -C 09-gpu-boot-iso -j4 BUILD="$qa/build/09"
python3 -B "$qa/run_qa.py" > "$qa/results_v3.jsonl"
python3 -B "$qa/bench_showcase.py" --start-c 60
```

The rig was shared during early QA. Interrupted cases resumed from their last completed record. All showcase measurements ran after GPU 3 was released for exclusive use. At 16:45:57 UTC, GPU 3 reported 4 MiB, 0% utilization and no compute PID. The guest processes had exited and no task-named files remained in the rig’s temporary directory.
