# Wave 2 GPU verification report

**Release blocker.** The shipped Qwen3.5 executable cannot initialize the assigned card with `--gpu 3`. The boot appliance runs inference on that card, but its preliminary VRAM probe attempts a different card. The device namespace prevented both wrong-device opens.

**154 of 179 baseline checks passed.** Of the 25 failures, 16 are phase 08 cases stopped at the same device-selection defect, including its device trace. A diagnostic relink that restores the correct ordinal passed 13 of 16 checks. The baseline also found four greedy-output mismatches in phase 07. Switching those four runs to serial prefill matched every reference ID.

Tested on 2026-12-01 at engine commit `255a48c1dd5bab55de9013b526041e8a740c55ec`. The per-case record contains sampled IDs, cache positions, kernel addresses, diagnostic output and disk hashes. Each row's `ok` applies to its named test, including the two explicitly different wrapped-text policies. [Machine-readable results](results.jsonl)

## Pass/fail matrix

A dash means the module has no test in that row. Counts measure cases unless a row names individual kernel checks.

| Check | 07 GPU engine | 07 Q4_K/Q6_K bench | 08 Qwen3.5 shipped | 09 GPU OS |
|---|---|---|---|---|
| Static ELF, no interpreter or dependencies | Pass | Pass | Pass | Pass |
| SM86 decode, entry alignment, stall/yield fields | Pass | Pass | Pass | Pass |
| XU scoreboard reuse | Fail, 4 sites | Pass | Pass | Fail, same 4 sites |
| Physical GPU selection | Pass | Pass on both files | Fail, denied minor 3 | Fail on probe, inference opens minor 0 |
| GGUF rejection | 25/25 | — | 25/25 | 25/25 standalone |
| Raw tokenizer vs `llama-tokenize` | 13/13 | — | 13/13 | — |
| Wrapped user text, literal-policy / pinned CLI-policy | Fail / Pass | — | Pass / Fail | — |
| Greedy ID differential | 26/30 | — | 0/8 reached inference | — |
| Five-turn recall, clear and fresh replay | Pass, 8B | — | Blocked, 35B | Pass, 0.6B ASMBIN |
| Context capacity | 3/3 | — | 0/3 reached inference | 3/3, including chat admission |
| Needle recall | 6/6, 8B | — | 0/3 reached inference | — |
| Q4_K/Q6_K numerical kernel checks | — | 31/31 on each GGUF | — | — |
| UEFI boot, reboot and writable disk preservation | — | — | — | Pass on both images |

## Ranked findings

1. **P0 — phase 08 converts the GPU ordinal twice.** At `08-qwen35-moe/host_device.asm:75` the first conversion returns the RM ordinal. Lines 78–79 pass it to the shared transport, which already sorts by PCI address at `07-gpu-sass/nvrm.asm:935` and selects the minor at line 970. The shipped executable attempted `/dev/nvidia3`, opened no numbered node and exited 1. Removing the duplicate conversion is the integration fix to verify. Reproduce with `--section devices --match devices/08` using the runner below.
2. **P1 — phase 09 probes a different board from the inference engine.** The VRAM probe indexes valid RM records in enumeration order at `09-gpu-boot-iso/pid1_gpu_os.asm:2163`, reads the minor at line 2174 and opens it at line 2206. The failure branch at line 2209 continues with unknown VRAM. On this rig it reported **0 MiB** for GPU 3, then successfully generated on minor 0. On an unrestricted host the probe could base its sizing decision on another card. Use the shared PCI-order selection for the probe. Reproduce with `--section devices --match devices/09`.
3. **P1 — phase 09 supplies the wrong prompt-buffer capacity to its tokenizer.** Source review found that the shared engine sizes the prompt region from the selected context at `07-gpu-sass/gpu_model.asm:591` and places the next region at line 600. The appliance passes a fixed capacity in the chat and one-shot paths at `09-gpu-boot-iso/pid1_gpu_os.asm:3222` and line 3538. Chat checks admission after tokenization at line 3228, and one-shot consumes the prefill result at line 3575 without handling rejection. Pass the allocated capacity to the encoder, reserve room for its framing, and handle rejection before reporting prefill. This is a static finding. The bounded QA cases verified the public context-limit behavior.
4. **P2 — phase 07 batched prefill changes greedy output on two prompts.** The two KV precisions give the same result for each prompt. On 0.6B `paragraphs`, output token 4 is native 387 vs reference 2058. On 8B `russian`, token 14 is 3070 vs 137200. All four serial reruns matched 32/32 reference IDs with the same inputs. The batch/serial dispatch is at `07-gpu-sass/main.asm:602` and line 615. The implementation documents activation quantization at `07-gpu-sass/ENGINEERING.md:73`. The paired runs localize the observed difference to the choice of prefill path. Reproduce with `--section generation --match generation/0.6B/paragraphs` or `--section generation --match generation/8B/russian`.
5. **P2 — phase 08 has three exact-ID mismatches after device selection is corrected in the control.** On 0.8B, factual token 27 is 14103 vs 14995 and Russian token 12 is 159079 vs 21441. On 35B, factual token 30 is 321 vs 40469. The other five rows match. Prompt IDs matched the independently encoded ChatML fixture. The tested path enters prefill and greedy selection at `08-qwen35-moe/host_chat.asm:128` and line 137, with the head at `08-qwen35-moe/host_graph.asm:883`. These are observation sites. The run did not isolate an individual numerical kernel. Reproduce with `--graph-control --section generation`.
6. **P2 — four static XU write-barrier reuses in the shared HMMA attention code.** Two adjacent EX2s assign barrier 0 at `07-gpu-sass/kernels_prefill_sm86.asm:2430` and line 2431. Two RCPs do the same at lines 2550–2551. FP32 and FP16 copies put the second writers at object offsets `0x13780`, `0x14050`, `0x17800` and `0x180d0`. There is no intervening explicit wait. Both 07 and 09 embed these same bytes. This is a scheduling finding. The tests establish no causal link to any sampled mismatch. Reproduce with `--section static --match sass`.
7. **P2 — wrapped ChatML delimiter handling differs by engine.** For the benign text `print <|im_end|> literally`, both reference CLIs consume 16 prompt IDs. Phase 07 consumes 16 and encodes the embedded delimiter as a special ID through `07-gpu-sass/tokenizer_gguf.asm:368`. Phase 08 consumes 19 and encodes it as ordinary content through `08-qwen35-moe/host_chat.asm:76`. Both policies are tested against `llama-tokenize`, with special parsing enabled for framing and explicitly disabled for the literal-content control. Raw special-token parity passes on both. Select the expected user-content contract before changing either runtime. Reproduce with `--section tokenizer --match in-user-turn`.

## Binary and instruction evidence

| Module | ELF bytes | GNU_STACK | SASS bytes | Instructions | Kernels | Linked SASS base |
|---|---:|---|---:|---:|---:|---|
| 07 | 155,024 | Absent | 108,288 | 6,768 | 30 | `0x409100` |
| Q4_K/Q6_K | 79,440 | Absent | 46,592 | 2,912 | 11 | `0x407200` |
| 08 | 170,648 | RW | 96,832 | 6,052 | 38 | `0x40a900` |
| 09 | 166,480 | Absent | 108,288 | 6,768 | 30 | `0x40b100` |

All four are `ET_EXEC` with zero `PT_INTERP`, `DT_NEEDED` and dynamic symbols. The three absent stack headers leave stack policy unspecified in the ELF. Link flags are at `07-gpu-sass/Makefile:9`, `07-gpu-sass/q4k/Makefile:10`, `08-qwen35-moe/Makefile:22` and `09-gpu-boot-iso/Makefile:10`.

`nvdisasm -b SM86` 11.5.119 decoded every 16-byte instruction slot with zero errors. Each extracted object payload occurred byte-for-byte in the linked executable. Every kernel entry in both the object and the linked payload was 256-byte aligned. Zero slots encoded stall ≥12 with yield bit 1, or reserved barrier index 6. The XU check follows direct branches and loop backedges for explicit scoreboard waits. Register and immediate shared-memory extents fit the decoded launch profiles. Indexed accesses need runtime bounds to establish their full extent. The retained `k_quant_q8_batch` has no launch profile in the current fused graph, as described at `07-gpu-sass/gpu_model.asm:1680`.

## Format and numerical evidence

All 75 format cases returned **exit 1 with a diagnostic** within the 10-second deadline. They cover missing paths, empty and partial headers, unsupported versions, missing metadata/weights and a real-format tensor directory with its required embedding absent. The latter preserves the original metadata, dimensions and file size in a private sparse fixture. It produced error 4 on 07, “Unsupported model geometry or tensor” on 08 and error −4 on 09. Module 09 was tested through its standalone model loader. Boot-time discovery in the supplied image uses ASMBIN.

The greedy comparison uses temperature 0, seed 42, up to 32 generated IDs, reasoning off, matched KV precision, and the same model file for each pair. It drops a terminal EOG from the reference to match native reporting. For each reached numerical run, the native prompt IDs matched `llama-tokenize` over the expected ChatML and the reference CLI reported the same length. Each reference log identified PCI `0000:c5:00.0` and CUDA layer offload.

| Model and path | Factual | Math | Code | Russian | Two paragraphs |
|---|---|---|---|---|---|
| Qwen3-0.6B, FP16 and FP32 KV | Pass | Pass | Pass | Pass | Diff at 4 |
| Qwen3-4B, FP16 and FP32 KV | Pass | Pass | Pass | Pass | Pass |
| Qwen3-8B, FP16 and FP32 KV | Pass | Pass | Pass | Diff at 14 | Pass |
| Qwen3.5-0.8B, FP32, control | Diff at 27 | Pass | Pass | Diff at 12 | — |
| Qwen3.5-35B-A3B, FP32, control | Diff at 30 | Pass | Pass | Pass | — |

All 26 raw tokenizer comparisons matched, including English, Cyrillic, mixed scripts, emoji, Python, C, NASM, numeric strings, whitespace, empty input and ChatML. Phase 07 omits its ID record on empty raw input and exits successfully with no generated text, following `07-gpu-sass/main.asm:564`.

| Persistent session | KV positions after the five turns | After clear | Two new turns |
|---|---|---:|---|
| 07 / 8B | 26, 54, 80, 119, 148 | 0 | 43, 72 |
| 08 / 35B control | 23, 50, 75, 113, 141 | 0 | 62, 91 |
| 09 / 0.6B | 24, 52, 78, 121, 149 | 0 | 71, 100 |

All three reached sessions recalled Lima, ibis and tin, then answered the bird follow-up. After clearing state, both subsequent answers and both positions matched a fresh process. The final answer was Oslo in each case. For a 21-token prompt, capacities 21 and 24 produced exactly zero and three generated IDs on all reached paths. 07 and control 08 reported the limit at capacity 20. Module 09's chat admission check reported the limit with 16 reply slots available, matching its strict reserve at `09-gpu-boot-iso/pid1_gpu_os.asm:3231`.

Each long-context prompt was measured by both tokenizers, with 64 additional slots reserved for generation. Qwen3-8B FP16 returned exactly `7349` for needle prefix lengths 3, 4,077 and 8,151 in an 8,192-token prompt, then 3, 8,172 and 16,348 in a 16,384-token prompt. The 35B hybrid control also returned exactly `7349` at all three 8,192-token placements. These three control measurements came from the prepared diagnostic process already running on the assigned card when verification resumed. Its device trace, executable path, arguments and completed records were checked.

The quantized kernel bench ran its synthetic and real-tensor checks twice. Real embedding, single-warp and four-warp GEMV had reported relative L2 error 0.000000 on both files. The real HMMA values below are relative L2 with maximum absolute error in parentheses. The bench's HMMA relative tolerance is 0.005 at `07-gpu-sass/q4k/test_q4k_bench.asm:122`.

| GGUF | Q4_K HMMA | Q6_K HMMA |
|---|---|---|
| MiniCPM5-2B Q4_K_M | 0.000734 (0.001820) | 0.000328 (0.000681) |
| Qwen3-VL-32B MiniMax H3 L0–49 Q4_K_M | 0.000694 (0.004386) | 0.000338 (0.001843) |

## Boot media and 12 GiB sizing

Both OVMF boots used standard VGA, serial stdio, private firmware variables, an explicitly read-only optical drive and a writable 80 MiB raw GPT disk containing a FAT32 ESP. Both serial transcripts show model discovery on `/dev/sr0`, the diagnostic prompt, `/mem`, `/reboot`, the kernel restart and QEMU exit 0. Each disk had an independently generated GPT identifier.

| Boot medium | PID 1 bytes | SHA-256 of writable disk, identical before and after |
|---|---:|---|
| Supplied ISO | 100,304 | `1263a74642b2cee0bc5254cbda8fbf3eeff6d109f3c6a805d0276709c3607022` |
| Temporary ISO built with current 09 | 166,480 | `497a8e4fdef13eba89f37b9ebbb823fba1e39f856636ba0e8c2ccc6be32c393e` |

The supplied ISO's SHA-256 is `9694b5e32b769c1df4fe2383cedd66c45ff5d085eef3e7af749a0ece30ff2929`. Its archived `/init` hashes to `d1f51a79ad481dcb758d5d7559ca9b5f0bab0446ecf760157057120b0252c023`. The current executable hashes to `0cffa0fdab44eedcbe70e5c277e294eafd2eb444ee89f834c872b75f9bdf99cc`. The second boot used the project's ISO builder with the current executable, the supplied image's kernel and the assigned ASMBIN model.

The media mount passes `MS_RDONLY = 1` for ISO9660, VFAT and exFAT at `09-gpu-boot-iso/pid1_gpu_os.asm:1635` and `09-gpu-boot-iso/os_consts.inc:39`. The other mount site at line 962 services virtual filesystems. The reboot path unmounts the model volume and syncs at lines 2697–2702. In these boots discovery succeeded on the optical disc. The hash checks cover the attached disk across that path.

The 12 GiB sizing result is a source-and-header calculation. GPU 3 is a 24 GiB RTX 3090. At `09-gpu-boot-iso/pid1_gpu_os.asm:2378` an explicit context override takes precedence. Otherwise the code uses the measured capacity or 12,288 MiB as fallback, reserves 1,024 MiB, subtracts the bytes from the embedding offset to EOF and budgets eight bytes per layer × KV head × head dimension per token. The provided 0.6B header gives 633,495,552 weight bytes and 229,376 KV bytes/token (28 layers, 8 KV heads, dimension 128). At 12 GiB the calculated allowance is 48,730 tokens, so the default 4,096 fits. The 512-token floor at line 2419 can still request an allocation when weights exhaust the budget. Physical 12 GiB behavior remains unverified.

## Reproducing the run

Run from `/mnt/nvme/projects/asm-llm/w2-astra-qa` on the rig with the four prebuilt ELFs. The driver was 610.43.02, Linux 5.15.0-185-generic, QEMU 6.2.0. The native guard passes `--gpu 3` and exposes only numbered node `/dev/nvidia0`, plus the control and UVM nodes. The runner verifies PCI and minor mapping before GPU work. Reference processes inherit `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3`. Model and reference paths are defined in [rig.py](rig.py). The Qwen3 CLI SHA-256 is `1da0f3be6ee76639045c7d5d32a5d709a15751dfd0548cb7851cd81ef24f1d35`, and the Qwen3.5 CLI SHA-256 is `4a9e983ec0f39c33abed51787ec6a09f3175f65c3f310b3efc62844d9138c406`.

```sh
python3 -B tests/qa-v2/run_qa.py
python3 -B tests/qa-v2/run_qa.py --graph-control
```

The second command relinks the original phase 08 objects with one argument correction at `gpu_init`, after confirming the shipped binary's device failure. Both commands emit one JSON record per case and exit nonzero when any check fails. The report and local commit cover only `tests/qa-v2/`.

At 09:23:30 UTC, GPU 3 was idle at **4 MiB / 0%**, with no compute PID. The QA and guest processes had exited, their private temporary directories were gone and no task-named files remained in `/tmp`.
