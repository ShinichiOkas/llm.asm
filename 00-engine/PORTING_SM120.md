# NVIDIA Blackwell (`sm120` / RTX 5090, PCI `10de:2b85`) Linux-Static Port

Validated on an NVIDIA GeForce RTX 5090 (`GB202`, 32 GB, driver `620.73.04` open kernel module, Ubuntu 26.04 kernel `7.0.0-30`) with zero `libc`, zero `libcuda.so`, zero `nvcc` and zero `ptxas` at build or run time. `nvdisasm` and `ptxas` from CUDA `13.1` were used offline only, to check encodings and to read reference schedules.

Scope: `bin/asm-llm-gpu` (dense Qwen3 engine, Q8_0 and Q4_K_M), `bin/qwen35` (Qwen3.5 hybrid DeltaNet/MoE pack, Q8_0 and Q4_K_M), `bin/asm-llm-gpu-os` run as a standalone process (dense engine) and the `q4k/test_q4k_bench` kernel suite. `multi-arch` and the bare-metal UEFI driver are not ported.

Unlike Ada, Blackwell is not binary compatible with the SM86 pack. The pack keeps one source and is re-encoded at build time:

```sh
make TARGET=nvidia-gb20x          # passes SASS_DEFINES=-DSASS_SM120 to kernels/sm86/dense, kernels/sm86/qwen35-moe and boot-iso
```

A build for one ISA refuses to run on the other. `nvrm.asm` is shared by every Linux binary, so `gpu_init` attaches only the compute and copy classes its build runs on: `0xCEC0`/`0xCAB5` with `-DSASS_SM120`, `0xC9C0` or `0xC7C0` with `0xC7B5` without it. Any other GPU fails at that step, before anything is submitted, with a message naming the `make` line to use. `multi-arch` never gets `-DSASS_SM120`, so it fails the same way on a 5090, and `make TARGET=nvidia-gb20x` does not build it.

---

## 1. Hardware & Driver Delta (`sm86` -> `sm120`)

| Component | Ampere (`sm86` / GA10x) | Blackwell (`sm120` / GB20x) | Where |
|---|---|---|---|
| Compute class | `0xC7C0` `AMPERE_COMPUTE_B` | **`0xCEC0` `BLACKWELL_COMPUTE_B`** (`0xCD97` is the 3D class; `0xCDC0` is GB10x) | `nvrm.asm`: `0xCEC0` only with `-DSASS_SM120`, else `0xC9C0`, `0xC7C0` |
| Copy class | `0xC7B5` | **`0xCAB5` `BLACKWELL_DMA_COPY_B`** | `nvrm.asm` |
| GPFIFO / usermode class | `0xC56F` / `0xC461` | unchanged (RM still accepts them on GB202) | - |
| QMD | v03_00, 256 B | **v05_00, 384 B** (every field moved; several shifted) | `gpu_qmd_to_v5` |
| QMD `SASS_VERSION` | `0x86` | **`0xA4`** (RM `sm_version` `0xa04`) | `nvrm_consts.inc` |
| Per-thread register reserve | 0 | **2** (see §3.3) | `gpu_qmd_to_v5` |
| SASS encoding | SM86 | Re-encoded by `-DSASS_SM120` (§2) | `sass_sm86.inc` |

---

## 2. SASS Encoding Delta (`-DSASS_SM120`)

Every macro keeps its SM86 operands, so no kernel source changes for encoding. `nvdisasm -b SM120` decodes the whole pack (20,800 slots, 332,800 B) with 0 errors.

| Instruction / field | SM86 | SM120 |
|---|---|---|
| Uniform register field (LDG/STG `desc[UR]`) | 6 bits, `URZ` = `0x3f` | 8 bits, `URZ` = `0xff` (`S_URZ`) |
| `BRA` offset | byte offset, `lo[63:32]` + `hi[17:0]` | 4-byte units, `lo[23:16]` + `[81:34]` |
| `S_END_KERNEL` self-branch | `0xfffffff000007947` | `0xfffffffc00fc7947` |
| `MOV Rd, c[0x0][off]` | ALU op with `c[]` operand | no `c[]` form: `LDC` on scoreboard 5 + `NOP` waiting on it, so callers keep fixed latency |
| `IMNMX` (`S_IMIN/IMAX_S32_I`) | opcode `0x817` | `VIMNMX.S32`, opcode `0x848` |
| `I2IP.S8.S32.SAT` | `.SAT` at `hi[12]` | `.SAT` at `hi[10]` |

---

## 3. Scheduling Delta

The pack is hand scheduled for SM86, so each SM120 latency change shows up as a wrong result, not as a fault. 3.1 and 3.2 produced run-to-run nondeterminism in batched prefill before they were fixed. 3.4 to 3.6 cover a second, rarer failure that only `Qwen3-4B-Q4_K_M` prefill of a few hundred tokens shows.

### 3.1 Scoreboard set needs stall >= 2

An instruction that sets a read or write scoreboard must stall at least 2 cycles before a later instruction may wait on it. `SASS_STALL` raises the stall of any scoreboard-setting instruction to 2 on SM120. SM86 bytes are unchanged.

### 3.2 ALU-pipe dependent-issue latency is 5

Read from `ptxas 13.1 -arch=sm_120` schedules of dependent chains (ptxas packs a chain at its minimum legal distance):

| Producer -> consumer | `sm_86` | `sm_120` |
|---|---|---|
| FMA pipe -> FMA pipe (`FFMA`, `FMUL`, `FADD`, `IMAD`, `HFMA2`, ...) | 4 | 4 |
| FMA pipe <-> ALU pipe | 5 | 5 |
| ALU pipe -> ALU pipe (`IADD3`, `LOP3`, `SHF`, `ISETP`, `FMNMX`, `VIMNMX`, `F2FP`, `LEA`, ...) | 4 | **5** |
| `IMAD.WIDE` -> `LDG`/`STG` address | - | 5 |

The SM86 pack places a few dependent pairs closer than SM120 allows. `PAD120(st, n)` adds `n` stall cycles to the producer on SM120 only:

| Site | Pair | Pad |
|---|---|---|
| `kernels_prefill_sm86.asm` `k_causal_gqa_batch*` (vec4 loop, all four variants) | `FMUL R7` -> `FMNMX` (online-softmax max) | +1 |
| `kernels_prefill_sm86.asm` outf16 epilogue | `FMUL R23` -> `F2FP` | +1 |
| `kernels_prefill_sm86.asm` `k_rmsnorm_batch_outf16` | `IMAD.WIDE R22` -> `LDG` address | +3 |
| `q4k/kernels_q4k_sm86.asm` (10 sites) | `SHF`/`LOP3`/`IADD3`/`FFMA` -> ALU consumer | +1 |
| `q4k/kernels_q4k_dp4a_sm86.asm` (4 sites) | `IADD3` loop counters | +1 |
| `q4k/kernels_q4k_imma_sm86.inc` (bench-only `k_gemm_q4_k_imma_sm86`) | `LOP3` -> `IMMA.16832` A operand (ptxas: 7) | +1 |

The softmax pair was the root cause of nondeterminism: when `FMNMX` read the stale `R7`, the running max `m` changed, and the output moved by 1 ulp depending on timing. After padding, all 28 per-layer K/V cache hashes are bit-identical over 8 runs.

The sites came from a scratch checker that walks every fixed-latency RAW pair in `nvdisasm -b SM120` output, including branch edges, against the table above. The last 10 flags it reports are `IMAD.WIDE` pairs under mutually exclusive predicates (`P2`/`P3`, `P5`/`!P5`), which are false positives.

### 3.3 Two registers per thread are reserved

A kernel that uses `R0..R(n-1)` needs `REGISTER_COUNT >= n + 2` on SM120, or its top two registers read as zero. ptxas agrees: the `hello` kernel uses up to `R7` and ptxas sets `REG:10`. `gpu_qmd_to_v5` adds 2 to every v05 `REGISTER_COUNT` (capped at 255), so kernel sources keep their SM86 register counts.

### 3.4 `BAR.SYNC` needs `DEFER_BLOCKING`

ptxas 13.1 emits `bar.sync 0` as `BAR.SYNC.DEFER_BLOCKING 0x0` for both `sm_86` and `sm_120`: the pack's encoding plus high-word bit 16. The pack used the plain form, which `nvdisasm` decodes as `BAR.SYNC 0x0`. SM86 runs it correctly. On SM120, greedy 64-token runs of `Qwen3-4B-Q4_K_M` on a 25-sentence prompt (about 300 tokens) gave the wrong stream or Xid 13 in about 20% of runs. With the bit set it drops to about 5%. `S_BAR_SYNC` sets the bit on SM120 only.

### 3.5 HMMA operands need the HMMA's read scoreboard

On SM120 the K-quant `HMMA` tiles set read barrier 3, and the first operand reload of each group waits on it. This came from reading NVIDIA's SM100 register tables, as shipped in Mesa NAK (`src/nouveau/compiler/latencies/sm100/reg_war.csv`), as requiring it. That reading was wrong. Rows are writers and columns are readers (the `imad_wide_read_*` rows are all `none`), and the `hmma` reader column is `1` for every writer. The `1 & sb` cells sit under the `branch`, `dmma`, `decoupled` and `decoupled_agu` reader columns, which is the rule in 3.8. The waits stay. They did not change the failure rate in 3.4.

Checked and not a problem, all against ptxas sm_120 output:
- `ISETP` -> `@P BRA` at 13 cycles, the ptxas minimum (3.9).
- `F2FP` -> `HMMA` operand at 7 or more cycles, and `LOP3` -> `IMMA` at 7 (the pad in 3.2 covers the one site below 7).
- No fixed-latency write lands on an `HMMA` operand within 36 cycles of the read.

### 3.6 The chained kernel's L1 invalidate lands after its first loads

What was left after 3.4 came from the Q6_K 64x64 GEMM (`k_gemm_q6_k_hmma_sm86`) reading stale L1 lines. Every QMD sets `INVALIDATE_SHADER_DATA_CACHE`. On SM120 that invalidate does not finish before a `DEPENDENT_QMD0` child's first CTAs issue loads. The GEMM's activation input `X` (`packed_f16_va`) is one buffer that the layer's GEMMs read with different contents: `rmsnorm` output for Q/K/V and gate/up, attention output for O, `swiglu` output for down. In `Qwen3-4B-Q4_K_M`, `attn_v` and `ffn_down` are Q6_K in half the layers. When the down GEMM starts, L1 can still hold `X` lines from the earlier GEMMs. The Q6_K tile loads `X` in its prologue, so it can hit those lines before the invalidate lands. One wrong token row then spreads through attention to every later token.

Repro: layer 0's FFN (`swiglu` + down GEMM, the down GEMM is Q6_K) re-run 40 times inside one prefill, PX hashed per 64x64 tile, 40 runs each:

| Variant | Bad runs |
|---|---|
| Unchanged (two 64x64 CTAs per SM possible) | 23/40 |
| `INVALIDATE_SHADER_DATA_CACHE` cleared on every QMD | 39/40 |
| `CCTL.IVALL` at the Q6_K kernel's entry | 1/40 |
| `NANOSLEEP 20 us` at the Q6_K kernel's entry | 1/40 |
| `X` loads `.STRONG.GPU` (skip L1) in the Q6_K tile only | 3/40 |
| `X` loads `.STRONG.GPU` in the Q4_K tile only | 19/40 |
| 64 KiB shared memory requested (one CTA per SM, the previous workaround) | 0/40 |
| **`CCTL.IVALL` at every K-quant prefill GEMM's entry (this fix)** | **0/40** |

Ruled out on the same repro: `DEPENDENT_QMD0_ACTION` `INVALIDATE_COPY_SCHEDULE` (24/40), `DEPENDENT_QMD0_PREFETCH` off (23/40), `CWD_MEMBAR_TASK_CHASING_ENABLE` (24/40), `LATCH_ACQUIRE_INVALIDATE_*` (16/40), `MEMBAR.SC.GPU` before the `swiglu` exit (17/40), and a 20 us sleep at the `swiglu` entry (19/40, so the child does not start before its parent ends). Also the QMD settings CUDA 13.1 itself writes for chained CUDA-graph nodes on this GPU (captured from its pushbuffer): all four `INVALIDATE_TEXTURE_*`/`SHADER_DATA` bits (18/40), plus `REQUIRE_SCHEDULING_PCAS` (21/40), plus `CWD_MEMBAR_TASK_CHASING_ENABLE` and `SELF_COPY_ON_COMPLETION` (23/40), each without the fix below. 20 and 32 KiB of shared memory with two CTAs per SM still fail (16/40, 21/40), so this is not a shared-memory overrun. Earlier, on the 160-run test: `QMD_GROUP_ID` `0x1f`, `CWD_MEMBAR_TYPE` `L1_SYSMEMBAR`, `HOLD_CTA_LAUNCH_UNTIL_PARENT_LATCH_ACQUIRE_AND_CTA_COMPLETE`, `REGISTER_COUNT`, `BARRIER_COUNT`, and the static latency and scoreboard checks. Why the 64 KiB request also hid it is not proven. A likely reason is that a CTA needing most of the SM's shared memory launches later, after the invalidate.

Fix (SM120 builds only): `EMIT_GEMM_64x64_COMMON_SETUP` starts with `CCTL.IVALL`, the instruction ptxas and Mesa NAK emit for a gpu-scope acquire. The PTX ISA leaves this invalidate to the driver ("The driver must invalidate global L1 cache lines between dependent grids", `ld` cache operators). It covers the Q4_K and Q6_K 64x64 and 64x128 tiles. The one-CTA-per-SM request is gone. pp512 costs about 1% (same session, two runs each: `Qwen3-0.6B-Q4_K_M` 54.2k vs 54.9k, `Qwen3-4B-Q4_K_M` 17.12k vs 17.27k tok/s), likely because each new CTA also drops the L1 lines a co-resident CTA is using. tg128 does not change. Other kernels that read a reused buffer early could hit the same race; none has shown it.

The Xid 13s all reported the same `ESR_PC` words (`0x1c81fb60`, `0x1174`), which are not a code address. None occurred with the fix in 480 runs.

### 3.7 Stores read their registers after `BAR.SYNC` lets the warp go

With 3.6 in place, `Qwen3-4B-Q4_K_M` still raised a rare Xid 13 (`Out Of Range Address`, `SM Global Exception` / `Warp Exception`): about 1 in 150 prefills of a one-chunk 429-token prompt, and 1 in 780 of the two-chunk 55-sentence prompt. The `0x728`/`0x72c` words dmesg prints are report masks, not a PC: `test_hello` with a forced fault prints the same values. The fault PC came from an RM debugger object (class `0x83de`, allocated under the device with the compute channel as target, the same path tinygrad's `ops_nv.py` uses). With it present GSP holds the faulting context instead of recovering it, and `NV83DE_CTRL_CMD_DEBUG_READ_SINGLE_SM_ERROR_STATE` returns each SM's warp ESR, ESR address and PC. Every fault was a shared-memory `STS` in `EMIT_GEMM_64x64_EPILOGUE`, its address register holding the low half of `state_va`.

The epilogue issues 32 `STS [R12..R15 + off], R6x..R9x` without a read scoreboard, then `BAR.SYNC`, then `S_MOV_C0` loads `Y_va` and `state_va` into `R12..R15`. On SM86 an `STS` has read its operands by the time the barrier releases. On SM120 a store reads its address and data registers when the memory pipe serves it, which can be after the barrier and after the `LDC` that overwrites them. The same rule is behind 3.5: an operand read needs the reader's read scoreboard, not a fixed stall.

Repro: one-chunk 429-token prompt, one prefill per turn, 1,000 turns per process, 4-6 processes, Xid counted from dmesg:

| Variant | Faults / prefills |
|---|---|
| Unchanged | ~1/150 |
| Stall floor 6 on the whole kernel | 2/2,591 |
| Stall floor 11 on the whole kernel | 0/4,000 |
| Stall floor 11 on the main loop only | 4/986 |
| Stall floor 11 on the setup only | 4/970 |
| Stall floor 11 on the epilogue only | 3/2,415 |
| **`STS` set read scoreboard 4, `BAR.SYNC` waits on it (this fix)** | **0/6,000** |

A fixed stall does not bound when the memory pipe serves a store. The whole-kernel floor likely passes because it slows issue enough to keep the pipe's queue short; not proven.

Fix (SM120 builds only): the 32 epilogue `STS` set read scoreboard 4 (`CTRL_RD`) and the following `BAR.SYNC` waits on it. It covers the Q4_K and Q6_K 64x64 and 64x128 tiles. The SM86 `.rodata` is byte-identical before and after. On the two-chunk 779-token prompt (55 sentences) it gives 0 faults in 8,000 prefills, all the same token, where about 10 were expected before. The section 5 suite passes unchanged, with the same benchmarks.

The same pattern elsewhere is 3.8.


### 3.8 Every decoupled read needs its barrier before the register is reused

3.7 is one case of a rule in `reg_war.csv`: any writer that overwrites a register a decoupled instruction still reads must first wait on that instruction's read scoreboard, or on its write scoreboard for a load. Decoupled means what Mesa's `sm120_instr_latencies.rs` classes as decoupled: loads and stores, `SHFL`, `MUFU`, the `F2F`/`F2I`/`I2F` conversions, `LDC`, `ATOM` and a few more. The same wait covers a write to a register a pending load will write. `audit_sass.py --sm120` now checks this over every path of every kernel, including loop back edges. It reads `ATOMG` and `REDG` too (in `ATOMG PT, R85, [R76.64], R84` the predicate destination comes first). A `.E` global address is a register pair even where nvdisasm prints no `.64` (`ATOMG.E.CAS.64.STRONG.GPU PT, R4, [R2], R4, R6` reads `R2` and `R3`), and `.64`, `.128`, `.F64` and `.F32x2`/`.F32x4` data are pairs and quads. Predicates written after the register destination count as writes (`IADD3` carry out, `IMAD.WIDE`, `LEA`, `VOTE`), so a guard on such a predicate no longer counts as exclusive after it changes. It checks an instruction against the read its own previous iteration left pending, and it stops with the pc, opcode and operand on any opcode, modifier or operand form it does not know, including a write to a uniform register, which it does not track. Both checks follow every `BRA` form (`BRA`, `BRA.INC`, `BRA.DEC`) to its target. nvdisasm 12.8 appends control-bit annotations (`S2R R0, SR_TID.X &wr=0x0 ?trans4`), which the audit drops: 12.8.90, 12.9.88 and 13.5.76 then give the same instruction text for the dense pack. `make test-audit` runs its tests on hand-written lines. On `ff77aaf`, before the 3.7 fix, it flags 35 of the 62 dense-pack kernels and prints 2,748 reader, writer and register triples, including all 32 epilogue `STS` of each K-quant GEMM. The common shapes:

- `STS` then `BAR.SYNC`, then a reload of the address or data register: the block reductions in `k_rmsnorm*`, the fused RMSNorm prologue, `k_argmax_p1`, the 4-warp matvec tails, `k_sample_candidates`, and the KV tile stores in `k_causal_gqa_batch*`.
- `STS` or `STG` data reused by the next block of work: the `k_causal_gqa_hmma_batch*` Q8_0 quantizer, warp 1's K/V stores in `k_fused_qk_rope_gqa*`, `k_rmsnorm_q8_1`'s `out_xb` store.
- A load address reused before the load is waited: the `pos`/`cos` loads in `k_fused_qk_rope_gqa*` and the `cos`/`sin` loads in `k_qk_norm_rope_kv_batch*`.
- A pending load's destination overwritten: `R14` in `k_matvec_q4_k_indexed` and `k_matvec_q6_k_indexed`, which the index load writes and the constant load after it overwrites.

Each site now sets a read barrier on the reader and waits on it at the first write, usually the `BAR.SYNC` that already follows. `sass_sm86.inc` adds `RB120(bar)` and `WB120(mask)`, which are the barrier and the wait on SM120 and expand to "no barrier" (7) and "no wait" (0) on SM86, so the SM86 dense and q4k packs stay byte-identical. Where the checker flagged a pair that a predicate rules out (a predicated prefetch whose loop exits on the same predicate, the fast and general paths of `k_rmsnorm`), the fix is a wait on a barrier that is idle on that path, so the audit needs no allowlist. Six write-after-write pairs in the Q8_0 `IMMA` kernels are left: two predicated loads into one register under `P2` (`tid < 64`) and `P3` (`128 <= tid < 192`), which never both hold. The audit does not check that class.

None of these sites is tied to a fault seen here. With the changes, `Qwen3-4B-Q4_K_M` gives 0 faults in 4,000 prefills of the 429-token prompt and 4,000 of the 779-token prompt, one token throughout, and the section 5 suite gives the same output hashes as before on every determinism and repeat prompt. pp512 and tg128 do not change (three interleaved rounds, all within 0.2%).

### 3.9 A guarded instruction needs 13 cycles after the `ISETP` that sets its predicate

A guarded instruction does not wait for its predicate. If a warp issues `@P X` 11 or fewer cycles after the `ISETP` that writes `P` (12 or fewer for a guarded `LDG`), `X` runs under the old value of `P`. The `ISETP`'s write still lands: a later read of `P` as a `SEL` source sees the new value. ptxas sm_120 never issues a guard sooner than 13 cycles after an `ISETP` or `FSETP` (14 sites checked), and Mesa NAK's SM100 table (`latencies/sm100/pred_raw.csv`, `guard` row) gives 13 for every ALU and FMA writer. Keep 13.

The stall count sets only the minimum distance. Four warps per SMSP leave a `BAR.SYNC` together, and the scheduler holds each one for a different number of cycles. Below 13, whether a warp reads the old value depends on that warp, on the yield bit and pipe of the instruction ahead of the guard, and on the code address. That looks like layout-dependent nondeterminism. Within one build it is nearly fixed per warp: in one layout warps 4, 5, 12 and 13 misread every time and warps 0, 1, 8 and 9 never did.

The first split-KV decode attention (section 5, "Decode attention") picked `65536 / splits` in the kernel: `ISETP` on `splits - 1` into `P4`, `P5`, `P6`, then `@P4`, `@P5` and `@P6 IMAD.MOV.U32 R94` eight cycles later. The previous `P4` (this head stores K/V) is true for one head in four on `Qwen3-4B-Q4_K_M`. At one split some of those warps took half the chunk, left timesteps out, and greedy tokens changed from run to run. `Qwen3-4B-Q4_K_M`, 19-sentence prompt (275 tokens, one split), each warp storing its `R94`:

| Variant | Runs that give the previous commit's tokens | Warps with a wrong `R94` |
|---|---|---|
| As written | 8-17/20 | rate changes with layout, up to 180,000 per run |
| `P4`-`P6` cleared just before the `ISETP`s, 5 layouts | 20/20 each | 0 |
| `P4`-`P6` set just before the `ISETP`s | 0/20 | every head |
| Guards 12 or more cycles after their `ISETP` (stall change only), 3 layouts | 50/50 | 0 |
| Guards 13 or more cycles after, `NOP` at each of 10 positions or the kernel moved by 16-128 B | 20/20 each | 0 |

Clock reads (`CS2R.32 SR_CLOCKLO`) just before the `ISETP` and just before the guarded `MOV` give each warp's real distance. With `P4`-`P6` set beforehand, every warp at 9-11 cycles read the old value (5,373,708 of 5,373,708) and none at 12 or more did (0 of 22,495,476). A masked tail for the four-timestep loop (`@P4`-`@P6 LDG` of K at 10, 11 and 12 cycles) was dropped earlier for breaking parity. It failed the same way: in a warp's first iteration the old predicates skipped real K loads. With the guards at 13, or with `P4`-`P6` set true beforehand, it gives one hash and passes parity. At 12 it still fails. The kernel now takes `chunk` from `gpu_forward` (state `+28`), and every guard in the split code is 13 or more cycles after its `ISETP`.

---

## 4. QMD v05_00 Design

- `tools/qmd/gen_qmd_v5_table.py` generates `qmd_v5_table.inc` from NVIDIA `open-gpu-doc` `clc6c0qmd.h` (v03_00) and `clcec0qmd.h` (v05_00). Each row moves one field, with its shift (program address `>>4`, cbuf address `>>6`, shared memory `>>7`, local memory `>>4`).
- Callers keep authoring v03_00. `gpu_qmd_to_v5(src, dst, delta)` writes a 384 B v05 shadow, sets `QMD_MAJOR_VERSION=5`, `QMD_TYPE=GRID_CTA` and the register reserve. It adds `delta` to `DEPENDENT_QMD0_POINTER` so a v03 chain maps onto a shadow chain.
- `gpu_model.asm` keeps a v05 shadow of every packed chain at a 512 B stride (`GMOD_CHAIN5_VA`). `chain_to_v5` rewrites it after each bake, and `build_pushbuf*` launch the shadow root. Off Blackwell both are no-ops.
- `test_hello` and `q4k/test_q4k_bench` convert their own launches the same way.
- Dependent-QMD chaining matches tinygrad's Blackwell path (`DEPENDENT_QMD0` with `SCHEDULE` + prefetch). The `CWD_MEMBAR` enums are identical in v03 and v05.

---

## 5. Build & Verification Commands

```sh
cd 00-engine
make TARGET=nvidia-gb20x
make -C kernels/sm86/dense test-hello SASS_DEFINES=-DSASS_SM120
make -C kernels/sm86/dense/q4k SASS_DEFINES=-DSASS_SM120
kernels/sm86/dense/q4k/build/test_q4k_bench --gpu 0 --test-only --gguf Qwen3-4B-Q4_K_M.gguf
make -C kernels/sm86/dense test-prefill-repeat SASS_DEFINES=-DSASS_SM120 MODEL=Qwen3-4B-Q4_K_M.gguf  # smoke test for 3.4-3.7, ~80 s
make -C kernels/sm86/dense test-fusion SASS_DEFINES=-DSASS_SM120  # decode fusions vs the unfused path
make -C kernels/sm86/dense test-splitk SASS_DEFINES=-DSASS_SM120  # split-K prefill GEMMs vs the unsplit kernels
cd kernels/sm86/dense
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --long
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --only sampling
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --only warp
objcopy -O binary --only-section=.rodata build/kernels_sm86.o /tmp/pack.bin
nvdisasm -b SM120 -raw /tmp/pack.bin > /dev/null
python3 audit_sass.py build/kernels_sm86.o build/asm-llm-gpu --sm120
python3 audit_sass.py q4k/build/kernels_q4k_sm86.o q4k/build/test_q4k_bench --sm120
python3 check_sm120.py build/kernels_sm86.o          # 3.2 and 3.9: fixed-latency reads issued too early
python3 check_sm120.py ../qwen35-moe/build/kernels.o # also on packs audit_sass.py stops on (UMOV)
make test-audit                                      # both checkers on hand-written lines
```

`verify_gguf.py` now accepts both one and two newlines after the echoed `llama-cli` prompt. llama.cpp `45b8962` prints one, and the old split raised `IndexError`.

### Live RTX 5090 Results

- **Static binaries:** `asm-llm-gpu`, `asm-llm-server`, `llm-asm`, `multi-arch`, `qwen35`, `asm-llm-gpu-os`: no `INTERP`, `GNU_STACK` `RW`.
- **`nvdisasm -b SM120`:** 0 errors over the dense pack (20,800 slots). `audit_sass.py --sm120`: 65 dense and 15 q4k kernels, zero illegal stall/yield slots, zero XU write-barrier reuses, zero late register reads, and no guarded instruction (`@P`, `@!P`) issued less than 13 cycles after the fixed-latency instruction that writes its predicate, on any path (257 dense and 50 q4k guards sit at exactly 13, verified across `nvdisasm` 12.8.90, 12.9.88, and 13.5.76). `tools/sass-toolchain/sass.py` does not know SM120 yet, so `make verify-sass TARGET=nvidia-gb20x` is not available.
- **`check_sm120.py`:** walks every path out of each ALU and FMA producer and flags a register read under 3.2's latency (5 cycles ALU, 4 FMA to FMA, 7 to an HMMA/IMMA operand), a guard under 13 cycles (3.9) and a predicate operand under 5. It uses `audit_sass.py`'s decoder and skips `UMOV`, so it also runs on `qwen35-moe`, where `audit_sass.py --sm120` stops. The dense (65 kernels) and q4k (15) packs report nothing. `qwen35-moe` at `f7b06d2` reports 19, in four groups:
  - `k_ple_gate_bcast`: `MOV` -> `FMNMX` at 4 cycles. A real hazard: it made Qwen4 with `--ple-gguf` nondeterministic, and #292 pads it.
  - `k_gemv_q4k_1w`, `k_moe_down_q4k_accum` and `k_moe_gate_up_swiglu_q4k` (6): `SHF`/`LOP3` -> `LOP3` at 4 cycles, the same ALU -> ALU pair the dense q4k pack pads (3.2). No wrong output has been tied to them yet.
  - `k_delta_chunk_prep` (12): `F2FP` -> `STG` data at 1 to 4 cycles. The 3.2 table has no ALU -> store-data row, so the checker's 5 is an assumption here.
- **`test_hello`:** 256/256 threads and the DMA roundtrip pass.
- **`test_fusion`:** 109/109 pass. It runs the fused decode kernels below on synthetic data and compares each intermediate with the unfused path. `k_matvec_swiglu_q4_k_q8_1` with its Q8_1 output against the same matvec followed by `k_quant_q8_1_vec`, in `gpu_model.asm`'s buffer layout, at D x H = 1024 x 512, 8192 x 4096 and 2560 x 1280 (H < D: the loader accepts it, no shipped model has it) and 1024 x 3072 and 2560 x 9728: the post-norm input bytes are unchanged, and the gate output, Q8_1 bytes and block counters match exactly. Split-KV attention (`k_fused_qk_rope_gqa_f16` with QK norm and `_bias_f16` with Qwen2's QKV bias, no norm) at 2, 4 and 8 splits against one split, on the heads of `Qwen3-0.6B` (16 / 8 KV), `Qwen3-4B` (32 / 8) and `Qwen2-0.5B` (14 / 2), at 13 positions from 1 to 4,001 that give empty, short and odd-length last splits: `att_out` within 4.8e-7 of one split (limit 1e-4), the Q8_1 output of every run identical to `k_quant_q8_1_vec` on its own `att_out`, the FP16 K/V rows stored at `pos` identical, and the head counters back at zero. With the SwiGLU output put back at `+H` (a test-only variant), the three H < D shapes fail: 604, 4,873 and 1,517 input bytes overwritten.
- **`test_splitk`:** 80/80 pass. It runs `k_gemm_imma_64x128_sk_q8_0`, `k_gemm_q4_k_hmma_sk` and `k_gemm_q6_k_hmma_sk` against the unsplit kernels on synthetic data, with the residual add, at B = 1, 63, 64, 65, 127, 128, 129, 511, 512 and 513 in 512-token chunks: Q8_0 M = 1,024 at K = 2,048 and 3,072, Q4_K at K = 2,048 and 3,072 and with output stride 1,536, Q6_K at K = 3,072, and the `Qwen3-0.6B` and `Qwen3-4B` V shapes (output strides 4,096 and 6,144). The worst |split - unsplit| over the largest |unsplit| of the batch is 4.2e-7 on Q8_0, 3.2e-6 on Q4_K and 3.5e-6 on Q6_K (limit 1e-5); floats outside the output are unchanged and the tile counters are back at zero after every batch. Q6_K weight rows in the test start every 32 bytes, as `gguf_loader.asm` pads them: the dense Q6_K GEMMs load weights with `LDG.E.128`, so an unpadded 210-byte block stride faults with Xid 13 Misaligned Address.
- **`asm-llm-gpu-os` (standalone, `-p ... -n 64 --tokens`):** generated token IDs identical to `asm-llm-gpu` in 24/24 runs: `Qwen3-0.6B-Q8_0`, `Qwen3-0.6B-Q4_K_M` and `Qwen3-4B-Q4_K_M`, two prompts, `--kv-fp16`/`--kv-fp32`, batched and `--pp-serial`. 0 Xid. Its PID 1 boot path is not tested on a 5090.
- **`q4k/test_q4k_bench --test-only`:** 33/33 pass against the FP64 CPU reference (25 synthetic, 8 real `Qwen3-4B-Q4_K_M` tensors). Decode GEMV errors match the RTX 3090 table in `q4k/README.md` (for example `k_matvec_q4_k` `max_abs` `0.000019` / `0.000031`).
- **`verify_gguf.py` on `Qwen3-0.6B-Q8_0`** (llama.cpp `45b8962` CPU build as reference): token parity with `llama-tokenize` (7 prompts); `"The capital of France is **Paris**."` token-identical to `llama-cli` in all four modes (`--kv-fp16`/`--kv-fp32`, batched/`--pp-serial`); incremental chat 3/3; needle at 4,115 and 8,210 tokens; seeded sampling; warp greedy prefix 32/32. 0 Xid.
- **`verify_gguf.py` on Q4_K_M:** `Qwen3-0.6B-Q4_K_M` passes parity, incremental, both needles and sampling. Its warp check stops at a greedy prefix below 32, and so does `Qwen3-4B-Q4_K_M`'s. `Qwen3-4B-Q4_K_M` passes sampling, and its batched parity check fails at token 5 (`Paris.` vs `**Paris**.`; `--pp-serial` matches). Across the five Q4_K splits from `llama-cli` (parity and warp prompts, batched and serial), the engine's token is llama.cpp's top-1 or top-2, with the top two 0.10 to 0.69 nats apart. In 4 of the 5 the engine picks `llama-server`'s top-1, which there disagrees with `llama-cli`: llama.cpp's batched and token-by-token paths split at the same token.
- **Determinism:** greedy token IDs over 64 tokens, `--kv-fp16`, on four prompts: the short and primes prompts from `kernels/sm86/dense/README.md`, a 41-token CPU-pipeline prompt, and a 779-token prompt (55 sentences; prefill chunks of 512 + 267). 10/10 batched + 2/2 `--pp-serial` runs identical on `Qwen3-0.6B-Q8_0`, `Qwen3-0.6B-Q4_K_M` and `Qwen3-4B-Q4_K_M`. These four prompts never caught the 3.4/3.6 failure; the 25-sentence prompt does. With 3.4 to 3.6 in place, `Qwen3-4B-Q4_K_M` on the 19-, 25- and 55-sentence prompts gives one token stream in 160/160 runs each, 0 Xid.
- **Batched vs `--pp-serial`:** on 3 of those 4 prompts the greedy streams split at token 21, 0 and 26. At each split, llama.cpp's own top two candidates are 0.13, 0.03 and 0.02 nats apart, and batched picks llama's top-1 in 2 of 3. At the token-21 split, llama.cpp's CPU backend picks the batched token and its CUDA backend picks the serial one. These are near-ties between Q8 activations and FP32, not an SM120 fault. Not checked on an RTX 3090. Since the split-K GEMMs, the token-26 split (the 779-token prompt on `Qwen3-0.6B-Q8_0`) is gone: batched gives the serial stream.
- **Against llama.cpp CUDA:** the `verify_gguf.py` parity and warp checks also pass with the `build-cuda` llama.cpp tools.

### Benchmarks

`asm-llm-gpu --kv-fp16 --max-seq 8192 --bench-pp 512 --bench-tg 128`, median of three interleaved rounds (they agree within 0.3%). Reference: llama.cpp `45b8962` CUDA build (`-DCMAKE_CUDA_ARCHITECTURES=120`), `llama-bench -ngl 99 -p 512 -n 128 -r 3`, same GPU.

| Model | `asm-llm-gpu` pp512 | llama.cpp pp512 | `asm-llm-gpu` tg128 | llama.cpp tg128 (depth 0 / 512) |
|---|---|---|---|---|
| `Qwen3-0.6B-Q8_0` | 120,454 | 68,518 ± 5,263 | 1,259.8 | 947.0 ± 2.2 / 910.2 ± 4.1 |
| `Qwen3-0.6B-Q4_K_M` | 107,179 | 66,159 ± 5,882 | 1,153.9 | 1,024.0 ± 2.7 / 987.0 ± 3.5 |
| `Qwen3-4B-Q4_K_M` | 22,296 | 22,785 ± 673 | 402.4 | 391.5 ± 0.5 / 379.2 ± 0.6 |

On the RTX 3090 this engine beats llama.cpp CUDA. On the 5090 it reaches 176%, 162% and 98% of llama.cpp on pp512. `--bench-tg` decodes after the 512-token prefill, so its fair reference is llama.cpp's tg128 at depth 512 (`llama-bench -fa 1 -ctk f16 -ctv f16 -d 512`): 138%, 117% and 106%. Before the prefill changes below, pp512 was 63,107, 53,713 and 16,984 and tg128 718.4, 649.3 and 331.3 (same session); before the decode changes, tg128 was 593.6, 487.0 and 259.0. The pp512 gain from the first port (21k on 0.6B Q8_0) to 63k was host-side: v05 shadows built in cached memory (`773f55f`) and copied with 32-byte moves. Apart from decode attention, prefill attention, the two Q8_0 quantizing kernels and the split-K GEMMs (below), the schedules are SM86 schedules with only the pads they need to be correct, and only the K-quant tile and split-K selectors were retuned for 170 SMs. The perf banner still reads "RTX 3090, pure SM86 SASS".

### Decode attention

Five SM120-only changes to `k_fused_qk_rope_gqa*_f16` (FP16 cache), plus one to the SwiGLU matvec that moves the same column. SM86 bytes do not change. tg128, median of three interleaved rounds per step:

| Step | `Qwen3-0.6B-Q8_0` | `Qwen3-0.6B-Q4_K_M` | `Qwen3-4B-Q4_K_M` |
|---|---|---|---|
| Before | 590.7 | 483.5 | 258.2 |
| Four timesteps in flight | 709.9 | 567.1 | 286.3 |
| Constants before the `sin` load | 711.8 | 568.4 | 286.7 |
| Q8_1 output for a K-quant O-proj | 712.3 | 604.8 | 302.4 |
| SwiGLU Q8_1 output for the down-proj (FFN) | 711.9 | 631.5 | 323.6 |
| `V_cur` loaded with `K` | 715.0 | 633.6 | 324.2 |
| KV range split across CTAs | 717.8 | 648.3 | 331.0 |

The last three rows come from one session, in which the previous row measured 712.4, 604.8 and 302.3. The split pays off with depth. tg128 after a `--bench-pp` prefill of that depth, mean of two interleaved rounds, before and after the split:

| Depth | `Qwen3-0.6B-Q8_0` | `Qwen3-0.6B-Q4_K_M` | `Qwen3-4B-Q4_K_M` |
|---|---|---|---|
| 1,920 | 570.1 -> 678.9 | 516.0 -> 619.1 | 282.1 -> 316.1 |
| 4,000 | 438.6 -> 631.0 | 406.2 -> 579.0 | 237.0 -> 296.7 |

- Each warp handles timesteps t, t+16, t+32 and t+48 per iteration, with the four dot reductions and the `EX2`s interleaved; the old loop finishes the rest. Registers go from 48 to 96. The summation order changes, so some Q4_K_M greedy continuations change after tens of tokens. Against llama.cpp on the four determinism prompts the matched prefixes are unchanged except one `Qwen3-0.6B-Q4_K_M` batched prompt (36 to 28 tokens).
- On SM120 `S_MOV_C0` is an `LDC` plus a `NOP` waiting on scoreboard 5, which the `sin` table `LDG` also sets. The QK-norm constants now load before the table loads, so the norm no longer waits for a global load it does not need.
- With a K-quant O-projection, warp 0 of each head quantizes its 128 outputs to Q8_1 with `k_quant_q8_1_vec`'s layout, summation order and rounding, and the graph drops that node (72 to 36 `k_quant_q8_1_vec` launches per token on `Qwen3-4B-Q4_K_M`). Output is bit-identical.
- Not attention: `k_matvec_swiglu_q4_k_q8_1` quantizes its output for the down-projection the same way. The last CTA of each 32-row block, found with an `ATOMG.INC` counter, reloads the block and quantizes it. It writes the block after the D-wide post-norm input it reads (`PX_Q8 + D`, `PX_SC + D/4`), since other CTAs of the same launch may still be reading that input. Decode on the Q4_K_M models then runs no `k_quant_q8_1_vec` (36 to 0 per token on `Qwen3-4B-Q4_K_M`). Output is bit-identical.
- Warp 1 issues its two `V` loads with its `K` loads, before the K-norm and RoPE, instead of after them. Output is bit-identical.
- `gpu_forward` picks a power-of-two split count per token: at most 8, with heads x splits <= 128 and heads x splits x 8 <= pos. It writes the count and the per-split chunk of past timesteps to the state block, and rewrites the attention grids when the count changes. Each CTA takes one chunk, and the last CTA of each head (an `ATOMG.INC` counter) merges the partial softmax states in split order, so the result does not depend on which CTA finishes last. Splits start at depth 256 on `Qwen3-0.6B` and 512 on `Qwen3-4B`. Past that depth the summation order changes, so some greedy continuations change (of the four determinism prompts, the 779-token one on the Q4_K_M models). 3.9 explains why the chunk comes from the host.

### Prefill

Six SM120-only changes, found with per-kernel `PROFILE_QMD` profiles at pp512 and pp2048. SM86 bytes do not change. pp512 / tg128 after it, median of three interleaved rounds, all seven builds in one session:

| Step | `Qwen3-0.6B-Q8_0` | `Qwen3-0.6B-Q4_K_M` | `Qwen3-4B-Q4_K_M` |
|---|---|---|---|
| Before (`4fe0574`) | 63,107 / 718.4 | 53,713 / 649.3 | 16,984 / 331.3 |
| Attention K/V tile in one round trip | 69,776 / 718.7 | 58,402 / 649.1 | 17,545 / 331.5 |
| K-quant GEMMs on the 64x64 tile | 69,800 / 718.7 | 59,883 / 648.9 | 18,992 / 331.3 |
| Packed chains out of uncached memory | 76,597 / 718.0 | 65,042 / 649.4 | 19,628 / 331.5 |
| State block in VRAM | 88,913 / 741.6 | 78,299 / 664.5 | 20,807 / 334.1 |
| Constant bank 0 from VRAM | 105,480 / 1,259.2 | 93,040 / 1,156.4 | 22,052 / 401.8 |
| Q8_0 quantizing kernels, four loads in flight | 107,207 / 1,259.0 | 92,988 / 1,154.5 | 22,067 / 401.7 |

pp2048, mean of two interleaved rounds, before and after: 41,463 -> 84,310, 37,289 -> 75,219 and 13,749 -> 20,621 (tg128 after it 671.8 -> 1,127.2, 613.7 -> 1,053.4 and 314.6 -> 383.6).

- `k_causal_gqa_hmma_batch*` with the FP16 cache staged each 16-key K and V tile through eight `LDG.E.128` -> `STS.128` steps, each load waiting for the previous store to read its registers. The four K loads and four V loads now issue together, then the eight stores. Attention on 0.6B Q8_0 goes from 68 to 41 us per layer at pp512 and from 224 to 86 us at pp2048.
- The 2-register reserve (3.3) leaves the 64x128 HMMA tile (256 threads, 128 + 2 registers) one CTA per SM, so SM120 always takes the 64x64 K-quant tile above 64 tokens. SM86 keeps its selector.
- SM120 launches the v05 shadows, so the packed v03 chains are host-side staging that each chunk patches and `chain_to_v5` converts. They now sit in cached sysmem and the shadows in write-combined sysmem. CPU caching follows `NVOS32_ATTR_COHERENCY` at allocation (`NVOS33_FLAGS_WC` on the map left them uncached), so `gpu_alloc` has an SM120-only `GPU_ALLOC_SYS_WC`. Patching plus `chain_to_v5` per chunk drops from 0.72 to 0.09 ms on 0.6B Q8_0. Mapping all of SYS_CTRL cached was as fast for prefill but cost 1% of tg128.
- The state block (token, pos, batch_B, ...) moves to a 4 KiB VRAM page with a write-combined BAR1 map. Kernels read it with `LDG`, and from uncached sysmem each read crossed PCIe: `k_rmsnorm_quant_q8_batch` cut short right after its batch_B load already took 12.1 of its 13.3 us.
- Each chain QMD's `CONSTANT_BUFFER_0` points at a VRAM copy of its slot's constant bank, written once at the end of the bake; the sysmem slots stay the host-side source. `k_rmsnorm_quant_q8_batch` cut short after one `c[0x0]` read took 6.4 us per call, against 1.0 us when it exits at entry. Decode runs the same chains, which is why tg128 gains 70%, 74% and 20%.
- `k_rmsnorm_quant_q8_batch` and `k_swiglu_quant_q8_batch` take four elements per thread per loop trip, all loads issued first, then fall back to the one-element loop. Output is bit-identical.

Each step gives the same greedy hashes on the four determinism prompts as the step before, on every model whose kernels it changes. Where pp512 time went after these six (`PROFILE_QMD`, one chunk, first to last completion): 0.6B Q8_0 4.63 ms, 68% IMMA GEMMs and 19% attention; 0.6B Q4_K_M 5.36 ms, 73% HMMA GEMMs and 16% attention; 4B Q4_K_M 22.78 ms, 88% HMMA GEMMs.

### Split-K prefill GEMMs

On `Qwen3-0.6B` the M = 1024 GEMMs (O, down, and the Q4_K_M model's separate Q6_K V) left most SMs idle: 64 CTAs of the 64x128 IMMA tile (one per SM) on Q8_0, 128 CTAs of the 64x64 HMMA tile (three per SM) on Q4_K_M. SM120-only kernels `k_gemm_imma_64x128_sk_q8_0`, `k_gemm_q4_k_hmma_sk` and `k_gemm_q6_k_hmma_sk` split K in two (grid depth 2, `ctaid.z` takes a fixed half of K). Each CTA stores its fp32 partial tile to a scratch buffer, then `MEMBAR.ALL.GPU`, `BAR.SYNC` and one `ATOMG.INC` per tile; the last CTA of each tile adds the two partials in split order, then Y. The sum does not depend on which CTA arrives last. The bake splits a GEMM only when M <= dim, the doubled grid still fits in one wave (170 CTAs of the 64x128 tile, 510 of the 64x64 one), and the K blocks divide evenly; `Qwen3-4B-Q4_K_M` qualifies only for its Q6_K V GEMMs. The new kernels have their own copies of the bodies; the plain kernels are byte-identical. The partials and tile counters share one VRAM buffer that `splitk_scratch` allocates when the bake first splits a GEMM: min(dim, 2,048) columns (the widest output the split test accepts), at most 8 MiB. Under `--pp-serial`, for a model `gpu_prefill_batch` runs serially, or when no GEMM splits, nothing is allocated; when the allocation fails, every GEMM bakes unsplit and the model still loads (`-DSPLITK_FORCE_ALLOC_FAIL` forces that for testing). pp / tg128 after it, median of three interleaved rounds, one session:

| | `Qwen3-0.6B-Q8_0` | `Qwen3-0.6B-Q4_K_M` | `Qwen3-4B-Q4_K_M` |
|---|---|---|---|
| pp512 before (`e522fae`) | 107,132 / 1,258.6 | 93,107 / 1,154.9 | 22,021 / 401.2 |
| pp512, Q8_0 split | 120,007 / 1,259.1 | 93,127 / 1,150.9 | 21,985 / 402.0 |
| pp512, Q4_K / Q6_K split | 120,169 / 1,258.6 | 106,841 / 1,152.0 | 22,176 / 401.5 |
| pp2048 before -> after | 83,860 -> 91,532 | 74,844 -> 83,429 | 20,425 -> 20,581 |

Per call at pp512 on `Qwen3-0.6B-Q8_0`, O 22.1 -> 15.2 us and down 32.1 -> 20.7 us (chain 4.63 -> 4.15 ms); on `Qwen3-0.6B-Q4_K_M`, O 26.7 -> 18.6-18.9, down 39.8 -> 26.4 (Q4_K) and 45.0 -> 27.7 (Q6_K), V 15.8 -> 12.9 us (chain 5.35 -> 4.68 ms); on `Qwen3-4B-Q4_K_M`, V 35.9 -> 25.1 us. Three splits for the K-quant down GEMM measured slower than two. Splitting changes the summation order, so greedy continuations change on the 0.6B models (`Qwen3-0.6B-Q8_0`'s 779-token prompt now gives the `--pp-serial` stream) and on `Qwen3-4B-Q4_K_M`; parity, needles and sampling results stay as listed above, and 40 runs of each of the 8-, 19- and 55-sentence prompts give one stream per prompt.

The first batched reduce read a row pointer one cycle after the `IADD3` that advanced it, so it redid the first half of the rows (nondeterministic output). 3.2's ALU latency of 5 applies; the fix is the stall, not a new rule.

### Decode at depth 512

`PROFILE_QMD` over 128 decode tokens after a 512-token prefill: embedding to argmax takes 0.784, 0.852 and 2.476 ms per token on the three models, and the plain build's wall time per token is only 10-16 us longer, so decode is bound by the GPU chain. The LM heads stream weights at 1.69 TB/s (the 5090 peaks at 1.79). One `Qwen3-0.6B-Q8_0` layer moves 16.7 MB in 24.4 us (0.68 TB/s); at the LM head's rate that would take 9.9 us, so each of its five dependent nodes costs about 2.9 us beyond its bytes (launch dependency, ramp and tail on small grids). On the Q4_K_M models `k_rmsnorm_q8_1` is 15% (0.6B) and 7% (4B) of the chain for almost no bytes; Q8_0 fuses the norm into its matvecs. `Qwen3-4B-Q4_K_M` as a whole streams its 2.49 GB per token at 1.0 TB/s.

---

## 6. `qwen35-moe` Pack

```sh
make TARGET=nvidia-gb20x
# or directly:
make -C kernels/sm86/qwen35-moe SASS_DEFINES=-DSASS_SM120
```

The pack keeps its SM86 schedules. An SM120 build differs only in the changes below, each gated by `SASS_SM120` or a macro that is a no-op on SM86 (`PAD120`, `RB120`, `WB120`). Every SM86 object and `qwen35` is byte-identical to the build before them, `.rodata` included.

- **Build:** `00-engine/Makefile` passes `SASS_DEFINES` to `kernels/sm86/qwen35-moe`, `targets/nvidia-gb20x.mk` removes `qwen35` from `UNPORTED_BINS`, and `build/sass.flags` rebuilds `main.o`, `kernels.o` and `nvrm.o` when the defines change, as in dense.
- **Encodings (section 2):** the pack's own `S_LDG_E_U8` uses the URZ descriptor, and `S_IMIN_U32_R` emits `VIMNMX.U32`. Both are checked with `nvdisasm -b SM120`.
- **QMD v05 (section 4):** `host_device.asm` allocates a BAR-mapped v05 shadow pool beside `qmd_pool` (4 MiB), `dec_pool` (2 MiB) and, in `host_qwen4.asm`, the MTP verify block. `qmd5_sync` runs `gpu_qmd_to_v5` over the written slots after `flush_graph` and both bakes, and again on the slots that `run_decode_pool` and `run_static_pool` patch. Submit adds the shadow delta to the root.
- **3.2:** 41 ALU-to-ALU pairs padded with `PAD120`. The fault that found them: `k_conv4_l2_fused`'s loop counter (`IADD3` -> `ISETP` at 4 cycles) read the old count, so the loop did not end. The GPU raised Xid 31 (MMU read fault) on every run.
- **3.6:** `CCTL.IVALL` at the entry of every prefill GEMM: the 64x64 HMMA setup (Q8_0, F32, Q5_K, Q6_K, BF16), the grouped MoE gate/up, down and IQ4_XS GEMMs, and the three Q8_0 IMMA tiles.
- **3.7 and 3.8:** read barriers on the `STS` before each reduction `BAR.SYNC` (norms, head norms, attention merge, argmax, router, MoE bucket scans, GEMM transposes) and on loop-carried `STG`/`LDG` registers, with the wait placed before the overwrite. `audit_sass.py --sm120` went from 1,084 late reads in 37 kernels to 0.
- **3.9:** `k_moe_scatter_add`'s loop guard issued 8 cycles after its `ISETP`; it now issues 13 cycles after.

Live RTX 5090 results (`Qwen3.5-0.8B-GGUF` Q8_0 / Q4_K_M and `Qwen3.5-35B-A3B-GGUF` Q4_K_M):

- **Static checks:** `nvdisasm -b SM120` 0 errors over 127 kernels (28,332 slots). `audit_sass.py --sm120` and the #167 guard audit: zero late register reads, zero guards under 13 cycles.
- **Answers:** all three models give `The capital of France is **Paris**.` with `--no-think`.
- **Token parity** against llama.cpp `45b8962` CPU (`llama-server`, greedy, same input IDs, 32 tokens): 0.8B Q8_0 thinking and no-think 32/32, 0.8B Q4_K_M no-think 32/32 and thinking 26/32. The 35B no-think matches 32/32, thinking 21/32. A 727-token prompt (two prefill chunks) matches 32/32 on both 0.8B files and 19/32 on the 35B. Each split is a near-tie (0.06 to 0.19 logit apart).
- **Determinism:** 20 runs per model on the 727-token prompt give one FP32 logits hash and one 32-token greedy hash per model. 0 Xid.

`--bench` median of three runs against `llama-bench -ngl 99 -p 512 -n 128 -r 3` (llama.cpp `45b8962` CUDA build, median sample), same GPU:

| Model | `qwen35` pp512 | llama.cpp pp512 | `qwen35` tg128 | llama.cpp tg128 |
|---|---|---|---|---|
| `Qwen3.5-0.8B-Q8_0` | 46,269 | 54,219 | 1,034.5 | 816.0 |
| `Qwen3.5-0.8B-Q4_K_M` | 10,733 | 53,635 | 949.4 | 894.1 |
| `Qwen3.5-35B-A3B-Q4_K_M` | 10,627 | 13,674 | 364.2 | 294.5 |

### SM120 `qwen35-moe` Prefill & Decode Switchover (`host_graph.asm`, `host_device.asm`, `p20_flags.inc`)

Each optimization group carries a compile-time bisect flag in `p20_flags.inc` (`-DNO_P20..P23`, `-DNO_D2..D8_*`; default-off / opt-in cuts: `P20_MOE_UNROLL`, `P20_IMMA_64X64`, `P22_MOE_CFG21`, `P22_SSM_SK4`, `D6_LMHEAD_LTC256`, `D8_DELTA_HEADNORM`). Default SM86 `qwen35` `.rodata` (`f56f178e...`) remains byte-identical. `kernels.o` (`9759ef45...` before the Qwen4 changes below) differs only in NASM's macro-local label numbers (`..@N`), because `k_flash256_half` is now emitted through the `FLASH_*` macros it shares with `k_flash256_decode`; every section and named symbol is unchanged.

- **Prefill (`kernels_sm120_prefill.asm`, P20-P23, RoPE cache):** dispatches Q4_K / Q5_K / Q6_K / F32 split-K HMMA prefill tiles (removing the per-token GEMV fallback on dense Q4_K layers), Chunkwise WY DeltaNet (`C=32` HMMA), 5-CTA `BN=32` FP16-X grouped MoE HMMA, fused RMSNorm+Q8_0 packing, non-split-K FP16 router with shared-expert gate row, 4-warp shared-KV `k_flash256_half_4w`, SM120 L2 cache policies (`SASS_SM120_L2POL`: `UR8:UR9=0x12f00000` L2EF + `LTC256B` weights, `UR4:UR5=0x14f00000` L2EL `ssm_state`), and a 1,024-position RoPE cos/sin table precomputed at `graph_alloc`.
- **Decode (`kernels_sm120_decode.asm`, `CWD_MEMBAR=L1_NONE`, D2-D8):** sets `CWD_MEMBAR_TYPE=L1_NONE` on intermediate QMDs, mirrors the two patchable v03 QMDs in host RAM to eliminate BAR readbacks during `run_decode_pool`, fuses MoE gate/up + shared expert + Q8_1 `sup` output, dispatches Q5_K x Q8_1 DP4A MoE down, 130-CTA BF16 router + post-attention norm publish, `K=4096` 24-warp L2-cached Q8 GEMV, conv4+SiLU+L2 inside the delta step, and QK-norm/RoPE inside decode attention.
- **Live RTX 5090 verification (`620.73.04`, `--bench`, 0 Xids):**
  - `Qwen3.5-0.8B-Q8_0`: `107,869 tok/s` pp512 (`2.33x` vs `46,269` baseline), `1,294.7 tok/s` tg128 (`1.25x` vs `1,034.5` baseline), deterministic greedy match across repeated runs.
  - `Qwen3.5-0.8B-Q4_K_M`: `76,744 tok/s` pp512 (`7.15x` baseline, `1.43x` llama.cpp), `1,193.8 tok/s` tg128 (`1.34x` llama.cpp).
  - `Qwen3.5-35B-A3B-Q4_K_M`: `20,357 tok/s` pp512 (`1.92x` baseline, `1.49x` llama.cpp), `488.4 tok/s` tg128 (`1.34x` baseline, `1.66x` llama.cpp).
- **Long-prompt prefill check:** `tests/test_long_prefill.py` (`make test-long-prefill`) compares next-token logits of a ~1K-token prompt between the default prefill chunk and `--prefill-chunk 64`, so the batch > 192 IMMA paths (P20-P23) are checked against the small-batch ones. It caught the `P21_IMMA_MULTI` host bug fixed in #316 (`p21_imma_multi` quantized `imma_sc` instead of `sx_norm`): cosine 0.31 on Qwen3.5-0.8B and 0.80 on Qwen4 with `--ple-gguf`, garbage Qwen4 text from ~1K tokens and an MTP segfault at 32K. `test_parity.py` prompts are below the 192-token threshold.
- **Qwen4 and MTP decode (SM120 unless noted, RTX 5090 Laptop, driver `620.85.02`):**
  - `k_ple_gate_bcast`: the `FMNMX` read its clamp constant 4 cycles after the `MOV` (3.2), so Qwen4 with `--ple-gguf` gave a different stream from run to run.
  - MTP greedy decode matches `--no-mtp`: the batch-2 verify graph takes the same kernels and reduction order as batch-1 decode (per-token router and GEMVs; `k_conv4_l2_dec` in the GDN snapshot, as D2 does), and the decode graph is rebuilt for long context at the position where attention switches to stripes (512). `tests/test_mtp.py` (`make test-mtp`) checks 7 prompts with FP16 and FP32 KV. SM86 keeps main's MTP host path: batched verify, the 1024 rebuild position, `ple_prev` restored with the snapshot (its preprocessed host differs from main only in inert data, labels and a larger MTP QMD pool).
  - The verify GEMVs read each weight once for both tokens (`kernels_mtp_pair.asm`: Q8_0 dp4a, Q5_K, Q6_K) and keep the single-token summation order. `emit_decode_quant` checks the quantized length only above batch 1; the SM120 inline-Q8 writers set it to 0, so a batch above 1 quantizes again.
  - The block-40 MTP prefill bridge runs 512-token chunks instead of 64; the 511-pair chunk is padded with a placeholder pair so flash prefill gets multiples of 16.
  - Decode attention from position 512 with eight query heads per KV head: `k_flash256_decode` takes one CTA per KV head and key stripe, so each key is read once instead of eight times (Qwen4 and Qwen3.5-35B). Stripes are fixed 64-key groups, so a query gives the same bits alone or next to another.
  - `k_moe_gate_up_swiglu_iq4xs_pairs` decodes IQ4_XS gate/up eight weights at a time; the hyper-connection down and inject GEMVs take four warps per row.

  `--bench` median of three interleaved rounds, and decode after a long prompt (median of three; decode is the difference of two wall times, so those rows vary by up to 10% between runs), against `origin/main` with the default `P21_IMMA_MULTI` (`main`, before the #316 fix) and with it off (`main -P21`); `this` includes the #316 fix; Qwen4 with `--ple-gguf`:

  | Case | `main` | `main -P21` | this |
  |---|---|---|---|
  | Qwen4-35B-A3B UD-IQ4_XS pp512 / tg128, no MTP | 4,599 / 137.0 | 4,589 / 137.0 | 4,849 / 162.2 |
  | Qwen4 pp512 / tg128, MTP | 4,209 / 83.2 | 4,192 / 83.1 | 4,611 / 104.0 |
  | Qwen4 32K prompt, prefill s / decode tok/s, no MTP | wrong output | 13.9 / 83.9 | 14.0 / 138.6 |
  | Qwen4 32K, MTP | segfault | 15.6 / 102.3 | 14.6 / 188.8 |
  | Qwen4 60K, no MTP | wrong output | 28.9 / 62.7 | 28.9 / 127.1 |
  | Qwen4 60K, MTP | segfault | 33.8 / 86.5 | 30.5 / 175.3 |
  | Qwen3.5-35B-A3B Q4_K_M pp512 / tg128 | 8,323 / 245.9 | 8,100 / 245.8 | 8,443 / 245.5 |
  | Qwen3.5-35B 32K (`--max-seq 40000`), prefill s / decode tok/s | 10.9 / 116.3 | | 11.4 / 200.0 |
  | Qwen3.5-0.8B Q8_0 pp512 / tg128 | 57,479 / 792.1 | 53,490 / 791.5 | 54,954 / 789.7 |

  Qwen3.5-35B with `--max-seq 65536` fails VRAM allocation on `main` and here.

- **Blackwell QMD v5 Hardware PDL (`bake_dec_pdl`, `S_PREEXIT` `0x782d` / `S_ACQBULK` `0x782e`, `-DNO_D8_PDL` opts out):** overlaps tail execution of parent QMD `i` with independent weight/norm/state pre-loads in whitelisted child QMD `i+1` via CWD latch arrive/wait + shader/tex acquire invalidation. **Last-node and aborted-chain behavior:** `bake_dec_pdl` iterates only `i = 0 .. dec_tot_cnt - 3` (child `<= dec_tot_cnt - 2`) and skips both `dec_fwd_cnt - 1` (as parent) and `dec_fwd_cnt - 2` (so `dec_fwd_cnt - 1` is never a PDL child whose latch wait bits could be wiped on relink), and keeps the per-token re-synced tail QMD (`dec_tot_cnt - 1`) completely outside PDL. `CWD_MEMBAR_TYPE = L1_MEMBAR` (`0x00030000`) is required on PDL parents so L1 stores drain to L2 before `ARRIVE_AT_LATCH` releases the child's `ACQBULK` (verified on RTX 5090 `Qwen3.5-35B-A3B-Q4_K_M`: `481.2 -> 513.9 tok/s` tg128 with exact greedy parity vs `-DNO_D8_PDL`, whereas dropping `L1_MEMBAR` to `L1_NONE` causes greedy divergence) and no trailing child is left waiting on a latch. On early kernel exit without reaching `S_PREEXIT`, Blackwell hardware still signals the parent's CWD latch automatically at full grid completion (`PRE_EXIT_AT_LAST_CTA_LAUNCH`); on a channel fault/abort, RM tears down the compute channel with no persistent cross-launch latch state.


### Bare-Metal Zero-OS UEFI M5 (`baremetal/m5/`, `make -C baremetal m5hw`)

Cold-booting `bmb-m5hw` directly from UEFI on the RTX 5090 (no Linux, no Windows) fetches `Qwen3.5-35B-A3B-Q4_K_M` (22.02 GB) over LAN via UEFI SNP/iPXE, boots GSP-RM 610.43.02 through the FSP chain of trust, enables `PERF_BOOST_2X` P0 clocks, DMA-uploads weights into VRAM in `1,625 ms`, runs the SM120 `qwen35-moe` engine with VRAM-resident QMDs, `CWD_MEMBAR_TYPE=L1_NONE`, and Blackwell QMD v5 hardware PDL (`m5_bake_dec_pdl` in `bake_decode_pool`), serves OpenAI `/v1/chat/completions` on `:8080`, and cleanly unloads/halts GSP (`code 360`):

- **Throughput (RTX 5090, Zero-OS UEFI):** `pp512 = 20,371.73 tok/s` (`+0.07%` vs Linux SM120 peak), `tg64 = 519.98 tok/s`, `tg128 = 514.04 tok/s` (`-0.45%` vs Linux `516.38`), LAN non-stream `535.6 tok/s`, LAN SSE `532.8 tok/s` (`tests/m3_check.py` PASS).
- **Parity & Safety:** 32/32 bit-identical greedy tokens vs Linux SM120, `bmb_audit.py 9 --fw 610 --engine --blob` 0 failures, QEMU `m5sim` 6,663/6,663 VRAM QMDs / 0 sim errors, clean GSP unload (`MAILBOX0 80000000`, `CPUCTL 00000410`, `WPR2_HI 0/0`, `BUS_MASTER off`, `PCI cmd 0002`, 0 GPU faults, 0 Xids).

---

## 7. Remaining Work

1. Two untested ways to drop the `CCTL.IVALL` in 3.6: a latch pair (`ARRIVE_AT_LATCH_*` on the parent, `WAIT_ON_LATCH_*` + `LATCH_ACQUIRE_INVALIDATE_*` on the child, as CUDA programmatic dependent launch sets them), or ending the chain before the affected GEMMs and sending `INVALIDATE_SHADER_CACHES` from the pushbuffer, as NVK and tinygrad do.
1. `sass.py`: SM120 forms (URZ width, `BRA`, `VIMNMX`, `LDC`) and an SM120 latency model in `hazards.py`, so `make verify-sass TARGET=nvidia-gb20x` works.
2. `multi-arch` pack: same `SASS_DEFINES` route plus a latency audit, as `qwen35-moe` got in section 6. `qwen35-moe`: an HMMA prefill path for dense Q4_K tensors (section 6).
3. Prefill: attention still waits a global round trip per 16-key tile (no prefetch of the next tile). `Qwen3-4B-Q4_K_M` spends 88% of its chain in the FP16 HMMA K-quant GEMMs and needs an int8 path to go further. Why one uncached sysmem read cost a kernel 5 to 11 us is not measured.
4. Decode: fold `k_rmsnorm_q8_1` into the Q4_K/Q6_K matvecs, as `k_rmsnorm_matvec_q8_0` does for Q8_0 (57 and 73 nodes per token on the Q4_K_M models). The ~2.9 us per dependent node needs fewer nodes or the latch pair in item 1 to overlap a launch with its predecessor's tail. The four-warp Q4_K matvec reaches about 1.0 TB/s against the LM head's 1.69.
5. Bare-metal `baremetal/drivers/nvidia_gb20x/`: GSP-FMC boot, `0xCEC0`/`0xCAB5`, QMD v05_00.
