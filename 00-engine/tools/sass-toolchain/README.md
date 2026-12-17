# SM86 / SM89 / SM37 SASS toolchain

Assemble readable kernel source into little-endian 16-byte instructions, disassemble raw code back to editable source, and audit its scheduling on the CPU. The assembler and disassembler use Python 3 and the standard library. The encoding table covers the project's phase 07 and 08 kernels, with 115 operand forms on Ampere and four additional FP8 QMMA forms on Ada. Unsupported encodings produce an error at their byte offset. Kepler (`SM37`, the Tesla K80) has its own codec and source format, described under [SM37](#sm37-kepler-gk210-tesla-k80).

## Use

Run these commands from this directory. The sample computes one output per thread and reproduces the phase 07 hello kernel through its EXIT instruction.

```sh
python3 -B sass.py asm hello.sass -o /tmp/hello.bin
python3 -B sass.py dis /tmp/hello.bin
python3 -B sass.py verify /tmp/hello.bin
python3 -B sass.py verify ../07-gpu-sass ../08-qwen35-moe --json
```

The directory scan reads `.o` and `.bin` files recursively. For NASM host objects it uses GNU `nm` and `objcopy` to identify the SASS symbols and extract only the corresponding part of `.rodata`. It counts host-only objects separately. A raw file has one unnamed image entry, so its audit considers every instruction a potential control-flow entry. An object with symbols is analyzed from each kernel's own entry, with branches constrained to its extent.

Use `--arch SM89` on each command for Ada. The default is `SM86`. The Ada forms include the four E4M3/E5M2 input pairs for `QMMA.16832.F32`, with FP32 accumulation. The test suite includes a machine word emitted by CUDA 12.8 `ptxas -arch=sm_89`. [NVIDIA PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma)

## Source format

Write one instruction per line. A label names the current instruction address. `//` starts a comment. The assembler accepts NVIDIA-style operands, the two-operand `MOV` alias, predicate guards, byte addresses, decimal FP32 immediates, and hex FP32 bit patterns. Disassembly renders floating-point immediates in hex to preserve NaN payloads and signed zero. Branches use signed 50-bit byte displacements from the next instruction. Constant-bank addresses must be four-byte aligned.

```text
loop: LDG.E R8, [R2.64+0x10] | wr=1 stall=2
      MUFU.RSQ R10, R8        | wait=2 wr=0 stall=4
      FMUL R12, R10, 0.5      | wait=1 stall=4
      @P0 BRA loop            | stall=5
      EXIT                    | stall=5
```

| Schedule field | Accepted values | Default |
| --- | --- | --- |
| `stall` | 0–15 encoded stall cycles | 1 |
| `yield` | 1 requests yield, 0 sets the hardware no-yield bit | 0 |
| `wr`, `rd` | 0–5 are scoreboards, 6 is reserved, 7 or `-` means unused | 7 |
| `wait` | Six-bit mask, bit *i* waits on scoreboard *i* | 0 |
| `reuse` | Four-bit encoded operand-reuse mask | 0 |

Scheduling fields are explicit. An omitted field takes its default. The assembler preserves encodable reserved combinations so the verifier can diagnose the original bytes.

## Audit and differential checks

The verifier follows direct branches, conditional fallthrough and loop backedges to a fixed point. At joins it retains obligations from both predecessors. It applies the wait mask before checking the current instruction. Operand tracking includes vector loads/stores, 64-bit address pairs, predicate operands and matrix fragments.

| Level | Checks |
| --- | --- |
| Error | Project stall/yield rule, reserved barrier index, invalid register bundle, branch crossing a kernel boundary, or XU/SFU write-barrier reassignment before a wait |
| Warning | Possible reads or overwrites before scoreboard completion, untracked variable-latency results, simultaneous use of a read/write barrier, early consumption of a tensor result, or a wait on a barrier that the previous instruction set with stall 0 or 1 (`scoreboard-early-wait`: the barrier may not be set yet when the wait is checked) |
| Note | Potential register-bank contention when three distinct scalar ALU sources have the same parity |

The latency check uses the project's 24-cycle tensor issue-window estimate, permits accumulator forwarding and accounts for explicit stalls. The bank check uses a two-bank, two-read-port estimate. Actual operand-cache hits, hardware stalls and correlations between predicates can reduce these advisory counts. A static finding identifies a scheduling site. Measuring its effect on numerical results or throughput requires execution.

Pass `--nvdisasm /path/to/nvdisasm` for an independent check. For every slot, the verifier checks NVIDIA's offset and two hex words against the input, encodes the operands from NVIDIA's instruction text, and requires exact byte equality. It imports the schedule from the binary because the listing omits those fields. Separately it disassembles and reassembles the complete image with its own text codec. The tests include golden schedule words, backward branches and deliberately hazardous programs.

The CLI exits 0 after a completed audit with zero errors, 1 for audit findings at error severity, and 2 for malformed inputs, external tool failures or an empty inventory. Warnings and notes are available in either successful or failing audits. `--json` emits every finding with its kernel and byte offset, followed by totals.

## Reproduce on Linux

Use NASM, GNU binutils and NVIDIA `nvdisasm` with SM89 support. The helper assembles the three engine targets and the auxiliary hello and loader objects in a new output directory. It runs the unit suite, then checks both architectures and writes separate JSONL reports. All verification runs on the CPU.

```sh
NVDISASM=/usr/local/cuda/bin/nvdisasm python3 -B -m unittest -v
NVDISASM=/usr/local/cuda/bin/nvdisasm sh verify_repo.sh .. /path/to/new-output-directory
```

## SM37: Kepler GK210 (Tesla K80)

`--arch SM37` assembles, disassembles and verifies Kepler GK210 code, the first step towards a Tesla K80 target. Kepler code is a series of 64-byte groups: one scheduling control word, then seven 64-bit instructions. That layout has its own codec, `kepler.py`, with 944 instruction forms. They cover the instruction classes that token-decoding kernels need (`FFMA`, `FMUL`, `FADD`, `MUFU`, global and shared loads and stores, `SHFL`, `BAR`, `ISETP`, `BRA`, `EXIT`, `S2R`, `IMAD`, `ISCADD`) and every instruction CUDA 11.4 `ptxas` emits for the reference kernels in `sm37_reference.ptx` and the emulator's test kernels in `sm37_semantics.ptx`. `hello_sm37.sass` is a smoke kernel, `out[i] = i * 3 + base`, as `ptxas` compiles it; it assembles to the same 128 bytes.

```sh
python3 -B sass.py asm --arch SM37 hello_sm37.sass -o /tmp/hello_sm37.bin
python3 -B sass.py dis --arch SM37 /tmp/hello_sm37.bin
python3 -B sass.py verify --arch SM37 --nvdisasm /path/to/cuda-11.4/nvdisasm /tmp/hello_sm37.bin
```

### Source format

```text
      ISETP.GE.AND P0, PT, R0, c[0x0][0x150], PT  | sched=0x28
      @P0 BRA done                                 | sched=0x2c
      FFMA R5, R4, c[0x0][0x154], R2               | sched=0x20
done: EXIT                                         | sched=0x2e
```

- Operands, labels, guards and `//` comments are written as for the other targets. Mnemonics and operands are spelled as CUDA 11.4 `nvdisasm` prints them. For example, an `IADD` that negates a register is `IADD R0, -R1, R2`, but with a constant operand `nvdisasm` calls it `ISUB R0, c[0x0][0x140], R1`.
- Every instruction needs its schedule byte, `| sched=0xNN`; there is no default. The assembler packs each group's seven bytes into its control word, and the disassembler prints them back.
- Code starts on a 64-byte boundary. The assembler fills the last group with `NOP | sched=0x00`.
- Branch targets are byte addresses, encoded relative to the next instruction. A group's first instruction is reached through the group's own address, its control word, as `ptxas` does: a label on that instruction resolves to the group address. A numeric target of group + 8 is rejected.
- `FADD`, `FMUL`, `FFMA` and `FSETP` immediates hold only the top 20 bits of an FP32 value, so a constant that needs more is rejected; use `FMUL32I` or `MOV32I`. Disassembly prints these immediates as hex bit patterns.

### Schedule bytes

The toolchain stores each schedule byte exactly as written and does not interpret it. KeplerAs reads the bits as stall cycles (bits 0–3), a shared-memory barrier (bit 4), *no* dual issue (bit 5), a global-memory barrier (bit 6) and a texture barrier (bit 7). That reading has not been checked on a K80. There is therefore no hazard audit for SM37: `verify` reports no findings, and its JSON says `"audit": "not available for SM37"`. Until the reading is confirmed, `ptxas`'s own output for equivalent code is the reference for schedule bytes.

### Checks

`verify --arch SM37` requires every kernel to start a group. It disassembles each image and reassembles the text to the same bytes. With `--nvdisasm`, CUDA 11.4's `nvdisasm -b SM37` must agree on every control word, address and instruction word, and its text for each instruction must encode back to the same word. CUDA 12's `nvdisasm` does not decode SM37. `nvdisasm` prints any NaN as `QNAN` or `SNAN` without its payload, so those immediates are compared by sign. It also prints absolute shared-memory addresses unsigned; the codec accepts both spellings.

`ptxas` can end a kernel with a group of `BRA`-to-self and `NOP` padding that has no control word. It comes after `EXIT` and never runs. `nvdisasm` decodes it as eight instructions; `kepler.py` rejects it, and the tests remove it before comparing.

| Variable | Tool | What the tests check with it |
| --- | --- | --- |
| (none) | — | `ptxas`'s words for the smoke and decode-set kernels; byte-exact round trips of both and of random encodings of every form; that no two forms overlap; labels, groups and padding; malformed input |
| `NVDISASM_SM37` | CUDA 11.4 `nvdisasm` | 8 random encodings of every form, for each of three seeds (22,656 words): each must decode in `nvdisasm`, and its text must encode back to the same word |
| `PTXAS_SM37` | CUDA 11.4 `ptxas` | `sm37_reference.ptx` still compiles to the words in the tests, and all five kernels (36 groups) decode and reassemble to their own bytes; with `NVDISASM_SM37` also set, `nvdisasm` must agree on each kernel |

```sh
NVDISASM_SM37=/path/to/nvdisasm PTXAS_SM37=/path/to/ptxas python3 -B -m unittest -v test_toolchain.KeplerTests
```

The CI job `engine-sm37` runs these tests. It downloads `nvdisasm` and `ptxas` 11.4.152 from NVIDIA's redistributable archives (`cuda_nvdisasm`, `cuda_nvcc`), checked against the SHA-256 that NVIDIA publishes in `redistrib_11.4.4.json`. Neither tool is committed, linked or shipped.

The field positions started from the GK110 tables in [envytools](https://github.com/envytools/envytools) (`envydis/gk110.c`, MIT). Each was then confirmed by flipping every bit of `ptxas`-compiled instructions and reading `nvdisasm`'s text. [KeplerAs](https://github.com/xiuxiazhang/KeplerAs) (MIT) was read only for its notation of the schedule bytes. No code was copied from either.

### Emulator

`kepler_emu.py` runs SM37 code on the CPU, so that SM37 kernels can be tested without a K80. It needs NumPy (a test dependency only).

```python
import kepler_emu as ke

kernel = ke.load_cubin(open("k.cubin", "rb").read())["gemv_q8"]   # or code from sass.py asm
mem = ke.Memory()
x, out = mem.put(inputs), mem.alloc(4 * n)
emu = ke.Emulator(mem)
emu.run(kernel.code, grid=(3,), block=(192,), params=struct.pack("<QQ", out, x),
        shared=kernel.shared, banks=kernel.banks)
result = mem.get(out, np.float32, n)
```

- **Model.** Every thread of the grid runs, as NumPy arrays. At each step the threads at the lowest address run one instruction; threads that branch apart run their paths in turn and join again. `SSY` sets a reconvergence point for each thread, and an instruction with the `.S` flag (bit 22) sends its threads there after it runs. `BAR.SYNC` holds a block until every thread that has not exited waits at it.
- **Arithmetic.** Integers are exact. FP32 rounds to nearest even, `FFMA` once; `.FTZ` flushes denormal inputs and outputs, and a NaN result is `0x7fffffff`. `MUFU` computes each function exactly, with denormals flushed; `RRO` passes its operand through.
- **Memory.** `Memory` is one flat buffer at `0x3_ffff_c000`, so buffers cross a 4 GiB boundary and catch carries lost in 64-bit addresses. Constant bank 0 holds `%ntid` at `0x28`, `%nctaid` at `0x34`, the stack top at `0x44` and the parameters from `0x140`; `load_cubin` also reads a kernel's other constant banks and its shared-memory size.
- **Errors.** `EmulatorError` names the instruction and address. It is raised for anything the model does not cover, such as an unknown flag or mode, and for what the hardware leaves undefined: a register read before any write, an unaligned or out-of-bounds access, a shuffle from an inactive thread, threads of one block at different barriers, and a kernel still running after `max_steps`.
- **Not modelled:** timing and the schedule bytes, caches, atomics, `MUFU`'s error on the card, and texture loads other than `LDG`.

`test_kepler_emu.py` checks it. Without NVIDIA's tools it checks the arithmetic helpers against exact rational arithmetic, runs the smoke kernel, and checks each error. With `PTXAS_SM37` it compiles `sm37_semantics.ptx`, which applies PTX operations to edge-case inputs, runs the SASS, and compares every result with NumPy's evaluation of the PTX: bit for bit, except that any NaN matches any NaN, `min` and `max` may return either zero for +0 and −0, and `MUFU` results may differ by 2 ulps. It also runs the reference kernels, and checks that `ptxas` used each instruction a test is meant to cover.

```sh
PTXAS_SM37=/path/to/ptxas python3 -B -m unittest -v test_kepler_emu
```

`ptxas` 11.4 drops `.ftz` from `setp.f32` for `sm_37`, so `.FTZ` comparisons are modelled but not checked.

## Rig results

At base `97b9944`, all **14 tests passed**. CUDA 12.8.90 `nvdisasm -hex -b SM86` and `-b SM89` each agreed on all **29,958 instruction slots / 479,328 bytes**. All four SASS-bearing objects and 17 host-only objects were accounted for. Kernel counts include the copy of the Q4_K suite linked into the main engine.

| Object | Kernel entries | Instructions | Bytes checked | Error sites |
| --- | ---: | ---: | ---: | ---: |
| 07 integrated kernels | 58 | 13,760 | 220,160 | 0 |
| 07 hello | 1 | 17 | 272 | 0 |
| 07 standalone Q4_K | 11 | 2,944 | 47,104 | 0 |
| 08 Qwen3.5 | 71 | 13,237 | 211,792 | 61 |

Each architecture produced 61 error sites, 942 warnings and 410 bank-contention notes. All 61 errors are phase 08 XU/SFU barrier-reuse findings. The first example in each kernel is an adjacent pair of producers with the same write barrier and a zero wait mask on the second instruction.

| Kernel | Sites | First two producer offsets in the object image | Operation | Write barrier |
| --- | ---: | --- | --- | --- |
| `k_moe_grouped_q4k_hmma` | 6 | `0x2c4e0`, `0x2c4f0` | MUFU.EX2 | 3 |
| `k_moe_bucket_p3_scatter` | 1 | `0x31510`, `0x31520` | POPC | 2 |
| `k_attn_gate_256_prefill` | 54 | `0x324f0`, `0x32500` | MUFU.EX2 | 3 |

The full findings and build log are on the rig under `/mnt/nvme2/scratch/13-sass-toolchain/20261201T151222Z/` in `verified/SM86.jsonl`, `verified/SM89.jsonl` and `verification.log`.
