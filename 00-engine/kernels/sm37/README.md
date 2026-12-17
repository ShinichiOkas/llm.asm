# `kernels/sm37/`: Kepler GK210 kernel pack (Tesla K80)

The GPU kernels for `TARGET=nvidia-gk210`, the Tesla K80.

**Status:** one smoke kernel and eight inference kernels in a CPU-verifiable
pack. There is no driver or host inference path for GK210 here, and this pack
has not run on a physical K80.

| Kernel | Operation |
| --- | --- |
| `k_smoke` | `out[i] = i * 3 + base` |
| `k_embed_dequant` | Q8_0 embedding row to FP32 |
| `k_rmsnorm` | RMS normalization of one FP32 vector |
| `k_matvec_q8_0` | Q8_0 weights times an FP32 vector |
| `k_argmax_p1`, `k_argmax_p2` | Per-block argmax and the final reduction |
| `k_matvec_swiglu_q8_0` | `silu(W_gate x) * (W_up x)`, Q8_0 gate and up weights, one warp per row |
| `k_matvec_q8_0_4w` | Q8_0 weights times an FP32 vector, four warps per row, `K % 1024 == 0` |
| `k_fused_qk_rope_gqa` | One decode step of attention, head_dim 128: optional Q/K RMSNorm, NeoX RoPE, the KV-cache write at `pos`, and GQA attention over an FP32 cache, without bias |

The inference kernels take the same parameters, in the same order, as their
SM86 counterparts, from `c[0x0][0x140]`. `k_matvec_swiglu_q8_0` has a `u32` at
`0x164` that it does not read, so that `w_up` stays at the SM86 kernel's offset.
The mat-vec kernels accept `K = 0` and then read no weights or inputs.

| File | What it is |
| --- | --- |
| `sass_sm37.inc` | NASM macros that encode Kepler instructions, one per instruction form, plus the macros that lay out groups and control words |
| `kernels_sm37.asm` | The kernel pack: `sass_kernels_start`, one `k_*` symbol per kernel, `sass_kernels_end` |
| `kernels_sm37.ptx`, `reference_sm37.py` | PTX byte reference and independent NumPy results; verification only |
| `test_sass_sm37.asm`, `test_sass_sm37.sass` | Every macro with edge-case operands, and the same code in the SASS toolchain's text format |
| `test_kernels_sm37.py` | The checks below |

## Build and check

Built with NASM only, like the SM86 pack. The checks run on the CPU and need no GPU:

```sh
make -C 00-engine TARGET=nvidia-gk210                      # the pack, and the host programs without AVX
make -C 00-engine TARGET=nvidia-gk210 verify-static verify-sse2
PTXAS_SM37=/path/to/cuda-11.4/ptxas make -C 00-engine/kernels/sm37 test
make -C 00-engine TARGET=nvidia-gk210 verify-sass NVDISASM=/path/to/cuda-11.4/nvdisasm
```

The CPU-only helpers are `00-engine/bin/nvidia-gk210/asm-llm-server` and
`00-engine/bin/nvidia-gk210/llm-asm`. This profile does not build a GPU
engine or boot ISO. Its outputs and CLI object files are separate from
the default target.

- `make test` requires:
  - `k_smoke` to equal [`hello_sm37.sass`](../../tools/sass-toolchain/hello_sm37.sass), which the toolchain's tests hold to the bytes CUDA 11.4 `ptxas` emits;
  - with CUDA 11.4.152 `ptxas` and NumPy, the eight inference kernels to match
    the reference instruction and schedule bytes, and their emulator results to
    match independent NumPy calculations. The cases include both clamps of
    SwiGLU's exponent, attention at `pos` 0, below 16 and above it, groups of
    1, 2 and 4 heads, attention without the Q/K norm, and `K = 0`;
  - the test source to assemble to the same bytes as its listing;
  - bad operands to stop NASM.
- The emulator runs a block's threads in a fixed order and does not detect
  races on shared memory, so a kernel's barriers are checked by the `ptxas`
  byte comparison, not by the emulator runs.
- `verify-sass` decodes the pack with [`tools/sass-toolchain`](../../tools/sass-toolchain) and reassembles it to the same bytes. With `NVDISASM` it also requires CUDA 11.4 `nvdisasm` to agree on every word.

## Design and source credits

The existing [SM86 pack](../sm86/dense/kernels_sm86.asm) informed argument
order, launch dimensions, the one-warp-per-row Q8_0 reduction, and the
two-pass argmax, and for the later kernels the order of every FP32 operation
in SwiGLU, the four-warp merge and the fused attention. No SM86 SASS was
copied. The Kepler code originated in
[fork PR #13](https://github.com/dlworrell/llm.asm/pull/13) and
[fork PR #14](https://github.com/dlworrell/llm.asm/pull/14): the PTX here was
compiled with CUDA 11.4.152 `ptxas`, and its instructions and schedule bytes
were transcribed to NASM macro calls. `ptxas`, `nvdisasm`, and NumPy are
verification tools, not runtime dependencies. See the
[SM37 toolchain notes](../../tools/sass-toolchain/README.md#sm37-kepler-gk210-tesla-k80)
for the envytools opcode/field and KeplerAs scheduling-notation credits.

## Writing kernels

Each instruction macro takes its operands, then the instruction's schedule byte, then an optional guard (`PRED_P0` to `PRED_PT`, `PRED_NP0` to `PRED_NP6`):

```nasm
k_example:
    K_MOV_C0   R1, 0x44, 0x30              ; MOV R1, c[0x0][0x44]
    K_S2R      R0, SR_TID_X, 0x28
    K_EXIT     0x2e, PRED_NP0              ; @!P0 EXIT
    K_END_KERNEL                           ; BRA to itself, then NOPs to the end of the group
```

- Code is in 64-byte groups: one control word, then seven instructions. The macros insert the control words; the source lists only instructions.
- A label at the start of a group names the group's address, which is how `ptxas` branches to a group's first instruction.
- End every kernel with `K_END_KERNEL`, and put `K_ALIGN 256` before each kernel after the first. `K_PACK_END` after `sass_kernels_end` stops the build if a group was left open.
- What the schedule bits mean has not been established (see the toolchain README). Until it has, copy the schedule bytes `ptxas` emits for equivalent code; `sm37_reference.ptx` in the toolchain is the place for such reference kernels.
- Add a macro for a new instruction form with its encoding from `kepler.py`. Add a line for it to both test files.
