# SM37 (Tesla K80 / Kepler GK210): kernel status, roadmap, and sources

The goal is a Linux inference path for Tesla K80 hardware with a pre-AVX
host, without adding CUDA libraries to the shipped engine. This page covers
what is in `main` for that goal, what remains, and where the code came from.
Nothing here has run on a physical K80.

## What is in `main`

| Piece | Where | Evidence |
| --- | --- | --- |
| SM37 assembler and disassembler | [`kepler.py`](kepler.py), [SM37 section](README.md#sm37-kepler-gk210-tesla-k80) | Round-trips every form; CUDA 11.4 `nvdisasm` agrees on every word when `NVDISASM_SM37` is set. |
| CPU reference emulator | [`kepler_emu.py`](kepler_emu.py), [`test_kepler_emu.py`](test_kepler_emu.py) | Matches NumPy's evaluation of [`sm37_semantics.ptx`](sm37_semantics.ptx). Functional only: it does not model timing or shared-memory races. |
| `TARGET=nvidia-gk210` build profile | [`targets/nvidia-gk210.mk`](../../targets/nvidia-gk210.mk) | Builds the kernel pack and the SSE2 host programs; the GPU engines are not ported. |
| SSE2 host support | [`shared/f16_sse2.inc`](../../../shared/f16_sse2.inc) | CI runs the SSE2 build on an emulated Westmere CPU. |
| Kernel pack | [`kernels/sm37/`](../../kernels/sm37/README.md) | `k_smoke`, `k_embed_dequant`, `k_rmsnorm`, `k_matvec_q8_0`, `k_argmax_p1`, `k_argmax_p2`, `k_matvec_swiglu_q8_0`, `k_matvec_q8_0_4w`, `k_fused_qk_rope_gqa`. Byte-checked against CUDA 11.4 `ptxas` and checked in the emulator against NumPy. |

The kernel table in [`kernels/sm37/README.md`](../../kernels/sm37/README.md)
is the inventory of record; this page does not repeat it.

## Roadmap

Not in `main`; no implementation or hardware result is claimed for any item.
Each kernel lands as its own PR with the same `ptxas` byte checks and emulator
parity tests as the existing pack, and is then added to the kernel table.

1. **Remaining kernels:** Q4_K mat-vec, the FP16-cache and bias attention
   variants, prefill GEMM, and a standalone SwiGLU fallback.
2. **Emulated forward pass:** run a small model through the emulator in the
   host's launch order, compare each layer against the CPU reference within a
   documented tolerance, and compare the next tokens.
3. **One physical card:** a host driver path for GK210 (R470), the smoke
   kernel on a K80, then a first token. GK210 is not supported by nouveau.
4. **Scale out:** validate transfers, then a layer split across several
   GPUs. Bare-metal bring-up is a separate, later project.

## Sources

Only sources that `main`'s SM37 code or its tests depend on are listed.
None is a runtime dependency of a core binary.

| Source | Licence | How it was used |
| --- | --- | --- |
| [envytools](https://github.com/envytools/envytools) (`envydis/gk110.c`) | MIT | Starting point for the opcode and field positions in `kepler.py`. Each field was then confirmed with CUDA 11.4 `nvdisasm`. No code copied. |
| [KeplerAs](https://github.com/xiuxiazhang/KeplerAs) | MIT | Read for its notation of the schedule bytes. Its reading of the bits is not hardware-verified. No code copied. |
| NVIDIA CUDA 11.4.152 `ptxas` and `nvdisasm` ([redistributable manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_11.4.4.json)) | NVIDIA CUDA EULA | Test tools only. `ptxas` compiles the reference PTX whose instruction and schedule bytes the pack reproduces; `nvdisasm` checks encodings. CI fetches both and checks their SHA-256; neither is committed, linked or shipped. |
| llm.asm's [SM86 pack](../../kernels/sm86/dense/kernels_sm86.asm) and [host launch code](../../kernels/sm86/dense/gpu_model.asm) | MIT (this repository) | Interfaces, launch shapes and operation order for the SM37 kernels. No SM86 SASS was reused. |
| Fabian Giesen's [half-to-float](https://gist.github.com/rygorous/2144712) and [float-to-half](https://gist.github.com/rygorous/2156668) code | Public domain / CC0 | Technique adapted in `shared/f16_sse2.inc`; its header records what differs. |
| [NumPy](https://numpy.org/) | BSD-3-Clause | Reference results for the emulator and kernel tests. Test dependency only. |
| [QEMU](https://www.qemu.org/) | GPL-2.0 | User-mode Westmere CPU model for the SSE2 host tests. Test dependency only; it does not emulate the K80. |
