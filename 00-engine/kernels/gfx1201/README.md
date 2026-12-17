# AMD RDNA 4 on Radeon AI PRO R9700 (`gfx1201`)

This standalone Linux x86-64 engine runs dense Qwen3 GGUF on one GPU. NASM
emits both the host code and the GPU instructions. The static executable
opens `/dev/kfd` and the DRM render node directly. It needs no libc or ROCm
runtime. Build from this directory with GNU make, NASM and GNU ld.

```sh
make
make verify-static verify-isa     # also needs readelf, LLVM 20+ and Python 3

gpu=2                            # replace with your KFD index, see below
model=/path/to/Qwen3-0.6B-Q8_0.gguf
make GPU="$gpu" test-hello test-gemv test-gemv-k bench-bw
build/asm-llm-rdna4 --gpu "$gpu" -m "$model" -p "The capital of France is" -n 32
```

The zero-based index counts nodes with nonzero `gpu_id` in numeric order
under `/sys/class/kfd/kfd/topology/nodes/`. Check `drm_render_minor` and
`gfx_target_version` in each node's `properties`. Direct KFD access ignores
`HIP_VISIBLE_DEVICES`. The default is index 0. Only version `120001` is accepted.

The shared [dense backend](../gfx1032/gpu_model.asm) uses greedy decoding,
serial prefill and an FP32 KV cache. The CLI defaults to 2048 tokens and
attention supports up to 8192, subject to the model's context limit. Models
need 128-wide heads, a power-of-two GQA ratio, F32 norms, no biases, widths
(model, query and FFN) divisible by 1024 and a vocabulary divisible by 32.
This target covers Linux only. MoE, multi-GPU and UEFI are out of scope.

## How the port works

[`rdna4.inc`](rdna4.inc) assembles the shared gfx1032 kernels and the
[gfx1100](../gfx1100/README.md) interleaved GEMVs for wave32. It sets the
gfx12 descriptor fields, moves workgroup X from `ttmp9` to `s2`, encodes
SMEM, 96-bit GLOBAL and `v_max_f32`, and splits waits and workgroup barriers.
See the [AMD RDNA 4 ISA](https://docs.amd.com/api/khub/documents/uQpkEvk3pv~kfAb2x~j4uw/content)
and [LLVM AMDGPU ABI](https://llvm.org/docs/AMDGPUUsage.html).

[`vm_sync.inc`](vm_sync.inc) maps and unmaps a temporary GTT page and waits
up to two seconds for the VM update fence before KFD acquires the VM. This
avoids a [page table initialization race](https://github.com/torvalds/linux/commit/53d9ef2f518add783bb48a69d77bbc8aea99e911)
observed at cold start. The driver must support `vm_timeline_syncobj_out`
in `DRM_IOCTL_AMDGPU_GEM_VA`. Initialization steps 20–26 cover this sequence.

## Verification on one R9700

On 2026-12-15, Linux 7.0.0-44-generic, amdgpu 7.1.9.31600000, 64 CUs,
32624 MiB VRAM. All 13 kernel descriptors and instruction streams passed
`verify-isa` against `llvm-mc -mcpu=gfx1201`. [`reference.awk`](reference.awk)
adapts the gfx1100 assembly references and emits LLVM descriptors from their
metadata. LLVM 24 matched every byte. With LLVM 20 the shared verifier
ignores only the unused VOPC e64 src2 bits in argmax.

- `test-hello` returned 256/256 exact GTT values and 65536/65536 exact VRAM
  values on 100 consecutive launches and 20 more spaced one second apart.
- `test-gemv` passed Q8_0 with 1, 2, 4 and 8 splits at absolute error
  ≤ `1e-3 + 1e-4 * abs(ref)`. `test-gemv-k` passed Q4_K, Q5_K, Q6_K and
  IQ4_XS at ≤ `1e-3 + 2e-6 * sum(abs(w*x))`. Large matrices sample the
  first and last 256 rows.
- The [NumPy float64 reference](../gfx1032/tools/qwen3_ref.py) matched
  32/32 greedy IDs on each Qwen3-0.6B file after a five-token raw prompt,
  and 16/16 on Q8_0 after a 1013-token chat prompt. We used [Qwen Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a)
  and [Unsloth Q4_K_M, Q5_K_M and IQ4_XS](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b).

```sh
# Run test-model for each file. The reference caches dequantized weights in RAM.
OPENBLAS_NUM_THREADS=8 make GPU="$gpu" MODEL="$model" test-model
OPENBLAS_NUM_THREADS=8 make GPU="$gpu" MODEL="$model" test-model-long  # Q8_0

# Measure each model four times, discard the warm-up and take the median.
prompt=$(python3 -c "print('The quick brown fox jumps over the lazy dog. ' * 100)")
for i in 0 1 2 3; do
    build/asm-llm-rdna4 --gpu "$gpu" -m "$model" --tokens -p "$prompt" -n 128
done
```

| Qwen3-0.6B | Prefill (1013 tokens) | Decode | Timed decode tokens |
|---|---:|---:|---:|
| Q8_0 | 338.86 tok/s | 255.68 tok/s | 127 |
| Q4_K_M | 361.46 tok/s | 273.41 tok/s | 98 (EOS) |
