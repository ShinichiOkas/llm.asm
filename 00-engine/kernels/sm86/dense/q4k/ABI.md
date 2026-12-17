# Q4_K / Q6_K SM86 SASS Kernel ABI Contract

All kernels in `kernels_q4k_sm86.asm` are 256-byte aligned inside `.rodata` between `sass_q4k_kernels_start` and `sass_q4k_kernels_end`, assembled directly by NASM with zero CUDA toolchain dependencies.

All kernels operate directly on native GGML quantized tensor layouts in VRAM with zero weight expansion:
- **`GGML_TYPE_Q4_K` (`type=12`, `QK_K=256`, `144 bytes/block`)**:
  - `+0..+1`: `d` (fp16), `+2..+3`: `dmin` (fp16)
  - `+4..+15`: `scales[12]` (packed 6-bit `sc[0..7]` and `m[0..7]`)
  - `+16..+143`: `qs[128]` (4 chunks of 32 bytes; low nibbles use `sc[2c], m[2c]`, high nibbles use `sc[2c+1], m[2c+1]`)
  - Exact dequantization: `w = d * sc * q4 - dmin * m`
  - Row stride: `(K / 256) * 144` bytes. Base pointer `w_va` must be 16-byte aligned (guaranteed by GGUF 32-byte tensor alignment).
- **`GGML_TYPE_Q6_K` (`type=14`, `QK_K=256`, `210 bytes/block`)**:
  - `+0..+127`: `ql[128]` (low 4 bits)
  - `+128..+191`: `qh[64]` (high 2 bits)
  - `+192..+207`: `scales[16]` (int8, 1 per 16 elements)
  - `+208..+209`: `d` (fp16)
  - Exact dequantization: `w = d * sc[sub] * (q6 - 32)`
  - Row stride: `(K / 256) * 210` bytes. Decode kernels use 16-bit and 8-bit loads; Tensor Core prefill uses 8-byte-aligned masked 64-bit vector loads (`ptr & ~7`) with in-register byte extraction (`SEL` + `SHF.R.U32`), avoiding all misaligned traps on 210-byte super-blocks (`W_va` must be 8-byte aligned, guaranteed by GGUF 32-byte alignment).

All kernels follow the standard `07-gpu-sass` `cbuf0` convention: driver headers at `0x00..0x2f`, kernel arguments starting at `0x160`.

---

## 1. Decode Embedding Kernels

### `k_embed_q4_k`
Dequantizes row `token_id = state[0]` of a Q4_K embedding table `[vocab, dim]` into FP32 `out_x[dim]`.
- **Launch**: `grid = (dim / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 32`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `dim` multiple of 256.

| `cbuf0` Offset | Type | Field | Description |
|---|---|---|---|
| `0x160` | `u64` | `emb_va` | Base VA of Q4_K embedding table `[vocab, dim]` |
| `0x168` | `u64` | `out_x_va` | Output FP32 buffer `[dim]` |
| `0x170` | `u64` | `state_va` | GPU state buffer (`[+0] = u32 token_id`) |
| `0x178` | `u32` | `dim` | Hidden dimension (multiple of 256) |
| `0x17c` | `u32` | `row_stride` | `(dim / 256) * 144` bytes |

### `k_embed_q6_k`
Dequantizes row `token_id = state[0]` of a Q6_K embedding table `[vocab, dim]` into FP32 `out_x[dim]`.
- **Launch**: `grid = (dim / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 32`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `dim` multiple of 256.
- **Arguments**: Identical to `k_embed_q4_k`, with `row_stride = (dim / 256) * 210`.

---

## 2. Decode GEMV Kernels

### `k_matvec_q4_k`
1-warp-per-row (4 rows/block) decode GEMV: `y[row] = dot(W_q4k[row], x) + (add_res ? y[row] : 0)`.
- **Launch**: `grid = ((M + 3) / 4, 1, 1)`, `block = (128, 1, 1)`, `regs = 48`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `K` multiple of 256; arbitrary `M >= 1`.

| `cbuf0` Offset | Type | Field | Description |
|---|---|---|---|
| `0x160` | `u64` | `y_va` | Output FP32 vector `[M]` |
| `0x168` | `u64` | `w_va` | Q4_K weight matrix `[M, K]` |
| `0x170` | `u64` | `x_va` | Input FP32 vector `[K]` |
| `0x178` | `u32` | `M` | Number of output rows |
| `0x17c` | `u32` | `K` | Inner dimension (multiple of 256) |
| `0x180` | `u32` | `row_stride` | `(K / 256) * 144` bytes |
| `0x184` | `u32` | `add_res` | `0` = overwrite `y[row]`, non-zero = add to `y[row]` |

### `k_matvec_q4_k_4w`
4-warp-per-row (1 row/block) cooperative decode GEMV for Q4_K. Maximizes GDDR6X bandwidth on small/medium `M`, large `K` projections (`O-proj`, `Down-proj`, `QKV`).
- **Launch**: `grid = (M, 1, 1)`, `block = (128, 1, 1)`, `regs = 48`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `K` multiple of 256 (works for any `K / 256 >= 1`, not limited to multiples of 1024).
- **Arguments**: Identical to `k_matvec_q4_k`.

### `k_matvec_swiglu_q4_k`
Fused Gate + Up + SiLU*Up decode kernel for Q4_K. Reads `x[K]` once and computes `out[row] = silu(dot(W_gate[row], x)) * dot(W_up[row], x)`.
- **Launch**: `grid = ((M + 3) / 4, 1, 1)`, `block = (128, 1, 1)`, `regs = 64`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `K` multiple of 256; arbitrary `M >= 1`.

| `cbuf0` Offset | Type | Field | Description |
|---|---|---|---|
| `0x160` | `u64` | `out_va` | Output FP32 vector `[M]` |
| `0x168` | `u64` | `w_gate_va` | Q4_K Gate weight matrix `[M, K]` |
| `0x170` | `u64` | `x_va` | Input FP32 vector `[K]` |
| `0x178` | `u32` | `M` | Intermediate FFN dimension (`hidden_dim`) |
| `0x17c` | `u32` | `K` | Input dimension (`dim`, multiple of 256) |
| `0x180` | `u32` | `row_stride` | `(K / 256) * 144` bytes |
| `0x184` | `u32` | `reserved` | Set to `0` |
| `0x188` | `u64` | `w_up_va` | Q4_K Up weight matrix `[M, K]` |

### `k_matvec_q6_k`
1-warp-per-row (4 rows/block) decode GEMV for Q6_K.
- **Launch**: `grid = ((M + 3) / 4, 1, 1)`, `block = (128, 1, 1)`, `regs = 48`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `K` multiple of 256; arbitrary `M >= 1`.
- **Arguments**: Identical to `k_matvec_q4_k`, with `row_stride = (K / 256) * 210`.

### `k_matvec_q6_k_4w`
4-warp-per-row (1 row/block) cooperative decode GEMV for Q6_K.
- **Launch**: `grid = (M, 1, 1)`, `block = (128, 1, 1)`, `regs = 48`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `K` multiple of 256.
- **Arguments**: Identical to `k_matvec_q6_k`.

---

## 3. Batched Tensor Core Prefill GEMM Kernels (`HMMA.16816.F32.F16`)

### `k_gemm_q4_k_hmma_sm86`
Batched Tensor Core prefill GEMM: `Y[B, M] = W_q4k[M, K] @ X_f32[B, K]^T + (add_res ? Y[B, M] : 0)`.
- **Tile**: `BM = 64, BN = 64, BK = 32`, 4 warps = 128 threads (`2x2` warp grid, `32x32` output tile per warp), 2-stage software-pipelined XOR-swizzled `16 KB` FP16 shared memory (zero bank conflicts on `STS.128`, `LDSM.16.M88.4`, and epilogue transpose).
- **Launch**: `grid = (M / 64, (B + 63) / 64, 1)`, `block = (128, 1, 1)`, `regs = 128`, `shmem = 0x4000`, `smem_cfg = 17` (64 KB SMEM carveout -> 4 CTAs/SM)
- **Constraints**: `M` multiple of 64, `K` multiple of 256, arbitrary `B >= 1` (out-of-bounds `b >= B` zero-padded on load and masked on store). `Y_va`, `W_va`, and `X_va` must be 16-byte aligned.

| `cbuf0` Offset | Type | Field | Description |
|---|---|---|---|
| `0x160` | `u64` | `Y_va` | Output FP32 matrix `[B, M]` (row-major) |
| `0x168` | `u64` | `W_va` | Q4_K weight matrix `[M, K]` |
| `0x170` | `u64` | `X_va` | Input FP32 activation matrix `[B, K]` (row-major) |
| `0x178` | `u64` | `state_va` | GPU state buffer (`[+16] = u32 batch_B`) |
| `0x180` | `u32` | `M` | Output rows (multiple of 64) |
| `0x184` | `u32` | `K` | Inner dimension (multiple of 256) |
| `0x188` | `u32` | `W_row_stride` | `(K / 256) * 144` bytes |
| `0x18c` | `u32` | `add_res` | `0` = overwrite `Y`, non-zero = accumulate `Y += W @ X^T` |
| `0x190` | `u32` | `ldY` | Optional row stride of `Y` in floats (`0` = use `M`; set to `qkv_dim` for split `Q+K` / `V` writes into packed `PQKV`) |
| `0x194` | `u32` | `swizzle_xy` | Optional CTA order (`0` = `grid=(M/64, ceil(B/64))`, non-zero = `grid=(ceil(B/64), M/64)` for L2 weight reuse) |

### `k_gemm_q6_k_hmma_sm86`
Batched Tensor Core prefill GEMM for `GGML_TYPE_Q6_K`: `Y[B, M] = W_q6k[M, K] @ X_f32[B, K]^T + (add_res ? Y[B, M] : 0)`.
- **Launch**: `grid = (M / 64, (B + 63) / 64, 1)`, `block = (128, 1, 1)`, `regs = 128`, `shmem = 0x4000`, `smem_cfg = 17`
- **Constraints**: `M` multiple of 64, `K` multiple of 256, arbitrary `B >= 1`.
- **Arguments**: Identical to `k_gemm_q4_k_hmma_sm86`, with `W_row_stride = (K / 256) * 210`.

---

## 4. Indexed MoE Decode GEMV Kernels (Zero-CPU-Roundtrip Dispatch)

### `k_matvec_q4_k_indexed`
4-warp-per-row cooperative Q4_K decode GEMV that reads `expert_id` and `expert_weight` directly from GPU VRAM buffers for zero-CPU-roundtrip MoE routing.
- **Launch**: `grid = (M, 1, 1)`, `block = (128, 1, 1)`, `regs = 48`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `K` multiple of 256.

| `cbuf0` Offset | Type | Field | Description |
|---|---|---|---|
| `0x160` | `u64` | `y_va` | Output FP32 vector `[M]` |
| `0x168` | `u64` | `w_base_va` | Base VA of stacked Q4_K experts `[n_experts, M, K]` |
| `0x170` | `u64` | `x_va` | Input FP32 vector `[K]` |
| `0x178` | `u32` | `M` | Output rows per expert |
| `0x17c` | `u32` | `K` | Inner dimension (multiple of 256) |
| `0x180` | `u32` | `row_stride` | `(K / 256) * 144` bytes |
| `0x184` | `u32` | `flags` | `bit 0`: `add_res` (`1` = accumulate into `y`), `bit 1`: `apply_weight` (`1` = multiply by `expert_weights[slot_idx]`) |
| `0x188` | `u64` | `expert_ids_va` | VRAM array `u32 expert_ids[top_k]` |
| `0x190` | `u64` | `expert_weights_va` | VRAM array `f32 expert_weights[top_k]` |
| `0x198` | `u32` | `slot_idx` | Active expert slot index (`0 .. top_k - 1`) |
| `0x19c` | `u32` | `expert_stride` | Byte stride between experts (`M * row_stride`) |

### `k_matvec_q6_k_indexed`
4-warp-per-row cooperative Q6_K indexed MoE decode GEMV.
- **Launch**: `grid = (M, 1, 1)`, `block = (128, 1, 1)`, `regs = 48`, `shmem = 0x400`, `smem_cfg = 9`
- **Constraints**: `K` multiple of 256.
- **Arguments**: Identical to `k_matvec_q4_k_indexed`, with `row_stride = (K / 256) * 210` and `expert_stride = M * row_stride`.
