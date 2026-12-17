// ============================================================================
// q4k_gemm_sm86.cu — Target SM86 (RTX 3090 GA102) Native GGML Q4_K
// Dequantization + Batched GEMM Kernels (B=8 and B=16) for SPEC-SASS.
//
// Arithmetic intensity at B=8..16:
//   2 * 256 * B FLOPs / 144 bytes = 28.4..56.9 FLOPs/byte (past GDDR6X ridge!)
//   Bottlenecked by SM86 ALU/unpack, LDS/LDG scoreboards, stall counts,
//   yield hints, operand reuse cache, and register-file bank conflicts.
//
// Zero branches / zero BSSY/BSYNC inside the hot K-loop compute basic block
// so SM86 binary SASS scheduling, barrier optimization, and register-bank
// recoloring operate cleanly over the entire straight-line compute BB.
// ============================================================================

#include <cuda_fp16.h>
#include <stdint.h>

// Exact GGML_TYPE_Q4_K superblock layout (QK_K = 256 weights, 144 bytes)
struct __align__(16) BlockQ4K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

// Bit-exact IEEE-754 magic-float unpack (zero slow quarter-rate I2FP!)
__device__ __forceinline__ float u4_to_f32(uint32_t v) {
    return __uint_as_float((v & 0xFu) | 0x4B000000u) - 8388608.0f;
}

__device__ __forceinline__ float u6_to_f32(uint32_t v) {
    return __uint_as_float((v & 0x3Fu) | 0x4B000000u) - 8388608.0f;
}

// ============================================================================
// Kernel 1: q4k_gemm_b8 — 2 rows/warp (8 rows/CTA), B <= 8, 8 KB SMEM
// Grid: ((M + 7) / 8, 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void q4k_gemm_b8(
    float* __restrict__ Y,             // [B, M] row-major
    const BlockQ4K* __restrict__ W,    // [M, K/256] native GGML Q4_K
    const float* __restrict__ X,       // [B, K] row-major
    int M, int K, int B,
    uint64_t* __restrict__ clk_out,    // optional per-CTA %clock64 (nullptr ok)
    uint32_t* __restrict__ smid_out    // optional per-CTA %smid (nullptr ok)
) {
    uint64_t t0 = 0;
    if (clk_out && threadIdx.x == 0) {
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));
    }
    if (smid_out && threadIdx.x == 0) {
        uint32_t smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_out[blockIdx.x] = smid;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + warp * 2;
    const int row1 = row0 + 1;
    const int n_blocks = K >> 8;

    // Clamp pointers outside the loop so the compute BB is 100% branchless
    const int safe_r0 = (row0 < M) ? row0 : 0;
    const int safe_r1 = (row1 < M) ? row1 : 0;
    const BlockQ4K* w_row0 = W + (size_t)safe_r0 * n_blocks;
    const BlockQ4K* w_row1 = W + (size_t)safe_r1 * n_blocks;

    __shared__ float smem_X[8][256];

    float acc0[8], acc1[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    const int ld_b0 = threadIdx.x >> 6;  // 0 or 1
    const int ld_f4 = threadIdx.x & 63;  // 0..63

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int k_base = blk << 8;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int b = s * 2 + ld_b0;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b < B) {
                v = reinterpret_cast<const float4*>(X + (size_t)b * K + k_base)[ld_f4];
            }
            reinterpret_cast<float4*>(&smem_X[b][0])[ld_f4] = v;
        }
        __syncthreads();

        // === HOT STRAIGHT-LINE COMPUTE BASIC BLOCK (SPEC-SASS TARGET) ===
        const BlockQ4K* b0 = w_row0 + blk;
        const BlockQ4K* b1 = w_row1 + blk;
        float d0 = __half2float(b0->d), dm0_h = __half2float(b0->dmin);
        float d1 = __half2float(b1->d), dm1_h = __half2float(b1->dmin);

        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(b0->scales);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(b1->scales);
        uint32_t a0 = p0[0], a1 = p0[1], a2 = p0[2];
        uint32_t c0 = p1[0], c1 = p1[1], c2 = p1[2];

        float ds0[8], mn0[8], ds1[8], mn1[8];
        ds0[0] = d0 * u6_to_f32(a0);         mn0[0] = -dm0_h * u6_to_f32(a1);
        ds0[1] = d0 * u6_to_f32(a0 >> 8);    mn0[1] = -dm0_h * u6_to_f32(a1 >> 8);
        ds0[2] = d0 * u6_to_f32(a0 >> 16);   mn0[2] = -dm0_h * u6_to_f32(a1 >> 16);
        ds0[3] = d0 * u6_to_f32(a0 >> 24);   mn0[3] = -dm0_h * u6_to_f32(a1 >> 24);
        ds0[4] = d0 * u6_to_f32((a2 & 0xFu)         | ((a0 >> 2)  & 0x30u));
        ds0[5] = d0 * u6_to_f32(((a2 >> 8)  & 0xFu) | ((a0 >> 10) & 0x30u));
        ds0[6] = d0 * u6_to_f32(((a2 >> 16) & 0xFu) | ((a0 >> 18) & 0x30u));
        ds0[7] = d0 * u6_to_f32(((a2 >> 24) & 0xFu) | ((a0 >> 26) & 0x30u));
        mn0[4] = -dm0_h * u6_to_f32(((a2 >> 4)  & 0xFu) | ((a1 >> 2)  & 0x30u));
        mn0[5] = -dm0_h * u6_to_f32(((a2 >> 12) & 0xFu) | ((a1 >> 10) & 0x30u));
        mn0[6] = -dm0_h * u6_to_f32(((a2 >> 20) & 0xFu) | ((a1 >> 18) & 0x30u));
        mn0[7] = -dm0_h * u6_to_f32(((a2 >> 28) & 0xFu) | ((a1 >> 26) & 0x30u));

        ds1[0] = d1 * u6_to_f32(c0);         mn1[0] = -dm1_h * u6_to_f32(c1);
        ds1[1] = d1 * u6_to_f32(c0 >> 8);    mn1[1] = -dm1_h * u6_to_f32(c1 >> 8);
        ds1[2] = d1 * u6_to_f32(c0 >> 16);   mn1[2] = -dm1_h * u6_to_f32(c1 >> 16);
        ds1[3] = d1 * u6_to_f32(c0 >> 24);   mn1[3] = -dm1_h * u6_to_f32(c1 >> 24);
        ds1[4] = d1 * u6_to_f32((c2 & 0xFu)         | ((c0 >> 2)  & 0x30u));
        ds1[5] = d1 * u6_to_f32(((c2 >> 8)  & 0xFu) | ((c0 >> 10) & 0x30u));
        ds1[6] = d1 * u6_to_f32(((c2 >> 16) & 0xFu) | ((c0 >> 18) & 0x30u));
        ds1[7] = d1 * u6_to_f32(((c2 >> 24) & 0xFu) | ((c0 >> 26) & 0x30u));
        mn1[4] = -dm1_h * u6_to_f32(((c2 >> 4)  & 0xFu) | ((c1 >> 2)  & 0x30u));
        mn1[5] = -dm1_h * u6_to_f32(((c2 >> 12) & 0xFu) | ((c1 >> 10) & 0x30u));
        mn1[6] = -dm1_h * u6_to_f32(((c2 >> 20) & 0xFu) | ((c1 >> 18) & 0x30u));
        mn1[7] = -dm1_h * u6_to_f32(((c2 >> 28) & 0xFu) | ((c1 >> 26) & 0x30u));

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t q0 = b0->qs[c * 32 + lane];
            uint32_t q1 = b1->qs[c * 32 + lane];
            float w0_lo = fmaf(ds0[2 * c],     u4_to_f32(q0),      mn0[2 * c]);
            float w0_hi = fmaf(ds0[2 * c + 1], u4_to_f32(q0 >> 4), mn0[2 * c + 1]);
            float w1_lo = fmaf(ds1[2 * c],     u4_to_f32(q1),      mn1[2 * c]);
            float w1_hi = fmaf(ds1[2 * c + 1], u4_to_f32(q1 >> 4), mn1[2 * c + 1]);
            int k_lo = c * 64 + lane;
            int k_hi = k_lo + 32;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                float x_lo = smem_X[b][k_lo];
                float x_hi = smem_X[b][k_hi];
                acc0[b] = fmaf(w0_lo, x_lo, acc0[b]);
                acc1[b] = fmaf(w1_lo, x_lo, acc1[b]);
                acc0[b] = fmaf(w0_hi, x_hi, acc0[b]);
                acc1[b] = fmaf(w1_hi, x_hi, acc1[b]);
            }
        }
        // === END HOT COMPUTE BASIC BLOCK ===
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        float v0 = acc0[b], v1 = acc1[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, off);
            v1 += __shfl_xor_sync(0xffffffffu, v1, off);
        }
        if (lane == 0 && b < B) {
            if (row0 < M) Y[(size_t)b * M + row0] = v0;
            if (row1 < M) Y[(size_t)b * M + row1] = v1;
        }
    }

    if (clk_out && threadIdx.x == 0) {
        uint64_t t1;
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));
        clk_out[blockIdx.x] = t1 - t0;
    }
}

// ============================================================================
// Kernel 2: q4k_gemm_b16 — 1 row/warp (4 rows/CTA), B <= 16, 16 KB SMEM
// Grid: ((M + 3) / 4, 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 3)
void q4k_gemm_b16(
    float* __restrict__ Y,
    const BlockQ4K* __restrict__ W,
    const float* __restrict__ X,
    int M, int K, int B,
    uint64_t* __restrict__ clk_out,
    uint32_t* __restrict__ smid_out
) {
    uint64_t t0 = 0;
    if (clk_out && threadIdx.x == 0) {
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));
    }
    if (smid_out && threadIdx.x == 0) {
        uint32_t smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_out[blockIdx.x] = smid;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int n_blocks = K >> 8;

    const int safe_r = (row < M) ? row : 0;
    const BlockQ4K* w_row = W + (size_t)safe_r * n_blocks;

    __shared__ float smem_X[16][256];

    float acc[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) acc[b] = 0.0f;

    const int ld_b0 = threadIdx.x >> 6;
    const int ld_f4 = threadIdx.x & 63;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int k_base = blk << 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int b = s * 2 + ld_b0;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b < B) {
                v = reinterpret_cast<const float4*>(X + (size_t)b * K + k_base)[ld_f4];
            }
            reinterpret_cast<float4*>(&smem_X[b][0])[ld_f4] = v;
        }
        __syncthreads();

        // === HOT STRAIGHT-LINE COMPUTE BASIC BLOCK (SPEC-SASS TARGET) ===
        const BlockQ4K* bptr = w_row + blk;
        float d = __half2float(bptr->d);
        float dmin = __half2float(bptr->dmin);

        const uint32_t* p = reinterpret_cast<const uint32_t*>(bptr->scales);
        uint32_t s0 = p[0], s1 = p[1], s2 = p[2];

        float ds[8], mn[8];
        ds[0] = d * u6_to_f32(s0);         mn[0] = -dmin * u6_to_f32(s1);
        ds[1] = d * u6_to_f32(s0 >> 8);    mn[1] = -dmin * u6_to_f32(s1 >> 8);
        ds[2] = d * u6_to_f32(s0 >> 16);   mn[2] = -dmin * u6_to_f32(s1 >> 16);
        ds[3] = d * u6_to_f32(s0 >> 24);   mn[3] = -dmin * u6_to_f32(s1 >> 24);
        ds[4] = d * u6_to_f32((s2 & 0xFu)         | ((s0 >> 2)  & 0x30u));
        ds[5] = d * u6_to_f32(((s2 >> 8)  & 0xFu) | ((s0 >> 10) & 0x30u));
        ds[6] = d * u6_to_f32(((s2 >> 16) & 0xFu) | ((s0 >> 18) & 0x30u));
        ds[7] = d * u6_to_f32(((s2 >> 24) & 0xFu) | ((s0 >> 26) & 0x30u));
        mn[4] = -dmin * u6_to_f32(((s2 >> 4)  & 0xFu) | ((s1 >> 2)  & 0x30u));
        mn[5] = -dmin * u6_to_f32(((s2 >> 12) & 0xFu) | ((s1 >> 10) & 0x30u));
        mn[6] = -dmin * u6_to_f32(((s2 >> 20) & 0xFu) | ((s1 >> 18) & 0x30u));
        mn[7] = -dmin * u6_to_f32(((s2 >> 28) & 0xFu) | ((s1 >> 26) & 0x30u));

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qb = bptr->qs[c * 32 + lane];
            float w_lo = fmaf(ds[2 * c],     u4_to_f32(qb),      mn[2 * c]);
            float w_hi = fmaf(ds[2 * c + 1], u4_to_f32(qb >> 4), mn[2 * c + 1]);
            int k_lo = c * 64 + lane;
            int k_hi = k_lo + 32;
            #pragma unroll
            for (int b = 0; b < 16; ++b) {
                float x_lo = smem_X[b][k_lo];
                float x_hi = smem_X[b][k_hi];
                acc[b] = fmaf(w_lo, x_lo, acc[b]);
                acc[b] = fmaf(w_hi, x_hi, acc[b]);
            }
        }
        // === END HOT COMPUTE BASIC BLOCK ===
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        float v = acc[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0 && b < B && row < M) {
            Y[(size_t)b * M + row] = v;
        }
    }

    if (clk_out && threadIdx.x == 0) {
        uint64_t t1;
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));
        clk_out[blockIdx.x] = t1 - t0;
    }
}
