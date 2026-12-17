// ============================================================================
// qwen3_ops_sm86.cu — Supporting Batched Qwen3 (0.6B & 8B) Transformer Kernels
//
// Uses position-major contiguous KV-cache layout:
//   KV_cache[pos, layer, kv(0=K,1=V), b, kv_head, head_dim] (FP16)
// so that all active KV state for tokens [0..pos] across all layers is ONE
// contiguous GPU memory range — enabling <3 ms Mind-Git prefix DMA snapshots!
// ============================================================================

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__
void qwen3_embed_f16_to_f32(
    float* __restrict__ out,          // [B, H]
    const half* __restrict__ embed,   // [V, H]
    const int* __restrict__ tokens,   // [B]
    int B, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H;
    if (idx >= total) return;
    int b = idx / H;
    int h = idx % H;
    int tok = tokens[b];
    out[idx] = __half2float(embed[(size_t)tok * H + h]);
}

extern "C" __global__
void qwen3_rmsnorm_f32(
    float* __restrict__ out,          // [B, H]
    const float* __restrict__ x,      // [B, H]
    const float* __restrict__ weight, // [H]
    int B, int H, float eps
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* xb = x + (size_t)b * H;
    float* ob = out + (size_t)b * H;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = xb[i];
        sum_sq += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        ob[i] = xb[i] * inv * weight[i];
    }
}

// Qwen3 QK-RMSNorm + NeoX half-split RoPE + write K,V into position-major KV-Cache:
//   KV_cache[pos, layer, kv, b, kh, d]
//   pos_stride_elems = n_layers * 2 * B * n_kv_heads * head_dim
//   layer_off_elems  = layer * 2 * B * n_kv_heads * head_dim
//   kv_half_elems    = B * n_kv_heads * head_dim
extern "C" __global__
void qwen3_qk_norm_rope_kv(
    float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    half* __restrict__ kv_cache,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int n_layers, int layer_idx, int pos, float rope_theta, float eps
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (b >= B || d >= head_dim) return;

    const int half_d = head_dim >> 1;
    __shared__ float s_buf[128];

    bool is_q = (h < n_q_heads);
    int kh = h - n_q_heads;

    float val = is_q
        ? Q[((size_t)b * n_q_heads + h) * head_dim + d]
        : K[((size_t)b * n_kv_heads + kh) * head_dim + d];

    float sq = val * val;
    int lane = d & 31;
    int warp = d >> 5;
    __shared__ float wsum[4];
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) wsum[warp] = sq;
    __syncthreads();
    float inv = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / (float)head_dim + eps);

    const float* nw = is_q ? q_norm_w : k_norm_w;
    s_buf[d] = val * inv * nw[d];
    __syncthreads();

    int pair_idx = (d < half_d) ? d : (d - half_d);
    float freq = powf(rope_theta, -2.0f * (float)pair_idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cs = cosf(angle);
    float sn = sinf(angle);

    float out_v = (d < half_d)
        ? (s_buf[d] * cs - s_buf[d + half_d] * sn)
        : (s_buf[d] * cs + s_buf[d - half_d] * sn);

    if (is_q) {
        Q[((size_t)b * n_q_heads + h) * head_dim + d] = out_v;
    } else {
        size_t kv_half = (size_t)B * n_kv_heads * head_dim;
        size_t pos_stride = (size_t)n_layers * 2 * kv_half;
        size_t base = (size_t)pos * pos_stride + (size_t)layer_idx * 2 * kv_half;
        size_t elem = ((size_t)b * n_kv_heads + kh) * head_dim + d;
        kv_cache[base + elem] = __float2half(out_v);
        kv_cache[base + kv_half + elem] = __float2half(V[elem]);
    }
}

// Causal GQA Attention reading position-major KV-Cache for t = 0..pos inclusive
extern "C" __global__
void qwen3_gqa_attention(
    float* __restrict__ out,
    const float* __restrict__ Q,
    const half* __restrict__ kv_cache,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int n_layers, int layer_idx, int pos
) {
    int b = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x;
    if (b >= B || qh >= n_q_heads || d >= head_dim) return;

    int group = n_q_heads / n_kv_heads;
    int kvh = qh / group;
    float q_val = Q[((size_t)b * n_q_heads + qh) * head_dim + d];
    float scale = rsqrtf((float)head_dim);

    size_t kv_half = (size_t)B * n_kv_heads * head_dim;
    size_t pos_stride = (size_t)n_layers * 2 * kv_half;
    size_t layer_base = (size_t)layer_idx * 2 * kv_half + ((size_t)b * n_kv_heads + kvh) * head_dim + d;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    int lane = d & 31;
    int warp = d >> 5;
    __shared__ float wsum[4];

    for (int t = 0; t <= pos; ++t) {
        size_t k_off = (size_t)t * pos_stride + layer_base;
        float k_val = __half2float(kv_cache[k_off]);
        float prod = q_val * k_val;
        for (int off = 16; off > 0; off >>= 1)
            prod += __shfl_xor_sync(0xffffffffu, prod, off);
        if (lane == 0) wsum[warp] = prod;
        __syncthreads();
        float score = (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * scale;
        __syncthreads();

        float new_m = fmaxf(m_max, score);
        float alpha = expf(m_max - new_m);
        float p = expf(score - new_m);
        l_sum = l_sum * alpha + p;
        float v_val = __half2float(kv_cache[k_off + kv_half]);
        acc = acc * alpha + p * v_val;
        m_max = new_m;
    }

    out[((size_t)b * n_q_heads + qh) * head_dim + d] = acc / l_sum;
}

extern "C" __global__
void qwen3_swiglu_mul(
    float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float silu = g / (1.0f + expf(-g));
    out[i] = silu * up[i];
}

extern "C" __global__
void qwen3_residual_add(
    float* __restrict__ x,
    const float* __restrict__ delta,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += delta[i];
}

extern "C" __global__
void qwen3_lm_head_f16(
    float* __restrict__ logits,
    const half* __restrict__ W_lm,
    const float* __restrict__ X,
    int B, int V, int H
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v = blockIdx.x * 4 + warp;
    if (v >= V || B <= 0 || B > 16) return;

    const half2* w_row2 = reinterpret_cast<const half2*>(W_lm + (size_t)v * H);
    const int H2 = H >> 1;

    float sum[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) sum[b] = 0.0f;

    for (int k = lane; k < H2; k += 32) {
        float2 wf = __half22float2(w_row2[k]);
        for (int b = 0; b < B; ++b) {
            float2 xf = reinterpret_cast<const float2*>(X + (size_t)b * H)[k];
            sum[b] = fmaf(wf.x, xf.x, sum[b]);
            sum[b] = fmaf(wf.y, xf.y, sum[b]);
        }
    }
    for (int b = 0; b < B; ++b) {
        float s = sum[b];
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) {
            logits[(size_t)b * V + v] = s;
        }
    }
}

extern "C" __global__
void qwen3_argmax_f32(
    int* __restrict__ out_tokens,
    float* __restrict__ out_max_logits,
    const float* __restrict__ logits,
    int B, int V
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* row = logits + (size_t)b * V;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float v2 = s_val[threadIdx.x + stride];
            int i2 = s_idx[threadIdx.x + stride];
            if (v2 > s_val[threadIdx.x] || (v2 == s_val[threadIdx.x] && i2 < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = v2;
                s_idx[threadIdx.x] = i2;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_tokens[b] = s_idx[0];
        if (out_max_logits) out_max_logits[b] = s_val[0];
    }
}

extern "C" __global__
void spec_sass_judge_compare(
    const float* __restrict__ Y_mut,
    const float* __restrict__ Y_ref,
    int n,
    float* __restrict__ out_stats
) {
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    float max_rel = 0.0f;
    uint32_t bad_nan = 0;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float a = Y_mut[i];
        float b = Y_ref[i];
        if (isnan(a) || isinf(a) || isnan(b) || isinf(b)) {
            bad_nan = 1;
            continue;
        }
        float diff = fabsf(a - b);
        float rb = fabsf(b);
        if (diff > max_abs) max_abs = diff;
        if (rb > max_ref) max_ref = rb;
        float rel = diff / fmaxf(rb, 1e-3f);
        if (rel > max_rel) max_rel = rel;
    }

    __shared__ float s_abs[256], s_rel[256], s_ref[256];
    __shared__ uint32_t s_nan[256];
    int tid = threadIdx.x;
    s_abs[tid] = max_abs; s_rel[tid] = max_rel; s_ref[tid] = max_ref; s_nan[tid] = bad_nan;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_abs[tid] = fmaxf(s_abs[tid], s_abs[tid + s]);
            s_rel[tid] = fmaxf(s_rel[tid], s_rel[tid + s]);
            s_ref[tid] = fmaxf(s_ref[tid], s_ref[tid + s]);
            s_nan[tid] |= s_nan[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMax(reinterpret_cast<int*>(&out_stats[0]), __float_as_int(s_abs[0]));
        atomicMax(reinterpret_cast<int*>(&out_stats[1]), __float_as_int(s_rel[0]));
        atomicMax(reinterpret_cast<int*>(&out_stats[2]), __float_as_int(s_ref[0]));
        if (s_nan[0]) atomicAdd(reinterpret_cast<uint32_t*>(&out_stats[3]), 1u);
    }
}
