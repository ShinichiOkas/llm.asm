// ============================================================================
// spec_sass_runtime.cu — SPEC-SASS Multi-GPU CUDA Driver API Runtime
//
// Per-GPU handle architecture enabling true simultaneous Dual-GPU execution:
//   - GPU 0 Handle: Live Qwen3 (0.6B or 8B) Native Q4_K Batched Decode (78/82 SMs)
//                   + Hardware 4/82-SM Green Context 1/64 Speculative Judge
//                   + Active-Prefix Mind-Git Pinned-Host DMA Rollback (<4 ms!)
//                   + Atomic <0.1 us Hot-Swap Dispatch Table
//   - GPU 1 Handle: Dedicated 82/82-SM Potts/Ising Surrogate + 2,048-Replica
//                   GPU Parallel Tempering MCMC + ABBA/BAAB SASS Evaluator
//                   running concurrently with zero interference on GPU 0!
// ============================================================================

#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <algorithm>
#include <vector>
#include <set>

#include "abba_output.h"

#define CHECK_CU(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char* _s = nullptr; \
        cuGetErrorString(_r, &_s); \
        fprintf(stderr, "[SPEC-SASS CUDA ERR] %s:%d: %s -> %d (%s)\n", \
                __FILE__, __LINE__, #call, (int)_r, _s ? _s : "?"); \
        return (int)_r; \
    } \
} while(0)

static inline double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static constexpr int MAX_SLOTS = 512;
static constexpr int MAX_COMMITS = 16;
static constexpr int MAX_LAYERS = 64;
static constexpr int POTTS_MAX_N = 512;
static constexpr int POTTS_MAX_REGS = 128;
static constexpr int POTTS_NUM_FEATS = 24;

struct MutantSlot {
    bool valid;
    bool banned;
    CUmodule mod_primary;
    CUfunction fn_primary;
    CUmodule mod_judge;
    CUfunction fn_judge;
    char func_name[64];
    int batch_cap;
    double load_ms;
};

struct Qwen3LayerDev {
    CUdeviceptr q_proj;
    CUdeviceptr k_proj;
    CUdeviceptr v_proj;
    CUdeviceptr o_proj;
    CUdeviceptr gate_proj;
    CUdeviceptr up_proj;
    CUdeviceptr down_proj;
    CUdeviceptr in_norm;
    CUdeviceptr post_norm;
    CUdeviceptr q_norm;
    CUdeviceptr k_norm;
};

struct MindGitCommit {
    bool valid;
    int commit_id;
    int pos;              // last verified token position (inclusive)
    int kernel_id;
    size_t kv_bytes_used; // exact contiguous prefix bytes [0 .. (pos+1) * kv_bytes_per_pos)
    void* host_kv_buf;
};

struct SpecSassEngine {
    bool initialized;
    int device_ordinal;
    CUdevice dev;
    char dev_name[128];
    char pci_bus_id[32];
    int total_sms;
    int primary_sms;
    int judge_sms;
    bool green_ctx_active;

    CUgreenCtx gctx_primary;
    CUgreenCtx gctx_judge;
    CUcontext ctx_primary;
    CUcontext ctx_judge;
    CUcontext ctx_sandbox;

    CUstream stream_primary;
    CUstream stream_judge;

    CUmodule mod_ops_primary;
    CUmodule mod_ops_judge;
    CUmodule mod_potts;

    CUfunction fn_embed;
    CUfunction fn_rmsnorm;
    CUfunction fn_qk_rope_kv;
    CUfunction fn_gqa_attn;
    CUfunction fn_swiglu;
    CUfunction fn_res_add;
    CUfunction fn_lm_head;
    CUfunction fn_argmax;
    CUfunction fn_judge_cmp_primary;
    CUfunction fn_judge_cmp_judge;

    CUfunction fn_potts_step;
    CUfunction fn_potts_exchange;
    CUfunction fn_potts_features;

    MutantSlot slots[MAX_SLOTS];
    int num_slots;
    int active_slot;
    int golden_slot;

    CUdeviceptr d_judge_Y_ref;
    size_t judge_Y_ref_bytes;
    CUdeviceptr d_judge_stats;
    CUdeviceptr d_judge_smids;
    CUdeviceptr d_bench_clk;

    bool model_loaded;
    int n_layers;
    int hidden_size;
    int inter_size;
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int max_seq;
    int batch_B;
    float rms_eps;
    float rope_theta;

    Qwen3LayerDev layers[MAX_LAYERS];
    CUdeviceptr d_embed_f16;
    CUdeviceptr d_lm_head_f16;
    CUdeviceptr d_final_norm;

    // Position-major contiguous KV Cache: [max_seq, n_layers, 2, B, n_kv_heads, head_dim] fp16
    CUdeviceptr d_kv_cache;
    size_t kv_bytes_per_pos;
    size_t kv_total_bytes;

    CUdeviceptr d_x, d_xn, d_q, d_k, d_v, d_attn, d_o, d_gate, d_up, d_down;
    CUdeviceptr d_logits, d_tokens, d_max_log;

    MindGitCommit commits[MAX_COMMITS];
    size_t commit_slot_bytes;

    bool potts_ready;
    int potts_R;
    int potts_N;
    CUdeviceptr d_potts_prob;
    CUdeviceptr d_potts_orders;
    CUdeviceptr d_potts_inv_pos;
    CUdeviceptr d_potts_stalls;
    CUdeviceptr d_potts_yields;
    CUdeviceptr d_potts_bars;
    CUdeviceptr d_potts_reg_maps;
    CUdeviceptr d_potts_energies;
    CUdeviceptr d_potts_temps;
    CUdeviceptr d_potts_rng;
    CUdeviceptr d_potts_accepted;
    CUdeviceptr d_potts_swaps;
    CUdeviceptr d_potts_feats;
};

static inline CUresult set_ctx(CUcontext c) {
    return cuCtxSetCurrent(c);
}

static inline int grid_x_for_gemm(int M, int batch_cap) {
    return (batch_cap <= 8) ? ((M + 7) / 8) : ((M + 3) / 4);
}

static int init_engine_instance(
    SpecSassEngine* E,
    int device_ordinal,
    const char* ops_cubin_path,
    const char* potts_cubin_path,
    int judge_sm_req
) {
    memset(E, 0, sizeof(*E));
    CHECK_CU(cuInit(0));
    int dev_cnt = 0;
    CHECK_CU(cuDeviceGetCount(&dev_cnt));
    if (device_ordinal < 0 || device_ordinal >= dev_cnt) {
        fprintf(stderr, "[SPEC-SASS] device_ordinal=%d out of range (count=%d)\n", device_ordinal, dev_cnt);
        return -1;
    }
    E->device_ordinal = device_ordinal;
    CHECK_CU(cuDeviceGet(&E->dev, device_ordinal));
    cuDeviceGetName(E->dev_name, sizeof(E->dev_name), E->dev);
    cuDeviceGetPCIBusId(E->pci_bus_id, sizeof(E->pci_bus_id), E->dev);
    CHECK_CU(cuDeviceGetAttribute(&E->total_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, E->dev));

    E->green_ctx_active = false;
    if (judge_sm_req > 0) {
        CUdevResource sm_res;
        if (cuDeviceGetDevResource(E->dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
            CUdevResource judge_res[1];
            CUdevResource rem_res;
            unsigned int nb = 1;
            if (cuDevSmResourceSplitByCount(judge_res, &nb, &sm_res, &rem_res, 0, (unsigned int)judge_sm_req) == CUDA_SUCCESS && nb == 1) {
                CUdevResourceDesc desc_j, desc_p;
                if (cuDevResourceGenerateDesc(&desc_j, judge_res, 1) == CUDA_SUCCESS &&
                    cuDevResourceGenerateDesc(&desc_p, &rem_res, 1) == CUDA_SUCCESS) {
                    if (cuGreenCtxCreate(&E->gctx_primary, desc_p, E->dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                        cuGreenCtxCreate(&E->gctx_judge, desc_j, E->dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                        if (cuCtxFromGreenCtx(&E->ctx_primary, E->gctx_primary) == CUDA_SUCCESS &&
                            cuCtxFromGreenCtx(&E->ctx_judge, E->gctx_judge) == CUDA_SUCCESS) {
                            E->green_ctx_active = true;
                            E->judge_sms = (int)judge_res[0].sm.smCount;
                            E->primary_sms = (int)rem_res.sm.smCount;
                        }
                    }
                }
            }
        }
    }

    if (!E->green_ctx_active) {
        CHECK_CU(cuCtxCreate_v2(&E->ctx_primary, 0, E->dev));
        E->ctx_judge = E->ctx_primary;
        E->primary_sms = E->total_sms;
        E->judge_sms = E->total_sms;
    }

    CHECK_CU(cuCtxCreate_v2(&E->ctx_sandbox, 0, E->dev));

    CHECK_CU(set_ctx(E->ctx_primary));
    CHECK_CU(cuStreamCreate(&E->stream_primary, CU_STREAM_NON_BLOCKING));

    if (ops_cubin_path && ops_cubin_path[0]) {
        CHECK_CU(cuModuleLoad(&E->mod_ops_primary, ops_cubin_path));
        CHECK_CU(cuModuleGetFunction(&E->fn_embed, E->mod_ops_primary, "qwen3_embed_f16_to_f32"));
        CHECK_CU(cuModuleGetFunction(&E->fn_rmsnorm, E->mod_ops_primary, "qwen3_rmsnorm_f32"));
        CHECK_CU(cuModuleGetFunction(&E->fn_qk_rope_kv, E->mod_ops_primary, "qwen3_qk_norm_rope_kv"));
        CHECK_CU(cuModuleGetFunction(&E->fn_gqa_attn, E->mod_ops_primary, "qwen3_gqa_attention"));
        CHECK_CU(cuModuleGetFunction(&E->fn_swiglu, E->mod_ops_primary, "qwen3_swiglu_mul"));
        CHECK_CU(cuModuleGetFunction(&E->fn_res_add, E->mod_ops_primary, "qwen3_residual_add"));
        CHECK_CU(cuModuleGetFunction(&E->fn_lm_head, E->mod_ops_primary, "qwen3_lm_head_f16"));
        CHECK_CU(cuModuleGetFunction(&E->fn_argmax, E->mod_ops_primary, "qwen3_argmax_f32"));
        CHECK_CU(cuModuleGetFunction(&E->fn_judge_cmp_primary, E->mod_ops_primary, "spec_sass_judge_compare"));
    }

    if (potts_cubin_path && potts_cubin_path[0]) {
        CHECK_CU(cuModuleLoad(&E->mod_potts, potts_cubin_path));
        CHECK_CU(cuModuleGetFunction(&E->fn_potts_step, E->mod_potts, "potts_mcmc_step_kernel"));
        CHECK_CU(cuModuleGetFunction(&E->fn_potts_exchange, E->mod_potts, "potts_pt_exchange_kernel"));
        CHECK_CU(cuModuleGetFunction(&E->fn_potts_features, E->mod_potts, "potts_extract_features_kernel"));
    }

    // Large enough for Qwen3-8B gate_proj [16, 12288] -> 768 KB
    E->judge_Y_ref_bytes = (size_t)16 * 16384 * sizeof(float);
    CHECK_CU(cuMemAlloc_v2(&E->d_judge_Y_ref, E->judge_Y_ref_bytes));
    CHECK_CU(cuMemAlloc_v2(&E->d_judge_stats, 4 * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_judge_smids, 4096 * sizeof(uint32_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_bench_clk, 4096 * sizeof(uint64_t)));

    CHECK_CU(set_ctx(E->ctx_judge));
    if (E->green_ctx_active) {
        CHECK_CU(cuGreenCtxStreamCreate(&E->stream_judge, E->gctx_judge, CU_STREAM_NON_BLOCKING, 0));
    } else {
        CHECK_CU(cuStreamCreate(&E->stream_judge, CU_STREAM_NON_BLOCKING));
    }
    if (ops_cubin_path && ops_cubin_path[0]) {
        if (E->ctx_judge != E->ctx_primary) {
            CHECK_CU(cuModuleLoad(&E->mod_ops_judge, ops_cubin_path));
            CHECK_CU(cuModuleGetFunction(&E->fn_judge_cmp_judge, E->mod_ops_judge, "spec_sass_judge_compare"));
        } else {
            E->mod_ops_judge = E->mod_ops_primary;
            E->fn_judge_cmp_judge = E->fn_judge_cmp_primary;
        }
    }

    CHECK_CU(set_ctx(E->ctx_primary));
    E->active_slot = -1;
    E->golden_slot = -1;
    E->initialized = true;
    return 0;
}

extern "C" {

int spec_sass_device_count() {
    if (cuInit(0) != CUDA_SUCCESS) return 0;
    int cnt = 0;
    cuDeviceGetCount(&cnt);
    return cnt;
}

void* spec_sass_create(int device_ordinal, const char* ops_cubin_path, const char* potts_cubin_path, int judge_sm_req) {
    SpecSassEngine* E = new SpecSassEngine();
    if (init_engine_instance(E, device_ordinal, ops_cubin_path, potts_cubin_path, judge_sm_req) != 0) {
        delete E;
        return nullptr;
    }
    return (void*)E;
}

void spec_sass_get_hw_info_h(
    void* handle,
    int* total_sms, int* primary_sms, int* judge_sms, int* green_active,
    char* out_name, int name_len, char* out_pci, int pci_len
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E) return;
    if (total_sms) *total_sms = E->total_sms;
    if (primary_sms) *primary_sms = E->primary_sms;
    if (judge_sms) *judge_sms = E->judge_sms;
    if (green_active) *green_active = E->green_ctx_active ? 1 : 0;
    if (out_name && name_len > 0) { strncpy(out_name, E->dev_name, name_len - 1); out_name[name_len - 1] = 0; }
    if (out_pci && pci_len > 0) { strncpy(out_pci, E->pci_bus_id, pci_len - 1); out_pci[pci_len - 1] = 0; }
}

void spec_sass_destroy(void* handle) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || !E->initialized) return;
    set_ctx(E->ctx_primary);
    for (int i = 0; i < MAX_COMMITS; ++i) {
        if (E->commits[i].host_kv_buf) {
            cuMemFreeHost(E->commits[i].host_kv_buf);
            E->commits[i].host_kv_buf = nullptr;
        }
    }
    for (int i = 0; i < E->num_slots; ++i) {
        if (E->slots[i].valid) {
            if (E->slots[i].mod_primary) cuModuleUnload(E->slots[i].mod_primary);
            if (E->ctx_judge != E->ctx_primary && E->slots[i].mod_judge) {
                set_ctx(E->ctx_judge);
                cuModuleUnload(E->slots[i].mod_judge);
                set_ctx(E->ctx_primary);
            }
        }
    }
    if (E->d_judge_Y_ref) cuMemFree_v2(E->d_judge_Y_ref);
    if (E->d_judge_stats) cuMemFree_v2(E->d_judge_stats);
    if (E->d_judge_smids) cuMemFree_v2(E->d_judge_smids);
    if (E->d_bench_clk) cuMemFree_v2(E->d_bench_clk);

    if (E->model_loaded) {
        for (int l = 0; l < E->n_layers; ++l) {
            cuMemFree_v2(E->layers[l].q_proj);
            cuMemFree_v2(E->layers[l].k_proj);
            cuMemFree_v2(E->layers[l].v_proj);
            cuMemFree_v2(E->layers[l].o_proj);
            cuMemFree_v2(E->layers[l].gate_proj);
            cuMemFree_v2(E->layers[l].up_proj);
            cuMemFree_v2(E->layers[l].down_proj);
            cuMemFree_v2(E->layers[l].in_norm);
            cuMemFree_v2(E->layers[l].post_norm);
            cuMemFree_v2(E->layers[l].q_norm);
            cuMemFree_v2(E->layers[l].k_norm);
        }
        cuMemFree_v2(E->d_embed_f16);
        cuMemFree_v2(E->d_lm_head_f16);
        cuMemFree_v2(E->d_final_norm);
        cuMemFree_v2(E->d_kv_cache);
        cuMemFree_v2(E->d_x); cuMemFree_v2(E->d_xn);
        cuMemFree_v2(E->d_q); cuMemFree_v2(E->d_k); cuMemFree_v2(E->d_v);
        cuMemFree_v2(E->d_attn); cuMemFree_v2(E->d_o);
        cuMemFree_v2(E->d_gate); cuMemFree_v2(E->d_up); cuMemFree_v2(E->d_down);
        cuMemFree_v2(E->d_logits); cuMemFree_v2(E->d_tokens); cuMemFree_v2(E->d_max_log);
    }

    if (E->potts_ready) {
        cuMemFree_v2(E->d_potts_prob);
        cuMemFree_v2(E->d_potts_orders);
        cuMemFree_v2(E->d_potts_inv_pos);
        cuMemFree_v2(E->d_potts_stalls);
        cuMemFree_v2(E->d_potts_yields);
        cuMemFree_v2(E->d_potts_bars);
        cuMemFree_v2(E->d_potts_reg_maps);
        cuMemFree_v2(E->d_potts_energies);
        cuMemFree_v2(E->d_potts_temps);
        cuMemFree_v2(E->d_potts_rng);
        cuMemFree_v2(E->d_potts_accepted);
        cuMemFree_v2(E->d_potts_swaps);
        cuMemFree_v2(E->d_potts_feats);
    }

    if (E->stream_primary) cuStreamDestroy_v2(E->stream_primary);
    if (E->stream_judge) cuStreamDestroy_v2(E->stream_judge);
    if (E->ctx_sandbox) cuCtxDestroy_v2(E->ctx_sandbox);
    if (E->green_ctx_active) {
        cuGreenCtxDestroy(E->gctx_judge);
        cuGreenCtxDestroy(E->gctx_primary);
    } else if (E->ctx_primary) {
        cuCtxDestroy_v2(E->ctx_primary);
    }
    E->initialized = false;
    delete E;
}

// ============================================================================
// 2. GPU JAIL: SANDBOX, CUBIN LOAD & <0.1 US HOT-SWAP TABLE
// ============================================================================
int jail_sandbox_smoke_test_h(
    void* handle,
    const void* cubin_data, size_t cubin_len,
    const char* func_name, int batch_cap,
    const void* W_host, size_t W_bytes,
    const float* X_host, int M, int K, int B,
    float* Y_out_host
) {
    (void)cubin_len;
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E) return -1;
    if (set_ctx(E->ctx_sandbox) != CUDA_SUCCESS) {
        cuCtxCreate_v2(&E->ctx_sandbox, 0, E->dev);
        set_ctx(E->ctx_sandbox);
    }
    CUmodule mod = nullptr;
    CUresult r = cuModuleLoadData(&mod, cubin_data);
    if (r != CUDA_SUCCESS) { set_ctx(E->ctx_primary); return (int)r; }
    CUfunction fn = nullptr;
    r = cuModuleGetFunction(&fn, mod, func_name);
    if (r != CUDA_SUCCESS) { cuModuleUnload(mod); set_ctx(E->ctx_primary); return (int)r; }

    CUdeviceptr dY = 0, dW = 0, dX = 0;
    size_t Y_bytes = (size_t)B * M * sizeof(float);
    size_t X_bytes = (size_t)B * K * sizeof(float);
    cuMemAlloc_v2(&dY, Y_bytes);
    cuMemAlloc_v2(&dW, W_bytes);
    cuMemAlloc_v2(&dX, X_bytes);
    cuMemcpyHtoD_v2(dW, W_host, W_bytes);
    cuMemcpyHtoD_v2(dX, X_host, X_bytes);

    uint64_t null_p = 0;
    void* params[8] = { &dY, &dW, &dX, &M, &K, &B, &null_p, &null_p };
    int gx = grid_x_for_gemm(M, batch_cap);
    r = cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr);
    if (r == CUDA_SUCCESS) r = cuCtxSynchronize();
    if (r == CUDA_SUCCESS && Y_out_host) cuMemcpyDtoH_v2(Y_out_host, dY, Y_bytes);

    if (r != CUDA_SUCCESS) {
        cuCtxDestroy_v2(E->ctx_sandbox);
        E->ctx_sandbox = nullptr;
        cuCtxCreate_v2(&E->ctx_sandbox, 0, E->dev);
    } else {
        cuMemFree_v2(dY); cuMemFree_v2(dW); cuMemFree_v2(dX);
        cuModuleUnload(mod);
    }
    set_ctx(E->ctx_primary);
    return (int)r;
}

int jail_load_mutant_h(
    void* handle,
    const void* cubin_data, size_t cubin_len,
    const char* func_name, int batch_cap,
    int is_golden, double* out_load_ms
) {
    (void)cubin_len;
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || E->num_slots >= MAX_SLOTS) return -1;
    int slot = E->num_slots;
    MutantSlot& s = E->slots[slot];
    memset(&s, 0, sizeof(s));
    strncpy(s.func_name, func_name, sizeof(s.func_name) - 1);
    s.batch_cap = batch_cap;

    double t0 = now_ns();
    CHECK_CU(set_ctx(E->ctx_primary));
    CUresult r = cuModuleLoadData(&s.mod_primary, cubin_data);
    if (r != CUDA_SUCCESS) return -((int)r);
    r = cuModuleGetFunction(&s.fn_primary, s.mod_primary, func_name);
    if (r != CUDA_SUCCESS) { cuModuleUnload(s.mod_primary); return -((int)r); }
    double t1 = now_ns();
    s.load_ms = (t1 - t0) * 1e-6;

    if (is_golden) {
        if (E->ctx_judge != E->ctx_primary) {
            CHECK_CU(set_ctx(E->ctx_judge));
            r = cuModuleLoadData(&s.mod_judge, cubin_data);
            if (r != CUDA_SUCCESS) { set_ctx(E->ctx_primary); return -((int)r); }
            r = cuModuleGetFunction(&s.fn_judge, s.mod_judge, func_name);
            set_ctx(E->ctx_primary);
            if (r != CUDA_SUCCESS) return -((int)r);
        } else {
            s.mod_judge = s.mod_primary;
            s.fn_judge = s.fn_primary;
        }
        E->golden_slot = slot;
    }

    s.valid = true;
    s.banned = false;
    E->num_slots++;
    if (E->active_slot < 0) E->active_slot = slot;
    if (out_load_ms) *out_load_ms = s.load_ms;
    return slot;
}

int jail_swap_active_h(void* handle, int slot_id, double* out_swap_us) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || slot_id < 0 || slot_id >= E->num_slots || !E->slots[slot_id].valid || E->slots[slot_id].banned) {
        return -1;
    }
    double t0 = now_ns();
    __atomic_store_n(&E->active_slot, slot_id, __ATOMIC_RELEASE);
    double t1 = now_ns();
    if (out_swap_us) *out_swap_us = (t1 - t0) * 1e-3;
    return 0;
}

int jail_ban_slot_h(void* handle, int slot_id) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || slot_id < 0 || slot_id >= E->num_slots) return -1;
    E->slots[slot_id].banned = true;
    if (E->active_slot == slot_id && E->golden_slot >= 0) {
        __atomic_store_n(&E->active_slot, E->golden_slot, __ATOMIC_RELEASE);
    }
    return 0;
}

int jail_get_active_slot_h(void* handle) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    return E ? __atomic_load_n(&E->active_slot, __ATOMIC_ACQUIRE) : -1;
}

int jail_is_banned_h(void* handle, int slot_id) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    return (E && slot_id >= 0 && slot_id < E->num_slots && E->slots[slot_id].banned) ? 1 : 0;
}

// ============================================================================
// 3. CALIBRATED ABBA / BAAB BENCHMARKING + %CLOCK64 + 4/82-SM JUDGE
// ============================================================================
struct BenchBufferSet {
    SpecSassEngine* owner;
    CUdeviceptr dY, dW, dX;
    int M, K, B;
    size_t W_bytes;
};

void* jail_alloc_bench_buffers_h(void* handle, const void* W_host, size_t W_bytes, const float* X_host, int M, int K, int B) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E) return nullptr;
    set_ctx(E->ctx_primary);
    BenchBufferSet* bs = new BenchBufferSet();
    bs->owner = E;
    bs->M = M; bs->K = K; bs->B = B; bs->W_bytes = W_bytes;
    cuMemAlloc_v2(&bs->dY, (size_t)B * M * sizeof(float));
    cuMemAlloc_v2(&bs->dW, W_bytes);
    cuMemAlloc_v2(&bs->dX, (size_t)B * K * sizeof(float));
    cuMemcpyHtoD_v2(bs->dW, W_host, W_bytes);
    cuMemcpyHtoD_v2(bs->dX, X_host, (size_t)B * K * sizeof(float));
    return bs;
}

void jail_free_bench_buffers_h(void* ptr) {
    if (!ptr) return;
    BenchBufferSet* bs = (BenchBufferSet*)ptr;
    set_ctx(bs->owner->ctx_primary);
    cuMemFree_v2(bs->dY); cuMemFree_v2(bs->dW); cuMemFree_v2(bs->dX);
    delete bs;
}

static double run_timed_batch(SpecSassEngine* E, CUfunction fn, BenchBufferSet* bs, int batch_cap, int iters, CUevent ev0, CUevent ev1) {
    uint64_t null_p = 0;
    int M = bs->M, K = bs->K, B = bs->B;
    void* params[8] = { &bs->dY, &bs->dW, &bs->dX, &M, &K, &B, &null_p, &null_p };
    int gx = grid_x_for_gemm(M, batch_cap);
    cuEventRecord(ev0, E->stream_primary);
    for (int i = 0; i < iters; ++i) {
        cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, E->stream_primary, params, nullptr);
    }
    cuEventRecord(ev1, E->stream_primary);
    cuEventSynchronize(ev1);
    float ms = 0.0f;
    cuEventElapsedTime(&ms, ev0, ev1);
    return (double)ms * 1000.0 / (double)iters;
}

static double measure_median_clk64(SpecSassEngine* E, CUfunction fn, BenchBufferSet* bs, int batch_cap) {
    uint64_t null_p = 0;
    int M = bs->M, K = bs->K, B = bs->B;
    int gx = grid_x_for_gemm(M, batch_cap);
    void* params[8] = { &bs->dY, &bs->dW, &bs->dX, &M, &K, &B, &E->d_bench_clk, &null_p };
    cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, E->stream_primary, params, nullptr);
    cuStreamSynchronize(E->stream_primary);
    std::vector<uint64_t> clk(gx);
    cuMemcpyDtoH_v2(clk.data(), E->d_bench_clk, (size_t)gx * sizeof(uint64_t));
    std::sort(clk.begin(), clk.end());
    return (double)clk[gx / 2];
}

int jail_bench_abba_h(
    void* handle, int slot_a, int slot_b, void* bench_bufs,
    int rounds, int iters, int start_baab, double* out_stats
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || slot_a < 0 || slot_a >= E->num_slots || slot_b < 0 || slot_b >= E->num_slots) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    BenchBufferSet* bs = (BenchBufferSet*)bench_bufs;
    CUfunction fn_a = E->slots[slot_a].fn_primary;
    CUfunction fn_b = E->slots[slot_b].fn_primary;
    int cap_a = E->slots[slot_a].batch_cap;
    int cap_b = E->slots[slot_b].batch_cap;

    CUevent ev0, ev1;
    CHECK_CU(cuEventCreate(&ev0, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventCreate(&ev1, CU_EVENT_DEFAULT));

    run_timed_batch(E, fn_a, bs, cap_a, 25, ev0, ev1);
    run_timed_batch(E, fn_b, bs, cap_b, 25, ev0, ev1);

    std::vector<double> ta, tb;
    for (int r = 0; r < rounds; ++r) {
        bool do_baab = ((r + (start_baab ? 1 : 0)) % 2) == 1;
        const char* seq = do_baab ? "BAAB" : "ABBA";
        for (int k = 0; k < 4; ++k) {
            if (seq[k] == 'A') ta.push_back(run_timed_batch(E, fn_a, bs, cap_a, iters, ev0, ev1));
            else               tb.push_back(run_timed_batch(E, fn_b, bs, cap_b, iters, ev0, ev1));
        }
    }

    auto calc_med_std = [](std::vector<double>& v, double& med, double& sd) {
        std::sort(v.begin(), v.end());
        med = v[v.size() / 2];
        double mean = 0.0;
        for (double x : v) mean += x;
        mean /= (double)v.size();
        double var = 0.0;
        for (double x : v) var += (x - mean) * (x - mean);
        sd = sqrt(var / (double)v.size());
    };

    double med_a, sd_a, med_b, sd_b;
    calc_med_std(ta, med_a, sd_a);
    calc_med_std(tb, med_b, sd_b);

    double clk_a = measure_median_clk64(E, fn_a, bs, cap_a);
    double clk_b = measure_median_clk64(E, fn_b, bs, cap_b);

    size_t n_out = (size_t)bs->B * bs->M;
    std::vector<float> ya(n_out), yb(n_out);
    uint64_t null_p = 0;
    int M = bs->M, K = bs->K, B = bs->B;
    void* params[8] = { &bs->dY, &bs->dW, &bs->dX, &M, &K, &B, &null_p, &null_p };
    cuLaunchKernel(fn_a, grid_x_for_gemm(M, cap_a), 1, 1, 128, 1, 1, 0, E->stream_primary, params, nullptr);
    cuStreamSynchronize(E->stream_primary);
    cuMemcpyDtoH_v2(ya.data(), bs->dY, n_out * sizeof(float));

    cuLaunchKernel(fn_b, grid_x_for_gemm(M, cap_b), 1, 1, 128, 1, 1, 0, E->stream_primary, params, nullptr);
    cuStreamSynchronize(E->stream_primary);
    cuMemcpyDtoH_v2(yb.data(), bs->dY, n_out * sizeof(float));

    const double max_diff = spec_sass::abba_max_abs_diff(ya.data(), yb.data(), n_out);

    cuEventDestroy_v2(ev0);
    cuEventDestroy_v2(ev1);

    out_stats[0] = med_a;
    out_stats[1] = med_b;
    out_stats[2] = (med_a - med_b) / med_a * 100.0;
    out_stats[3] = sd_a;
    out_stats[4] = sd_b;
    out_stats[5] = clk_a;
    out_stats[6] = clk_b;
    out_stats[7] = max_diff;
    return 0;
}

int jail_judge_verify_bench_h(void* handle, int mutant_slot, void* bench_bufs, double* out_stats, int* out_judge_smids, int max_smid_out) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || mutant_slot < 0 || mutant_slot >= E->num_slots || E->golden_slot < 0) return -1;
    BenchBufferSet* bs = (BenchBufferSet*)bench_bufs;
    int M = bs->M, K = bs->K, B = bs->B;
    int cap_m = E->slots[mutant_slot].batch_cap;
    int cap_g = E->slots[E->golden_slot].batch_cap;
    int gx_m = grid_x_for_gemm(M, cap_m);
    int gx_g = grid_x_for_gemm(M, cap_g);
    uint64_t null_p = 0;

    CHECK_CU(set_ctx(E->ctx_primary));
    void* p_mut[8] = { &bs->dY, &bs->dW, &bs->dX, &M, &K, &B, &null_p, &E->d_judge_smids };
    CHECK_CU(cuLaunchKernel(E->slots[mutant_slot].fn_primary, gx_m, 1, 1, 128, 1, 1, 0, E->stream_primary, p_mut, nullptr));
    CHECK_CU(cuStreamSynchronize(E->stream_primary));
    std::vector<uint32_t> sm_prim(gx_m);
    cuMemcpyDtoH_v2(sm_prim.data(), E->d_judge_smids, (size_t)gx_m * sizeof(uint32_t));
    std::set<uint32_t> uniq_prim(sm_prim.begin(), sm_prim.end());

    CHECK_CU(set_ctx(E->ctx_judge));
    CUevent jev0, jev1;
    CHECK_CU(cuEventCreate(&jev0, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventCreate(&jev1, CU_EVENT_DEFAULT));

    void* p_ref[8] = { &E->d_judge_Y_ref, &bs->dW, &bs->dX, &M, &K, &B, &null_p, &E->d_judge_smids };
    CHECK_CU(cuEventRecord(jev0, E->stream_judge));
    CHECK_CU(cuLaunchKernel(E->slots[E->golden_slot].fn_judge, gx_g, 1, 1, 128, 1, 1, 0, E->stream_judge, p_ref, nullptr));

    int total_n = B * M;
    cuMemsetD32Async(E->d_judge_stats, 0, 4, E->stream_judge);
    void* p_cmp[4] = { &bs->dY, &E->d_judge_Y_ref, &total_n, &E->d_judge_stats };
    int cmp_grid = std::min(64, (total_n + 255) / 256);
    CHECK_CU(cuLaunchKernel(E->fn_judge_cmp_judge, cmp_grid, 1, 1, 256, 1, 1, 0, E->stream_judge, p_cmp, nullptr));
    CHECK_CU(cuEventRecord(jev1, E->stream_judge));
    CHECK_CU(cuEventSynchronize(jev1));

    float j_ms = 0.0f;
    cuEventElapsedTime(&j_ms, jev0, jev1);
    cuEventDestroy_v2(jev0); cuEventDestroy_v2(jev1);

    float h_stats[4] = {0};
    uint32_t h_nan = 0;
    cuMemcpyDtoH_v2(h_stats, E->d_judge_stats, 4 * sizeof(float));
    memcpy(&h_nan, &h_stats[3], sizeof(uint32_t));

    std::vector<uint32_t> sm_judge(gx_g);
    cuMemcpyDtoH_v2(sm_judge.data(), E->d_judge_smids, (size_t)gx_g * sizeof(uint32_t));
    std::set<uint32_t> uniq_judge(sm_judge.begin(), sm_judge.end());

    if (out_judge_smids && max_smid_out > 0) {
        int idx = 0;
        for (uint32_t s : uniq_judge) {
            if (idx < max_smid_out) out_judge_smids[idx++] = (int)s;
        }
    }

    CHECK_CU(set_ctx(E->ctx_primary));
    out_stats[0] = (double)h_stats[0];
    out_stats[1] = (double)h_stats[1];
    out_stats[2] = (double)h_nan;
    out_stats[3] = (double)j_ms * 1000.0;
    out_stats[4] = (double)uniq_judge.size();
    out_stats[5] = (double)uniq_prim.size();
    return 0;
}

// ============================================================================
// 4. QWEN3 (0.6B & 8B) NATIVE Q4_K ENGINE & ACTIVE-PREFIX MIND-GIT DMA
// ============================================================================
int qwen3_init_model_h(
    void* handle,
    int n_layers, int hidden_size, int inter_size,
    int n_q_heads, int n_kv_heads, int head_dim,
    int vocab_size, int max_seq, int batch_B,
    float rms_eps, float rope_theta
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || n_layers > MAX_LAYERS) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    E->n_layers = n_layers;
    E->hidden_size = hidden_size;
    E->inter_size = inter_size;
    E->n_q_heads = n_q_heads;
    E->n_kv_heads = n_kv_heads;
    E->head_dim = head_dim;
    E->vocab_size = vocab_size;
    E->max_seq = max_seq;
    E->batch_B = batch_B;
    E->rms_eps = rms_eps;
    E->rope_theta = rope_theta;

    int q_dim = n_q_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

    CHECK_CU(cuMemAlloc_v2(&E->d_x,       (size_t)batch_B * hidden_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_xn,      (size_t)batch_B * hidden_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_q,       (size_t)batch_B * q_dim * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_k,       (size_t)batch_B * kv_dim * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_v,       (size_t)batch_B * kv_dim * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_attn,    (size_t)batch_B * q_dim * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_o,       (size_t)batch_B * hidden_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_gate,    (size_t)batch_B * inter_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_up,      (size_t)batch_B * inter_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_down,    (size_t)batch_B * hidden_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_logits,  (size_t)batch_B * vocab_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_tokens,  (size_t)batch_B * sizeof(int)));
    CHECK_CU(cuMemAlloc_v2(&E->d_max_log, (size_t)batch_B * sizeof(float)));

    // Position-major contiguous KV cache: [max_seq, n_layers, 2, B, n_kv_heads, head_dim] fp16
    E->kv_bytes_per_pos = (size_t)n_layers * 2 * (size_t)batch_B * (size_t)n_kv_heads * (size_t)head_dim * sizeof(uint16_t);
    E->kv_total_bytes = (size_t)max_seq * E->kv_bytes_per_pos;
    CHECK_CU(cuMemAlloc_v2(&E->d_kv_cache, E->kv_total_bytes));
    CHECK_CU(cuMemsetD8_v2(E->d_kv_cache, 0, E->kv_total_bytes));

    E->commit_slot_bytes = E->kv_total_bytes;
    for (int i = 0; i < 8; ++i) {
        CHECK_CU(cuMemHostAlloc(&E->commits[i].host_kv_buf, E->commit_slot_bytes, CU_MEMHOSTALLOC_PORTABLE));
        E->commits[i].valid = false;
    }

    E->model_loaded = true;
    return 0;
}

int qwen3_upload_globals_h(void* handle, const void* embed_f16, const void* lm_head_f16, const float* final_norm_f32) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    size_t emb_bytes = (size_t)E->vocab_size * E->hidden_size * sizeof(uint16_t);
    size_t norm_bytes = (size_t)E->hidden_size * sizeof(float);
    CHECK_CU(cuMemAlloc_v2(&E->d_embed_f16, emb_bytes));
    CHECK_CU(cuMemAlloc_v2(&E->d_lm_head_f16, emb_bytes));
    CHECK_CU(cuMemAlloc_v2(&E->d_final_norm, norm_bytes));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_embed_f16, embed_f16, emb_bytes));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_lm_head_f16, lm_head_f16, emb_bytes));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_final_norm, final_norm_f32, norm_bytes));
    return 0;
}

int qwen3_upload_layer_h(
    void* handle, int l,
    const void* q_q4k, size_t q_bytes,
    const void* k_q4k, size_t k_bytes,
    const void* v_q4k, size_t v_bytes,
    const void* o_q4k, size_t o_bytes,
    const void* gate_q4k, size_t gate_bytes,
    const void* up_q4k, size_t up_bytes,
    const void* down_q4k, size_t down_bytes,
    const float* in_norm, const float* post_norm,
    const float* q_norm, const float* k_norm
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || l < 0 || l >= E->n_layers) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    Qwen3LayerDev& L = E->layers[l];
    auto up = [](CUdeviceptr& dst, const void* src, size_t bytes) -> CUresult {
        CUresult r = cuMemAlloc_v2(&dst, bytes);
        if (r != CUDA_SUCCESS) return r;
        return cuMemcpyHtoD_v2(dst, src, bytes);
    };
    CHECK_CU(up(L.q_proj, q_q4k, q_bytes));
    CHECK_CU(up(L.k_proj, k_q4k, k_bytes));
    CHECK_CU(up(L.v_proj, v_q4k, v_bytes));
    CHECK_CU(up(L.o_proj, o_q4k, o_bytes));
    CHECK_CU(up(L.gate_proj, gate_q4k, gate_bytes));
    CHECK_CU(up(L.up_proj, up_q4k, up_bytes));
    CHECK_CU(up(L.down_proj, down_q4k, down_bytes));
    CHECK_CU(up(L.in_norm, in_norm, (size_t)E->hidden_size * sizeof(float)));
    CHECK_CU(up(L.post_norm, post_norm, (size_t)E->hidden_size * sizeof(float)));
    CHECK_CU(up(L.q_norm, q_norm, (size_t)E->head_dim * sizeof(float)));
    CHECK_CU(up(L.k_norm, k_norm, (size_t)E->head_dim * sizeof(float)));
    return 0;
}

int qwen3_clear_kv_h(void* handle) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    CHECK_CU(cuMemsetD8_v2(E->d_kv_cache, 0, E->kv_total_bytes));
    return 0;
}

// Active-Prefix Mind-Git Commit: snapshots ONLY [0 .. (pos+1) * kv_bytes_per_pos) in ONE PCIe DMA!
int mindgit_commit_h(void* handle, int slot_idx, int commit_id, int pos, int kernel_id, double* out_ms, size_t* out_bytes) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || slot_idx < 0 || slot_idx >= 8 || !E->commits[slot_idx].host_kv_buf) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    CHECK_CU(cuStreamSynchronize(E->stream_primary));
    int active_len = std::max(0, std::min(pos + 1, E->max_seq));
    size_t nbytes = (size_t)active_len * E->kv_bytes_per_pos;
    double t0 = now_ns();
    if (nbytes > 0) {
        CHECK_CU(cuMemcpyDtoH_v2(E->commits[slot_idx].host_kv_buf, E->d_kv_cache, nbytes));
    }
    double t1 = now_ns();
    E->commits[slot_idx].valid = true;
    E->commits[slot_idx].commit_id = commit_id;
    E->commits[slot_idx].pos = pos;
    E->commits[slot_idx].kernel_id = kernel_id;
    E->commits[slot_idx].kv_bytes_used = nbytes;
    if (out_ms) *out_ms = (t1 - t0) * 1e-6;
    if (out_bytes) *out_bytes = nbytes;
    return 0;
}

// Active-Prefix Mind-Git Rollback: restores committed prefix [0..pos] + zeros any dirty tail (pos+1..dirty_pos)!
int mindgit_rollback_h(void* handle, int slot_idx, int dirty_pos, double* out_ms, size_t* out_bytes) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || slot_idx < 0 || slot_idx >= 8 || !E->commits[slot_idx].valid) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    CHECK_CU(cuStreamSynchronize(E->stream_primary));
    size_t nbytes = E->commits[slot_idx].kv_bytes_used;
    int clean_end = E->commits[slot_idx].pos + 1;
    int dirty_end = std::max(clean_end, std::min(dirty_pos + 1, E->max_seq));
    size_t tail_bytes = (size_t)(dirty_end - clean_end) * E->kv_bytes_per_pos;

    double t0 = now_ns();
    if (nbytes > 0) {
        CHECK_CU(cuMemcpyHtoD_v2(E->d_kv_cache, E->commits[slot_idx].host_kv_buf, nbytes));
    }
    if (tail_bytes > 0) {
        CHECK_CU(cuMemsetD8_v2(E->d_kv_cache + nbytes, 0, tail_bytes));
    }
    double t1 = now_ns();
    if (out_ms) *out_ms = (t1 - t0) * 1e-6;
    if (out_bytes) *out_bytes = nbytes;
    return 0;
}

size_t mindgit_kv_total_bytes_h(void* handle) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    return E ? E->kv_total_bytes : 0;
}

size_t mindgit_kv_bytes_per_pos_h(void* handle) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    return E ? E->kv_bytes_per_pos : 0;
}

int mindgit_read_kv_bytes_h(void* handle, void* dst_host, size_t nbytes) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || nbytes > E->kv_total_bytes) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    CHECK_CU(cuStreamSynchronize(E->stream_primary));
    CHECK_CU(cuMemcpyDtoH_v2(dst_host, E->d_kv_cache, nbytes));
    return 0;
}

static inline CUresult launch_q4k_gemm(
    CUfunction fn, int batch_cap, CUstream st,
    CUdeviceptr dY, CUdeviceptr dW, CUdeviceptr dX,
    int M, int K, int B, CUdeviceptr d_smids
) {
    uint64_t null_p = 0;
    uint64_t sm_p = (uint64_t)d_smids;
    void* params[8] = { &dY, &dW, &dX, &M, &K, &B, &null_p, &sm_p };
    int gx = grid_x_for_gemm(M, batch_cap);
    return cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, st, params, nullptr);
}

int qwen3_decode_step_h(
    void* handle,
    const int* in_tokens_host,
    int pos,
    int run_judge,
    int judge_layer,
    int* out_next_tokens_host,
    float* out_max_logits_host,
    double* out_step_ms,
    double* out_judge
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || !E->model_loaded || E->active_slot < 0) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));

    int act_id = __atomic_load_n(&E->active_slot, __ATOMIC_ACQUIRE);
    CUfunction fn_gemm = E->slots[act_id].fn_primary;
    int cap = E->slots[act_id].batch_cap;
    int B = E->batch_B;
    int H = E->hidden_size;
    int I = E->inter_size;
    int q_dim = E->n_q_heads * E->head_dim;
    int kv_dim = E->n_kv_heads * E->head_dim;

    double t0 = now_ns();
    CHECK_CU(cuMemcpyHtoDAsync_v2(E->d_tokens, in_tokens_host, (size_t)B * sizeof(int), E->stream_primary));

    {
        int total = B * H;
        void* p[5] = { &E->d_x, &E->d_embed_f16, &E->d_tokens, &B, &H };
        CHECK_CU(cuLaunchKernel(E->fn_embed, (total + 255) / 256, 1, 1, 256, 1, 1, 0, E->stream_primary, p, nullptr));
    }

    if (out_judge) { for (int k = 0; k < 5; ++k) out_judge[k] = 0.0; }

    for (int l = 0; l < E->n_layers; ++l) {
        Qwen3LayerDev& L = E->layers[l];

        {
            void* p[6] = { &E->d_xn, &E->d_x, &L.in_norm, &B, &H, &E->rms_eps };
            CHECK_CU(cuLaunchKernel(E->fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, E->stream_primary, p, nullptr));
        }

        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, E->stream_primary, E->d_q, L.q_proj, E->d_xn, q_dim, H, B, 0));
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, E->stream_primary, E->d_k, L.k_proj, E->d_xn, kv_dim, H, B, 0));
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, E->stream_primary, E->d_v, L.v_proj, E->d_xn, kv_dim, H, B, 0));

        {
            void* p[15] = {
                &E->d_q, &E->d_k, &E->d_v, &L.q_norm, &L.k_norm, &E->d_kv_cache,
                &B, &E->n_q_heads, &E->n_kv_heads, &E->head_dim,
                &E->n_layers, &l, &pos, &E->rope_theta, &E->rms_eps
            };
            CHECK_CU(cuLaunchKernel(E->fn_qk_rope_kv, B, E->n_q_heads + E->n_kv_heads, 1,
                                    E->head_dim, 1, 1, 0, E->stream_primary, p, nullptr));
        }

        {
            void* p[10] = {
                &E->d_attn, &E->d_q, &E->d_kv_cache,
                &B, &E->n_q_heads, &E->n_kv_heads, &E->head_dim, &E->n_layers, &l, &pos
            };
            CHECK_CU(cuLaunchKernel(E->fn_gqa_attn, B, E->n_q_heads, 1,
                                    E->head_dim, 1, 1, 0, E->stream_primary, p, nullptr));
        }

        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, E->stream_primary, E->d_o, L.o_proj, E->d_attn, H, q_dim, B, 0));
        {
            int n = B * H;
            void* p[3] = { &E->d_x, &E->d_o, &n };
            CHECK_CU(cuLaunchKernel(E->fn_res_add, (n + 255) / 256, 1, 1, 256, 1, 1, 0, E->stream_primary, p, nullptr));
        }

        {
            void* p[6] = { &E->d_xn, &E->d_x, &L.post_norm, &B, &H, &E->rms_eps };
            CHECK_CU(cuLaunchKernel(E->fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, E->stream_primary, p, nullptr));
        }

        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, E->stream_primary, E->d_gate, L.gate_proj, E->d_xn, I, H, B, 0));
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, E->stream_primary, E->d_up, L.up_proj, E->d_xn, I, H, B, 0));

        if (run_judge && l == judge_layer && E->golden_slot >= 0) {
            CHECK_CU(cuStreamSynchronize(E->stream_primary));
            double jt0 = now_ns();
            CHECK_CU(set_ctx(E->ctx_judge));
            int cap_g = E->slots[E->golden_slot].batch_cap;
            int gx_g = grid_x_for_gemm(I, cap_g);
            CHECK_CU(launch_q4k_gemm(E->slots[E->golden_slot].fn_judge, cap_g, E->stream_judge,
                                     E->d_judge_Y_ref, L.gate_proj, E->d_xn, I, H, B, E->d_judge_smids));
            int total_n = B * I;
            cuMemsetD32Async(E->d_judge_stats, 0, 4, E->stream_judge);
            void* p_cmp[4] = { &E->d_gate, &E->d_judge_Y_ref, &total_n, &E->d_judge_stats };
            int cmp_grid = std::min(64, (total_n + 255) / 256);
            CHECK_CU(cuLaunchKernel(E->fn_judge_cmp_judge, cmp_grid, 1, 1, 256, 1, 1, 0, E->stream_judge, p_cmp, nullptr));
            CHECK_CU(cuStreamSynchronize(E->stream_judge));
            double jt1 = now_ns();

            float h_stats[4] = {0};
            uint32_t h_nan = 0;
            cuMemcpyDtoH_v2(h_stats, E->d_judge_stats, 4 * sizeof(float));
            memcpy(&h_nan, &h_stats[3], sizeof(uint32_t));

            std::vector<uint32_t> sm_j(gx_g);
            cuMemcpyDtoH_v2(sm_j.data(), E->d_judge_smids, (size_t)gx_g * sizeof(uint32_t));
            std::set<uint32_t> uniq_j(sm_j.begin(), sm_j.end());

            CHECK_CU(set_ctx(E->ctx_primary));
            if (out_judge) {
                out_judge[0] = (double)h_stats[0];
                out_judge[1] = (double)h_stats[1];
                out_judge[2] = (double)h_nan;
                out_judge[3] = (jt1 - jt0) * 1e-3;
                out_judge[4] = (double)uniq_j.size();
            }
        }

        {
            int n = B * I;
            void* p[4] = { &E->d_gate, &E->d_gate, &E->d_up, &n };
            CHECK_CU(cuLaunchKernel(E->fn_swiglu, (n + 255) / 256, 1, 1, 256, 1, 1, 0, E->stream_primary, p, nullptr));
        }
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, E->stream_primary, E->d_down, L.down_proj, E->d_gate, H, I, B, 0));
        {
            int n = B * H;
            void* p[3] = { &E->d_x, &E->d_down, &n };
            CHECK_CU(cuLaunchKernel(E->fn_res_add, (n + 255) / 256, 1, 1, 256, 1, 1, 0, E->stream_primary, p, nullptr));
        }
    }

    {
        void* p[6] = { &E->d_xn, &E->d_x, &E->d_final_norm, &B, &H, &E->rms_eps };
        CHECK_CU(cuLaunchKernel(E->fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, E->stream_primary, p, nullptr));
    }
    {
        int V = E->vocab_size;
        void* p[6] = { &E->d_logits, &E->d_lm_head_f16, &E->d_xn, &B, &V, &H };
        CHECK_CU(cuLaunchKernel(E->fn_lm_head, (V + 3) / 4, 1, 1, 128, 1, 1, 0, E->stream_primary, p, nullptr));
    }
    {
        int V = E->vocab_size;
        void* p[5] = { &E->d_tokens, &E->d_max_log, &E->d_logits, &B, &V };
        CHECK_CU(cuLaunchKernel(E->fn_argmax, B, 1, 1, 256, 1, 1, 0, E->stream_primary, p, nullptr));
    }

    CHECK_CU(cuMemcpyDtoHAsync_v2(out_next_tokens_host, E->d_tokens, (size_t)B * sizeof(int), E->stream_primary));
    if (out_max_logits_host) {
        CHECK_CU(cuMemcpyDtoHAsync_v2(out_max_logits_host, E->d_max_log, (size_t)B * sizeof(float), E->stream_primary));
    }
    CHECK_CU(cuStreamSynchronize(E->stream_primary));
    double t1 = now_ns();
    if (out_step_ms) *out_step_ms = (t1 - t0) * 1e-6;
    return 0;
}

// ============================================================================
// 5. GPU PARALLEL TEMPERING MCMC BRIDGE (PER-HANDLE -> DEDICATED GPU 1!)
// ============================================================================
int potts_init_gpu_h(
    void* handle, int R, int N,
    const void* prob_struct_bytes, size_t prob_size,
    const int16_t* init_orders, const int16_t* init_inv_pos,
    const uint8_t* init_stalls, const uint8_t* init_yields,
    const uint8_t* init_bars, const uint8_t* init_reg_maps,
    const float* temps, uint32_t seed
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    if (E->potts_ready) {
        cuMemFree_v2(E->d_potts_prob); cuMemFree_v2(E->d_potts_orders);
        cuMemFree_v2(E->d_potts_inv_pos); cuMemFree_v2(E->d_potts_stalls);
        cuMemFree_v2(E->d_potts_yields); cuMemFree_v2(E->d_potts_bars);
        cuMemFree_v2(E->d_potts_reg_maps); cuMemFree_v2(E->d_potts_energies);
        cuMemFree_v2(E->d_potts_temps); cuMemFree_v2(E->d_potts_rng);
        cuMemFree_v2(E->d_potts_accepted); cuMemFree_v2(E->d_potts_swaps);
        cuMemFree_v2(E->d_potts_feats);
    }

    E->potts_R = R; E->potts_N = N;
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_prob, prob_size));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_prob, prob_struct_bytes, prob_size));

    CHECK_CU(cuMemAlloc_v2(&E->d_potts_orders,   (size_t)R * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_inv_pos,  (size_t)R * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_stalls,   (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_yields,   (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_bars,     (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_reg_maps, (size_t)R * POTTS_MAX_REGS * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_energies, (size_t)R * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_temps,    (size_t)R * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_rng,      (size_t)R * sizeof(uint32_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_accepted, (size_t)R * sizeof(uint64_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_swaps,    sizeof(uint64_t)));
    CHECK_CU(cuMemAlloc_v2(&E->d_potts_feats,    (size_t)R * POTTS_NUM_FEATS * sizeof(float)));

    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_orders,   init_orders,   (size_t)R * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_inv_pos,  init_inv_pos,  (size_t)R * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_stalls,   init_stalls,   (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_yields,   init_yields,   (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_bars,     init_bars,     (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_reg_maps, init_reg_maps, (size_t)R * POTTS_MAX_REGS * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_temps,    temps,         (size_t)R * sizeof(float)));

    std::vector<float> init_e(R, 1e30f);
    std::vector<uint32_t> rngs(R);
    for (int i = 0; i < R; ++i) rngs[i] = seed ^ (uint32_t)(i * 2654435761u + 17u);
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_energies, init_e.data(), (size_t)R * sizeof(float)));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_rng,      rngs.data(),   (size_t)R * sizeof(uint32_t)));
    CHECK_CU(cuMemsetD8_v2(E->d_potts_accepted, 0, (size_t)R * sizeof(uint64_t)));
    CHECK_CU(cuMemsetD8_v2(E->d_potts_swaps, 0, sizeof(uint64_t)));

    E->potts_ready = true;
    return 0;
}

int potts_update_problem_h(void* handle, const void* prob_struct_bytes, size_t prob_size) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || !E->potts_ready) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    CHECK_CU(cuMemcpyHtoD_v2(E->d_potts_prob, prob_struct_bytes, prob_size));
    void* p[10] = {
        &E->d_potts_prob, &E->d_potts_orders, &E->d_potts_inv_pos,
        &E->d_potts_stalls, &E->d_potts_yields, &E->d_potts_bars,
        &E->d_potts_reg_maps, &E->d_potts_feats, &E->d_potts_energies, &E->potts_R
    };
    int gx = (E->potts_R + 127) / 128;
    CHECK_CU(cuLaunchKernel(E->fn_potts_features, gx, 1, 1, 128, 1, 1, 0, E->stream_primary, p, nullptr));
    CHECK_CU(cuStreamSynchronize(E->stream_primary));
    return 0;
}

int potts_extract_features_batch_h(
    void* handle, int count,
    const void* prob_struct_bytes, size_t prob_size,
    const int16_t* orders, const int16_t* inv_pos,
    const uint8_t* stalls, const uint8_t* yields,
    const uint8_t* bars, const uint8_t* reg_maps,
    float* out_features, float* out_energies
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    CUdeviceptr d_prob, d_ord, d_inv, d_st, d_yl, d_br, d_rm, d_ft, d_en;
    CHECK_CU(cuMemAlloc_v2(&d_prob, prob_size));
    CHECK_CU(cuMemAlloc_v2(&d_ord,  (size_t)count * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemAlloc_v2(&d_inv,  (size_t)count * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemAlloc_v2(&d_st,   (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&d_yl,   (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&d_br,   (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&d_rm,   (size_t)count * POTTS_MAX_REGS * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&d_ft,   (size_t)count * POTTS_NUM_FEATS * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&d_en,   (size_t)count * sizeof(float)));

    CHECK_CU(cuMemcpyHtoD_v2(d_prob, prob_struct_bytes, prob_size));
    CHECK_CU(cuMemcpyHtoD_v2(d_ord, orders, (size_t)count * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_inv, inv_pos, (size_t)count * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_st,  stalls, (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_yl,  yields, (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_br,  bars, (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_rm,  reg_maps, (size_t)count * POTTS_MAX_REGS * sizeof(uint8_t)));

    void* p[10] = { &d_prob, &d_ord, &d_inv, &d_st, &d_yl, &d_br, &d_rm, &d_ft, &d_en, &count };
    int gx = (count + 127) / 128;
    CHECK_CU(cuLaunchKernel(E->fn_potts_features, gx, 1, 1, 128, 1, 1, 0, E->stream_primary, p, nullptr));
    CHECK_CU(cuStreamSynchronize(E->stream_primary));

    CHECK_CU(cuMemcpyDtoH_v2(out_features, d_ft, (size_t)count * POTTS_NUM_FEATS * sizeof(float)));
    if (out_energies) CHECK_CU(cuMemcpyDtoH_v2(out_energies, d_en, (size_t)count * sizeof(float)));

    cuMemFree_v2(d_prob); cuMemFree_v2(d_ord); cuMemFree_v2(d_inv);
    cuMemFree_v2(d_st); cuMemFree_v2(d_yl); cuMemFree_v2(d_br);
    cuMemFree_v2(d_rm); cuMemFree_v2(d_ft); cuMemFree_v2(d_en);
    return 0;
}

int potts_run_pt_rounds_h(
    void* handle, int rounds, int steps_per_round,
    float* out_energies, double* out_ms,
    uint64_t* out_total_proposals, uint64_t* out_total_accepted, uint64_t* out_total_swaps
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || !E->potts_ready) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    int R = E->potts_R;
    int N = E->potts_N;
    int gx_step = (R + 127) / 128;
    int gx_exch = ((R / 2) + 127) / 128;

    CHECK_CU(cuMemsetD8_v2(E->d_potts_accepted, 0, (size_t)R * sizeof(uint64_t)));
    CHECK_CU(cuMemsetD8_v2(E->d_potts_swaps, 0, sizeof(uint64_t)));

    double t0 = now_ns();
    for (int rd = 0; rd < rounds; ++rd) {
        void* p_step13[13] = {
            &E->d_potts_prob, &E->d_potts_orders, &E->d_potts_inv_pos,
            &E->d_potts_stalls, &E->d_potts_yields, &E->d_potts_bars,
            &E->d_potts_reg_maps, &E->d_potts_energies, &E->d_potts_temps,
            &E->d_potts_rng, &E->d_potts_accepted, &R, &steps_per_round
        };
        CHECK_CU(cuLaunchKernel(E->fn_potts_step, gx_step, 1, 1, 128, 1, 1, 0, E->stream_primary, p_step13, nullptr));

        int parity = rd & 1;
        void* p_exch[13] = {
            &E->d_potts_orders, &E->d_potts_inv_pos, &E->d_potts_stalls,
            &E->d_potts_yields, &E->d_potts_bars, &E->d_potts_reg_maps,
            &E->d_potts_energies, &E->d_potts_temps, &E->d_potts_rng,
            &E->d_potts_swaps, &R, &N, &parity
        };
        CHECK_CU(cuLaunchKernel(E->fn_potts_exchange, gx_exch, 1, 1, 128, 1, 1, 0, E->stream_primary, p_exch, nullptr));
    }
    CHECK_CU(cuStreamSynchronize(E->stream_primary));
    double t1 = now_ns();

    if (out_energies) CHECK_CU(cuMemcpyDtoH_v2(out_energies, E->d_potts_energies, (size_t)R * sizeof(float)));
    std::vector<uint64_t> acc(R);
    CHECK_CU(cuMemcpyDtoH_v2(acc.data(), E->d_potts_accepted, (size_t)R * sizeof(uint64_t)));
    uint64_t tot_acc = 0;
    for (uint64_t x : acc) tot_acc += x;
    uint64_t tot_swaps = 0;
    CHECK_CU(cuMemcpyDtoH_v2(&tot_swaps, E->d_potts_swaps, sizeof(uint64_t)));

    if (out_ms) *out_ms = (t1 - t0) * 1e-6;
    if (out_total_proposals) *out_total_proposals = (uint64_t)R * (uint64_t)rounds * (uint64_t)steps_per_round;
    if (out_total_accepted) *out_total_accepted = tot_acc;
    if (out_total_swaps) *out_total_swaps = tot_swaps;
    return 0;
}

int potts_read_replica_h(
    void* handle, int r,
    int16_t* out_order, uint8_t* out_stall, uint8_t* out_yield,
    uint8_t* out_bar, uint8_t* out_reg_map, float* out_energy
) {
    SpecSassEngine* E = (SpecSassEngine*)handle;
    if (!E || !E->potts_ready || r < 0 || r >= E->potts_R) return -1;
    CHECK_CU(set_ctx(E->ctx_primary));
    CHECK_CU(cuMemcpyDtoH_v2(out_order,   E->d_potts_orders   + (size_t)r * POTTS_MAX_N * sizeof(int16_t), POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyDtoH_v2(out_stall,   E->d_potts_stalls   + (size_t)r * POTTS_MAX_N * sizeof(uint8_t), POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyDtoH_v2(out_yield,   E->d_potts_yields   + (size_t)r * POTTS_MAX_N * sizeof(uint8_t), POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyDtoH_v2(out_bar,     E->d_potts_bars     + (size_t)r * POTTS_MAX_N * sizeof(uint8_t), POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyDtoH_v2(out_reg_map, E->d_potts_reg_maps + (size_t)r * POTTS_MAX_REGS * sizeof(uint8_t), POTTS_MAX_REGS * sizeof(uint8_t)));
    if (out_energy) CHECK_CU(cuMemcpyDtoH_v2(out_energy, E->d_potts_energies + (size_t)r * sizeof(float), sizeof(float)));
    return 0;
}

} // extern "C"
