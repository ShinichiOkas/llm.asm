// ============================================================================
// potts_mcmc.cu — GPU-Accelerated Thermodynamic Potts / Ising Surrogate &
// Parallel Tempering MCMC Solver for SM86 SASS Schedules (1,024+ Replicas)
//
// Each replica maintains a full DAG-legal SM86 schedule spin configuration:
//   sigma = (order[N], stall[N], yield[N], bar[N], reg_map[128])
//
// Evaluates the hardware-grounded Potts/Ising Hamiltonian H_theta(sigma)
// trained directly on RTX 3090 %clock64 + CUDA event measurements, and runs
// batched Metropolis-Hastings + Parallel Tempering replica exchange on dedicated RTX 3090 (GPU 1).
// ============================================================================

#include <stdint.h>
#include <math.h>

static constexpr int MAX_N = 512;
static constexpr int MAX_REGS = 128;
static constexpr int NUM_FEATS = 24;

// Op classes for SM86 SASS instructions:
// 0 = INT_ALU (LOP3, IADD3, LEA)
// 1 = SHF (SHF.R, SHF.L)
// 2 = FP_ALU (FADD, FMUL)
// 3 = FFMA
// 4 = XU_FP16 (HADD2, MUFU, F2F, I2F)
// 5 = LDG
// 6 = LDS
// 7 = ADDR_WIDE (IMAD.WIDE, IMAD.X, IADD3.X)

struct PottsProblem {
    int N;                                 // number of instructions in compute BB (<= 512)
    int num_swizzlable;                    // number of swizzlable BB-local registers
    int op_class[MAX_N];                   // op class 0..7
    int src_reg[MAX_N * 3];                // up to 3 scalar R-reg sources (-1 if none)
    int dst_reg[MAX_N];                    // scalar R-reg dest (-1 if none)
    int raw_consumer[MAX_N];               // first RAW consumer original idx (-1 if none)
    int raw_req_lat[MAX_N];                // required fixed-latency cycles to consumer (0 for LDG/LDS)
    int is_var_load[MAX_N];                // 1=LDG, 2=LDS, 0=fixed
    int pinned_first;                      // 1 if original idx 0 must stay at slot 0
    uint32_t dep_succ[MAX_N * 16];         // 512-bit direct successor mask (RAW/WAR/WAW)
    uint32_t dep_pred[MAX_N * 16];         // 512-bit direct predecessor mask
    int swizzlable_regs[MAX_REGS];         // list of reg IDs eligible for bank swap
    float theta[NUM_FEATS];                // learned Potts/Ising energy weights (fitted on RTX 3090!)
    float bias;                            // learned energy offset (cycles/us scale)
};

__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
}

__device__ __forceinline__ float rand_u01(uint32_t& s) {
    return (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ bool has_edge(const uint32_t* mat, int u, int v) {
    return (mat[u * 16 + (v >> 5)] >> (v & 31)) & 1u;
}

// Compute the 24-dimensional Potts / Ising physical feature vector phi(sigma)
// and dot with learned silicon weights theta -> Hamiltonian H_theta(sigma).
__device__ float compute_potts_energy(
    const PottsProblem* __restrict__ prob,
    const int16_t* __restrict__ order,     // slot k -> orig_idx
    const int16_t* __restrict__ inv_pos,   // orig_idx -> slot k
    const uint8_t* __restrict__ stall,     // slot k -> stall (1..12)
    const uint8_t* __restrict__ yld,       // slot k -> yield (0..1)
    const uint8_t* __restrict__ bar,       // slot k -> barrier id (1..5 for LDG/LDS)
    const uint8_t* __restrict__ reg_map,   // orig_reg -> mapped_reg
    float* out_feats                       // optional [NUM_FEATS]
) {
    const int N = prob->N;
    float f[NUM_FEATS];
    #pragma unroll
    for (int i = 0; i < NUM_FEATS; ++i) f[i] = 0.0f;

    // Prefix sum of stalls for O(1) cycle-distance queries in +/-12 window!
    int pref[MAX_N + 1];
    pref[0] = 0;
    for (int k = 0; k < N; ++k) {
        pref[k + 1] = pref[k] + (int)stall[k];
    }

    // Track last seen barrier consumer slot for barrier contention coupling
    int bar_first_cons[6];
    int bar_count[6];
    #pragma unroll
    for (int b = 0; b < 6; ++b) { bar_first_cons[b] = 100000; bar_count[b] = 0; }

    for (int k = 0; k < N; ++k) {
        int u = order[k];
        int opc = prob->op_class[u];
        int st = stall[k];
        int y  = yld[k];

        // --- UNARY POTTS FIELDS h_i ---
        // f[0]: total stall sum (normalized /100)
        f[0] += (float)st * 0.01f;
        // f[1]: excess stall on ALU/FFMA/FP ops (st - 1)
        if (opc <= 3) f[1] += (float)(st - 1) * 0.01f;
        // f[2]: stall on LDS ops
        if (opc == 6) f[2] += (float)st * 0.01f;
        // f[3]: stall on LDG ops
        if (opc == 5) f[3] += (float)st * 0.01f;
        // f[4]: yield count on compute ops (ALU/FFMA)
        if (opc <= 3) f[4] += (float)y * 0.01f;
        // f[5]: yield count on memory ops (LDG/LDS)
        if (opc == 5 || opc == 6) f[5] += (float)y * 0.01f;

        // Register-bank conflict unary field (3-source FFMA / LOP3 / IADD3)
        int r0 = prob->src_reg[u * 3 + 0];
        int r1 = prob->src_reg[u * 3 + 1];
        int r2 = prob->src_reg[u * 3 + 2];
        int m0 = (r0 >= 0 && r0 < MAX_REGS) ? (int)reg_map[r0] : -1;
        int m1 = (r1 >= 0 && r1 < MAX_REGS) ? (int)reg_map[r1] : -1;
        int m2 = (r2 >= 0 && r2 < MAX_REGS) ? (int)reg_map[r2] : -1;

        if (m0 >= 0 && m1 >= 0 && m2 >= 0) {
            int p0 = m0 & 1, p1 = m1 & 1, p2 = m2 & 1;
            if (p0 == p1 && p1 == p2) {
                f[6] += 0.1f; // all 3 sources same parity (2-bank stall!)
            }
            int b0 = m0 & 3, b1 = m1 & 3, b2 = m2 & 3;
            int dups = (b0 == b1) + (b0 == b2) + (b1 == b2);
            f[7] += (float)dups * 0.05f; // mod-4 bank collisions
        }

        // --- PAIRWISE POTTS COUPLINGS J_{ij} OVER WINDOW |k2 - k| <= 12 ---
        // Reuse cache hit coupling (adjacent slots sharing src0 or src2)
        if (k + 1 < N) {
            int u2 = order[k + 1];
            int opc2 = prob->op_class[u2];
            int nr0 = prob->src_reg[u2 * 3 + 0];
            int nm0 = (nr0 >= 0 && nr0 < MAX_REGS) ? (int)reg_map[nr0] : -1;
            if (m0 >= 0 && m0 == nm0 && prob->dst_reg[u] != r0) {
                f[8] += 0.02f; // operand A .reuse hit
            }
            // Consecutive LDS-LDS MIO queue burst
            if (opc == 6 && opc2 == 6) {
                f[9] += 0.05f;
                if (st <= 1) f[10] += 0.05f; // tight back-to-back LDS burst
            }
            // Consecutive LDG-LDG burst
            if (opc == 5 && opc2 == 5) {
                f[11] += 0.05f;
            }
            // FFMA <-> LDS dual-pipe interleaving
            if ((opc == 3 && opc2 == 6) || (opc == 6 && opc2 == 3)) {
                f[12] += 0.02f;
            }
            // ALU <-> LDS interleaving
            if ((opc <= 2 && opc2 == 6) || (opc == 6 && opc2 <= 2)) {
                f[13] += 0.02f;
            }
            // Consecutive FFMA-FFMA chain (pipe throughput + reuse)
            if (opc == 3 && opc2 == 3) {
                f[14] += 0.02f;
            }
        }

        // MIO congestion within window [k+1 .. k+6]
        int lds_win = 0;
        int ldg_win = 0;
        int w_end = (k + 6 < N) ? (k + 6) : N;
        for (int k2 = k + 1; k2 < w_end; ++k2) {
            int o2 = prob->op_class[order[k2]];
            if (o2 == 6) lds_win++;
            else if (o2 == 5) ldg_win++;
        }
        if (opc == 6 && lds_win >= 3) {
            f[15] += (float)(lds_win - 2) * 0.02f; // dense LDS cluster MIO pressure
        }
        if (opc == 5 && ldg_win >= 2) {
            f[16] += (float)(ldg_win - 1) * 0.02f; // dense LDG cluster
        }

        // Producer -> first consumer latency hiding & scoreboard coupling!
        int cons_u = prob->raw_consumer[u];
        if (cons_u >= 0) {
            int kc = inv_pos[cons_u];
            int cyc_gap = (kc > k) ? (pref[kc] - pref[k]) : 0;
            int slot_gap = (kc > k) ? (kc - k) : 0;
            if (opc == 5) {
                // LDG latency hiding (~180-300 cyc; more hiding instructions before wait = lower energy!)
                float hidden = fminf((float)cyc_gap, 120.0f) * (1.0f / 120.0f);
                f[17] += (1.0f - hidden) * 0.1f; // unhidden LDG latency penalty
                f[18] += (float)k / (float)N * 0.1f; // late LDG issuance penalty
            } else if (opc == 6) {
                // LDS latency hiding (~24 cyc)
                float deficit = fmaxf(0.0f, 26.0f - (float)cyc_gap);
                f[19] += deficit * 0.01f; // unhidden LDS latency penalty
                if (slot_gap >= 14) f[20] += 0.02f; // well-hidden LDS bonus
            } else {
                // Fixed-latency RAW slack excess
                int req = prob->raw_req_lat[u];
                if (cyc_gap > req) {
                    f[21] += fminf((float)(cyc_gap - req), 8.0f) * 0.01f;
                }
            }
            // Track barrier contention on LDG/LDS
            if (opc == 5 || opc == 6) {
                int b = bar[k];
                if (b >= 1 && b <= 5) {
                    if (bar_count[b] > 0) {
                        int span = abs(kc - bar_first_cons[b]);
                        f[22] += fminf((float)span, 64.0f) * 0.005f; // barrier consumer-span mismatch!
                    }
                    if (kc < bar_first_cons[b]) bar_first_cons[b] = kc;
                    bar_count[b]++;
                }
            }
        }
    }

    // f[23]: total instruction-weighted issue span (pref[N] / N)
    f[23] = (float)pref[N] / (float)(N > 0 ? N : 1);

    float E = prob->bias;
    #pragma unroll
    for (int i = 0; i < NUM_FEATS; ++i) {
        E += prob->theta[i] * f[i];
        if (out_feats) out_feats[i] = f[i];
    }
    return E;
}

// Check if fixed-latency constraints are satisfied around slot k (exact SM86 safety!)
__device__ bool check_local_latency_ok(
    const PottsProblem* __restrict__ prob,
    const int16_t* __restrict__ order,
    const int16_t* __restrict__ inv_pos,
    const uint8_t* __restrict__ stall,
    int k_changed
) {
    const int N = prob->N;
    int lo = (k_changed - 10 > 0) ? (k_changed - 10) : 0;
    int hi = (k_changed + 1 < N) ? (k_changed + 1) : (N - 1);
    for (int p = lo; p <= hi; ++p) {
        int u = order[p];
        int req = prob->raw_req_lat[u];
        if (req <= 1) continue;
        int cu = prob->raw_consumer[u];
        if (cu < 0) continue;
        int kc = inv_pos[cu];
        if (kc <= p || kc > p + 12) continue;
        int gap = 0;
        for (int s = p; s < kc; ++s) gap += (int)stall[s];
        if (gap < req) return false;
    }
    return true;
}

// Batched GPU Parallel Tempering MCMC Step Kernel:
// 1 block per replica? Even faster: 1 thread per replica (R=1024 threads = 8 blocks x 128 threads),
// OR 1 block per 32 replicas. With 1024 replicas = 1024 threads across 82 SMs,
// each thread executes `steps_per_launch` Metropolis proposals independently!
extern "C" __global__
void potts_mcmc_step_kernel(
    const PottsProblem* __restrict__ prob,
    int16_t* __restrict__ all_orders,      // [R, MAX_N]
    int16_t* __restrict__ all_inv_pos,     // [R, MAX_N]
    uint8_t* __restrict__ all_stalls,      // [R, MAX_N]
    uint8_t* __restrict__ all_yields,      // [R, MAX_N]
    uint8_t* __restrict__ all_bars,        // [R, MAX_N]
    uint8_t* __restrict__ all_reg_maps,    // [R, MAX_REGS]
    float* __restrict__ all_energies,      // [R]
    const float* __restrict__ temps,       // [R] geometric temperature ladder
    uint32_t* __restrict__ rng_states,     // [R]
    uint64_t* __restrict__ accepted_cnt,   // [R]
    int R, int steps_per_launch
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;

    const int N = prob->N;
    int16_t* order   = all_orders   + (size_t)r * MAX_N;
    int16_t* inv_pos = all_inv_pos  + (size_t)r * MAX_N;
    uint8_t* stall   = all_stalls   + (size_t)r * MAX_N;
    uint8_t* yld     = all_yields   + (size_t)r * MAX_N;
    uint8_t* bar     = all_bars     + (size_t)r * MAX_N;
    uint8_t* reg_map = all_reg_maps + (size_t)r * MAX_REGS;

    uint32_t rng = rng_states[r];
    float T = temps[r];
    float inv_T = 1.0f / fmaxf(T, 1e-5f);
    float cur_E = all_energies[r];
    if (cur_E > 1e20f) {
        cur_E = compute_potts_energy(prob, order, inv_pos, stall, yld, bar, reg_map, nullptr);
    }

    uint64_t acc = 0;
    int start_k = prob->pinned_first ? 1 : 0;

    for (int step = 0; step < steps_per_launch; ++step) {
        float u_move = rand_u01(rng);

        if (u_move < 0.45f) {
            // MOVE 1: DAG-legal adjacent swap (k, k+1)
            int k = start_k + (int)(xorshift32(rng) % (uint32_t)(N - 1 - start_k));
            int a = order[k];
            int b = order[k + 1];
            if (has_edge(prob->dep_succ, a, b)) continue; // violates RAW/WAR/WAW!

            // Tentatively swap
            order[k] = b; order[k + 1] = a;
            inv_pos[b] = k; inv_pos[a] = k + 1;

            // Swap barrier tags with their instructions
            uint8_t ba = bar[k], bb_v = bar[k + 1];
            bar[k] = bb_v; bar[k + 1] = ba;

            // Ensure fixed-latency stays legal around k, k+1
            if (!check_local_latency_ok(prob, order, inv_pos, stall, k) ||
                !check_local_latency_ok(prob, order, inv_pos, stall, k + 1)) {
                order[k] = a; order[k + 1] = b;
                inv_pos[a] = k; inv_pos[b] = k + 1;
                bar[k] = ba; bar[k + 1] = bb_v;
                continue;
            }

            float new_E = compute_potts_energy(prob, order, inv_pos, stall, yld, bar, reg_map, nullptr);
            float dE = new_E - cur_E;
            if (dE <= 0.0f || rand_u01(rng) < expf(-dE * inv_T)) {
                cur_E = new_E;
                acc++;
            } else {
                order[k] = a; order[k + 1] = b;
                inv_pos[a] = k; inv_pos[b] = k + 1;
                bar[k] = ba; bar[k + 1] = bb_v;
            }
        } else if (u_move < 0.72f) {
            // MOVE 2: Stall mutation (+1 / -1 in [1..8]) respecting SM86 fixed-latency floor
            int k = start_k + (int)(xorshift32(rng) % (uint32_t)(N - start_k));
            uint8_t old_st = stall[k];
            int delta = (xorshift32(rng) & 1u) ? 1 : -1;
            int nst = (int)old_st + delta;
            if (nst < 1 || nst > 8) continue;
            stall[k] = (uint8_t)nst;
            if (delta < 0 && !check_local_latency_ok(prob, order, inv_pos, stall, k)) {
                stall[k] = old_st;
                continue;
            }
            float new_E = compute_potts_energy(prob, order, inv_pos, stall, yld, bar, reg_map, nullptr);
            float dE = new_E - cur_E;
            if (dE <= 0.0f || rand_u01(rng) < expf(-dE * inv_T)) {
                cur_E = new_E;
                acc++;
            } else {
                stall[k] = old_st;
            }
        } else if (u_move < 0.85f) {
            // MOVE 3: Yield hint flip (0 <-> 1)
            int k = start_k + (int)(xorshift32(rng) % (uint32_t)(N - start_k));
            if (stall[k] >= 12) continue;
            uint8_t old_y = yld[k];
            yld[k] = old_y ^ 1u;
            float new_E = compute_potts_energy(prob, order, inv_pos, stall, yld, bar, reg_map, nullptr);
            float dE = new_E - cur_E;
            if (dE <= 0.0f || rand_u01(rng) < expf(-dE * inv_T)) {
                cur_E = new_E;
                acc++;
            } else {
                yld[k] = old_y;
            }
        } else if (u_move < 0.94f && prob->num_swizzlable >= 2) {
            // MOVE 4: Bijective Register-Bank Swizzle (swap two BB-local register IDs!)
            int i1 = (int)(xorshift32(rng) % (uint32_t)prob->num_swizzlable);
            int i2 = (int)(xorshift32(rng) % (uint32_t)(prob->num_swizzlable - 1));
            if (i2 >= i1) i2++;
            int r1 = prob->swizzlable_regs[i1];
            int r2 = prob->swizzlable_regs[i2];
            uint8_t m1 = reg_map[r1], m2 = reg_map[r2];
            reg_map[r1] = m2; reg_map[r2] = m1;
            float new_E = compute_potts_energy(prob, order, inv_pos, stall, yld, bar, reg_map, nullptr);
            float dE = new_E - cur_E;
            if (dE <= 0.0f || rand_u01(rng) < expf(-dE * inv_T)) {
                cur_E = new_E;
                acc++;
            } else {
                reg_map[r1] = m1; reg_map[r2] = m2;
            }
        } else {
            // MOVE 5: Barrier channel reassignment (B1..B5) on a variable-latency LDG/LDS slot
            int k = start_k + (int)(xorshift32(rng) % (uint32_t)(N - start_k));
            int u = order[k];
            if (prob->is_var_load[u] == 0) continue;
            uint8_t old_b = bar[k];
            uint8_t new_b = (uint8_t)(1 + (xorshift32(rng) % 5u));
            if (new_b == old_b) continue;
            bar[k] = new_b;
            float new_E = compute_potts_energy(prob, order, inv_pos, stall, yld, bar, reg_map, nullptr);
            float dE = new_E - cur_E;
            if (dE <= 0.0f || rand_u01(rng) < expf(-dE * inv_T)) {
                cur_E = new_E;
                acc++;
            } else {
                bar[k] = old_b;
            }
        }
    }

    all_energies[r] = cur_E;
    rng_states[r] = rng;
    accepted_cnt[r] += acc;
}

// Parallel Tempering Replica Exchange Kernel (even/odd pairs along temperature ladder)
extern "C" __global__
void potts_pt_exchange_kernel(
    int16_t* __restrict__ all_orders,
    int16_t* __restrict__ all_inv_pos,
    uint8_t* __restrict__ all_stalls,
    uint8_t* __restrict__ all_yields,
    uint8_t* __restrict__ all_bars,
    uint8_t* __restrict__ all_reg_maps,
    float* __restrict__ all_energies,
    const float* __restrict__ temps,
    uint32_t* __restrict__ rng_states,
    uint64_t* __restrict__ swap_cnt,
    int R, int N, int parity
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int r0 = pair_idx * 2 + parity;
    int r1 = r0 + 1;
    if (r1 >= R) return;

    float E0 = all_energies[r0];
    float E1 = all_energies[r1];
    float beta0 = 1.0f / fmaxf(temps[r0], 1e-5f);
    float beta1 = 1.0f / fmaxf(temps[r1], 1e-5f);
    // Standard PT swap criterion: delta = (beta0 - beta1) * (E1 - E0)
    // Since T0 < T1 => beta0 > beta1: if E1 < E0 (hotter replica found lower energy!), delta < 0 -> accept with prob 1!
    float log_acc = (beta0 - beta1) * (E0 - E1);
    uint32_t rng = rng_states[r0];
    bool do_swap = (log_acc >= 0.0f) || (rand_u01(rng) < expf(log_acc));
    rng_states[r0] = rng;
    if (!do_swap) return;

    // Swap states between r0 and r1
    all_energies[r0] = E1;
    all_energies[r1] = E0;
    int16_t* o0 = all_orders + (size_t)r0 * MAX_N;
    int16_t* o1 = all_orders + (size_t)r1 * MAX_N;
    int16_t* p0 = all_inv_pos + (size_t)r0 * MAX_N;
    int16_t* p1 = all_inv_pos + (size_t)r1 * MAX_N;
    uint8_t* s0 = all_stalls + (size_t)r0 * MAX_N;
    uint8_t* s1 = all_stalls + (size_t)r1 * MAX_N;
    uint8_t* y0 = all_yields + (size_t)r0 * MAX_N;
    uint8_t* y1 = all_yields + (size_t)r1 * MAX_N;
    uint8_t* b0 = all_bars   + (size_t)r0 * MAX_N;
    uint8_t* b1 = all_bars   + (size_t)r1 * MAX_N;
    for (int k = 0; k < N; ++k) {
        int16_t to = o0[k]; o0[k] = o1[k]; o1[k] = to;
        int16_t tp = p0[k]; p0[k] = p1[k]; p1[k] = tp;
        uint8_t ts = s0[k]; s0[k] = s1[k]; s1[k] = ts;
        uint8_t ty = y0[k]; y0[k] = y1[k]; y1[k] = ty;
        uint8_t tb = b0[k]; b0[k] = b1[k]; b1[k] = tb;
    }
    uint8_t* m0 = all_reg_maps + (size_t)r0 * MAX_REGS;
    uint8_t* m1 = all_reg_maps + (size_t)r1 * MAX_REGS;
    for (int j = 0; j < MAX_REGS; ++j) {
        uint8_t tm = m0[j]; m0[j] = m1[j]; m1[j] = tm;
    }
    atomicAdd((unsigned long long*)swap_cnt, 1ULL);
}

// Helper kernel: compute exact 24-dim Potts feature vector for a batch of schedules
// (so Python training and GPU MCMC use the EXACT SAME feature function — zero train/eval skew!)
extern "C" __global__
void potts_extract_features_kernel(
    const PottsProblem* __restrict__ prob,
    const int16_t* __restrict__ all_orders,
    const int16_t* __restrict__ all_inv_pos,
    const uint8_t* __restrict__ all_stalls,
    const uint8_t* __restrict__ all_yields,
    const uint8_t* __restrict__ all_bars,
    const uint8_t* __restrict__ all_reg_maps,
    float* __restrict__ out_features,      // [R, NUM_FEATS]
    float* __restrict__ out_energies,      // [R]
    int R
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    float E = compute_potts_energy(
        prob,
        all_orders   + (size_t)r * MAX_N,
        all_inv_pos  + (size_t)r * MAX_N,
        all_stalls   + (size_t)r * MAX_N,
        all_yields   + (size_t)r * MAX_N,
        all_bars     + (size_t)r * MAX_N,
        all_reg_maps + (size_t)r * MAX_REGS,
        out_features + (size_t)r * NUM_FEATS
    );
    if (out_energies) out_energies[r] = E;
}
