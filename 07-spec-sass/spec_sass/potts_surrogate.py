"""Hardware-Grounded Potts / Ising Surrogate & Batched GPU Parallel Tempering MCMC.

Trains a compact 24-feature Potts/Ising Hamiltonian H_theta(sigma) directly on
real RTX 3090 (SM86) CUDA event & %clock64 measurements, then runs 1,024-replica
Parallel Tempering MCMC natively on dedicated RTX 3090 (GPU 1) with active Hardware-in-the-Loop (HIL)
refinement and ABBA/BAAB verification before every champion promotion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .runtime_bridge import AbbaResult, SpecSassRuntime
from .sass_mutator import (
    POTTS_MAX_N,
    POTTS_MAX_REGS,
    POTTS_NUM_FEATS,
    SM86CubinMutator,
    ScheduleState,
)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    def ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        sorted_values = a[order]
        edges = [0, *(np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1), len(a)]
        result = np.empty(len(a), dtype=np.float64)
        for start, end in zip(edges, edges[1:]):
            result[order[start:end]] = (start + end - 1) / 2
        return result

    return _pearson_corr(ranks(x), ranks(y))


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    dx = x.astype(np.float64) - np.mean(x)
    dy = y.astype(np.float64) - np.mean(y)
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / denom) if denom > 1e-12 else 0.0


@dataclass
class OptimizationReport:
    baseline_us: float
    baseline_clk: float
    champion_us: float
    champion_clk: float
    champion_slot: int
    champion_state: ScheduleState
    champion_cubin: bytes
    champion_stats: Dict[str, int]
    abba_final: AbbaResult
    aa_noise_pct: float
    surrogate_cv_spearman: float
    surrogate_cv_pearson: float
    surrogate_cv_mae_us: float
    calib_cv_spearman: float
    calib_cv_pearson: float
    calib_cv_mae_us: float
    total_mcmc_proposals: int
    total_mcmc_accepted: int
    total_pt_swaps: int
    mcmc_proposals_per_sec: float
    energy_history: List[float] = field(default_factory=list)
    champion_history: List[Dict[str, float]] = field(default_factory=list)
    theta: List[float] = field(default_factory=list)


class PottsSurrogateOptimizer:
    """Hardware-in-the-loop Potts/Ising + GPU Parallel Tempering SM86 SASS optimizer."""

    def __init__(
        self,
        mutator: SM86CubinMutator,
        runtime: SpecSassRuntime,
        bench_handle: int,
        batch_cap: int = 8,
        num_replicas: int = 1024,
        ridge_lambda: float = 6.0,
        seed: int = 20261208,
    ) -> None:
        self.mutator = mutator
        self.rt = runtime
        self.bench_handle = bench_handle
        self.batch_cap = batch_cap
        self.R = num_replicas
        self.ridge_lambda = ridge_lambda
        self.rng = np.random.default_rng(seed)

        # Physics-informed prior weights before silicon calibration
        self.theta = np.zeros(POTTS_NUM_FEATS, dtype=np.float32)
        self.theta[0] = 0.8   # total stall sum
        self.theta[1] = 0.5   # excess ALU stall
        self.theta[6] = 1.5   # 2-bank conflict
        self.theta[7] = 0.4   # 4-bank collision
        self.theta[8] = -0.3  # reuse hit bonus
        self.theta[15] = 0.6  # LDS MIO burst congestion
        self.theta[17] = 1.2  # unhidden LDG latency
        self.theta[19] = 0.8  # unhidden LDS latency
        self.theta[22] = 0.4  # barrier consumer-span contention
        self.bias = 0.0

        self.X_feats: List[np.ndarray] = []
        self.y_us: List[float] = []
        self.measured_states: List[Tuple[ScheduleState, float]] = []

    def _extract_features(self, states: List[ScheduleState]) -> Tuple[np.ndarray, np.ndarray]:
        m = len(states)
        orders = np.zeros((m, POTTS_MAX_N), dtype=np.int16)
        inv_pos = np.zeros((m, POTTS_MAX_N), dtype=np.int16)
        stalls = np.ones((m, POTTS_MAX_N), dtype=np.uint8)
        yields = np.zeros((m, POTTS_MAX_N), dtype=np.uint8)
        bars = np.full((m, POTTS_MAX_N), 7, dtype=np.uint8)
        reg_maps = np.zeros((m, POTTS_MAX_REGS), dtype=np.uint8)
        for i, st in enumerate(states):
            o, ip, s, y, b, rm = self.mutator.state_to_gpu_arrays(st)
            orders[i] = o
            inv_pos[i] = ip
            stalls[i] = s
            yields[i] = y
            bars[i] = b
            reg_maps[i] = rm
        prob = self.mutator.pack_potts_problem(self.theta, self.bias)
        return self.rt.potts_extract_features(prob, orders, inv_pos, stalls, yields, bars, reg_maps)

    def _fit_ridge(self) -> Tuple[float, float, float]:
        """Fit Potts/Ising couplings theta on real silicon measurements with auto-tuned ridge lambda."""
        y = np.asarray(self.y_us, dtype=np.float64)
        if len(y) < 2:
            raise ValueError("Potts calibration needs at least two exact measurements")
        X = np.vstack(self.X_feats).astype(np.float64)
        n, d = X.shape

        def solve_weights(X_tr: np.ndarray, y_tr: np.ndarray, lam: float) -> Tuple[np.ndarray, float]:
            # Center at the training mean so the intercept is unpenalized and
            # held-out schedules cannot influence the feature scale.
            mu = X_tr.mean(axis=0)
            sd = X_tr.std(axis=0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            Xs = (X_tr - mu) / sd
            ym = float(y_tr.mean())
            A = Xs.T @ Xs + lam * np.eye(d)
            w_s = np.linalg.solve(A, Xs.T @ (y_tr - ym))
            w = w_s / sd
            b = ym - float(np.dot(w, mu))
            return w, b

        perm = np.arange(n)
        rng_cv = np.random.default_rng(42)
        rng_cv.shuffle(perm)
        k_folds = min(5, max(2, n // 4))

        # Select ridge strength with one out-of-fold prediction per schedule.
        best_lam = self.ridge_lambda
        best_mae = 1e30
        best_sp = -2.0
        best_pr = 0.0
        for lam in (0.5, 2.0, 6.0, 18.0, 50.0):
            oof_pred = np.empty(n, dtype=np.float64)
            for fold in range(k_folds):
                val_idx = perm[fold::k_folds]
                tr_idx = np.setdiff1d(perm, val_idx)
                w_f, b_f = solve_weights(X[tr_idx], y[tr_idx], lam)
                oof_pred[val_idx] = X[val_idx] @ w_f + b_f
            mae = float(np.mean(np.abs(oof_pred - y)))
            sp = _spearman_corr(oof_pred, y)
            pr = _pearson_corr(oof_pred, y)
            if mae < best_mae:
                best_mae = mae
                best_sp = sp
                best_pr = pr
                best_lam = lam

        self.ridge_lambda = best_lam
        w_full, b_full = solve_weights(X, y, best_lam)
        self.theta = w_full.astype(np.float32)
        self.bias = float(b_full)
        return best_sp, best_pr, best_mae

    def _generate_calibration_population(self, n_samples: int, include_conservative: bool = True) -> List[ScheduleState]:
        n = len(self.mutator.bb)
        pop: List[ScheduleState] = []

        if include_conservative:
            pop.append(self.mutator.conservative_sass_state())
        pop.append(self.mutator.baseline_state())
        # Tight-stall identity state (minimum verified SM86 fixed-latency stalls + split LDG/LDS barriers)
        tight_id = ScheduleState(
            order=list(range(n)),
            stalls=[1] * n,
            yields=[0] * n,
            bars=[(1 + (k % 2)) if self.mutator.bb[k].is_var_load == 1 else ((3 + (k % 3)) if self.mutator.bb[k].is_var_load == 2 else 7) for k in range(n)],
            reg_map=list(range(POTTS_MAX_REGS)),
            tag="tight_identity",
        )
        pop.append(tight_id)
        # Bank-swizzled variants of identity order (exploring 10! BB-local register-bank permutations!)
        swiz_init = self.mutator.swizzlable_regs
        for sw_k in range(4):
            rm = list(range(POTTS_MAX_REGS))
            if len(swiz_init) >= 2:
                perm = list(swiz_init)
                self.rng.shuffle(perm)
                for a, b in zip(swiz_init, perm):
                    rm[a] = b
            pop.append(ScheduleState(
                order=list(range(n)),
                stalls=[1] * n,
                yields=[1 if (self.rng.random() < 0.1 * sw_k) else 0 for _ in range(n)],
                bars=[(1 + (k % 2)) if self.mutator.bb[k].is_var_load == 1 else ((3 + (k % 3)) if self.mutator.bb[k].is_var_load == 2 else 7) for k in range(n)],
                reg_map=rm,
                tag=f"id_swiz_{sw_k}",
            ))

        # Structured diverse sweep covering LDG/LDS hoisting, cooldowns, stalls, yields, barriers & bank swizzles
        grid_presets = [
            (220, 80, 12, 0, 1, 1, 0, 24),
            (220, 80, 12, 5, 2, 1, 0, 24),
            (200, 60, 10, -5, 3, 1, 0, 20),
            (180, 40, 8, 15, 4, 1, 0, 0),
            (250, 100, 15, 10, 2, 1, 1, 28),
            (100, 100, 10, 0, 1, 2, 0, 0),
            (50, 20, 5, -10, 5, 2, 1, 0),
            (0, 0, 10, 0, 0, 1, 0, 24),
            (-20, -20, 2, 20, 0, 3, 1, 0),
            (300, 50, 15, -15, 3, 1, 0, 26),
        ]
        for idx, (w_ldg, w_lds, w_d, w_f, cd, st_base, yld_p, _cut) in enumerate(grid_presets):
            order = self.mutator.list_schedule(
                w_ldg=w_ldg, w_lds=w_lds, w_depth=w_d, w_ffma=w_f, lds_cooldown=cd
            )
            stalls = [st_base] * n
            yields = [yld_p] * n
            bars = [
                (1 + (k % 5)) if self.mutator.bb[u].is_var_load else 7
                for k, u in enumerate(order)
            ]
            rmap = list(range(POTTS_MAX_REGS))
            pop.append(ScheduleState(order, stalls, yields, bars, rmap, tag=f"preset_{idx}"))

        # Random diverse perturbations for rich Potts coupling identification
        swiz = self.mutator.swizzlable_regs
        while len(pop) < n_samples:
            s_id = len(pop)
            w_ldg = float(self.rng.uniform(-40, 320))
            w_lds = float(self.rng.uniform(-30, 140))
            w_d = float(self.rng.uniform(0, 20))
            w_f = float(self.rng.uniform(-25, 25))
            cd = int(self.rng.integers(0, 6))
            noise = float(self.rng.uniform(0, 25))
            order = self.mutator.list_schedule(
                w_ldg=w_ldg, w_lds=w_lds, w_depth=w_d, w_ffma=w_f,
                lds_cooldown=cd, seed=int(self.rng.integers(1, 10**9)), noise_scale=noise,
            )
            st_mode = int(self.rng.integers(0, 6))
            if st_mode == 0:
                stalls = [1] * n
            elif st_mode == 1:
                stalls = [int(self.rng.integers(1, 3)) for _ in range(n)]
            elif st_mode == 2:
                stalls = [int(self.rng.integers(1, 5)) for _ in range(n)]
            elif st_mode == 3:
                stalls = [int(self.rng.integers(2, 6)) for _ in range(n)]
            elif st_mode == 4:
                base_st = int(self.rng.integers(2, 6))
                stalls = [base_st] * n
            else:
                stalls = [int(self.rng.integers(2, 5)) if self.mutator.bb[u].is_var_load == 2 else 1 for u in order]

            yld_prob = float(self.rng.uniform(0.0, 0.5))
            yields = [1 if self.rng.random() < yld_prob else 0 for _ in range(n)]
            bar_mode = int(self.rng.integers(0, 3))
            if bar_mode == 0:
                bars = [(1 + (k % 5)) if self.mutator.bb[u].is_var_load else 7 for k, u in enumerate(order)]
            elif bar_mode == 1:
                bars = [(1 if self.mutator.bb[u].is_var_load == 1 else (4 if self.mutator.bb[u].is_var_load == 2 else 7)) for u in order]
            else:
                bars = [int(self.rng.integers(1, 6)) if self.mutator.bb[u].is_var_load else 7 for u in order]

            rmap = list(range(POTTS_MAX_REGS))
            if len(swiz) >= 4 and self.rng.random() < 0.6:
                perm_swiz = list(swiz)
                self.rng.shuffle(perm_swiz)
                for orig_r, new_r in zip(swiz, perm_swiz):
                    rmap[orig_r] = new_r
            pop.append(ScheduleState(order, stalls, yields, bars, rmap, tag=f"cal_{s_id}"))

        return pop[:n_samples]

    def optimize(
        self,
        baseline_slot: int,
        baseline_state: ScheduleState,
        n_cal: int = 36,
        hil_rounds: int = 4,
        pt_rounds_per_hil: int = 12,
        pt_steps_per_round: int = 16,
        topk_per_hil: int = 6,
        abba_iters_fast: int = 30,
        abba_iters_final: int = 80,
        lds_implicit_threshold: int = 0,
        on_event: Optional[Callable[[Dict[str, object]], None]] = None,
        on_champion_cubin: Optional[Callable[[bytes, Dict[str, object]], None]] = None,
    ) -> OptimizationReport:
        """Full Hardware-in-the-Loop Potts/Ising + GPU Parallel Tempering optimization."""
        # 0. Stabilize RTX 3090 boost clocks to thermal steady-state, then establish A/A noise floor!
        self.rt.bench_abba(baseline_slot, baseline_slot, self.bench_handle, rounds=2, iters=250)
        aa = self.rt.bench_abba(baseline_slot, baseline_slot, self.bench_handle, rounds=4, iters=abba_iters_final)
        aa_noise_pct = abs(aa.delta_pct)
        baseline_us = aa.med_a_us
        baseline_clk = aa.clk_a

        champion_slot = baseline_slot
        champion_us = baseline_us
        champion_clk = baseline_clk
        champion_state = baseline_state
        champion_cubin, champion_stats = self.mutator.emit_cubin(
            baseline_state, respect_state_stalls=True, enable_reuse=(baseline_state.tag != "conservative_sass")
        )
        energy_history: List[float] = []
        champion_history: List[Dict[str, float]] = [
            {"step": 0, "us": baseline_us, "clk": baseline_clk, "gain_pct": 0.0}
        ]

        if on_event:
            on_event({
                "phase": "aa_calibration",
                "baseline_us": baseline_us,
                "baseline_clk": baseline_clk,
                "aa_noise_pct": aa_noise_pct,
            })

        # 1. Calibration sweep on dedicated RTX 3090 (GPU 1) to ground the Potts Hamiltonian
        # Canonicalize every state first so Potts features match the EXACT emitted SM86 binary!
        raw_cal_states = self._generate_calibration_population(n_cal, include_conservative=True)
        cal_records = []
        for st in raw_cal_states:
            enable_ru = (st.tag != "conservative_sass")
            canon_st, cb, info = self.mutator.canonicalize_state(
                st, respect_state_stalls=True, enable_reuse=enable_ru, lds_implicit_threshold=0
            )
            cal_records.append((canon_st, cb, info))

        cal_feats, _ = self._extract_features([rec[0] for rec in cal_records])

        for idx, (st, cb, info) in enumerate(cal_records):
            slot, _ld_ms = self.rt.load_mutant(cb, self.mutator.kernel_name, batch_cap=self.batch_cap)
            res = self.rt.bench_abba(baseline_slot, slot, self.bench_handle, rounds=2, iters=abba_iters_fast)
            if not res.exact:
                self.rt.ban_slot(slot)
                continue
            # Scale relative to baseline_us to eliminate slow thermal drift across calibration sweep!
            norm_us = baseline_us * (res.med_b_us / res.med_a_us)
            self.X_feats.append(cal_feats[idx])
            self.y_us.append(norm_us)
            self.measured_states.append((st, norm_us))

            if norm_us < champion_us * (1.0 - max(0.002, aa_noise_pct * 0.02)):
                # Confirm with stricter ABBA against current champion
                conf = self.rt.bench_abba(champion_slot, slot, self.bench_handle, rounds=3, iters=abba_iters_fast)
                if conf.exact and conf.delta_pct > max(0.25, aa_noise_pct * 2.0):
                    champion_slot = slot
                    champion_us = baseline_us * (res.med_b_us / res.med_a_us)
                    champion_clk = res.clk_b
                    champion_state = st
                    champion_cubin = cb
                    champion_stats = info
                    gain = (baseline_us - champion_us) / baseline_us * 100.0
                    champion_history.append({"step": len(self.y_us), "us": champion_us, "clk": champion_clk, "gain_pct": gain})
                    if on_event:
                        on_event({
                            "phase": "cal_champion",
                            "eval_idx": idx,
                            "us": champion_us,
                            "clk": champion_clk,
                            "gain_pct": gain,
                            "slot": slot,
                            "stats": info,
                        })
                    if on_champion_cubin:
                        on_champion_cubin(cb, {
                            "source": "calib", "us": champion_us, "clk": champion_clk,
                            "gain_pct": gain, "stats": info,
                        })

        cv_sp, cv_pr, cv_mae = self._fit_ridge()
        calib_cv_sp, calib_cv_pr, calib_cv_mae = cv_sp, cv_pr, cv_mae
        if on_event:
            on_event({
                "phase": "potts_trained",
                "n_samples": len(self.y_us),
                "cv_spearman": cv_sp,
                "cv_pearson": cv_pr,
                "cv_mae_us": cv_mae,
            })

        # 2. Initialize batched GPU Parallel Tempering MCMC on dedicated RTX 3090 (GPU 1)!
        # Seed replicas from top measured schedules so PT explores around good basins + hot global basins
        sorted_ms = sorted(self.measured_states, key=lambda x: x[1])
        seed_states = [s for s, _ in sorted_ms[: min(16, len(sorted_ms))]]

        orders = np.zeros((self.R, POTTS_MAX_N), dtype=np.int16)
        inv_pos = np.zeros((self.R, POTTS_MAX_N), dtype=np.int16)
        stalls = np.ones((self.R, POTTS_MAX_N), dtype=np.uint8)
        yields = np.zeros((self.R, POTTS_MAX_N), dtype=np.uint8)
        bars = np.full((self.R, POTTS_MAX_N), 7, dtype=np.uint8)
        reg_maps = np.zeros((self.R, POTTS_MAX_REGS), dtype=np.uint8)

        for r in range(self.R):
            st_seed = seed_states[r % len(seed_states)]
            o, ip, s, y, b, rm = self.mutator.state_to_gpu_arrays(st_seed)
            orders[r] = o
            inv_pos[r] = ip
            stalls[r] = s
            yields[r] = y
            bars[r] = b
            reg_maps[r] = rm

        # Geometric temperature ladder T_0=0.03 .. T_{R-1}=3.5 (in predicted-us energy scale)
        t_min, t_max = 0.03, 3.5
        temps = (t_min * (t_max / t_min) ** np.linspace(0.0, 1.0, self.R)).astype(np.float32)

        prob_bytes = self.mutator.pack_potts_problem(self.theta, self.bias)
        self.rt.potts_init_gpu(
            self.R, len(self.mutator.bb), prob_bytes,
            orders, inv_pos, stalls, yields, bars, reg_maps, temps,
            seed=int(self.rng.integers(1, 2**31 - 1)),
        )

        tot_proposals = 0
        tot_accepted = 0
        tot_swaps = 0
        tot_mcmc_ms = 0.0

        # 3. Active Hardware-in-the-Loop Parallel Tempering Rounds
        n_bb = len(self.mutator.bb)
        for hr in range(hil_rounds):
            pt_res = self.rt.potts_run_pt_rounds(self.R, pt_rounds_per_hil, pt_steps_per_round)
            tot_proposals += int(pt_res["proposals"])
            tot_accepted += int(pt_res["accepted"])
            tot_swaps += int(pt_res["swaps"])
            tot_mcmc_ms += float(pt_res["ms"])
            energies: np.ndarray = pt_res["energies"]  # type: ignore
            best_e = float(np.min(energies))
            cold_e = float(np.mean(energies[:32]))
            energy_history.append(best_e)

            # Extract top-K distinct low-energy replicas (prioritizing cold end)
            rank_idx = np.argsort(energies)
            cand_states: List[ScheduleState] = []
            seen_sig = set()
            for r_idx in rank_idx:
                o, s, y, b, rm, en = self.rt.potts_read_replica(int(r_idx))
                ord_l = [int(x) for x in o[:n_bb]]
                st_l = [int(x) for x in s[:n_bb]]
                yl_l = [int(x) for x in y[:n_bb]]
                br_l = [int(x) for x in b[:n_bb]]
                rm_l = [int(x) for x in rm[:POTTS_MAX_REGS]]
                sig = (tuple(ord_l[:32]), sum(st_l), sum(yl_l), tuple(rm_l[:16]))
                if sig in seen_sig:
                    continue
                if not self.mutator.verify_dag_legal(ord_l):
                    continue
                seen_sig.add(sig)
                cand_states.append(ScheduleState(ord_l, st_l, yl_l, br_l, rm_l, tag=f"pt_r{hr}_rep{int(r_idx)}"))
                if len(cand_states) >= topk_per_hil:
                    break

            if cand_states:
                cand_records = [
                    self.mutator.canonicalize_state(st, respect_state_stalls=True, enable_reuse=True, lds_implicit_threshold=0)
                    for st in cand_states
                ]
                cand_feats, _ = self._extract_features([rec[0] for rec in cand_records])
                for ci, (st, cb, info) in enumerate(cand_records):
                    slot, _ld_ms = self.rt.load_mutant(cb, self.mutator.kernel_name, batch_cap=self.batch_cap)
                    res = self.rt.bench_abba(baseline_slot, slot, self.bench_handle, rounds=2, iters=abba_iters_fast)
                    if not res.exact:
                        self.rt.ban_slot(slot)
                        continue
                    norm_us = baseline_us * (res.med_b_us / res.med_a_us)
                    self.X_feats.append(cand_feats[ci])
                    self.y_us.append(norm_us)
                    if norm_us < champion_us * (1.0 - max(0.0015, aa_noise_pct * 0.015)):
                        conf = self.rt.bench_abba(champion_slot, slot, self.bench_handle, rounds=3, iters=abba_iters_fast)
                        if conf.exact and conf.delta_pct > max(0.20, aa_noise_pct * 2.0):
                            champion_slot = slot
                            champion_us = norm_us
                            champion_clk = res.clk_b
                            champion_state = st
                            champion_cubin = cb
                            champion_stats = info
                            gain = (baseline_us - champion_us) / baseline_us * 100.0
                            champion_history.append({
                                "step": len(self.y_us), "us": champion_us, "clk": champion_clk, "gain_pct": gain
                            })
                            if on_event:
                                on_event({
                                    "phase": "pt_champion",
                                    "hil_round": hr + 1,
                                    "us": champion_us,
                                    "clk": champion_clk,
                                    "gain_pct": gain,
                                    "slot": slot,
                                    "best_energy": best_e,
                                    "stats": info,
                                })
                            if on_champion_cubin:
                                on_champion_cubin(cb, {
                                    "source": f"pt_hil_r{hr+1}", "us": champion_us, "clk": champion_clk,
                                    "gain_pct": gain, "best_energy": best_e, "stats": info,
                                })

            # Online Active EBM Refinement: refit Potts Hamiltonian on all real silicon data!
            cv_sp, cv_pr, cv_mae = self._fit_ridge()
            self.rt.potts_update_problem(self.mutator.pack_potts_problem(self.theta, self.bias))

            if on_event:
                on_event({
                    "phase": "hil_round_done",
                    "hil_round": hr + 1,
                    "best_energy": best_e,
                    "cold_mean_energy": cold_e,
                    "champion_us": champion_us,
                    "gain_pct": (baseline_us - champion_us) / baseline_us * 100.0,
                    "proposals_per_sec": pt_res["proposals_per_sec"],
                    "pt_swaps": pt_res["swaps"],
                    "cv_spearman": cv_sp,
                })

        # 4. Final strict ABBA/BAAB confirmation (6 rounds!) between Baseline and Champion
        abba_final = self.rt.bench_abba(
            baseline_slot, champion_slot, self.bench_handle, rounds=6, iters=abba_iters_final
        )
        prop_rate = (tot_proposals / (tot_mcmc_ms * 1e-3)) if tot_mcmc_ms > 0 else 0.0

        return OptimizationReport(
            baseline_us=abba_final.med_a_us,
            baseline_clk=abba_final.clk_a,
            champion_us=abba_final.med_b_us,
            champion_clk=abba_final.clk_b,
            champion_slot=champion_slot,
            champion_state=champion_state,
            champion_cubin=champion_cubin,
            champion_stats=champion_stats,
            abba_final=abba_final,
            aa_noise_pct=aa_noise_pct,
            surrogate_cv_spearman=cv_sp,
            surrogate_cv_pearson=cv_pr,
            surrogate_cv_mae_us=cv_mae,
            calib_cv_spearman=calib_cv_sp,
            calib_cv_pearson=calib_cv_pr,
            calib_cv_mae_us=calib_cv_mae,
            total_mcmc_proposals=tot_proposals,
            total_mcmc_accepted=tot_accepted,
            total_pt_swaps=tot_swaps,
            mcmc_proposals_per_sec=prop_rate,
            energy_history=energy_history,
            champion_history=champion_history,
            theta=[float(x) for x in self.theta],
        )
