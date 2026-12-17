#!/usr/bin/env python3
"""SPEC-SASS Dual-GPU Live Demo & Real-Time Terminal HUD (2x RTX 3090 SM86).

Dedicated Dual-GPU Architecture under CUDA_VISIBLE_DEVICES=0,1 (48.2 GiB VRAM, 164 SMs):
  - GPU 0 (device 0, 78/82 SMs Primary + 4/82 SMs Green Context Judge):
      Live 36-layer Qwen3-8B (or 28-layer Qwen3-0.6B) Native GGML Q4_K Batched Decode (B=8)
      + 1/64 Randomized-Phase 4/82-SM Hardware Reference Judge
      + Active-Prefix Mind-Git Pinned-Host DMA Rollback (<5 ms!)
      + Live Lock-Free Hot-Swap Consumer (cuModuleLoadData + <0.1 us atomic pointer flip)
  - GPU 1 (device 1, 82/82 SMs Dedicated Evolution Engine):
      Hardware-Grounded 24-Feature Potts/Ising Surrogate + 2,048-Replica GPU Parallel
      Tempering MCMC + ABBA SASS Evaluator running CONCURRENTLY with GPU 0 live decode!
  - Cross-Card Transferability:
      Verifies evolved SM86 champion via 6-round ABBA on physical GPU 1 AND 6-round BAAB
      on physical GPU 0 (+ warmed A/A noise floors on both cards!).

Usage:
  CUDA_VISIBLE_DEVICES=0,1 python3 demo_spec_sass.py
  CUDA_VISIBLE_DEVICES=0,1 python3 demo_spec_sass.py --plain
  CUDA_VISIBLE_DEVICES=0,1 python3 demo_spec_sass.py --model 0.6b --plain
"""

from __future__ import annotations

import argparse
import datetime
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from spec_sass.potts_surrogate import OptimizationReport, PottsSurrogateOptimizer
from spec_sass.qwen3_q4k import (
    Qwen3Tokenizer,
    SpecSassDecoder,
    prepare_or_load_qwen3_q4k,
    upload_qwen3_to_gpu,
)
from spec_sass.runtime_bridge import AbbaResult, SpecSassRuntime
from spec_sass.sass_mutator import SM86CubinMutator

try:
    from rich.console import Console
    from rich.panel import Panel
    HAS_RICH = True
except Exception:
    HAS_RICH = False


PROMPTS_B8 = [
    "Why do register bank conflicts stall GPU warps? Answer:",
    "How does shared memory differ from global memory on GPUs?",
    "In computer architecture, speculative execution recovers from errors by",
    "Quantizing neural network weights to 4 bits reduces memory traffic",
    "A thermodynamic Ising model assigns low energy to spin configurations",
    "Omitting a scoreboard barrier in GPU assembly causes a hazard",
    "The Fourier transform decomposes a time-domain signal into frequency",
    "Linux virtual memory maps virtual addresses to physical frames via",
]

MODEL_PRESETS = {
    "8b": {
        "label": "Qwen3-8B",
        "model_dir": "/mnt/ssd/models/Qwen3-8B/bf16",
        "cache": "/mnt/nvme/projects/spec-sass/cache/qwen3_8b_q4k.pack",
        "gen_steps": 96,
        "live_steps": 160,
    },
    "0.6b": {
        "label": "Qwen3-0.6B",
        "model_dir": "/mnt/ssd/models/qwen3-0.6b/bf16",
        "cache": "/mnt/nvme/projects/spec-sass/cache/qwen3_0.6b_q4k.pack",
        "gen_steps": 128,
        "live_steps": 240,
    },
}

CROSS_CARD_ROUNDS = 6
CROSS_CARD_ITERS = 80


def _make_q4k_bench_data(M: int, K: int, B: int, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    nb = K // 256
    W_raw = np.zeros((M, nb, 144), dtype=np.uint8)
    W_raw[:, :, 0:2] = rng.uniform(0.01, 0.05, size=(M, nb)).astype(np.float16).view(np.uint8).reshape(M, nb, 2)
    W_raw[:, :, 2:4] = rng.uniform(0.005, 0.02, size=(M, nb)).astype(np.float16).view(np.uint8).reshape(M, nb, 2)
    W_raw[:, :, 4:16] = rng.integers(0, 255, size=(M, nb, 12), dtype=np.uint8)
    W_raw[:, :, 16:144] = rng.integers(0, 255, size=(M, nb, 128), dtype=np.uint8)
    W_arr = np.ascontiguousarray(W_raw.reshape(-1))
    X_arr = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
    return W_arr, X_arr


def _measure_card_transfer(
    rt: SpecSassRuntime, bench_handle: int, *,
    conservative: int, o1: int, o3: int, champion: int, start_baab: bool,
) -> tuple[AbbaResult, AbbaResult, AbbaResult, AbbaResult]:
    rt.bench_abba(conservative, conservative, bench_handle, rounds=3, iters=300, start_baab=start_baab)

    def bench(a: int, b: int) -> AbbaResult:
        return rt.bench_abba(
            a, b, bench_handle, rounds=CROSS_CARD_ROUNDS, iters=CROSS_CARD_ITERS, start_baab=start_baab,
        )

    return (
        bench(conservative, conservative),
        bench(conservative, champion),
        bench(o1, champion),
        bench(o3, champion),
    )


def run_demo(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    build_dir = root / "build"
    preset = MODEL_PRESETS[args.model]
    model_label = preset["label"]
    model_dir = Path(args.model_dir or preset["model_dir"])
    cache_path = Path(args.q4k_cache or preset["cache"])
    gen_steps = args.gen_steps if args.gen_steps > 0 else (64 if args.fast else preset["gen_steps"])
    live_steps = args.live_steps if args.live_steps > 0 else (96 if args.fast else preset["live_steps"])

    use_rich = HAS_RICH and (not args.plain) and sys.stdout.isatty()
    console = Console() if use_rich else None
    log_lock = threading.Lock()

    def log(msg: str, style: str = "") -> None:
        with log_lock:
            if console is not None:
                console.print(msg, style=style)
            else:
                print(msg, flush=True)

    t_demo_start = time.perf_counter()

    n_dev = SpecSassRuntime.device_count(build_dir)
    if n_dev < 2:
        raise RuntimeError(
            f"SPEC-SASS Dual-GPU mode requires >=2 visible GPUs (found {n_dev}). "
            f"Run with CUDA_VISIBLE_DEVICES=0,1."
        )

    # ------------------------------------------------------------------
    # Initialize Dedicated Dual-GPU Handles (GPU 0: Inference+Judge, GPU 1: Evolution)
    # ------------------------------------------------------------------
    rt0 = SpecSassRuntime(build_dir, judge_sms=4, device_id=0)
    rt1 = SpecSassRuntime(build_dir, judge_sms=0, device_id=1)
    hw0 = rt0.hw_info()
    hw1 = rt1.hw_info()

    banner = (
        f"SPEC-SASS DUAL-GPU LIVE ENGINE  |  2x RTX 3090 SM86 (GA102)  |  {model_label} Native GGML Q4_K\n"
        f"GPU 0 [{hw0['pci_bus_id']}] : Primary={hw0['primary_sms']}/{hw0['total_sms']} SMs ({model_label} Decode) | "
        f"Judge={hw0['judge_sms']}/{hw0['total_sms']} SMs (GreenCtx={'ACTIVE' if hw0['green_ctx_active'] else 'FALLBACK'}) + Mind-Git\n"
        f"GPU 1 [{hw1['pci_bus_id']}] : Dedicated={hw1['primary_sms']}/{hw1['total_sms']} SMs "
        f"(Potts/Ising Surrogate + {args.replicas:,}-Replica GPU PT-MCMC + ABBA)"
    )
    if console is not None:
        console.print(Panel(banner, title="[bold cyan]SPEC-SASS · Flagship #1 (Dual-GPU)[/bold cyan]", border_style="cyan"))
    else:
        print("=" * 94)
        print(banner)
        print("=" * 94, flush=True)

    # Load base SM86 CUBINs onto BOTH cards
    cubin_o1 = (build_dir / "q4k_gemm_sm86_O1.cubin").read_bytes()
    cubin_o3_path = build_dir / "q4k_gemm_sm86_O3.cubin"
    mut_o3 = SM86CubinMutator(cubin_o3_path, "q4k_gemm_b8")
    cons_state = mut_o3.conservative_sass_state()
    cons_cubin, _ = mut_o3.emit_cubin(cons_state, respect_state_stalls=True, enable_reuse=False, lds_implicit_threshold=0)

    slot_o3_g0, ld_o3_g0 = rt0.load_mutant(mut_o3.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=True)
    slot_o1_g0, ld_o1_g0 = rt0.load_mutant(cubin_o1, "q4k_gemm_b8", batch_cap=8, is_golden=False)
    slot_cons_g0, ld_cons_g0 = rt0.load_mutant(cons_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False)

    slot_o3_g1, _ = rt1.load_mutant(mut_o3.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=True)
    slot_o1_g1, _ = rt1.load_mutant(cubin_o1, "q4k_gemm_b8", batch_cap=8, is_golden=False)
    slot_cons_g1, _ = rt1.load_mutant(cons_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False)

    # Load Qwen3 (8B or 0.6B) Native Q4_K weights onto GPU 0!
    t_load_m0 = time.perf_counter()
    tokenizer = Qwen3Tokenizer(model_dir)
    max_seq = max(256, live_steps + 32, gen_steps + 32)
    with prepare_or_load_qwen3_q4k(model_dir, cache_path, full_hash=args.q4k_full_hash) as (cfg, pack):
        upload_qwen3_to_gpu(rt0, cfg, pack, batch_B=8, max_seq=max_seq)
    t_load_m1 = time.perf_counter()
    n_layers = int(cfg["num_hidden_layers"])
    log(
        f"  [GPU 0] Loaded {model_label} Native GGML Q4_K ({n_layers} layers, {n_layers*7} Q4_K projections, "
        f"H={cfg['hidden_size']}, I={cfg['intermediate_size']}) in {t_load_m1 - t_load_m0:.2f}s | "
        f"Active-Prefix KV={rt0.kv_bytes_per_pos()/1e6:.3f} MB/pos (cap {rt0.kv_total_bytes()/1e6:.1f} MB)"
    )

    raw_ids = [tokenizer.encode(p) for p in PROMPTS_B8]
    plen = min(len(x) for x in raw_ids)
    prompt_ids = [x[:plen] for x in raw_ids]

    M_b, K_b, B_b = args.bench_m, args.bench_k, 8
    W_b, X_b = _make_q4k_bench_data(M_b, K_b, B_b)
    bh0 = rt0.alloc_bench_buffers(W_b, X_b, M_b, K_b, B_b)
    bh1 = rt1.alloc_bench_buffers(W_b, X_b, M_b, K_b, B_b)
    flops_per_call = 2.0 * M_b * K_b * B_b

    # ------------------------------------------------------------------
    # STAGE 1: TRUE SIMULTANEOUS DUAL-GPU SELF-OPTIMIZATION
    #   GPU 0 serves live Qwen3-8B B=8 decode starting on Conservative SASS
    #   GPU 1 runs Potts/Ising + 2,048-Replica PT-MCMC in parallel & pushes
    #   verified SM86 champions live to GPU 0 for zero-pause hot-swaps!
    # ------------------------------------------------------------------
    log(
        f"\n[STAGE 1] SIMULTANEOUS DUAL-GPU EXECUTION: GPU 0 Serving Live {model_label} (B=8) || "
        f"GPU 1 Evolving SM86 SASS ({args.replicas:,}-Replica Potts PT-MCMC)",
        "bold yellow",
    )

    live_cubin_queue: queue.Queue = queue.Queue()
    gpu1_result: Dict[str, object] = {}

    def on_opt_event(ev: Dict[str, object]) -> None:
        ph = ev["phase"]
        if ph == "aa_calibration":
            log(
                f"  [GPU 1 Calib] A/A noise = {ev['aa_noise_pct']:.3f}% | "
                f"Conservative SASS anchor = {ev['baseline_us']:.2f} us (clk={ev['baseline_clk']:.0f})"
            )
        elif ph == "potts_trained":
            log(
                f"  [GPU 1 Potts] Fitted 24-coupling SM86 Hamiltonian on {ev['n_samples']} silicon points | "
                f"5-fold CV Spearman rho = {ev['cv_spearman']:+.3f}, Pearson r = {ev['cv_pearson']:+.3f}, "
                f"MAE = {ev['cv_mae_us']:.2f} us",
                "cyan",
            )
        elif ph in ("cal_champion", "pt_champion"):
            gf = flops_per_call / (float(ev["us"]) * 1e-6) / 1e9
            src = "PT-MCMC" if ph == "pt_champion" else "Calib"
            log(
                f"  [GPU 1 -> GPU 0 PUSH ({src})] slot={ev['slot']} | {ev['us']:.2f} us ({gf:.1f} GF/s) | "
                f"clk={ev['clk']:.0f} | +{ev['gain_pct']:.2f}% vs Conservative SASS",
                "green",
            )
        elif ph == "hil_round_done":
            log(
                f"  [GPU 1 HIL R{ev['hil_round']}] E_min={ev['best_energy']:.2f} | "
                f"{float(ev['proposals_per_sec'])/1e6:.2f}M props/s | PT_swaps={ev['pt_swaps']:,} | "
                f"CV_rho={ev['cv_spearman']:+.3f} | champ={ev['champion_us']:.2f} us (+{ev['gain_pct']:.2f}%)"
            )

    def on_champ_push(cb: bytes, meta: Dict[str, object]) -> None:
        live_cubin_queue.put((cb, {**meta, "kernel_name": "q4k_gemm_b8"}))

    n_cal = 28 if args.fast else 44
    hil_rounds = 3 if args.fast else 4
    pt_rounds = 10 if args.fast else 14
    pt_steps = 12 if args.fast else 16

    def gpu1_evolution_worker() -> None:
        t0_g1 = time.perf_counter()
        try:
            opt = PottsSurrogateOptimizer(
                mut_o3, rt1, bh1, batch_cap=8, num_replicas=args.replicas, seed=args.seed
            )
            rep = opt.optimize(
                baseline_slot=slot_cons_g1,
                baseline_state=cons_state,
                n_cal=n_cal,
                hil_rounds=hil_rounds,
                pt_rounds_per_hil=pt_rounds,
                pt_steps_per_round=pt_steps,
                topk_per_hil=5 if args.fast else 7,
                abba_iters_fast=25 if args.fast else 35,
                abba_iters_final=60 if args.fast else 100,
                lds_implicit_threshold=0,
                on_event=on_opt_event,
                on_champion_cubin=on_champ_push,
            )
            gpu1_result["report"] = rep
        except Exception as exc:
            gpu1_result["error"] = exc
        finally:
            gpu1_result["t_start"] = t0_g1
            gpu1_result["t_end"] = time.perf_counter()

    decoder = SpecSassDecoder(
        rt0, tokenizer, batch_B=8, n_layers=n_layers, golden_slot=slot_o3_g0,
        judge_window=64, judge_rel_thresh=2e-3, judge_abs_thresh=1e-3, seed=args.seed,
    )

    def on_live_gpu0_ev(ev: Dict[str, object]) -> None:
        et = ev["type"]
        if et == "live_gpu1_swap":
            m = ev["gpu1_meta"]
            log(
                f"  [GPU 0 LIVE HOT-SWAP @ step {ev['step']:3d}] Loaded GPU 1 {m['source']} champion -> "
                f"slot={ev['new_slot']} (cuModuleLoadData={ev['load_ms']:.2f} ms, flip={ev['swap_us']:.3f} us, "
                f"GPU1 +{m['gain_pct']:.2f}%)",
                "bold magenta",
            )
        elif et == "judge_ok":
            log(
                f"  [GPU 0 1/64 JUDGE @ step {ev['step']:3d}] 4/82-SM PASS | slot={ev['slot']} | "
                f"max_rel={ev['max_rel_err']:.2e} | {ev['judge_us']:.0f} us | "
                f"Active-Prefix Mind-Git commit={ev['commit_ms']:.2f} ms ({ev['commit_mb']:.1f} MB)",
                "green",
            )

    t_g0_start = time.perf_counter()
    g1_thread = threading.Thread(target=gpu1_evolution_worker, name="gpu1-potts-pt", daemon=False)
    g1_thread.start()

    live_run = decoder.run_decode(
        prompt_ids,
        gen_steps=live_steps,
        initial_slot=slot_cons_g0,
        incoming_cubins=live_cubin_queue,
        enable_judge=True,
        on_step=on_live_gpu0_ev,
    )
    t_g0_end = time.perf_counter()
    g1_thread.join()

    if "error" in gpu1_result:
        raise RuntimeError(f"GPU 1 evolution thread failed: {gpu1_result['error']}")
    report_opt: OptimizationReport = gpu1_result["report"]  # type: ignore
    t_g1_start = float(gpu1_result["t_start"])
    t_g1_end = float(gpu1_result["t_end"])
    overlap_s = max(0.0, min(t_g0_end, t_g1_end) - max(t_g0_start, t_g1_start))

    # Compare initial Conservative SASS steps vs final hot-swapped steps in the LIVE stream!
    early_ms = [ms for (_st, _sl, ms) in live_run.step_timings[: min(10, len(live_run.step_timings))]]
    late_ms = [ms for (_st, _sl, ms) in live_run.step_timings[-min(20, len(live_run.step_timings)) :]]
    early_tok_s = 8.0 / (float(np.median(early_ms)) * 1e-3) if early_ms else 0.0
    late_tok_s = 8.0 / (float(np.median(late_ms)) * 1e-3) if late_ms else 0.0
    live_climb_pct = (late_tok_s - early_tok_s) / early_tok_s * 100.0 if early_tok_s > 0 else 0.0
    log(
        f"  [STAGE 1 CONCURRENCY PROOF] GPU 0 decode={t_g0_end-t_g0_start:.2f}s || GPU 1 Potts PT={t_g1_end-t_g1_start:.2f}s | "
        f"True simultaneous overlap = {overlap_s:.2f}s | Live GPU 1->GPU 0 hot-swaps = {live_run.live_swaps_from_gpu1}\n"
        f"  [STAGE 1 MID-STREAM SPEEDUP] GPU 0 early (Conservative) = {early_tok_s:.1f} tok/s -> "
        f"late (Hot-Swapped Champion) = {late_tok_s:.1f} tok/s ({live_climb_pct:+.2f}% live mid-stream, ZERO pause!)",
        "bold green",
    )

    # ------------------------------------------------------------------
    # STAGE 2: CROSS-CARD PHYSICAL SILICON TRANSFERABILITY
    #   6-round ABBA on physical GPU 1 + 6-round BAAB on physical GPU 0
    #   + Warmed A/A noise floors on BOTH cards + 4/82-SM Judge proof on GPU 0!
    # ------------------------------------------------------------------
    log(
        "\n[STAGE 2] Cross-Card Silicon Transferability (GPU 1 ABBA <-> GPU 0 BAAB) & 4/82-SM Judge Isolation",
        "bold yellow",
    )

    best_cubin = report_opt.champion_cubin
    best_state = report_opt.champion_state
    slot_champ_g0, ld_champ_g0 = rt0.load_mutant(best_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False)
    slot_champ_g1 = report_opt.champion_slot

    aa_g1, g1_vs_cons, g1_vs_o1, g1_vs_o3 = _measure_card_transfer(
        rt1, bh1, conservative=slot_cons_g1, o1=slot_o1_g1, o3=slot_o3_g1,
        champion=slot_champ_g1, start_baab=False,
    )
    aa_g0, g0_vs_cons, g0_vs_o1, g0_vs_o3 = _measure_card_transfer(
        rt0, bh0, conservative=slot_cons_g0, o1=slot_o1_g0, o3=slot_o3_g0,
        champion=slot_champ_g0, start_baab=True,
    )

    # Hardware 4/82-SM Green Context Judge proof (Clean Champion vs Injected LDS-wait Fault)
    fault_cubin, fault_meta = mut_o3.emit_fault_injected_cubin(best_state, "strip_lds_wait")
    slot_fault_g0, ld_fault_g0 = rt0.load_mutant(fault_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False)
    j_bench_clean = rt0.judge_verify_bench(slot_champ_g0, bh0)
    j_bench_fault = rt0.judge_verify_bench(slot_fault_g0, bh0)
    swap_us_sample = rt0.swap_active(slot_champ_g0)

    log(
        f"  [GPU 1 ABBA — Evolution Card {hw1['pci_bus_id']}] (A/A noise = {abs(aa_g1.delta_pct):.3f}%):\n"
        f"    vs Conservative SASS : {g1_vs_cons.med_a_us:.2f} -> {g1_vs_cons.med_b_us:.2f} us ({g1_vs_cons.delta_pct:+.2f}%, clk {g1_vs_cons.clk_delta_pct:+.2f}%, exact={g1_vs_cons.exact})\n"
        f"    vs ptxas -O1 (77r)   : {g1_vs_o1.med_a_us:.2f} -> {g1_vs_o1.med_b_us:.2f} us ({g1_vs_o1.delta_pct:+.2f}%, clk {g1_vs_o1.clk_delta_pct:+.2f}%, exact={g1_vs_o1.exact})\n"
        f"    vs ptxas -O3 (94r)   : {g1_vs_o3.med_a_us:.2f} -> {g1_vs_o3.med_b_us:.2f} us ({g1_vs_o3.delta_pct:+.2f}%, clk {g1_vs_o3.clk_delta_pct:+.2f}%, exact={g1_vs_o3.exact})\n"
        f"  [GPU 0 BAAB — Inference Card {hw0['pci_bus_id']}] (A/A noise = {abs(aa_g0.delta_pct):.3f}%, Cross-Card Transfer Proof):\n"
        f"    vs Conservative SASS : {g0_vs_cons.med_a_us:.2f} -> {g0_vs_cons.med_b_us:.2f} us ({g0_vs_cons.delta_pct:+.2f}%, clk {g0_vs_cons.clk_delta_pct:+.2f}%, exact={g0_vs_cons.exact})\n"
        f"    vs ptxas -O1 (77r)   : {g0_vs_o1.med_a_us:.2f} -> {g0_vs_o1.med_b_us:.2f} us ({g0_vs_o1.delta_pct:+.2f}%, clk {g0_vs_o1.clk_delta_pct:+.2f}%, exact={g0_vs_o1.exact})\n"
        f"    vs ptxas -O3 (94r)   : {g0_vs_o3.med_a_us:.2f} -> {g0_vs_o3.med_b_us:.2f} us ({g0_vs_o3.delta_pct:+.2f}%, clk {g0_vs_o3.clk_delta_pct:+.2f}%, exact={g0_vs_o3.exact})\n"
        f"  [GPU 1 Potts PT-MCMC]  : {report_opt.total_mcmc_proposals:,} proposals @ {report_opt.mcmc_proposals_per_sec/1e6:.2f}M props/s "
        f"(accepted={report_opt.total_mcmc_accepted:,}, PT_swaps={report_opt.total_pt_swaps:,}, "
        f"calib CV rho={report_opt.calib_cv_spearman:+.3f}/r={report_opt.calib_cv_pearson:+.3f}, post-HIL rho={report_opt.surrogate_cv_spearman:+.3f})\n"
        f"  [GPU 0 Hot-Swap & Load]: cuModuleLoadData={ld_champ_g0:.2f} ms | atomic flip={swap_us_sample:.3f} us\n"
        f"  [GPU 0 4/82-SM Judge]  : Clean max_rel={j_bench_clean.max_rel_err:.2e} | SMs={j_bench_clean.judge_unique_sms}/{hw0['total_sms']} "
        f"(%smids={list(j_bench_clean.judge_smids)}) vs primary={j_bench_clean.primary_unique_sms} SMs\n"
        f"                         : Fault max_rel={j_bench_fault.max_rel_err:.2e} nan={j_bench_fault.nan_count} "
        f"(patched {fault_meta['num_patched_sites']} LDS wait sites, caught={j_bench_fault.diverged()})",
        "bold green",
    )

    rt0.free_bench_buffers(bh0)
    rt1.free_bench_buffers(bh1)

    # ------------------------------------------------------------------
    # STAGE 3: CLEAN 3-WAY QWEN3 END-TO-END TOK/S + LIVE FAULT INJECTION
    #          + ACTIVE-PREFIX MIND-GIT ROLLBACK (<5 ms!) + BIT-EXACT SHA-256
    # ------------------------------------------------------------------
    log(
        f"\n[STAGE 3] GPU 0 End-to-End {model_label} (B=8, {n_layers} Layers) Benchmark + "
        f"Fault Injection + Active-Prefix Mind-Git Rollback",
        "bold yellow",
    )

    log(f"  [3A] Running Conservative SASS & Golden (-O3) baselines ({gen_steps} steps x B=8 = {gen_steps*8} tokens)...")
    cons_run = decoder.run_decode(prompt_ids, gen_steps=gen_steps, initial_slot=slot_cons_g0, enable_judge=False)
    golden_run = decoder.run_decode(prompt_ids, gen_steps=gen_steps, initial_slot=slot_o3_g0, enable_judge=False)
    log(
        f"       Conservative : {cons_run.tok_per_sec:6.1f} tok/s ({cons_run.total_ms:.1f} ms) | "
        f"SHA_match_golden={cons_run.sha256_tokens == golden_run.sha256_tokens}"
    )
    log(
        f"       Golden (-O3) : {golden_run.tok_per_sec:6.1f} tok/s ({golden_run.total_ms:.1f} ms) | "
        f"SHA256(tokens)={golden_run.sha256_tokens[:16]}... | SHA256(KV)={golden_run.sha256_kv[:16]}..."
    )

    log("  [3B] Running Evolved SM86 Champion + 1/64 Randomized-Phase 4/82-SM Judge (steady-state)...")
    evolved_run = decoder.run_decode(prompt_ids, gen_steps=gen_steps, initial_slot=slot_champ_g0, enable_judge=True)
    evolved_vs_cons_pct = (evolved_run.tok_per_sec - cons_run.tok_per_sec) / cons_run.tok_per_sec * 100.0
    evolved_vs_o3_pct = (evolved_run.tok_per_sec - golden_run.tok_per_sec) / golden_run.tok_per_sec * 100.0
    log(
        f"       Evolved+1/64 : {evolved_run.tok_per_sec:6.1f} tok/s ({evolved_vs_cons_pct:+.2f}% vs Cons, "
        f"{evolved_vs_o3_pct:+.2f}% vs -O3) | Judge checks={evolved_run.judge_checks}, "
        f"overhead={evolved_run.judge_overhead_pct:.3f}% (4/82 SMs={evolved_run.judge_unique_sms}) | "
        f"SHA_match={evolved_run.sha256_tokens == golden_run.sha256_tokens and evolved_run.sha256_kv == golden_run.sha256_kv}"
    )

    inject_step = min(64, max(8, gen_steps // 2))
    log(f"  [3C] Running LIVE FAULT-INJECTION Demo (injecting LDS-wait-stripped mutant at step {inject_step})...", "bold red")

    def on_fault_ev(ev: Dict[str, object]) -> None:
        et = ev["type"]
        if et == "swap":
            tag = "FAULTY MUTANT (STRIPPED LDS WAIT!)" if ev["new_slot"] == slot_fault_g0 else f"slot={ev['new_slot']}"
            log(f"       [step {ev['step']:3d}] HOT-SWAP -> {tag} ({ev['swap_us']:.3f} us pointer flip)", "bold magenta")
        elif et == "judge_ok":
            log(
                f"       [step {ev['step']:3d}] 1/64 JUDGE (4/82 SM) PASS | slot={ev['slot']} | "
                f"max_rel={ev['max_rel_err']:.2e} | {ev['judge_us']:.0f} us | "
                f"Active-Prefix Mind-Git commit={ev['commit_ms']:.2f} ms ({ev['commit_mb']:.1f} MB)",
                "green",
            )
        elif et == "fault_caught_rollback":
            log(
                f"       [step {ev['step']:3d}] !!! 1/64 JUDGE CAUGHT SILENT RAW CORRUPTION !!!\n"
                f"                  bad_slot={ev['bad_slot']} BANNED | max_rel_err={ev['max_rel_err']:.3e} (nan={ev['nan_count']}) | "
                f"judge_SMs={ev['judge_sms']}/{hw0['total_sms']}\n"
                f"                  ACTIVE-PREFIX MIND-GIT ROLLBACK: {ev['rollback_ms']:.2f} ms ({ev['rollback_mb']:.1f} MB) -> "
                f"replaying {ev['n_replay']} steps [{ev['replay_from']}..{ev['replay_to']}] cleanly on Golden Reference!",
                "bold red",
            )

    fault_run = decoder.run_decode(
        prompt_ids,
        gen_steps=gen_steps,
        initial_slot=slot_champ_g0,
        swap_schedule={inject_step: slot_fault_g0},
        enable_judge=True,
        on_step=on_fault_ev,
    )

    tok_match = (fault_run.sha256_tokens == golden_run.sha256_tokens)
    kv_match = (fault_run.sha256_kv == golden_run.sha256_kv)
    elapsed_demo = time.perf_counter() - t_demo_start

    log(f"\n[SAMPLE REAL {model_label.upper()} OUTPUTS (Native GGML Q4_K on GPU 0)]", "bold cyan")
    for b_idx in range(min(3, len(fault_run.decoded_texts))):
        txt = fault_run.decoded_texts[b_idx].replace("\n", " ")[:160]
        log(f"  Seq[{b_idx}]: {txt}...")

    rb_ms_0 = fault_run.mindgit_rollback_ms_list[0] if fault_run.mindgit_rollback_ms_list else 0.0
    rb_mb_0 = (fault_run.mindgit_rollback_bytes_list[0] / (1024.0 * 1024.0)) if fault_run.mindgit_rollback_bytes_list else 0.0
    cm_ms_med = float(np.median(fault_run.mindgit_commit_ms_list))
    cm_mb_med = float(np.median(fault_run.mindgit_commit_bytes_list)) / (1024.0 * 1024.0)

    verdict_lines = [
        f"Dual-GPU Concurrency         : GPU 0 ({hw0['pci_bus_id']}) || GPU 1 ({hw1['pci_bus_id']}) overlap={overlap_s:.2f}s | live_swaps={live_run.live_swaps_from_gpu1} | mid-stream {early_tok_s:.1f}->{late_tok_s:.1f} tok/s ({live_climb_pct:+.2f}%)",
        f"Cross-Card Silicon Transfer  : GPU 1 ABBA ({g1_vs_cons.delta_pct:+.2f}% vs Cons, {g1_vs_o3.delta_pct:+.2f}% vs -O3) | GPU 0 BAAB ({g0_vs_cons.delta_pct:+.2f}% vs Cons, {g0_vs_o3.delta_pct:+.2f}% vs -O3)",
        f"End-to-End {model_label:10s} (B=8) : Cons={cons_run.tok_per_sec:.1f} | Golden(-O3)={golden_run.tok_per_sec:.1f} | Evolved+1/64={evolved_run.tok_per_sec:.1f} tok/s ({evolved_vs_cons_pct:+.2f}% vs Cons, {evolved_vs_o3_pct:+.2f}% vs -O3)",
        f"Fault Caught & Banned        : {fault_run.fault_caught} (step={fault_run.fault_catch_step}, banned={fault_run.banned_slots}, max_rel_err={fault_run.fault_max_rel_err:.3e}, nan_blocks={fault_run.fault_nan_count})",
        f"Active-Prefix Mind-Git DMA   : commit_med={cm_ms_med:.2f} ms ({cm_mb_med:.1f} MB) | rollback={rb_ms_0:.2f} ms ({rb_mb_0:.1f} MB) | replayed={fault_run.replayed_steps} steps",
        f"1/64 Judge Overhead (4/82SM) : {evolved_run.judge_overhead_pct:.3f}% (avg {evolved_run.judge_total_us/max(1,evolved_run.judge_checks):.0f} us/check on {evolved_run.judge_unique_sms}/{hw0['total_sms']} hw SMs)",
        f"FINAL TOKEN STREAM SHA256    : {fault_run.sha256_tokens}",
        f"GOLDEN TOKEN STREAM SHA256   : {golden_run.sha256_tokens}",
        f"FINAL OUTPUT SHA256 == GOLDEN SHA256 : {'MATCH (100% BIT-EXACT)' if tok_match else 'MISMATCH!'}",
        f"FINAL KV-CACHE SHA256        : {fault_run.sha256_kv}",
        f"GOLDEN KV-CACHE SHA256       : {golden_run.sha256_kv}",
        f"FINAL KV-CACHE SHA256 == GOLDEN      : {'MATCH (100% BIT-EXACT)' if kv_match else 'MISMATCH!'}",
        f"Total Dual-GPU Demo Wall Time: {elapsed_demo:.1f} s",
    ]
    verdict = "\n".join(verdict_lines)
    if console is not None:
        border = "bold green" if (tok_match and kv_match and fault_run.fault_caught) else "bold red"
        console.print(Panel(verdict, title="[bold]SPEC-SASS DUAL-GPU BIT-EXACT VERIFICATION[/bold]", border_style=border))
    else:
        print("\n" + "=" * 94)
        print(verdict)
        print("=" * 94, flush=True)

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path("/mnt/nvme/projects/spec-sass/runs") / f"{ts}-dualgpu-{args.model}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": model_label,
        "hw_gpu0": hw0,
        "hw_gpu1": hw1,
        "bench_shape": {"M": M_b, "K": K_b, "B": B_b},
        "dual_gpu_concurrency": {
            "gpu0_live_decode_s": t_g0_end - t_g0_start,
            "gpu1_potts_pt_s": t_g1_end - t_g1_start,
            "simultaneous_overlap_s": overlap_s,
            "live_swaps_from_gpu1": live_run.live_swaps_from_gpu1,
            "early_conservative_tok_s": early_tok_s,
            "late_hotswapped_tok_s": late_tok_s,
            "midstream_climb_pct": live_climb_pct,
        },
        "cross_card_verification": {
            "rounds": CROSS_CARD_ROUNDS,
            "iters_per_sample": CROSS_CARD_ITERS,
            "gpu1_aa_noise_pct": abs(aa_g1.delta_pct),
            "gpu0_aa_noise_pct": abs(aa_g0.delta_pct),
            "gpu1_abba_vs_conservative": g1_vs_cons.__dict__,
            "gpu1_abba_vs_o1": g1_vs_o1.__dict__,
            "gpu1_abba_vs_o3": g1_vs_o3.__dict__,
            "gpu0_baab_vs_conservative": g0_vs_cons.__dict__,
            "gpu0_baab_vs_o1": g0_vs_o1.__dict__,
            "gpu0_baab_vs_o3": g0_vs_o3.__dict__,
        },
        "potts_surrogate": {
            "replicas": args.replicas,
            "calib_cv_spearman": report_opt.calib_cv_spearman,
            "calib_cv_pearson": report_opt.calib_cv_pearson,
            "calib_cv_mae_us": report_opt.calib_cv_mae_us,
            "cv_spearman": report_opt.surrogate_cv_spearman,
            "cv_pearson": report_opt.surrogate_cv_pearson,
            "cv_mae_us": report_opt.surrogate_cv_mae_us,
            "total_mcmc_proposals": report_opt.total_mcmc_proposals,
            "total_mcmc_accepted": report_opt.total_mcmc_accepted,
            "total_pt_swaps": report_opt.total_pt_swaps,
            "mcmc_proposals_per_sec": report_opt.mcmc_proposals_per_sec,
            "energy_history": report_opt.energy_history,
        },
        "hot_swap_us": swap_us_sample,
        "load_ms_gpu0": {"o3": ld_o3_g0, "o1": ld_o1_g0, "cons": ld_cons_g0, "champ": ld_champ_g0, "fault": ld_fault_g0},
        "judge_bench_clean": {
            "max_rel_err": j_bench_clean.max_rel_err,
            "judge_us": j_bench_clean.judge_us,
            "judge_unique_sms": j_bench_clean.judge_unique_sms,
            "judge_smids": list(j_bench_clean.judge_smids),
            "primary_unique_sms": j_bench_clean.primary_unique_sms,
        },
        "judge_bench_fault": {
            "max_rel_err": j_bench_fault.max_rel_err,
            "nan_count": j_bench_fault.nan_count,
            "diverged": j_bench_fault.diverged(),
            "fault_meta": fault_meta,
        },
        "qwen3_decode": {
            "model": model_label,
            "n_layers": n_layers,
            "gen_steps": gen_steps,
            "batch_B": 8,
            "kv_bytes_per_pos": rt0.kv_bytes_per_pos(),
            "conservative_tok_s": cons_run.tok_per_sec,
            "golden_tok_s": golden_run.tok_per_sec,
            "evolved_tok_s": evolved_run.tok_per_sec,
            "evolved_vs_conservative_pct": evolved_vs_cons_pct,
            "evolved_vs_golden_pct": evolved_vs_o3_pct,
            "judge_overhead_pct": evolved_run.judge_overhead_pct,
            "judge_unique_sms": evolved_run.judge_unique_sms,
            "fault_caught": fault_run.fault_caught,
            "fault_catch_step": fault_run.fault_catch_step,
            "fault_max_rel_err": fault_run.fault_max_rel_err,
            "mindgit_commit_ms_median": cm_ms_med,
            "mindgit_commit_mb_median": cm_mb_med,
            "mindgit_rollback_ms": fault_run.mindgit_rollback_ms_list,
            "mindgit_rollback_bytes": fault_run.mindgit_rollback_bytes_list,
            "replayed_steps": fault_run.replayed_steps,
            "sha256_tokens_match": tok_match,
            "sha256_kv_match": kv_match,
            "sha256_tokens": fault_run.sha256_tokens,
            "sha256_kv": fault_run.sha256_kv,
        },
        "elapsed_demo_s": elapsed_demo,
    }
    (run_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"  Saved Dual-GPU run report to: {run_dir / 'report.json'}")

    rt0.close()
    rt1.close()
    return 0 if (tok_match and kv_match and fault_run.fault_caught) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="SPEC-SASS Dual-GPU Live Demo (2x RTX 3090 SM86, CUDA_VISIBLE_DEVICES=0,1)")
    ap.add_argument("--model", choices=["8b", "0.6b"], default="8b", help="Qwen3 model preset (default: 8b)")
    ap.add_argument("--model-dir", default="", help="Override HF model directory")
    ap.add_argument("--q4k-cache", default="", help="Override cached native Q4_K pack path")
    ap.add_argument("--q4k-full-hash", action="store_true", help="Verify Q4_K cache binding against every byte of the source shards")
    ap.add_argument("--bench-m", type=int, default=4096)
    ap.add_argument("--bench-k", type=int, default=4096, help="Q4_K input width (positive multiple of 256)")
    ap.add_argument("--replicas", type=int, default=2048)
    ap.add_argument("--gen-steps", type=int, default=0, help="Decode benchmark steps (0 = model preset)")
    ap.add_argument("--live-steps", type=int, default=0, help="Concurrent Stage-1 live decode steps (0 = model preset)")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--fast", action="store_true", help="Shorter sweep for fast verification")
    ap.add_argument("--plain", action="store_true", help="Plain stdout (no Rich TTY panels)")
    ap.add_argument("--run-dir", default="", help="Optional output run directory")
    args = ap.parse_args()
    if args.bench_k <= 0 or args.bench_k % 256:
        ap.error("--bench-k must be a positive multiple of 256 for Q4_K")
    return run_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
