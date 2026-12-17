"""Comprehensive Dual-GPU Unit, Hardware Isolation, Cross-Card ABBA/BAAB,
Active-Prefix Mind-Git, Fault-Injection & Bit-Exactness Verification Suite.

Run on dedicated Dual-GPU (2x RTX 3090, GPU 0 + GPU 1):
  CUDA_VISIBLE_DEVICES=0,1 python3 -m unittest -v tests/test_spec_sass.py
"""

from __future__ import annotations

import queue
import struct
import threading
import unittest
from pathlib import Path

import numpy as np

from spec_sass.potts_surrogate import PottsSurrogateOptimizer
from spec_sass.qwen3_q4k import (
    Qwen3Tokenizer,
    SpecSassDecoder,
    dequantize_q4k_cpu,
    prepare_or_load_qwen3_q4k,
    quantize_f32_to_q4k,
    upload_qwen3_to_gpu,
)
from spec_sass.runtime_bridge import SpecSassRuntime
from spec_sass.sass_mutator import ControlWord, SM86CubinMutator

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build"
MODEL_06B_DIR = Path("/mnt/ssd/models/qwen3-0.6b/bf16")
CACHE_06B = Path("/mnt/nvme/projects/spec-sass/cache/qwen3_0.6b_q4k.pack")


class TestSpecSassDualGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.n_devices = SpecSassRuntime.device_count(BUILD_DIR)
        assert cls.n_devices >= 2, f"Expected >=2 GPUs under CUDA_VISIBLE_DEVICES=0,1, found {cls.n_devices}"
        cls.rt0 = SpecSassRuntime(BUILD_DIR, judge_sms=4, device_id=0)
        cls.rt1 = SpecSassRuntime(BUILD_DIR, judge_sms=0, device_id=1)
        cls.mut_o1 = SM86CubinMutator(BUILD_DIR / "q4k_gemm_sm86_O1.cubin", "q4k_gemm_b8")
        cls.mut_o3 = SM86CubinMutator(BUILD_DIR / "q4k_gemm_sm86_O3.cubin", "q4k_gemm_b8")

        cls.slot_o3_g0, _ = cls.rt0.load_mutant(cls.mut_o3.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=True)
        cls.slot_o1_g0, _ = cls.rt0.load_mutant(cls.mut_o1.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False)
        cls.slot_o3_g1, _ = cls.rt1.load_mutant(cls.mut_o3.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=True)
        cls.slot_o1_g1, _ = cls.rt1.load_mutant(cls.mut_o1.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt0.close()
        cls.rt1.close()

    def test_01_control_word_matches_engine_codec(self) -> None:
        """ControlWord encoding matches 00-engine/tools/sass-toolchain/codec.py bit-for-bit."""
        for st in (0, 1, 4, 11, 12, 15):
            for yh in (0, 1):
                for wr in (0, 3, 5, 7):
                    for rd in (0, 7):
                        for wt in (0, 1, 0x15, 0x3F):
                            for ru in (0, 1, 4, 7):
                                cw = ControlWord(st, yh, wr, rd, wt, ru)
                                self.assertTrue(cw.verify_matches_engine_codec())
                                dec = ControlWord.decode_hi(cw.encode_hi_bits())
                                self.assertEqual(dec.stall, st)
                                self.assertEqual(dec.yield_hint, 1 if st >= 12 else yh)
                                self.assertEqual(dec.wr, wr)
                                self.assertEqual(dec.rd, rd)
                                self.assertEqual(dec.wait, wt)
                                self.assertEqual(dec.reuse, ru)

    def test_02_q4k_quant_dequant_and_gpu_parity(self) -> None:
        """SM86 Q4_K GEMM B=8 matches exact GGML FP32 CPU reference on both GPU 0 and GPU 1."""
        rng = np.random.default_rng(77)
        M, K, B = 256, 512, 8
        W_f32 = rng.standard_normal((M, K), dtype=np.float32) * 0.2
        W_q4k = quantize_f32_to_q4k(W_f32)
        W_deq = dequantize_q4k_cpu(W_q4k, M, K)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        Y_cpu = X @ W_deq.T

        for rt in (self.rt0, self.rt1):
            rc, Y_gpu = rt.sandbox_smoke_test(
                self.mut_o3.orig_cubin, "q4k_gemm_b8", 8, W_q4k, X, M, K, B
            )
            self.assertEqual(rc, 0)
            self.assertLess(float(np.max(np.abs(Y_gpu - Y_cpu))), 1e-4)
            rel_l2 = float(np.linalg.norm(Y_gpu - Y_cpu) / (np.linalg.norm(Y_cpu) + 1e-9))
            self.assertLess(rel_l2, 1e-5)

    def test_03_dag_reordering_bank_swizzle_and_nvdisasm(self) -> None:
        """All SM86 mutation classes disassemble cleanly via nvdisasm and execute bit-exact."""
        st = self.mut_o3.baseline_state()
        st.order = self.mut_o3.list_schedule(w_ldg=220, w_lds=80, w_depth=12, w_ffma=5, lds_cooldown=2)
        self.assertTrue(self.mut_o3.verify_dag_legal(st.order))
        if len(self.mut_o3.swizzlable_regs) >= 2:
            r0, r1 = self.mut_o3.swizzlable_regs[0], self.mut_o3.swizzlable_regs[1]
            st.reg_map[r0], st.reg_map[r1] = r1, r0

        cb, _ = self.mut_o3.emit_cubin(st, respect_state_stalls=False, enable_reuse=True, lds_implicit_threshold=0)
        ok, err = self.mut_o3.verify_cubin_nvdisasm(cb)
        self.assertTrue(ok, f"nvdisasm failed: {err}")

        rng = np.random.default_rng(11)
        M, K, B = 512, 1024, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.2)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        rc0, Y_ref = self.rt0.sandbox_smoke_test(self.mut_o3.orig_cubin, "q4k_gemm_b8", 8, W_q4k, X, M, K, B)
        rc1, Y_mut = self.rt0.sandbox_smoke_test(cb, "q4k_gemm_b8", 8, W_q4k, X, M, K, B)
        self.assertEqual(rc0, 0)
        self.assertEqual(rc1, 0)
        self.assertTrue(np.array_equal(Y_ref.view(np.uint32), Y_mut.view(np.uint32)))

    def test_04_dual_gpu_hw_partition_and_4sm_judge_isolation(self) -> None:
        """GPU 0 has 78+4/82-SM Green Context isolation (%smid proof) and GPU 1 is a distinct 82-SM card."""
        hw0 = self.rt0.hw_info()
        hw1 = self.rt1.hw_info()
        self.assertNotEqual(hw0["pci_bus_id"], hw1["pci_bus_id"])
        self.assertTrue(hw0["green_ctx_active"])
        self.assertEqual(hw0["judge_sms"], 4)
        self.assertEqual(hw1["primary_sms"], hw1["total_sms"])

        rng = np.random.default_rng(19)
        M, K, B = 2048, 1024, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.2)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        bh0 = self.rt0.alloc_bench_buffers(W_q4k, X, M, K, B)
        try:
            j_clean = self.rt0.judge_verify_bench(self.slot_o1_g0, bh0)
            self.assertLessEqual(j_clean.judge_unique_sms, 4)
            self.assertGreater(j_clean.primary_unique_sms, 4)
            self.assertFalse(j_clean.diverged())

            fault_cb, meta = self.mut_o3.emit_fault_injected_cubin(self.mut_o3.baseline_state(), "strip_lds_wait")
            self.assertGreater(meta["num_patched_sites"], 0)
            slot_fault, _ = self.rt0.load_mutant(fault_cb, "q4k_gemm_b8", batch_cap=8)
            j_fault = self.rt0.judge_verify_bench(slot_fault, bh0)
            self.assertLessEqual(j_fault.judge_unique_sms, 4)
            self.assertTrue(j_fault.diverged(), f"Expected fault divergence, got {j_fault}")

            sw_us = self.rt0.swap_active(self.slot_o3_g0)
            self.assertLess(sw_us, 5.0)
            self.rt0.ban_slot(slot_fault)
            self.assertTrue(self.rt0.is_banned(slot_fault))
            with self.assertRaises(RuntimeError):
                self.rt0.swap_active(slot_fault)
        finally:
            self.rt0.free_bench_buffers(bh0)

    def test_05_gpu1_potts_pt_and_cross_card_abba_baab_transfer(self) -> None:
        """GPU 1 Potts PT-MCMC evolves a faster SM86 schedule that transfers physically to GPU 0 (ABBA <-> BAAB)."""
        rng = np.random.default_rng(31)
        M, K, B = 4096, 2048, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.2)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        bh0 = self.rt0.alloc_bench_buffers(W_q4k, X, M, K, B)
        bh1 = self.rt1.alloc_bench_buffers(W_q4k, X, M, K, B)
        try:
            cons_st = self.mut_o3.conservative_sass_state()
            cons_cb, _ = self.mut_o3.emit_cubin(cons_st, respect_state_stalls=True, enable_reuse=False, lds_implicit_threshold=0)
            slot_cons_g0, _ = self.rt0.load_mutant(cons_cb, "q4k_gemm_b8", batch_cap=8)
            slot_cons_g1, _ = self.rt1.load_mutant(cons_cb, "q4k_gemm_b8", batch_cap=8)

            opt = PottsSurrogateOptimizer(self.mut_o3, self.rt1, bh1, batch_cap=8, num_replicas=1024, seed=99)
            rep = opt.optimize(
                baseline_slot=slot_cons_g1,
                baseline_state=cons_st,
                n_cal=18,
                hil_rounds=2,
                pt_rounds_per_hil=6,
                pt_steps_per_round=10,
                topk_per_hil=4,
                abba_iters_fast=20,
                abba_iters_final=40,
                lds_implicit_threshold=0,
            )
            self.assertTrue(rep.abba_final.exact)
            self.assertGreater(rep.abba_final.delta_pct, 10.0)
            self.assertGreater(rep.total_mcmc_proposals, 100_000)

            # Cross-card physical transfer verification on GPU 0 via inverted BAAB!
            slot_champ_g0, _ = self.rt0.load_mutant(rep.champion_cubin, "q4k_gemm_b8", batch_cap=8)
            self.rt0.bench_abba(slot_cons_g0, slot_cons_g0, bh0, rounds=2, iters=150)
            baab_g0 = self.rt0.bench_abba(slot_cons_g0, slot_champ_g0, bh0, rounds=4, iters=40, start_baab=True)
            self.assertTrue(baab_g0.exact)
            self.assertGreater(baab_g0.delta_pct, 10.0, f"Cross-card GPU 0 BAAB failed to transfer: {baab_g0}")
        finally:
            self.rt0.free_bench_buffers(bh0)
            self.rt1.free_bench_buffers(bh1)

    def test_06_simultaneous_gpu0_decode_gpu1_pt_and_active_prefix_mindgit(self) -> None:
        """GPU 0 decodes Qwen3-0.6B while GPU 1 evolves & pushes live CUBINs concurrently;
        injected LDS fault is caught, rolled back in <8 ms via Active-Prefix Mind-Git, and bit-exact!"""
        if not MODEL_06B_DIR.exists():
            self.skipTest("Qwen3-0.6B model directory not present")
        tok = Qwen3Tokenizer(MODEL_06B_DIR)
        with prepare_or_load_qwen3_q4k(MODEL_06B_DIR, CACHE_06B) as (cfg, pack):
            upload_qwen3_to_gpu(self.rt0, cfg, pack, batch_B=8, max_seq=192)

        prompts = [tok.encode(f"Test prompt {i}: GPU SASS scheduling improves")[:8] for i in range(8)]
        dec = SpecSassDecoder(
            self.rt0, tok, batch_B=8, n_layers=int(cfg["num_hidden_layers"]),
            golden_slot=self.slot_o3_g0, judge_window=32, seed=1234,
        )

        # 6A. Simultaneous GPU 0 decode + GPU 1 Potts PT-MCMC streaming live CUBINs via queue!
        rng = np.random.default_rng(44)
        M, K, B = 2048, 1024, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.2)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        bh1 = self.rt1.alloc_bench_buffers(W_q4k, X, M, K, B)
        cons_st = self.mut_o3.conservative_sass_state()
        cons_cb, _ = self.mut_o3.emit_cubin(cons_st, respect_state_stalls=True, enable_reuse=False, lds_implicit_threshold=0)
        slot_cons_g0, _ = self.rt0.load_mutant(cons_cb, "q4k_gemm_b8", batch_cap=8)
        slot_cons_g1, _ = self.rt1.load_mutant(cons_cb, "q4k_gemm_b8", batch_cap=8)

        q_live: queue.Queue = queue.Queue()
        g1_err: list = []

        def g1_job() -> None:
            try:
                opt = PottsSurrogateOptimizer(self.mut_o3, self.rt1, bh1, batch_cap=8, num_replicas=512, seed=7)
                opt.optimize(
                    baseline_slot=slot_cons_g1, baseline_state=cons_st,
                    n_cal=12, hil_rounds=1, pt_rounds_per_hil=4, pt_steps_per_round=8,
                    topk_per_hil=3, abba_iters_fast=15, abba_iters_final=20,
                    on_champion_cubin=lambda cb, m: q_live.put((cb, {**m, "kernel_name": "q4k_gemm_b8"})),
                )
            except Exception as e:
                g1_err.append(e)

        t = threading.Thread(target=g1_job)
        t.start()
        live = dec.run_decode(prompts, gen_steps=64, initial_slot=slot_cons_g0, incoming_cubins=q_live, enable_judge=True)
        t.join()
        self.rt1.free_bench_buffers(bh1)
        self.assertEqual(g1_err, [], f"GPU 1 thread error: {g1_err}")
        self.assertGreater(live.live_swaps_from_gpu1, 0, "Expected >=1 live hot-swap from GPU 1 into GPU 0!")

        # 6B. Active-Prefix Mind-Git Fault Injection & Bit-Exact SHA-256 Recovery!
        golden = dec.run_decode(prompts, gen_steps=48, initial_slot=self.slot_o3_g0, enable_judge=False)
        fault_cb, _ = self.mut_o3.emit_fault_injected_cubin(self.mut_o3.baseline_state(), "strip_lds_wait")
        slot_fault, _ = self.rt0.load_mutant(fault_cb, "q4k_gemm_b8", batch_cap=8)
        recovered = dec.run_decode(
            prompts, gen_steps=48, initial_slot=self.slot_o1_g0,
            swap_schedule={16: slot_fault}, enable_judge=True,
        )
        self.assertTrue(recovered.fault_caught)
        self.assertIn(slot_fault, recovered.banned_slots)
        self.assertGreater(recovered.mindgit_rollbacks, 0)
        self.assertLess(recovered.mindgit_rollback_ms_list[0], 8.0, "Active-Prefix Mind-Git rollback should be <8 ms!")
        self.assertEqual(recovered.sha256_tokens, golden.sha256_tokens)
        self.assertEqual(recovered.sha256_kv, golden.sha256_kv)

    def test_07_sandbox_jail_contains_crashing_mutant(self) -> None:
        """GPU Jail process+GMMU isolated sandbox contains a hard-faulting SASS mutant
        without damaging GPU 0 Primary or GPU 1 Evolution contexts!"""
        bad = bytearray(self.mut_o3.orig_cubin)
        off = self.mut_o3.text_off + self.mut_o3.bb[0].pc
        struct.pack_into("<QQ", bad, off, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF)
        rng = np.random.default_rng(5)
        M, K, B = 128, 256, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.1)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        rc, _ = self.rt1.sandbox_smoke_test(
            bytes(bad), "q4k_gemm_b8", 8, W_q4k, X, M, K, B, isolate_process=True
        )
        self.assertNotEqual(rc, 0, "Expected corrupted SASS to fail inside Sandbox Jail")
        rc_ok0, _ = self.rt0.sandbox_smoke_test(
            self.mut_o3.orig_cubin, "q4k_gemm_b8", 8, W_q4k, X, M, K, B, isolate_process=False
        )
        rc_ok1, _ = self.rt1.sandbox_smoke_test(
            self.mut_o3.orig_cubin, "q4k_gemm_b8", 8, W_q4k, X, M, K, B, isolate_process=False
        )
        self.assertEqual(rc_ok0, 0)
        self.assertEqual(rc_ok1, 0)


if __name__ == "__main__":
    unittest.main()
