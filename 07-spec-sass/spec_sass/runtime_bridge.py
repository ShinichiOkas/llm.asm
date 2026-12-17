"""Typed multi-GPU ctypes bridge to libspec_sass.so (CUDA Driver API Runtime).

Supports simultaneous independent per-GPU handles under CUDA_VISIBLE_DEVICES=0,1:
  - SpecSassRuntime(build_dir, device_id=0, judge_sms=4) -> GPU 0 (78-SM Decode + 4-SM Judge + Mind-Git)
  - SpecSassRuntime(build_dir, device_id=1, judge_sms=0) -> GPU 1 (82-SM Potts PT-MCMC + ABBA Engine)
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .sass_mutator import POTTS_MAX_N, POTTS_MAX_REGS, POTTS_NUM_FEATS


@dataclass
class AbbaResult:
    med_a_us: float
    med_b_us: float
    delta_pct: float
    std_a_us: float
    std_b_us: float
    clk_a: float
    clk_b: float
    max_abs_diff: float

    @property
    def clk_delta_pct(self) -> float:
        return (self.clk_a - self.clk_b) / self.clk_a * 100.0 if self.clk_a > 0 else 0.0

    @property
    def exact(self) -> bool:
        return self.max_abs_diff == 0.0


@dataclass
class JudgeResult:
    max_abs_err: float
    max_rel_err: float
    nan_count: int
    judge_us: float
    judge_unique_sms: int
    primary_unique_sms: int = 0
    judge_smids: Tuple[int, ...] = ()

    def diverged(self, rel_thresh: float = 2e-3, abs_thresh: float = 1e-3) -> bool:
        return (self.nan_count > 0) or (self.max_rel_err > rel_thresh and self.max_abs_err > abs_thresh)


_SHARED_LIB: Optional[ctypes.CDLL] = None


def _get_lib(build_dir: Path) -> ctypes.CDLL:
    global _SHARED_LIB
    if _SHARED_LIB is not None:
        return _SHARED_LIB
    L = ctypes.CDLL(str(build_dir / "libspec_sass.so"))

    L.spec_sass_device_count.argtypes = []
    L.spec_sass_device_count.restype = ctypes.c_int

    L.spec_sass_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    L.spec_sass_create.restype = ctypes.c_void_p

    L.spec_sass_get_hw_info_h.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
    ]
    L.spec_sass_destroy.argtypes = [ctypes.c_void_p]

    L.jail_sandbox_smoke_test_h.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    L.jail_sandbox_smoke_test_h.restype = ctypes.c_int

    L.jail_load_mutant_h.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    L.jail_load_mutant_h.restype = ctypes.c_int

    L.jail_swap_active_h.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    L.jail_swap_active_h.restype = ctypes.c_int
    L.jail_ban_slot_h.argtypes = [ctypes.c_void_p, ctypes.c_int]
    L.jail_ban_slot_h.restype = ctypes.c_int
    L.jail_get_active_slot_h.argtypes = [ctypes.c_void_p]
    L.jail_get_active_slot_h.restype = ctypes.c_int
    L.jail_is_banned_h.argtypes = [ctypes.c_void_p, ctypes.c_int]
    L.jail_is_banned_h.restype = ctypes.c_int

    L.jail_alloc_bench_buffers_h.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    L.jail_alloc_bench_buffers_h.restype = ctypes.c_void_p
    L.jail_free_bench_buffers_h.argtypes = [ctypes.c_void_p]

    L.jail_bench_abba_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    L.jail_bench_abba_h.restype = ctypes.c_int

    L.jail_judge_verify_bench_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ]
    L.jail_judge_verify_bench_h.restype = ctypes.c_int

    L.qwen3_init_model_h.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
    ]
    L.qwen3_init_model_h.restype = ctypes.c_int

    L.qwen3_upload_globals_h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    L.qwen3_upload_globals_h.restype = ctypes.c_int

    L.qwen3_upload_layer_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    L.qwen3_upload_layer_h.restype = ctypes.c_int

    L.qwen3_clear_kv_h.argtypes = [ctypes.c_void_p]
    L.qwen3_clear_kv_h.restype = ctypes.c_int

    L.mindgit_commit_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_size_t),
    ]
    L.mindgit_commit_h.restype = ctypes.c_int

    L.mindgit_rollback_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_size_t),
    ]
    L.mindgit_rollback_h.restype = ctypes.c_int

    L.mindgit_kv_total_bytes_h.argtypes = [ctypes.c_void_p]
    L.mindgit_kv_total_bytes_h.restype = ctypes.c_size_t
    L.mindgit_kv_bytes_per_pos_h.argtypes = [ctypes.c_void_p]
    L.mindgit_kv_bytes_per_pos_h.restype = ctypes.c_size_t

    L.mindgit_read_kv_bytes_h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    L.mindgit_read_kv_bytes_h.restype = ctypes.c_int

    L.qwen3_decode_step_h.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    L.qwen3_decode_step_h.restype = ctypes.c_int

    L.potts_init_gpu_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32,
    ]
    L.potts_init_gpu_h.restype = ctypes.c_int

    L.potts_update_problem_h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    L.potts_update_problem_h.restype = ctypes.c_int

    L.potts_extract_features_batch_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    L.potts_extract_features_batch_h.restype = ctypes.c_int

    L.potts_run_pt_rounds_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    L.potts_run_pt_rounds_h.restype = ctypes.c_int

    L.potts_read_replica_h.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
    ]
    L.potts_read_replica_h.restype = ctypes.c_int

    _SHARED_LIB = L
    return L


class SpecSassRuntime:
    """Per-GPU handle wrapper around libspec_sass.so CUDA Driver API engine."""

    @staticmethod
    def device_count(build_dir: str | Path) -> int:
        return int(_get_lib(Path(build_dir)).spec_sass_device_count())

    def __init__(self, build_dir: str | Path, judge_sms: int = 4, device_id: int = 0) -> None:
        self.build_dir = Path(build_dir)
        self.device_id = int(device_id)
        self.lib = _get_lib(self.build_dir)
        ops_cubin = self.build_dir / "qwen3_ops_sm86.cubin"
        potts_cubin = self.build_dir / "potts_mcmc_sm86.cubin"
        h = self.lib.spec_sass_create(
            self.device_id, str(ops_cubin).encode(), str(potts_cubin).encode(), int(judge_sms)
        )
        if not h:
            raise RuntimeError(f"spec_sass_create(device={self.device_id}, judge_sms={judge_sms}) failed")
        self.handle = ctypes.c_void_p(h)
        self._closed = False

    def hw_info(self) -> Dict[str, object]:
        tot, prim, jdg, grn = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        name_buf = ctypes.create_string_buffer(128)
        pci_buf = ctypes.create_string_buffer(32)
        self.lib.spec_sass_get_hw_info_h(
            self.handle, ctypes.byref(tot), ctypes.byref(prim), ctypes.byref(jdg), ctypes.byref(grn),
            name_buf, 128, pci_buf, 32,
        )
        return {
            "device_id": self.device_id,
            "name": name_buf.value.decode("ascii", errors="replace"),
            "pci_bus_id": pci_buf.value.decode("ascii", errors="replace"),
            "total_sms": tot.value,
            "primary_sms": prim.value,
            "judge_sms": jdg.value,
            "green_ctx_active": bool(grn.value),
        }

    def sandbox_smoke_test(
        self, cubin: bytes, func_name: str, batch_cap: int,
        W_arr: np.ndarray, X_arr: np.ndarray, M: int, K: int, B: int,
        isolate_process: bool = False,
    ) -> Tuple[int, np.ndarray]:
        if isolate_process:
            with tempfile.TemporaryDirectory(prefix="spec_sass_jail_") as td:
                cb_p = Path(td) / "cand.cubin"
                w_p = Path(td) / "W.npy"
                x_p = Path(td) / "X.npy"
                y_p = Path(td) / "Y.npy"
                cb_p.write_bytes(cubin)
                np.save(w_p, W_arr)
                np.save(x_p, X_arr)
                script = (
                    "import sys, numpy as np; "
                    f"sys.path.insert(0, {str(self.build_dir.parent)!r}); "
                    "from spec_sass.runtime_bridge import SpecSassRuntime; "
                    f"rt = SpecSassRuntime({str(self.build_dir)!r}, judge_sms=0, device_id={self.device_id}); "
                    f"rc, Y = rt.sandbox_smoke_test(open({str(cb_p)!r}, 'rb').read(), {func_name!r}, {batch_cap}, "
                    f"np.load({str(w_p)!r}), np.load({str(x_p)!r}), {M}, {K}, {B}, isolate_process=False); "
                    f"np.save({str(y_p)!r}, Y); rt.close(); sys.exit(0 if rc == 0 else min(255, max(1, rc)))"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    env=os.environ.copy(), timeout=30,
                )
                Y_out = np.load(y_p) if y_p.exists() else np.zeros((B, M), dtype=np.float32)
                return proc.returncode, Y_out

        cbuf = ctypes.create_string_buffer(cubin)
        Y_out = np.zeros((B, M), dtype=np.float32)
        rc = self.lib.jail_sandbox_smoke_test_h(
            self.handle, cbuf, len(cubin), func_name.encode(), batch_cap,
            W_arr.ctypes.data, W_arr.nbytes, X_arr.ctypes.data,
            M, K, B, Y_out.ctypes.data,
        )
        return rc, Y_out

    def load_mutant(self, cubin: bytes, func_name: str, batch_cap: int = 8, is_golden: bool = False) -> Tuple[int, float]:
        cbuf = ctypes.create_string_buffer(cubin)
        load_ms = ctypes.c_double(0.0)
        slot = self.lib.jail_load_mutant_h(
            self.handle, cbuf, len(cubin), func_name.encode(), batch_cap,
            1 if is_golden else 0, ctypes.byref(load_ms),
        )
        if slot < 0:
            raise RuntimeError(f"jail_load_mutant_h failed: {slot}")
        return slot, load_ms.value

    def swap_active(self, slot_id: int) -> float:
        swap_us = ctypes.c_double(0.0)
        rc = self.lib.jail_swap_active_h(self.handle, slot_id, ctypes.byref(swap_us))
        if rc != 0:
            raise RuntimeError(f"jail_swap_active_h({slot_id}) failed (banned or invalid)")
        return swap_us.value

    def ban_slot(self, slot_id: int) -> None:
        self.lib.jail_ban_slot_h(self.handle, slot_id)

    def active_slot(self) -> int:
        return int(self.lib.jail_get_active_slot_h(self.handle))

    def is_banned(self, slot_id: int) -> bool:
        return bool(self.lib.jail_is_banned_h(self.handle, slot_id))

    def alloc_bench_buffers(self, W_arr: np.ndarray, X_arr: np.ndarray, M: int, K: int, B: int) -> int:
        return int(self.lib.jail_alloc_bench_buffers_h(
            self.handle, W_arr.ctypes.data, W_arr.nbytes, X_arr.ctypes.data, M, K, B
        ))

    def free_bench_buffers(self, bench_handle: int) -> None:
        self.lib.jail_free_bench_buffers_h(ctypes.c_void_p(bench_handle))

    def bench_abba(
        self, slot_a: int, slot_b: int, bench_handle: int,
        rounds: int = 4, iters: int = 60, start_baab: bool = False,
    ) -> AbbaResult:
        out = (ctypes.c_double * 8)()
        rc = self.lib.jail_bench_abba_h(
            self.handle, slot_a, slot_b, ctypes.c_void_p(bench_handle),
            rounds, iters, 1 if start_baab else 0, out,
        )
        if rc != 0:
            raise RuntimeError(f"jail_bench_abba_h failed: {rc}")
        return AbbaResult(
            med_a_us=out[0], med_b_us=out[1], delta_pct=out[2],
            std_a_us=out[3], std_b_us=out[4], clk_a=out[5], clk_b=out[6], max_abs_diff=out[7],
        )

    def judge_verify_bench(self, mutant_slot: int, bench_handle: int) -> JudgeResult:
        out = (ctypes.c_double * 6)()
        smids = (ctypes.c_int * 16)()
        rc = self.lib.jail_judge_verify_bench_h(
            self.handle, mutant_slot, ctypes.c_void_p(bench_handle), out, smids, 16
        )
        if rc != 0:
            raise RuntimeError(f"jail_judge_verify_bench_h failed: {rc}")
        n_sm = int(out[4])
        return JudgeResult(
            max_abs_err=out[0], max_rel_err=out[1], nan_count=int(out[2]),
            judge_us=out[3], judge_unique_sms=n_sm, primary_unique_sms=int(out[5]),
            judge_smids=tuple(int(smids[i]) for i in range(min(n_sm, 16))),
        )

    def mindgit_commit(self, slot_idx: int, commit_id: int, pos: int, kernel_id: int) -> Tuple[float, int]:
        ms = ctypes.c_double(0.0)
        nbytes = ctypes.c_size_t(0)
        rc = self.lib.mindgit_commit_h(
            self.handle, slot_idx, commit_id, pos, kernel_id, ctypes.byref(ms), ctypes.byref(nbytes)
        )
        if rc != 0:
            raise RuntimeError(f"mindgit_commit_h failed: {rc}")
        return ms.value, int(nbytes.value)

    def mindgit_rollback(self, slot_idx: int, dirty_pos: int) -> Tuple[float, int]:
        ms = ctypes.c_double(0.0)
        nbytes = ctypes.c_size_t(0)
        rc = self.lib.mindgit_rollback_h(
            self.handle, slot_idx, dirty_pos, ctypes.byref(ms), ctypes.byref(nbytes)
        )
        if rc != 0:
            raise RuntimeError(f"mindgit_rollback_h failed: {rc}")
        return ms.value, int(nbytes.value)

    def kv_total_bytes(self) -> int:
        return int(self.lib.mindgit_kv_total_bytes_h(self.handle))

    def kv_bytes_per_pos(self) -> int:
        return int(self.lib.mindgit_kv_bytes_per_pos_h(self.handle))

    def mindgit_read_kv(self, active_pos_count: Optional[int] = None) -> bytes:
        if active_pos_count is not None:
            nbytes = min(self.kv_total_bytes(), int(active_pos_count) * self.kv_bytes_per_pos())
        else:
            nbytes = self.kv_total_bytes()
        buf = bytearray(nbytes)
        arr = (ctypes.c_ubyte * nbytes).from_buffer(buf)
        rc = self.lib.mindgit_read_kv_bytes_h(self.handle, arr, nbytes)
        if rc != 0:
            raise RuntimeError(f"mindgit_read_kv_bytes_h failed: {rc}")
        return bytes(buf)

    def potts_extract_features(
        self, prob_bytes: bytes,
        orders: np.ndarray, inv_pos: np.ndarray,
        stalls: np.ndarray, yields: np.ndarray,
        bars: np.ndarray, reg_maps: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        count = int(orders.shape[0])
        pbuf = ctypes.create_string_buffer(prob_bytes)
        feats = np.zeros((count, POTTS_NUM_FEATS), dtype=np.float32)
        energies = np.zeros(count, dtype=np.float32)
        rc = self.lib.potts_extract_features_batch_h(
            self.handle, count, pbuf, len(prob_bytes),
            orders.ctypes.data, inv_pos.ctypes.data,
            stalls.ctypes.data, yields.ctypes.data,
            bars.ctypes.data, reg_maps.ctypes.data,
            feats.ctypes.data, energies.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"potts_extract_features_batch_h failed: {rc}")
        return feats, energies

    def potts_init_gpu(
        self, R: int, N: int, prob_bytes: bytes,
        orders: np.ndarray, inv_pos: np.ndarray,
        stalls: np.ndarray, yields: np.ndarray,
        bars: np.ndarray, reg_maps: np.ndarray,
        temps: np.ndarray, seed: int = 20261208,
    ) -> None:
        pbuf = ctypes.create_string_buffer(prob_bytes)
        rc = self.lib.potts_init_gpu_h(
            self.handle, R, N, pbuf, len(prob_bytes),
            orders.ctypes.data, inv_pos.ctypes.data,
            stalls.ctypes.data, yields.ctypes.data,
            bars.ctypes.data, reg_maps.ctypes.data,
            temps.ctypes.data, ctypes.c_uint32(seed),
        )
        if rc != 0:
            raise RuntimeError(f"potts_init_gpu_h failed: {rc}")

    def potts_update_problem(self, prob_bytes: bytes) -> None:
        pbuf = ctypes.create_string_buffer(prob_bytes)
        rc = self.lib.potts_update_problem_h(self.handle, pbuf, len(prob_bytes))
        if rc != 0:
            raise RuntimeError(f"potts_update_problem_h failed: {rc}")

    def potts_run_pt_rounds(self, R: int, rounds: int, steps_per_round: int) -> Dict[str, object]:
        energies = np.zeros(R, dtype=np.float32)
        ms = ctypes.c_double(0.0)
        tot_prop = ctypes.c_uint64(0)
        tot_acc = ctypes.c_uint64(0)
        tot_swaps = ctypes.c_uint64(0)
        rc = self.lib.potts_run_pt_rounds_h(
            self.handle, rounds, steps_per_round,
            energies.ctypes.data, ctypes.byref(ms),
            ctypes.byref(tot_prop), ctypes.byref(tot_acc), ctypes.byref(tot_swaps),
        )
        if rc != 0:
            raise RuntimeError(f"potts_run_pt_rounds_h failed: {rc}")
        return {
            "energies": energies,
            "ms": ms.value,
            "proposals": int(tot_prop.value),
            "accepted": int(tot_acc.value),
            "swaps": int(tot_swaps.value),
            "proposals_per_sec": (tot_prop.value / (ms.value * 1e-3)) if ms.value > 0 else 0.0,
        }

    def potts_read_replica(self, r: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        order = np.zeros(POTTS_MAX_N, dtype=np.int16)
        stall = np.zeros(POTTS_MAX_N, dtype=np.uint8)
        yld = np.zeros(POTTS_MAX_N, dtype=np.uint8)
        bar = np.zeros(POTTS_MAX_N, dtype=np.uint8)
        rmap = np.zeros(POTTS_MAX_REGS, dtype=np.uint8)
        energy = ctypes.c_float(0.0)
        rc = self.lib.potts_read_replica_h(
            self.handle, r, order.ctypes.data, stall.ctypes.data, yld.ctypes.data,
            bar.ctypes.data, rmap.ctypes.data, ctypes.byref(energy),
        )
        if rc != 0:
            raise RuntimeError(f"potts_read_replica_h({r}) failed: {rc}")
        return order, stall, yld, bar, rmap, float(energy.value)

    def close(self) -> None:
        if not self._closed and self.handle:
            self.lib.spec_sass_destroy(self.handle)
            self.handle = ctypes.c_void_p(0)
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
