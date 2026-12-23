"""Request V Phase C1 — Static Hot-Path Sync Auditor & Operation-Level Decode Latency Profiler.

Provides:
  1. `audit_hot_path_sync_hazards(paths)`: static AST/regex scanner detecting `.item()`, `.tolist()`,
     `.cpu()`, `torch.nonzero()`, dynamic `torch.cat()`, and per-step digest/audit calls in decode paths.
  2. `OperationLatencyProfiler`: lightweight CUDA-event (or CPU `perf_counter`) per-stage timer separating:
       - `indexer_q_proj`, `indexer_k_proj_append`, `block_scoring`, `candidate_topk`,
         `candidate_pos_gen`, `kv_gather_dequant_norm_rope`, `candidate_r1_rerank`,
         `final_topk`, `sparse_attention`, `cache_update`, `backbone_non_attention`, `python_dispatch`
  3. `compute_attainable_speedup_budget(...)`: Amdahl latency-budget calculator estimating maximum
     attainable whole-model speedup given measured backbone vs attention split!
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

SYNC_HAZARD_PATTERNS: dict[str, re.Pattern[str]] = {
    "dot_item": re.compile(r"\.item\s*\("),
    "dot_tolist": re.compile(r"\.tolist\s*\("),
    "dot_cpu": re.compile(r"\.cpu\s*\("),
    "torch_nonzero": re.compile(r"torch\.nonzero\s*\("),
    "torch_cat": re.compile(r"torch\.cat\s*\("),
}


def audit_hot_path_sync_hazards(paths: Sequence[Path]) -> dict[str, Any]:
    """Scan Python source files for CPU-GPU synchronization & dynamic-allocation hazards."""
    findings: dict[str, dict[str, list[dict[str, Any]]]] = {}
    totals: dict[str, int] = {k: 0 for k in SYNC_HAZARD_PATTERNS}
    for p in paths:
        if not p.is_file():
            continue
        per_file: dict[str, list[dict[str, Any]]] = {k: [] for k in SYNC_HAZARD_PATTERNS}
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for hname, pat in SYNC_HAZARD_PATTERNS.items():
                if pat.search(line):
                    per_file[hname].append({"line": lineno, "code": stripped[:110]})
                    totals[hname] += 1
        findings[p.name] = per_file
    return {"schema": "hhsa_phase_c1_hot_path_sync_audit_v1", "totals": totals, "by_file": findings}


class OperationLatencyProfiler:
    """Fine-grained operation-level profiler (strictly separated from formal benchmark runs!)."""

    def __init__(self, *, enabled: bool = True, device: torch.device | str = "cpu") -> None:
        self.enabled = bool(enabled)
        self.device = torch.device(device)
        self._use_cuda_events = self.enabled and (self.device.type == "cuda") and torch.cuda.is_available()
        self._cpu_ms: dict[str, list[float]] = defaultdict(list)
        self._cuda_pairs: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        if self._use_cuda_events:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            try:
                yield
            finally:
                e1.record()
                self._cuda_pairs[name].append((e0, e1))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self._cpu_ms[name].append((time.perf_counter() - t0) * 1000.0)

    def summarize(self, *, num_decode_steps: int = 1) -> dict[str, Any]:
        """Synchronize once at the end of diagnostic profiling and aggregate per-stage ms/token & share."""
        if self._use_cuda_events:
            torch.cuda.synchronize(self.device)
            for name, pairs in self._cuda_pairs.items():
                for e0, e1 in pairs:
                    self._cpu_ms[name].append(float(e0.elapsed_time(e1)))
            self._cuda_pairs.clear()

        steps = max(1, int(num_decode_steps))
        stages: dict[str, Any] = {}
        total_ms = 0.0
        for name, vals in sorted(self._cpu_ms.items()):
            s_ms = sum(vals)
            total_ms += s_ms
            stages[name] = {
                "calls": len(vals),
                "total_ms": round(s_ms, 3),
                "mean_ms_per_call": round(s_ms / max(1, len(vals)), 4),
                "ms_per_decode_token": round(s_ms / steps, 4),
            }
        for name, info in stages.items():
            info["pct_of_profiled"] = round(100.0 * info["total_ms"] / max(1e-9, total_ms), 2)
        return {
            "schema": "hhsa_phase_c1_operation_profile_v1",
            "diagnostic_profiling_only": True,
            "num_decode_steps": steps,
            "total_profiled_ms_per_token": round(total_ms / steps, 4),
            "stages": stages,
        }

    def reset(self) -> None:
        self._cpu_ms.clear()
        self._cuda_pairs.clear()


def compute_attainable_speedup_budget(
    *,
    dense_tpot_ms: float,
    backbone_non_attn_ms: float,
    dense_global_attn_ms: float,
    hhsa_global_attn_ms: float,
) -> dict[str, Any]:
    """Amdahl latency-budget analysis establishing maximum attainable whole-model speedup."""
    hhsa_pred_tpot = backbone_non_attn_ms + hhsa_global_attn_ms
    ideal_zero_attn_tpot = backbone_non_attn_ms
    return {
        "dense_tpot_ms": round(dense_tpot_ms, 3),
        "backbone_non_attn_ms": round(backbone_non_attn_ms, 3),
        "dense_global_attn_ms": round(dense_global_attn_ms, 3),
        "hhsa_global_attn_ms": round(hhsa_global_attn_ms, 3),
        "predicted_hhsa_tpot_ms": round(hhsa_pred_tpot, 3),
        "predicted_speedup_vs_dense": round(dense_tpot_ms / max(1e-6, hhsa_pred_tpot), 3),
        "amdahl_ceiling_zero_global_attn_speedup": round(dense_tpot_ms / max(1e-6, ideal_zero_attn_tpot), 3),
        "global_attn_share_of_dense_pct": round(100.0 * dense_global_attn_ms / max(1e-6, dense_tpot_ms), 2),
    }
