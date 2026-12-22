"""P2 Section 9 — Atomic, Resumable, Cost-Aware Reproducible Experiment Runner.

Prevents loss of partial long-context results (e.g., Phase 14 G2b 256K hitting VM expiry before flush):
  1. Per-unit (`context_len`, `arm_id`, `doc_id`) atomic persistence (`tmp + fsync + os.replace()`)
     via `dump_strict_json` (`allow_nan=False`). NEVER holds all arms in memory until completion!
  2. Explicit unit statuses: `ok`, `nan_failed`, `oom_failed`, `timeout_failed`, `partial_complete`, `skipped_budget_guard`.
  3. Verified artifact resume: checks file integrity, SHA-256 checksum, and `status == "ok"` before skipping!
  4. Cost-aware wall-time predictor & safety reserve guarding against VM expiration and budget overrun.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from hhsa.core.indexer_guards import NonFiniteTrainingError, dump_strict_json, sanitize_json_nonfinite

UnitStatus = Literal[
    "ok",
    "nan_failed",
    "oom_failed",
    "timeout_failed",
    "partial_complete",
    "skipped_budget_guard",
]


@dataclass(frozen=True)
class ExperimentUnitSpec:
    unit_id: str
    context_len: int
    arm_id: str
    doc_id: str = "all"
    estimated_seconds: float = 10.0


class CostAwareWallTimeScheduler:
    """Tracks elapsed wall time, hourly GPU burn rate, and enforces hard deadline & USD reserves."""

    def __init__(
        self,
        *,
        max_wall_seconds: float,
        safety_reserve_seconds: float = 180.0,
        usd_per_hour: float = 0.0,
        max_usd: float = 0.0,
        safety_reserve_usd: float = 0.0,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.max_wall_seconds = float(max_wall_seconds)
        self.safety_reserve_seconds = float(safety_reserve_seconds)
        self.usd_per_hour = float(usd_per_hour)
        self.max_usd = float(max_usd)
        self.safety_reserve_usd = float(safety_reserve_usd)
        self._clock = clock_fn or time.monotonic
        self._start_t = self._clock()
        self._observed_by_ctx: dict[int, list[float]] = {}

    def elapsed_seconds(self) -> float:
        return max(0.0, self._clock() - self._start_t)

    def elapsed_usd(self) -> float:
        return (self.elapsed_seconds() / 3600.0) * self.usd_per_hour

    def remaining_seconds(self) -> float:
        return max(0.0, self.max_wall_seconds - self.elapsed_seconds())

    def remaining_usd(self) -> float:
        if self.max_usd <= 0.0:
            return 0.0
        return max(0.0, self.max_usd - self.elapsed_usd())

    def record_duration(self, context_len: int, seconds: float) -> None:
        self._observed_by_ctx.setdefault(int(context_len), []).append(float(seconds))

    def predict_unit_seconds(self, unit: ExperimentUnitSpec) -> float:
        hist = self._observed_by_ctx.get(int(unit.context_len))
        if hist:
            return max(hist[-1], sum(hist) / len(hist)) * 1.15
        # Extrapolate conservatively from largest smaller observed context if available
        smaller = [c for c in self._observed_by_ctx if c < unit.context_len and self._observed_by_ctx[c]]
        if smaller:
            c0 = max(smaller)
            avg0 = sum(self._observed_by_ctx[c0]) / len(self._observed_by_ctx[c0])
            ratio = float(unit.context_len) / float(max(1, c0))
            return max(unit.estimated_seconds, avg0 * ratio * 1.25)
        return float(unit.estimated_seconds)

    def can_schedule(self, unit: ExperimentUnitSpec) -> tuple[bool, str]:
        pred_s = self.predict_unit_seconds(unit)
        rem_s = self.max_wall_seconds - self.elapsed_seconds()
        if pred_s + self.safety_reserve_seconds > rem_s:
            return False, (
                f"wall_time_guard: predicted {pred_s:.1f}s + reserve {self.safety_reserve_seconds:.1f}s "
                f"> remaining {rem_s:.1f}s"
            )
        if self.max_usd > 0.0 and self.usd_per_hour > 0.0:
            pred_usd = ((self.elapsed_seconds() + pred_s) / 3600.0) * self.usd_per_hour
            if pred_usd + self.safety_reserve_usd > self.max_usd:
                return False, (
                    f"cost_guard: projected ${pred_usd:.2f} + reserve ${self.safety_reserve_usd:.2f} "
                    f"> cap ${self.max_usd:.2f}"
                )
        return True, "ok"


class AtomicExperimentLedger:
    """Per-unit atomic JSON store with SHA-256 + run_context_fingerprint verified resume and strict RFC-8259 JSON."""

    def __init__(self, root_dir: Path, *, experiment_id: str, run_context_fingerprint: str = "default") -> None:
        self.root_dir = Path(root_dir)
        self.experiment_id = str(experiment_id)
        self.run_context_fingerprint = str(run_context_fingerprint)
        self.units_dir = self.root_dir / "units"
        self.manifest_path = self.root_dir / "experiment_manifest.json"
        self.units_dir.mkdir(parents=True, exist_ok=True)

    def _unit_path(self, unit_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in unit_id)
        return self.units_dir / f"{safe}.json"

    @staticmethod
    def _payload_sha(payload: dict[str, Any]) -> str:
        body = {k: v for k, v in payload.items() if k != "payload_sha256"}
        raw = json.dumps(body, sort_keys=True, allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def load_verified_unit(self, unit_id: str) -> dict[str, Any] | None:
        p = self._unit_path(unit_id)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        expected_sha = data.get("payload_sha256")
        if not expected_sha or self._payload_sha(data) != expected_sha:
            return None
        return data

    def should_skip_verified(self, unit_id: str) -> bool:
        data = self.load_verified_unit(unit_id)
        return bool(
            data is not None
            and data.get("status") == "ok"
            and data.get("run_context_fingerprint") == self.run_context_fingerprint
        )

    def save_unit(
        self,
        unit: ExperimentUnitSpec,
        *,
        status: UnitStatus,
        metrics: dict[str, Any] | None = None,
        error: str | None = None,
        duration_s: float = 0.0,
    ) -> dict[str, Any]:
        cleaned_metrics, reasons = sanitize_json_nonfinite(metrics or {})
        eff_status: UnitStatus = status
        eff_error = error
        if reasons and status == "ok":
            eff_status = "nan_failed"
            eff_error = f"Non-finite values detected in metrics: {reasons[:3]}"
        # Propagate nested manifest failures honestly (never mark nested partial/failed run as ok!)
        if eff_status == "ok" and isinstance(cleaned_metrics, dict):
            nested_st = cleaned_metrics.get("overall_status")
            if nested_st in ("failed", "partial_complete"):
                eff_status = "partial_complete"
                eff_error = f"Nested manifest reported overall_status={nested_st!r}"

        record: dict[str, Any] = {
            "schema": "hhsa_atomic_experiment_unit_v1",
            "experiment_id": self.experiment_id,
            "run_context_fingerprint": self.run_context_fingerprint,
            "unit": asdict(unit),
            "status": eff_status,
            "duration_s": round(float(duration_s), 4),
            "error": eff_error,
            "metrics": cleaned_metrics,
            "non_finite_sanitization_reasons": reasons,
        }
        record["payload_sha256"] = self._payload_sha(record)
        dump_strict_json(self._unit_path(unit.unit_id), record)
        self.flush_manifest()
        return record

    def flush_manifest(self) -> dict[str, Any]:
        statuses: dict[str, int] = {}
        unit_summaries: dict[str, Any] = {}
        for p in sorted(self.units_dir.glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            uid = str(rec.get("unit", {}).get("unit_id", p.stem))
            st = str(rec.get("status", "unknown"))
            statuses[st] = statuses.get(st, 0) + 1
            unit_summaries[uid] = {
                "status": st,
                "duration_s": rec.get("duration_s"),
                "payload_sha256": rec.get("payload_sha256"),
                "error": rec.get("error"),
            }
        overall = "ok" if (statuses and set(statuses.keys()) == {"ok"}) else ("partial_complete" if statuses.get("ok", 0) > 0 else "failed")
        manifest = {
            "schema": "hhsa_atomic_experiment_manifest_v1",
            "experiment_id": self.experiment_id,
            "overall_status": overall,
            "status_counts": statuses,
            "units": unit_summaries,
        }
        dump_strict_json(self.manifest_path, manifest)
        return manifest

    def run_units(
        self,
        units: list[ExperimentUnitSpec],
        execute_fn: Callable[[ExperimentUnitSpec], dict[str, Any]],
        *,
        scheduler: CostAwareWallTimeScheduler | None = None,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Execute units sequentially with verified resume, immediate per-unit atomic flush, and exception classification."""
        for unit in units:
            if resume and self.should_skip_verified(unit.unit_id):
                continue
            if scheduler is not None:
                ok_sched, reason = scheduler.can_schedule(unit)
                if not ok_sched:
                    self.save_unit(unit, status="skipped_budget_guard", error=reason, duration_s=0.0)
                    continue
            t0 = time.perf_counter()
            try:
                metrics = execute_fn(unit)
                dt = time.perf_counter() - t0
                if scheduler is not None:
                    scheduler.record_duration(unit.context_len, dt)
                self.save_unit(unit, status="ok", metrics=metrics, duration_s=dt)
            except NonFiniteTrainingError as exc:
                self.save_unit(unit, status="nan_failed", error=str(exc), duration_s=time.perf_counter() - t0)
            except TimeoutError as exc:
                self.save_unit(unit, status="timeout_failed", error=str(exc), duration_s=time.perf_counter() - t0)
            except RuntimeError as exc:
                msg = str(exc)
                st: UnitStatus = "oom_failed" if "out of memory" in msg.lower() else "partial_complete"
                self.save_unit(unit, status=st, error=f"{type(exc).__name__}: {msg}", duration_s=time.perf_counter() - t0)
            except Exception as exc:
                self.save_unit(unit, status="partial_complete", error=f"{type(exc).__name__}: {exc}", duration_s=time.perf_counter() - t0)
        return self.flush_manifest()
