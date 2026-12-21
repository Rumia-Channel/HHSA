"""Resumable staged runner with artifact integrity, timeout, budget, cleanup.

No cloud/VM/GPU calls occur unless caller injects setup/executor/teardown.  A
``dry_run`` only writes runner-owned checkpoint metadata + event log, never runs
stage commands, reads research outputs, acquires resources, or checks paid billing.
Artifacts are preserved and hashed; outputs are never overwritten.  ``resume``
reuses only completed stages whose files + SHA-256 + byte sizes + stage
fingerprints still match.  Corrupt state, changed configuration, conflicting run
ids, incomplete outputs, changed artifacts, missing dependencies, or output name
collisions fail closed; no historical artifacts are deleted.  Failed attempts and
logs are retained.  No automatic paid retry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj: object) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Atomically replace runner-owned state only, never research artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class Stage:
    stage_id: str
    command: tuple[str, ...]
    artifacts: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    timeout_s: float = 3600.0
    estimated_cost_usd: float = 0.0
    required: bool = True  # retained schema field; failed required outputs always block
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.stage_id or len(self.stage_id) > 64:
            raise ValueError("stage_id must be nonempty, <=64 chars")
        if not all(ch.isalnum() or ch in "_-" for ch in self.stage_id):
            raise ValueError("stage_id only letters/digits/_/-")
        if not self.command or not all(isinstance(x, str) and x for x in self.command):
            raise ValueError("command must contain nonempty string arguments")
        if self.timeout_s <= 0 or not self.timeout_s < float("inf"):
            raise ValueError("timeout_s must be finite positive")
        if self.estimated_cost_usd < 0 or not self.estimated_cost_usd < float("inf"):
            raise ValueError("estimated_cost_usd must be finite nonnegative")
        for artifact in self.artifacts:
            p = Path(artifact)
            if p.is_absolute() or ".." in p.parts or not artifact or artifact.endswith("/"):
                raise ValueError("artifacts must be safe relative file paths inside stage directory")

    def fingerprint(self) -> str:
        return canonical_sha256(asdict(self))


class StageError(RuntimeError): pass
class StageTimeout(StageError): pass
class BudgetRejected(StageError): pass
class PaidExecutionRejected(StageError): pass


@dataclass
class RunState:
    run_fingerprint: str
    run_id: str
    status: str = "pending"  # pending|dry_run|running|completed|failed
    started_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    current_stage: str | None = None
    failed_stage: str | None = None
    error: str | None = None
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)
    teardown_called: bool = False
    teardown_error: str | None = None
    events: list[dict[str, object]] = field(default_factory=list)


Executor = Callable[[Stage, Path], Sequence[Path] | None]
SetupFn = Callable[[], object]
TeardownFn = Callable[[object, bool, str | None], None]


def _artifact_manifest(stage_dir: Path, stage: Stage, explicit_artifacts: Sequence[Path] = ()) -> dict[str, dict[str, object]]:
    artifacts: dict[str, dict[str, object]] = {}
    for name in sorted(set(stage.artifacts)):
        output = stage_dir / name
        if not output.is_file():
            raise StageError(f"stage {stage.stage_id}: required artifact not created: {output}")
        artifacts[name] = {"path": str(output), "sha256": sha256_file(output), "bytes": output.stat().st_size}
    # Optional explicitly returned files are recorded if inside stage_dir; outputs
    # outside it must be staged + hashed explicitly, never assumed saved.
    for extra in explicit_artifacts:
        output = Path(extra)
        if not output.is_file():
            raise StageError(f"returned artifact missing: {output}")
        if output.parent != stage_dir and stage_dir not in output.parents:
            raise StageError(f"returned artifact {output} is outside stage_dir {stage_dir}")
        key = str(output.relative_to(stage_dir))
        artifacts[key] = {"path": str(output), "sha256": sha256_file(output), "bytes": output.stat().st_size}
    return artifacts


def _artifacts_ok(recorded: Mapping[str, Any], stage_fp: str, stage: Stage, stage_dir: Path) -> bool:
    if recorded.get("status") != "completed" or recorded.get("stage_fingerprint") != stage_fp:
        return False
    artifacts = recorded.get("artifacts") or {}
    for name in stage.artifacts:
        info = artifacts.get(name)
        if not isinstance(info, Mapping):
            return False
        output = stage_dir / name
        if not output.is_file() or output.stat().st_size != info.get("bytes") or sha256_file(output) != info.get("sha256"):
            return False
        recorded_path = Path(str(info.get("path", output)))
        if recorded_path != output:
            return False
    for name, info in artifacts.items():
        if not isinstance(info, Mapping): return False
        output = stage_dir / name
        if not output.is_file() or output.stat().st_size != info.get("bytes") or sha256_file(output) != info.get("sha256"):
            return False
    return True


def subprocess_executor(cwd: Path | str = ".", *, env: Mapping[str, str] | None = None) -> Executor:
    """Run argv commands without shell; uniquely create logs; kill on timeout."""
    root = Path(cwd); proc_env = os.environ.copy(); proc_env.update(env or {})

    def run(stage: Stage, stage_dir: Path) -> Sequence[Path]:
        stage_dir.mkdir(parents=True, exist_ok=True)
        attempt = 1
        while (stage_dir / f"stage.log.attempt{attempt}").exists():
            attempt += 1
        log_path = stage_dir / f"stage.log.attempt{attempt}"
        started = time.perf_counter()
        with log_path.open("x", encoding="utf-8") as log:
            log.write("COMMAND " + shlex.join(stage.command) + "\n"); log.flush()
            proc = subprocess.Popen(list(stage.command), cwd=str(root), env=proc_env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, text=True)
            try:
                proc.communicate(timeout=float(stage.timeout_s))
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                try: proc.communicate(timeout=10.0)
                except (OSError, subprocess.SubprocessError, ValueError):
                    # Original timeout remains; inspect preserved partial log.
                    pass
                raise StageTimeout(f"stage {stage.stage_id} timed out after {stage.timeout_s}s") from exc
            if proc.returncode != 0:
                raise StageError(f"stage {stage.stage_id}: command exited {proc.returncode}; see {log_path}")
            log.write(f"\nEXIT 0 elapsed_s={time.perf_counter()-started:.3f}\n")
        return []

    return run


class StagedRunner:
    def __init__(self, stages: Sequence[Stage], run_dir: Path | str, *, run_id: str = "staged", fingerprint_config: Mapping[str, object] | None = None) -> None:
        self.stages = list(stages); self.run_dir = Path(run_dir); self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "runner_state.json"; self.events_path = self.run_dir / "events.jsonl"; self.run_id = run_id
        ids = [s.stage_id for s in self.stages]
        if len(ids) != len(set(ids)): raise ValueError("duplicate stage_id")
        known = set(ids)
        for stage in self.stages:
            if stage.stage_id in stage.depends_on or set(stage.depends_on) - known:
                raise ValueError(f"invalid dependencies for {stage.stage_id}: {stage.depends_on}")
        # Dependency order + acyclicity checked before any runner-owned checkpoint.
        seen: set[str] = set()
        for stage in self.stages:
            if set(stage.depends_on) - seen:
                # `stages` must be topologically sorted; safer than silently reorder.
                raise ValueError(f"stage {stage.stage_id} dependencies must appear earlier in stage list")
            seen.add(stage.stage_id)
        self.run_fingerprint = canonical_sha256({"stages": [asdict(s) for s in self.stages], "config": dict(fingerprint_config or {})})
        self._load_or_init()

    def _load_or_init(self) -> None:
        if self.state_path.is_file():
            try: raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception as exc: raise StageError(f"preserve + inspect corrupt checkpoint {self.state_path}") from exc
            if raw.get("run_fingerprint") != self.run_fingerprint or raw.get("run_id") != self.run_id:
                raise StageError("run fingerprint/run_id mismatch; choose new run_dir, never duplicate/overwrite")
            self.state = RunState(**{k: v for k, v in raw.items() if k in RunState.__dataclass_fields__})
            if self.state.status == "running":
                self.state.status = "failed"; self.state.error = "recovered interrupted run; resume verified completed stages"
        else:
            self.state = RunState(run_fingerprint=self.run_fingerprint, run_id=self.run_id)
        self._save()

    def _save(self) -> None:
        self.state.updated_at = utc_now(); atomic_write_json(self.state_path, asdict(self.state))

    def _event(self, event: str, **fields: object) -> None:
        rec = {"timestamp_utc": utc_now(), "event": event, **fields}; self.state.events.append(rec); self._save()
        with self.events_path.open("a", encoding="utf-8") as f: f.write(json.dumps(rec, sort_keys=True) + "\n")

    def plan(self) -> dict[str, object]:
        return {"run_id": self.run_id, "run_fingerprint": self.run_fingerprint, "run_dir": str(self.run_dir), "stages": [asdict(s) for s in self.stages]}

    def run(
        self, *, dry_run: bool = True, resume: bool = True, global_timeout_s: float = 3600.0,
        executor: Executor | None = None, setup: SetupFn | None = None, teardown: TeardownFn | None = None,
        stage_validator: Callable[[Stage, Path], None] | None = None,
        execute_paid_compute: bool = False, user_approval: bool = False,
        cost_ceiling_usd: float = 0.0, approved_cost_ceiling_usd: float | None = None,
        observed_spend_usd: float = 0.0, minimum_reserve_usd: float = 0.0,
        session_compute_cap_usd: float | None = None, remaining_balance_probe: Callable[[], float] | None = None,
        spend_probe: Callable[[], float] | None = None, pre_registration_path: Path | str | None = None,
        checkpoint_sha256_verified: bool = False, full_tests_passed: bool = False,
    ) -> dict[str, object]:
        if global_timeout_s <= 0 or not global_timeout_s < float("inf"): raise ValueError("global_timeout_s must be finite positive")
        if dry_run:
            self.state.status = "dry_run"; self.state.error = None; self._save(); self._event("dry_run", executed=False)
            total_estimated = sum(s.estimated_cost_usd for s in self.stages)
            return {**self.plan(), "dry_run": True, "executed": False, "total_estimated_cost_usd": total_estimated, "state_path": str(self.state_path)}
        if executor is None: raise ValueError("non-dry run requires explicit executor; no cloud default")
        verified_completed: set[str] = set(); recorded_completed: set[str] = set()
        semantic_resume_errors: dict[str, str] = {}
        if resume:
            for stage in self.stages:
                key = stage.stage_id; stage_dir = self.run_dir / "stages" / key
                recorded = self.state.stages.get(key, {})
                if recorded.get("status") == "completed":
                    recorded_completed.add(key)
                    if _artifacts_ok(recorded, stage.fingerprint(), stage, stage_dir):
                        if stage_validator is not None:
                            try:
                                stage_validator(stage, stage_dir)
                            except Exception as val_exc:
                                semantic_resume_errors[key] = f"{type(val_exc).__name__}: {val_exc}"
                                continue
                        verified_completed.add(key)
        pending_stages = [s for s in self.stages if resume is False or s.stage_id not in verified_completed] if resume else list(self.stages)
        total_estimated = sum(s.estimated_cost_usd for s in pending_stages)
        paid = bool(execute_paid_compute or total_estimated > 0.0)
        if paid:
            if not user_approval: raise PaidExecutionRejected("paid execution requires explicit user_approval")
            if spend_probe is None: raise BudgetRejected("paid execution requires live spend_probe; no assumed $0")
            if remaining_balance_probe is None: raise BudgetRejected("paid execution requires live remaining_balance_probe; no assumed available credit")
            if teardown is None: raise PaidExecutionRejected("paid execution requires verified teardown/release callback")
            if cost_ceiling_usd <= 0 or not cost_ceiling_usd < float("inf"): raise BudgetRejected("positive finite cost_ceiling_usd required")
            if approved_cost_ceiling_usd is not None and cost_ceiling_usd > float(approved_cost_ceiling_usd): raise BudgetRejected("requested ceiling exceeds approved ceiling")
            if total_estimated + observed_spend_usd > cost_ceiling_usd + 1e-12: raise BudgetRejected("observed + in-flight + estimated run cost exceeds ceiling")
            if session_compute_cap_usd is not None and total_estimated + observed_spend_usd > float(session_compute_cap_usd): raise BudgetRejected("session Compute cap exceeded")
            if total_estimated > cost_ceiling_usd - observed_spend_usd + 1e-12: raise BudgetRejected("remaining cost ceiling insufficient")
            if pre_registration_path is None or not Path(pre_registration_path).is_file(): raise PaidExecutionRejected("existing pre-registration required")
            if not checkpoint_sha256_verified: raise PaidExecutionRejected("checkpoint_sha256_verified required")
            if not full_tests_passed: raise PaidExecutionRejected("full tests + short verification must pass before paid execution")
            try:
                if spend_probe is None: raise ValueError("missing spend probe")
                current_spend = float(spend_probe())
            except Exception as exc: raise BudgetRejected("spend tracking unavailable; halt paid execution") from exc
            if not current_spend < float("inf") or current_spend < 0: raise BudgetRejected("invalid live spend")
            if current_spend + total_estimated > cost_ceiling_usd + 1e-12: raise BudgetRejected("live observed + in-flight + estimated > ceiling")
            if session_compute_cap_usd is not None and current_spend + total_estimated > float(session_compute_cap_usd): raise BudgetRejected("live session Compute cap exceeded")
            try:
                if remaining_balance_probe is None: raise ValueError("missing remaining probe")
                remaining = float(remaining_balance_probe())
            except Exception as exc: raise BudgetRejected("live balance unavailable; halt paid execution") from exc
            if not remaining < float("inf") or remaining < 0 or remaining - total_estimated < minimum_reserve_usd: raise BudgetRejected("live remaining balance reserve check failed")

        if resume and len(verified_completed) == len(self.stages):
            return {"dry_run": False, "executed": False, "success": True, "already_completed_verified": True, "setup_called": False, "teardown_called": False, "run_id": self.run_id, "run_fingerprint": self.run_fingerprint, "state_path": str(self.state_path), "stages": self.state.stages}
        if resume:
            invalid_completed = sorted(recorded_completed - verified_completed)
            if invalid_completed:
                detail = f" (semantic errors: {semantic_resume_errors})" if semantic_resume_errors else ""
                raise StageError(f"completed stage checkpoint/artifact/semantic mismatch; preserve + inspect, don't duplicate: {invalid_completed}{detail}")
        for stage in self.stages:
            key = stage.stage_id; stage_dir = self.run_dir / "stages" / key
            if resume and key in verified_completed: continue
            for name in stage.artifacts:
                output = stage_dir / name
                if output.exists(): raise StageError(f"stage {key}: output name collision; preserve + inspect existing {output}, never overwrite")
        if resume and verified_completed:
            # Events are append-only; verified stage outputs are not re-run.
            self._event("stage_skipped_verified_completed", stage_ids=sorted(verified_completed))
        self.state.status = "running"; self.state.failed_stage = None; self.state.error = None; self._save(); started = time.monotonic()
        prior_completed = recorded_completed if resume else set()
        if not resume:
            # Keep files + history; do not reuse checkpoint records. Refuse output
            # name collisions instead of overwriting any existing research output.
            self.state.stages = {}; self.state.attempts = {}; self._save(); prior_completed = set()
        completed_this_run: set[str] = set(); resource: object | None = None; resource_acquired = False; success = False; error_msg: str | None = None
        try:
            if setup is not None:
                resource_acquired = True  # allow caller teardown after partial setup failure
                resource = setup(); self._event("setup_complete")
            for stage in self.stages:
                key = stage.stage_id; stage_dir = self.run_dir / "stages" / key; stage_dir.mkdir(parents=True, exist_ok=True); stage_fp = stage.fingerprint(); previous = self.state.stages.get(key, {})
                if resume and key in prior_completed:
                    if _artifacts_ok(previous, stage_fp, stage, stage_dir):
                        completed_this_run.add(key); self._event("stage_skipped_verified_completed", stage_id=key); continue
                    raise StageError(f"completed stage {key} artifacts/checkpoint mismatch; preserve + inspect, don't duplicate")
                for name in stage.artifacts:
                    output = stage_dir / name
                    if output.exists():
                        raise StageError(f"stage {key}: output name collision; preserve + inspect existing {output}, never overwrite")
                for dep in stage.depends_on:
                    if dep not in completed_this_run and dep not in (prior_completed if resume else set()): raise StageError(f"dependency {dep} not complete for {key}")
                elapsed = time.monotonic() - started
                if elapsed + 0.01 > global_timeout_s: raise StageTimeout(f"global timeout before {key}; elapsed={elapsed:.1f}s")
                remaining_global = max(0.01, float(global_timeout_s) - elapsed); stage_timeout = min(float(stage.timeout_s), remaining_global); stage_for_exec = Stage(**(asdict(stage) | {"timeout_s": stage_timeout}))
                # Fingerprint persisted is original stage, not shortened runtime cap.
                self.state.current_stage = key; self.state.attempts[key] = int(self.state.attempts.get(key, 0)) + 1; attempt = self.state.attempts[key]
                self.state.stages[key] = {"status": "running", "stage_fingerprint": stage_fp, "started_at": utc_now(), "attempt": attempt}; self._save(); self._event("stage_started", stage_id=key, attempt=attempt)
                if paid:
                    try:
                        if spend_probe is None: raise ValueError("missing spend probe")
                        current_spend = float(spend_probe())
                    except Exception as exc: raise BudgetRejected("spend tracking failed; halt paid execution") from exc
                    if not current_spend < float("inf") or current_spend < 0: raise BudgetRejected("invalid live spend or in-flight; halt paid execution")
                    if current_spend + stage.estimated_cost_usd > cost_ceiling_usd + 1e-12: raise BudgetRejected(f"spend ceiling before {key}")
                    if session_compute_cap_usd is not None and current_spend + stage.estimated_cost_usd > float(session_compute_cap_usd): raise BudgetRejected(f"session Compute cap before {key}")
                    if remaining_balance_probe is not None:
                        try: remaining = float(remaining_balance_probe())
                        except Exception as exc: raise BudgetRejected("billing check failed") from exc
                        if not remaining < float("inf") or remaining < 0: raise BudgetRejected("invalid live remaining balance")
                        if remaining - total_estimated < minimum_reserve_usd: raise BudgetRejected("minimum reserve check failed")
                explicit = list(executor(stage_for_exec, stage_dir) or []); artifacts = _artifact_manifest(stage_dir, stage, explicit)
                if stage_validator is not None:
                    try:
                        stage_validator(stage, stage_dir)
                    except Exception as val_exc:
                        raise StageError(f"stage {key}: semantic gate validation failed: {val_exc}") from val_exc
                self.state.stages[key] = {"status": "completed", "stage_fingerprint": stage_fp, "started_at": previous.get("started_at", utc_now()), "completed_at": utc_now(), "artifacts": artifacts, "attempt": attempt}; self.state.current_stage = None; self._save(); self._event("stage_completed", stage_id=key, artifact_count=len(artifacts)); completed_this_run.add(key)
            elapsed_total = time.monotonic() - started
            if elapsed_total > float(global_timeout_s): raise StageTimeout(f"global timeout after final stage; elapsed={elapsed_total:.1f}s")
            self.state.status = "completed"; self.state.current_stage = None; self.state.error = None; self._save(); success = True; self._event("run_completed")
            return {"dry_run": False, "executed": True, "success": True, "run_id": self.run_id, "run_fingerprint": self.run_fingerprint, "state_path": str(self.state_path), "stages": self.state.stages}
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"; failed_stage = self.state.current_stage; self.state.status = "failed"; self.state.failed_stage = failed_stage; self.state.error = error_msg
            if failed_stage:
                old = self.state.stages.get(failed_stage, {}); self.state.stages[failed_stage] = {**old, "status": "failed", "failed_at": utc_now(), "error": error_msg}
            self._save(); self._event("run_failed", stage_id=failed_stage, error=error_msg); raise
        finally:
            if resource_acquired:
                self.state.teardown_called = True; self._save()
                if teardown is None:
                    teardown_error = "no teardown callback; resource release/VM teardown + output preservation unverified"
                    self.state.teardown_error = teardown_error; self.state.status = "failed"; self.state.error = (error_msg + "; " + teardown_error) if error_msg else teardown_error; self._save(); self._event("teardown_error", error=teardown_error)
                    if success: raise StageError(teardown_error)
                else:
                    try: teardown(resource, success, error_msg); self.state.teardown_error = None
                    except Exception as teardown_exc:
                        teardown_error = f"{type(teardown_exc).__name__}: {teardown_exc}"; self.state.teardown_error = teardown_error; self.state.status = "failed"; self.state.error = (error_msg + "; teardown failed: " + teardown_error) if error_msg else teardown_error; self._save(); self._event("teardown_error", error=teardown_error)
                        if success: raise StageError("teardown failed after successful stages; output preservation + VM release must be checked") from teardown_exc
                    else: self._save(); self._event("teardown_complete", success=success, error=error_msg)
            else: self._save()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI supports dry-run planning only; paid runs require reviewed Python."""
    p = argparse.ArgumentParser(description="Dry-run checkpointed staged runner")
    p.add_argument("--stages-json", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--run-id", default="staged")
    args = p.parse_args(argv)
    raw = json.loads(args.stages_json.read_text(encoding="utf-8"))
    stages = [
        Stage(**(s | {"command": tuple(s["command"]), "artifacts": tuple(s.get("artifacts") or ()), "depends_on": tuple(s.get("depends_on") or ())}))
        for s in raw
    ]
    print(json.dumps(StagedRunner(stages, args.run_dir, run_id=args.run_id).run(dry_run=True), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
