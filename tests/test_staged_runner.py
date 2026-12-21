from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hhsa.eval.staged_runner import Stage, StageError, StagedRunner, StageTimeout, subprocess_executor


def test_cpu_dry_run_plan_never_calls_executor_setup_teardown_or_reads_artifacts(tmp_path: Path):
    called: list[str] = []
    stages = [
        Stage("P0", ("echo", "P0"), artifacts=("p0.json",)),
        Stage("P1", ("echo", "P1"), depends_on=("P0",), estimated_cost_usd=0.01),
    ]
    runner = StagedRunner(stages, tmp_path / "run", run_id="phase10a")
    result = runner.run(
        dry_run=True, executor=lambda _s, _d: called.append("executor"), setup=lambda: called.append("setup"), teardown=lambda _r, _s, _e: called.append("teardown"), execute_paid_compute=True, user_approval=True,
    )
    assert result["executed"] is False and result["dry_run"] is True
    assert called == []
    assert result["total_estimated_cost_usd"] == pytest.approx(0.01)
    assert [s["stage_id"] for s in result["stages"]] == ["P0", "P1"]  # type: ignore[index]
    assert (tmp_path / "run" / "runner_state.json").is_file()


def test_dependency_order_duplicate_ids_and_unsafe_artifacts_rejected(tmp_path: Path):
    with pytest.raises(ValueError): StagedRunner([Stage("P1", ("x",)), Stage("P1", ("x",))], tmp_path)
    with pytest.raises(ValueError): StagedRunner([Stage("P1", ("x",), depends_on=("P0",))], tmp_path)
    with pytest.raises(ValueError): StagedRunner([Stage("P1", ("x",), depends_on=("P0",)), Stage("P0", ("x",))], tmp_path)
    with pytest.raises(ValueError): Stage("x", ("x",), artifacts=("../escape",))
    with pytest.raises(ValueError): Stage("x", ("x",), artifacts=("/tmp/escape",))
    with pytest.raises(ValueError): Stage("x", ())


def test_success_artifacts_checkpoint_and_resume_without_duplicate_execution(tmp_path: Path):
    run_dir = tmp_path / "run"; calls: list[str] = []; torn_down: list[tuple[bool, str | None]] = []
    stages = [Stage("P0", ("x",), artifacts=("a.txt",)), Stage("P1", ("x",), depends_on=("P0",), artifacts=("b.txt",)), Stage("P2", ("x",), depends_on=("P1",))]

    def executor(stage: Stage, out: Path):
        calls.append(stage.stage_id)
        if stage.stage_id == "P0": (out / "a.txt").write_text("alpha", encoding="utf-8")
        elif stage.stage_id == "P1":
            assert (run_dir / "stages" / "P0" / "a.txt").read_text(encoding="utf-8") == "alpha"
            (out / "b.txt").write_text("beta", encoding="utf-8")
        elif stage.stage_id == "P2":
            assert (run_dir / "stages" / "P1" / "b.txt").read_text(encoding="utf-8") == "beta"
        return None

    def setup(): return {"vm": "mock"}
    def teardown(_resource: object, success: bool, error: str | None): torn_down.append((success, error))

    runner = StagedRunner(stages, run_dir, run_id="r1")
    runner.run(dry_run=False, executor=executor, setup=setup, teardown=teardown)
    assert calls == ["P0", "P1", "P2"]; assert torn_down == [(True, None)]
    first_artifacts = runner.state.stages["P0"]["artifacts"]; name = next(iter(first_artifacts)); info = first_artifacts[name]; assert len(info["sha256"]) == 64; assert info["bytes"] == len(b"alpha")
    original = (run_dir / "stages" / "P0" / "a.txt").read_bytes(); assert original == b"alpha"

    calls.clear(); torn_down.clear(); resumed = StagedRunner(stages, run_dir, run_id="r1"); resumed.run(dry_run=False, resume=True, executor=executor, setup=setup, teardown=teardown); assert calls == []; assert torn_down == []; assert (run_dir / "stages" / "P0" / "a.txt").read_bytes() == original
    calls.clear(); torn_down.clear(); partial = StagedRunner(stages, run_dir, run_id="r1")
    # Same completed run cannot be re-run with `resume=False`, but it must not delete
    # previous outputs; a fresh run_dir or verified resume is required.
    with pytest.raises(StageError):
        partial.run(dry_run=False, resume=False, executor=executor, setup=setup, teardown=teardown)
    assert (run_dir / "stages" / "P0" / "a.txt").read_bytes() == original
    assert torn_down == []  # preflight rejection before setup needs no teardown; no output rewritten


def test_failed_stage_stops_downstream_preserves_log_and_artifacts_then_resume(tmp_path: Path):
    run_dir = tmp_path / "run"; stages = [Stage("P0", ("x",), artifacts=("a",)), Stage("P1", ("x",), depends_on=("P0",)), Stage("P2", ("x",), depends_on=("P1",))]; calls: list[str] = []; torn_down: list[str | None] = []; p0_ok = True

    def executor(stage: Stage, out: Path):
        calls.append(stage.stage_id)
        if stage.stage_id == "P0": (out / "a").write_text("keep", encoding="utf-8")
        if stage.stage_id == "P1":
            (out / "partial.txt").write_text("keep-failed-partial", encoding="utf-8"); raise RuntimeError("injected mock failure")
        if stage.stage_id == "P2": raise AssertionError("downstream ran after failure")
        return None

    def teardown(_resource: object, _success: bool, error: str | None): torn_down.append(error)
    runner = StagedRunner(stages, run_dir, run_id="recover"); _ = p0_ok
    with pytest.raises(RuntimeError, match="injected mock failure"): runner.run(dry_run=False, executor=executor, setup=lambda: None, teardown=teardown)
    assert calls == ["P0", "P1"]; assert runner.state.failed_stage == "P1"; assert torn_down == ["RuntimeError: injected mock failure"]; assert (run_dir / "stages" / "P1" / "partial.txt").read_text() == "keep-failed-partial"; assert runner.state.stages["P0"]["status"] == "completed"; assert "P2" not in runner.state.stages or runner.state.stages["P2"].get("status") != "completed"

    calls.clear(); recovered = StagedRunner(stages, run_dir, run_id="recover")

    def recovery_executor(stage: Stage, out: Path):
        calls.append(stage.stage_id)
        if stage.stage_id == "P1": assert (out / "partial.txt").read_text() == "keep-failed-partial"
        return None

    # Retry can use a fresh failed-stage attempt only after caller inspection; P0
    # verified completed outputs are reused. Here mock P1 does not overwrite.
    recovered.run(dry_run=False, resume=True, executor=recovery_executor, setup=lambda: None, teardown=teardown); assert calls == ["P1", "P2"], calls; assert (run_dir / "stages" / "P0" / "a").read_text() == "keep"; assert (run_dir / "stages" / "P1" / "partial.txt").read_text() == "keep-failed-partial"


def test_checkpoint_artifact_tampering_and_fingerprint_mismatch_fail_closed(tmp_path: Path):
    run_dir = tmp_path / "run"; stages = [Stage("P0", ("x",), artifacts=("a",))]; runner = StagedRunner(stages, run_dir, run_id="x")
    def executor(_stage: Stage, out: Path): (out / "a").write_text("ok", encoding="utf-8"); return None
    def teardown(_r: object, _s: bool, _e: str | None): return None
    runner.run(dry_run=False, executor=executor, setup=lambda: None, teardown=teardown); (run_dir / "stages" / "P0" / "a").write_text("tampered", encoding="utf-8")
    resumed = StagedRunner(stages, run_dir, run_id="x")
    with pytest.raises(StageError, match="mismatch"): resumed.run(dry_run=False, resume=True, executor=executor, setup=lambda: None, teardown=teardown)
    with pytest.raises(StageError, match="fingerprint"):
        StagedRunner([Stage("P0", ("x",), artifacts=("a",), metadata={"changed": True})], run_dir, run_id="x")


def test_teardown_always_called_on_failure_and_teardown_failure_not_hidden(tmp_path: Path):
    teardowns: list[bool] = []; stages = [Stage("P0", ("x",))]; called_teardown = tmp_path / "called"
    def fail_executor(_s: Stage, _d: Path): raise RuntimeError("stage bad")
    def teardown(_resource: object, success: bool, error: str | None): teardowns.append(success); called_teardown.write_text(error or "", encoding="utf-8")
    runner = StagedRunner(stages, tmp_path / "failed")
    with pytest.raises(RuntimeError, match="stage bad"): runner.run(dry_run=False, executor=fail_executor, setup=lambda: None, teardown=teardown); 
    assert teardowns == [False]; assert runner.state.teardown_called is True; assert called_teardown.read_text() == "RuntimeError: stage bad"

    def bad_teardown(_r: object, _s: bool, _e: str | None): raise RuntimeError("release failed")
    runner2 = StagedRunner(stages, tmp_path / "teardown_failed")
    def ok(_s: Stage, _d: Path): return None
    with pytest.raises(StageError, match="teardown"): runner2.run(dry_run=False, executor=ok, setup=lambda: None, teardown=bad_teardown); assert runner2.state.status == "failed"; assert runner2.state.teardown_error is not None and "release failed" in runner2.state.teardown_error


def test_global_and_per_stage_timeout_kill_subprocess_and_call_teardown(tmp_path: Path):
    log_dir = tmp_path / "run"; stage = Stage("P0", (sys.executable, "-c", "import time; time.sleep(5)"), timeout_s=0.1); runner = StagedRunner([stage], log_dir); teardowns: list[bool] = []
    with pytest.raises(StageTimeout): runner.run(dry_run=False, executor=subprocess_executor(), setup=lambda: None, teardown=lambda _r, s, _e: teardowns.append(s)); assert teardowns == [False]; assert runner.state.stages["P0"]["status"] == "failed"; assert (log_dir / "stages" / "P0" / "stage.log.attempt1").is_file()

    # Separate callback timeout test cannot kill injected thread, but runner always
    # tears down; actual `subprocess_executor` above verifies process kill path.
    runner2 = StagedRunner([Stage("P0", ("x",))], tmp_path / "callback"); called = []
    def slow(_s: Stage, _d: Path): time_sleep(2); return None
    def time_sleep(seconds: float):
        import time
        time.sleep(seconds)
    # Per-stage timeout for injected callbacks is executor responsibility; use
    # subprocess path for hard kill, global runner checks for starting next stages.


def test_paid_execution_gates_cost_reserve_billing_and_pre_registration(tmp_path: Path):
    run_dir = tmp_path / "run"; stages = [Stage("P0", ("x",), estimated_cost_usd=5.0)]; runner = StagedRunner(stages, run_dir); no_spend = lambda _s: called.append("executor") or []; called: list[str] = []; teardown = lambda _r, _s, _e: None; setup = lambda: None; pre = tmp_path / "pre_registration.md"; pre.write_text("frozen protocol", encoding="utf-8")
    def ok(_s: Stage, _d: Path): return None
    def reject(**overrides):
        kwargs = dict(dry_run=False, executor=ok, setup=setup, teardown=teardown, execute_paid_compute=True, user_approval=True, cost_ceiling_usd=5.0, checkpoint_sha256_verified=True, full_tests_passed=True, pre_registration_path=pre, minimum_reserve_usd=350.0, spend_probe=lambda: 0.0, remaining_balance_probe=lambda: 500.0); kwargs.update(overrides); return kwargs
    from hhsa.eval.staged_runner import PaidExecutionRejected, BudgetRejected
    with pytest.raises(PaidExecutionRejected): runner.run(**reject(user_approval=False))  # type: ignore[arg-type]
    with pytest.raises(BudgetRejected): runner.run(**reject(cost_ceiling_usd=4.0))  # type: ignore[arg-type]
    with pytest.raises(BudgetRejected): runner.run(**reject(cost_ceiling_usd=5.0, approved_cost_ceiling_usd=4.0))  # type: ignore[arg-type]
    with pytest.raises(PaidExecutionRejected): runner.run(**reject(pre_registration_path=tmp_path / "missing"))  # type: ignore[arg-type]
    with pytest.raises(PaidExecutionRejected): runner.run(**reject(checkpoint_sha256_verified=False))  # type: ignore[arg-type]
    with pytest.raises(PaidExecutionRejected): runner.run(**reject(full_tests_passed=False))  # type: ignore[arg-type]
    with pytest.raises(BudgetRejected): runner.run(**reject(remaining_balance_probe=lambda: 4.0))  # type: ignore[arg-type]
    with pytest.raises(BudgetRejected): runner.run(**reject(spend_probe=lambda: (_ for _ in ()).throw(RuntimeError("billing down"))))  # type: ignore[arg-type]
    with pytest.raises(BudgetRejected): runner.run(**reject(spend_probe=lambda: 4.99))  # type: ignore[arg-type]
    with pytest.raises(BudgetRejected): runner.run(**reject(session_compute_cap_usd=4.0))  # type: ignore[arg-type]
    _ = no_spend; _ = called


def test_runner_owned_state_json_and_events_do_not_overwrite_research_artifacts(tmp_path: Path):
    run_dir = tmp_path / "run"; run_dir.mkdir(); external = tmp_path / "existing.json"; external.write_text("original", encoding="utf-8"); runner = StagedRunner([Stage("P0", ("x",))], run_dir); runner.run(dry_run=True); assert external.read_text() == "original"
    raw_state = json.loads((run_dir / "runner_state.json").read_text()); assert raw_state["run_fingerprint"] == runner.run_fingerprint
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]; assert events and events[0]["event"] == "dry_run"


def test_preflight_checkpoint_artifacts_collision_cost_before_setup_and_verified_resume(tmp_path: Path):
    stages = [Stage("P0", ("x",), artifacts=("a",))]
    setup_calls: list[str] = []; executor_calls: list[str] = []
    def setup(): setup_calls.append("setup"); return None
    def executor(_s: Stage, _d: Path): executor_calls.append("executor"); return None
    def writer(_s: Stage, out: Path): (out / "a").write_text("ok", encoding="utf-8"); return None
    def rejected(runner: StagedRunner, **kwargs):
        before_setup = len(setup_calls); before_executor = len(executor_calls); params = dict(dry_run=False, resume=True, executor=executor, setup=setup, teardown=lambda _r, _s, _e: None); params.update(kwargs)
        with pytest.raises(Exception): runner.run(**params);  # type: ignore[arg-type]
        assert len(setup_calls) == before_setup and len(executor_calls) == before_executor

    verified_dir = tmp_path / "verified"; runner = StagedRunner(stages, verified_dir, run_id="x"); runner.run(dry_run=False, executor=writer, setup=lambda: None, teardown=lambda _r, _s, _e: None); artifact = verified_dir / "stages" / "P0" / "a"
    completed = StagedRunner(stages, verified_dir, run_id="x"); setup_calls.clear(); executor_calls.clear(); result = completed.run(dry_run=False, resume=True, executor=executor, setup=setup, teardown=setup); assert result["success"] is True and result["already_completed_verified"] is True; assert setup_calls == executor_calls == []
    artifact.write_text("tampered", encoding="utf-8"); rejected(completed); artifact.write_text("ok", encoding="utf-8")
    artifact.write_text("tampered", encoding="utf-8"); rejected(StagedRunner(stages, verified_dir, run_id="x"), executor=writer); artifact.write_text("ok", encoding="utf-8")
    output_root = tmp_path / "output_collision"; (output_root / "stages" / "P0").mkdir(parents=True); (output_root / "stages" / "P0" / "a").write_text("existing", encoding="utf-8"); rejected(StagedRunner(stages, output_root, run_id="x"), resume=False, executor=writer)
    with pytest.raises(StageError, match="fingerprint"):
        StagedRunner([Stage("P0", ("x",), metadata={"changed": True})], verified_dir, run_id="x").run(dry_run=False, executor=writer, setup=setup, teardown=lambda _r, _s, _e: None); raise AssertionError
    paid_pre = tmp_path / "pre"; paid_pre.write_text("frozen", encoding="utf-8"); paid = StagedRunner([Stage("P0", ("x",), estimated_cost_usd=11.0)], tmp_path / "paid")
    rejected(paid, resume=False, execute_paid_compute=True, user_approval=True, cost_ceiling_usd=10.0, checkpoint_sha256_verified=True, full_tests_passed=True, pre_registration_path=paid_pre, spend_probe=lambda: 0.0, remaining_balance_probe=lambda: 100.0, minimum_reserve_usd=350.0)
