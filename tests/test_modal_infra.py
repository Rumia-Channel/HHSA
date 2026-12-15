"""Local non-GPU unit & regression tests for HHSA Modal infrastructure & guardrails."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.modal import app as modal_app


def test_modal_sdk_importable():
    import modal

    assert hasattr(modal, "App")
    assert hasattr(modal, "Volume")
    assert getattr(modal, "__version__", None)


def test_yaml_configs_and_resource_limits():
    gpu_cfg = modal_app.load_yaml(modal_app.GPU_PROFILES_PATH)
    exp_cfg = modal_app.load_yaml(modal_app.EXPERIMENTS_PATH)

    assert gpu_cfg["budget"]["monthly_credit_cap_usd"] == 30.0
    assert gpu_cfg["budget"]["target_out_of_pocket_usd"] == 0.0
    assert gpu_cfg["budget"]["hard_stop_usd"] == 29.0
    assert gpu_cfg["budget"]["remaining_balance_usd"] == 11.29
    assert gpu_cfg["budget"]["minimum_reserve_usd"] == 1.50
    assert gpu_cfg["budget"]["remaining_balance_snapshot_ledger_entries"] == 72

    for name, prof in gpu_cfg["profiles"].items():
        assert prof["retries"] == 0, name
        assert prof["max_containers"] == 1, name
        assert prof["scaledown_window"] <= 5, name
        assert prof["cpu_cores"] <= prof["cpu_limit"], name
        assert prof["memory_gib"] <= prof["memory_limit_gib"], name

    assert "prep_models_and_corpus" in exp_cfg["experiments"]
    assert "s3_cuda_regression" in exp_cfg["experiments"]
    s1_cmd = exp_cfg["experiments"]["s1_qwen35_9b_e2e_smoke"]["command"]
    assert "--follower-to-leader" in s1_cmd
    assert "11:7,19:15,23:15,31:27" in s1_cmd


def test_json_schemas_checkpoint_ledger_and_manifest_template():
    ledger = json.loads(
        (REPO_ROOT / "runs" / "phase8_modal" / "checkpoint_ledger.json").read_text(encoding="utf-8")
    )
    assert ledger["total_pt_files_on_disk"] == 70
    assert len(ledger["entries"]) == 59
    for entry in ledger["entries"]:
        assert len(entry["checkpoint_sha256"]) == 64
        assert entry["load_compatibility"] in {
            "unverified_pending_cuda_probe",
            "verified_loaded_by_p8b_20261215",
        }

    tpl = json.loads(
        (REPO_ROOT / "runs" / "phase8_modal" / "manifest_template.json").read_text(encoding="utf-8")
    )
    for key in (
        "git_commit_sha",
        "git_dirty",
        "git_diff_sha256",
        "transferred_source_sha256",
        "experiment_config_sha256",
        "modal_image_id",
        "modal_sdk_version",
    ):
        assert key in tpl["reproducibility"]
    for key in (
        "function_estimated_cost_usd",
        "function_max_cost_at_limit_usd",
        "image_build_usd",
        "container_init_usd",
        "teardown_idle_usd",
        "volume_storage_usd",
        "network_egress_usd",
        "checkpoint_transfer_usd",
        "cpu_ram_excess_usd",
        "other_workspace_usd",
        "dashboard_actual_workspace_spend_usd",
    ):
        assert key in tpl["cost_accounting"]


def test_remaining_balance_guard_and_hard_stop_rejection(tmp_path: Path):
    # Remaining-balance guard: snapshot remaining $3.00, $2.50 already spent since the
    # snapshot, candidate max ~$0.60, reserve $0.50 -> after-max below reserve => reject.
    ledger_path = tmp_path / "cost_ledger.jsonl"
    ledger_path.write_text(
        json.dumps({"function_estimated_cost_usd": 2.50, "function_max_cost_at_limit_usd": 2.50})
        + "\n",
        encoding="utf-8",
    )
    assert modal_app.read_cumulative_cost_usd(ledger_path) == pytest.approx(2.50)
    assert modal_app.read_spend_since_snapshot_usd(ledger_path, 0) == pytest.approx(2.50)

    base_cfg = modal_app.load_yaml(modal_app.GPU_PROFILES_PATH)
    tight_cfg = {
        **base_cfg,
        "budget": {
            **base_cfg["budget"],
            "remaining_balance_usd": 3.00,
            "minimum_reserve_usd": 0.50,
            "remaining_balance_snapshot_ledger_entries": 0,
        },
    }
    tight_path = tmp_path / "gpu_profiles_tight.yaml"
    tight_path.write_text(yaml.safe_dump(tight_cfg), encoding="utf-8")
    with pytest.raises(RuntimeError, match="BUDGET_REJECTED"):
        modal_app.validate_launch_plan(
            experiment="s3_cuda_regression",
            cost_ledger_path=ledger_path,
            gpu_profiles_path=tight_path,
        )

    # Explicit override still enforces monthly hard_stop ($29.00)
    high_ledger = tmp_path / "high.jsonl"
    high_ledger.write_text(
        json.dumps({"function_max_cost_at_limit_usd": 28.50}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="BUDGET_REJECTED"):
        modal_app.validate_launch_plan(
            experiment="s3_cuda_regression",
            cost_ledger_path=high_ledger,
            budget_cap_override=29.00,
        )

    # Fresh ledger -> passes and reports the remaining balance snapshot
    fresh_ledger = tmp_path / "empty.jsonl"
    plan = modal_app.validate_launch_plan(
        experiment="s3_cuda_regression",
        cost_ledger_path=fresh_ledger,
    )
    assert plan["active_cap_usd"] == pytest.approx(29.00)
    assert plan["remaining_balance_snapshot_usd"] == pytest.approx(11.29)
    assert plan["spent_since_snapshot_usd"] == pytest.approx(0.0)
    assert plan["remaining_before_run_usd"] == pytest.approx(11.29)
    assert plan["remaining_after_max_run_usd"] >= 1.50
    assert plan["cpu_tuple"] == (4.0, 4.0)
    assert plan["memory_mib_tuple"] == (32768, 32768)
    assert plan["scaledown_window_s"] == 2
    assert 0.55 <= plan["max_function_cost_at_limit_usd"] <= 0.65


def test_inter_experiment_mutual_exclusion_and_local_ledger_sync(tmp_path: Path):
    lock_file = tmp_path / ".active_lock"
    with modal_app.experiment_mutex(lock_file, experiment_id="exp_a"):
        assert lock_file.is_file()
        with pytest.raises(RuntimeError, match="Another Modal experiment lock is active"):
            with modal_app.experiment_mutex(lock_file, experiment_id="exp_b"):
                pass
    assert not lock_file.exists()

    # Verify local ledger sync on failure/interruption and success
    ledger = tmp_path / "sync_ledger.jsonl"
    plan = modal_app.validate_launch_plan(
        experiment="prep_models_and_corpus",
        cost_ledger_path=ledger,
    )
    err_entry = modal_app._record_local_run_outcome(
        ledger_path=ledger,
        plan=plan,
        wall_s=12.5,
        result=None,
        status_override="interrupted",
    )
    assert err_entry["status"] == "interrupted"
    assert err_entry["function_max_cost_at_limit_usd"] > 0
    assert modal_app.read_cumulative_cost_usd(ledger) == pytest.approx(
        err_entry["function_max_cost_at_limit_usd"]
    )


def test_rows_restore_cli_contract_and_no_out_root():
    for split, spec in modal_app.CORPUS_RESTORE_SPECS.items():
        cmd = modal_app.build_rows_restore_command(split, python_exe="python")
        assert "--out-root" not in cmd
        assert "--config" in cmd
        assert spec["config"] in cmd
        assert "--expect-sha" in cmd
        assert spec["expect_sha"] in cmd
        assert (REPO_ROOT / spec["config"]).is_file()


def test_function_caller_callee_signature_alignment_and_toctou_guard():
    """AST regression check: .remote() kwargs in main() must match Modal Function definitions exactly."""
    src = (REPO_ROOT / "scripts" / "modal" / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    fn_params: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "prep_models_and_corpus",
            "run_a10",
            "run_a100_80gb",
            "run_rtx_pro_6000",
        ):
            fn_params[node.name] = {arg.arg for arg in node.args.args}

    assert set(fn_params.keys()) == {
        "prep_models_and_corpus",
        "run_a10",
        "run_a100_80gb",
        "run_rtx_pro_6000",
    }

    # Verify prep_models_and_corpus.remote(...) kwargs == def prep_models_and_corpus params
    prep_calls = []
    runner_calls = []
    validate_inside_mutex = False
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.context_expr, ast.Call) and getattr(item.context_expr.func, "id", None) == "experiment_mutex":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call) and getattr(sub.func, "id", None) == "validate_launch_plan":
                            validate_inside_mutex = True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "remote":
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "prep_models_and_corpus":
                prep_calls.append(kw_names)
            elif isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Attribute) and node.func.value.func.attr == "with_options":
                runner_calls.append(kw_names)

    assert len(prep_calls) == 1
    assert prep_calls[0] == fn_params["prep_models_and_corpus"]
    assert len(runner_calls) == 1
    for rname in ("run_a10", "run_a100_80gb", "run_rtx_pro_6000"):
        assert runner_calls[0] == fn_params[rname]
    assert validate_inside_mutex, "validate_launch_plan must be re-run inside experiment_mutex to prevent TOCTOU"


def test_all_experiment_presets_valid_profiles_and_checkpoints():
    gpu_cfg = modal_app.load_yaml(modal_app.GPU_PROFILES_PATH)
    exp_cfg = modal_app.load_yaml(modal_app.EXPERIMENTS_PATH)
    profiles = gpu_cfg["profiles"]
    pinned = exp_cfg["pinned_hosts"]

    for exp_id, spec in exp_cfg["experiments"].items():
        assert spec["profile"] in profiles, exp_id
        assert int(spec["timeout_s"]) > 0, exp_id
        for ckpt in spec.get("required_checkpoints", []):
            assert (REPO_ROOT / ckpt).is_file(), f"Missing checkpoint {ckpt} for {exp_id}"
        for host in spec.get("hosts", []):
            assert host in pinned, f"Unknown host {host} in {exp_id}"
        for split in spec.get("restore_corpora", []):
            assert split in modal_app.CORPUS_RESTORE_SPECS, f"Unknown split {split} in {exp_id}"
        cmd = spec.get("command")
        if cmd:
            assert isinstance(cmd, list) and len(cmd) >= 2
            assert "--out-root" not in cmd
            if cmd[0] == "pytest":
                for arg in cmd[1:]:
                    if arg.startswith("tests/"):
                        assert (REPO_ROOT / arg).is_file(), f"Missing test file {arg} in {exp_id}"


def test_cli_dry_run_and_checkpoint_sha256_and_fetch_dry_run():
    res = subprocess.run(
        [sys.executable, "-m", "scripts.modal.app", "--experiment", "prep_models_and_corpus", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["experiment"] == "prep_models_and_corpus"
    assert payload["dry_run"] is True
    assert payload["active_cap_usd"] == pytest.approx(29.00)
    assert payload["remaining_balance_snapshot_usd"] == pytest.approx(11.29)
    assert payload["remaining_after_max_run_usd"] >= 1.50

    res_stage = subprocess.run(
        [sys.executable, "-m", "scripts.modal.stage_checkpoints", "--experiment", "s3_cuda_regression", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Staging 3 file(s)" in res_stage.stdout
    assert "Dry-run complete" in res_stage.stdout

    res_fetch = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.modal.fetch_artifacts",
            "--experiment",
            "s3_cuda_regression",
            "--run-id",
            "dry_test",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "modal volume get hhsa-phase8-vol" in res_fetch.stdout
