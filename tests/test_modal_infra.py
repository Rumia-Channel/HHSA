"""Local non-GPU unit tests for HHSA Modal infrastructure & guardrails."""

from __future__ import annotations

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
from scripts.modal import fetch_artifacts, stage_checkpoints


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
    assert gpu_cfg["budget"]["first_wave_provisional_cap_usd"] == 3.0

    for name, prof in gpu_cfg["profiles"].items():
        assert prof["retries"] == 0, name
        assert prof["max_containers"] == 1, name
        assert prof["scaledown_window"] <= 5, name
        assert prof["cpu_cores"] <= prof["cpu_limit"], name
        assert prof["memory_gib"] <= prof["memory_limit_gib"], name

    assert "prep_models_and_corpus" in exp_cfg["experiments"]
    assert "s3_cuda_regression" in exp_cfg["experiments"]
    # Verify S-1 smoke uses --follower-to-leader matching r2_qwen35_9b_eval_sel_s42
    s1_cmd = exp_cfg["experiments"]["s1_qwen35_9b_e2e_smoke"]["command"]
    assert "--follower-to-leader" in s1_cmd
    assert "11:7,19:15,23:15,31:27" in s1_cmd


def test_json_schemas_checkpoint_ledger_and_manifest_template():
    ledger = json.loads((REPO_ROOT / "runs" / "phase8_modal" / "checkpoint_ledger.json").read_text(encoding="utf-8"))
    assert ledger["total_pt_files_on_disk"] == 55
    assert len(ledger["entries"]) == 51
    for entry in ledger["entries"]:
        assert len(entry["checkpoint_sha256"]) == 64
        assert entry["load_compatibility"] == "unverified_pending_cuda_probe"

    tpl = json.loads((REPO_ROOT / "runs" / "phase8_modal" / "manifest_template.json").read_text(encoding="utf-8"))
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


def test_cost_ledger_and_budget_rejection(tmp_path: Path):
    ledger_path = tmp_path / "cost_ledger.jsonl"
    ledger_path.write_text(
        json.dumps({"function_estimated_cost_usd": 28.50}) + "\n",
        encoding="utf-8",
    )
    assert modal_app.read_cumulative_cost_usd(ledger_path) == pytest.approx(28.50)

    # s3_cuda_regression max cost (~$0.60) + $28.50 > $29.00 hard stop -> must reject
    with pytest.raises(RuntimeError, match="BUDGET_REJECTED"):
        modal_app.validate_launch_plan(
            experiment="s3_cuda_regression",
            cost_ledger_path=ledger_path,
        )

    # Fresh ledger -> must pass and expose explicit (request, limit) tuples
    fresh_ledger = tmp_path / "empty.jsonl"
    plan = modal_app.validate_launch_plan(
        experiment="s3_cuda_regression",
        cost_ledger_path=fresh_ledger,
    )
    assert plan["cpu_tuple"] == (4.0, 4.0)
    assert plan["memory_mib_tuple"] == (32768, 32768)
    assert plan["scaledown_window_s"] == 2
    assert 0.55 <= plan["max_function_cost_at_limit_usd"] <= 0.65


def test_inter_experiment_mutual_exclusion(tmp_path: Path):
    lock_file = tmp_path / ".active_lock"
    with modal_app.experiment_mutex(lock_file, experiment_id="exp_a"):
        assert lock_file.is_file()
        with pytest.raises(RuntimeError, match="Another Modal experiment lock is active"):
            with modal_app.experiment_mutex(lock_file, experiment_id="exp_b"):
                pass
    assert not lock_file.exists()


def test_cli_dry_run_and_checkpoint_sha256_and_fetch_dry_run():
    # 1. Local CLI dry-run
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

    # 2. Checkpoint SHA-256 verification dry-run
    res_stage = subprocess.run(
        [sys.executable, "-m", "scripts.modal.stage_checkpoints", "--experiment", "s3_cuda_regression", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Staging 3 file(s)" in res_stage.stdout
    assert "Dry-run complete" in res_stage.stdout

    # 3. Artifact fetch dry-run
    res_fetch = subprocess.run(
        [sys.executable, "-m", "scripts.modal.fetch_artifacts", "--experiment", "s3_cuda_regression", "--run-id", "dry_test", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "modal volume get hhsa-phase8-vol" in res_fetch.stdout
