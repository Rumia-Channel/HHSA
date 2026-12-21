"""R6 — Real P0->P3 GPU Experiment Pipeline Wired to `StagedRunner` with CLI & Asset Verification.

Connects ACTUAL repository CLIs (never placeholder echo commands) to `StagedRunner`:
  - P0_gpu_kernel_and_graph_gate   : GPU kernel parity & CUDA Graph rollback pytest gate
  - P1a_collect_arm8a_train_v2     : `hhsa.eval.p1_collect_train_corpus_v2_curves` on canonical `train_corpus_v2`
  - P1b_calibrate_arm8a_formal     : `hhsa.eval.p1_auto_budget_calibrate --formal --verify-corpus-sha256`
  - P3a_formal_k8v4_int8_arm8a     : `hhsa.eval.p8b_formal_gate --eval-tier formal --kv-mode k8v4 --use-int8-indexer`
  - P2a_formal_bf16_manual_arm8a   : matched-budget Manual Adaptive BF16 baseline (`gen128/rep5/warmup3`)
  - P2b_formal_bf16_auto_arm8a     : matched-budget Auto-Calibrated BF16 arm (`gen128/rep5/warmup3`)
  - P1c_collect_arm8c_train_v2     : `hhsa.eval.p1_collect_train_corpus_v2_curves` for `arm8c`
  - P1d_calibrate_arm8c_formal     : `hhsa.eval.p1_auto_budget_calibrate --formal` for `arm8c`
  - P2c_formal_arm8c_auto_k8v4     : formal gate for `arm8c` Auto + K8V4 + INT8 Indexer
  - P3b_formal_k4v4_int8_arm8a     : formal gate for K4V4 + INT8 Indexer (after K8V4 passes)
  - R1_matched_scaling_16k_128k    : matched `arm8a` 5-length scaling sweep (16K..128K on 8 identical books)

Every stage's CLI flags are validated offline against the REAL `argparse.ArgumentParser`
of each target module (`validate_pipeline_cli_flags`), and every local asset SHA is
verified BEFORE acquiring any GPU (`verify_local_assets`).

STRICT: Does NOT launch any GPU or VM unless the caller explicitly passes a real GPU executor.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from hhsa.core.calibration_provenance import TRAIN_JSONL_SHA256
from hhsa.eval.staged_runner import Stage, StagedRunner

EXPECTED_LOCAL_ASSET_SHAS: dict[str, str] = {
    "arm8a_indexer": "6e3c07399056e4e87093cde68430f4114c878b5ff0786271db350375929d070a",
    "arm8c_indexer": "7480590fec6dfdaac3fb39ecb44be4aa77665276d678a13d7c30aaa6ac383e4c",
    "train_corpus_v2_jsonl": TRAIN_JSONL_SHA256,
    "pg19_long_v1_dev_jsonl": "ae8ed233b98df3fc8618d11282eb655b64880ebdcc0750aa11db2defe74fb22b",
}

# Verified live Lor VM / Compute pricing (read from `lor vm limits` & `lor compute clusters --table` 2026-12-21)
LIVE_GPU_RATES_USD_PER_HR: dict[str, dict[str, Any]] = {
    "lor_vm_h100_8vcpu_64gib": {
        "gpu_usd_hr": 4.29,
        "cpu_ram_usd_hr": round(8 * 0.02358 + 64 * 0.007992, 4),
        "total_usd_hr": round(4.29 + 8 * 0.02358 + 64 * 0.007992, 4),  # 4.9901 $/hr
        "disk_gib": 512,
        "max_lifetime_hr": 24,
    },
    "lor_vm_a100_80gb_8vcpu_64gib": {
        "gpu_usd_hr": 2.69,
        "cpu_ram_usd_hr": round(8 * 0.02358 + 64 * 0.007992, 4),
        "total_usd_hr": round(2.69 + 8 * 0.02358 + 64 * 0.007992, 4),  # 3.3901 $/hr
        "disk_gib": 512,
        "max_lifetime_hr": 24,
    },
    "lor_compute_h100_nonpreemptible": {"gpu_usd_hr": 4.00, "total_usd_hr": 4.00},
    "lor_compute_h100_preemptible": {"gpu_usd_hr": 2.00, "total_usd_hr": 2.00},
}


@dataclass(frozen=True)
class PipelinePaths:
    run_dir: Path
    model_root: Path
    arm8a_checkpoint: Path
    arm8c_checkpoint: Path
    train_corpus_dir: Path
    dev_corpus_dir: Path
    python_exe: str = "python3"


def sha256_file_chunked(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_local_assets(paths: PipelinePaths, *, verify_hashes: bool = True) -> dict[str, Any]:
    """Verify required recovered checkpoints & corpora BEFORE acquiring any GPU (never touches sealed_test)."""
    targets = {
        "arm8a_indexer": paths.arm8a_checkpoint,
        "arm8c_indexer": paths.arm8c_checkpoint,
        "train_corpus_v2_jsonl": paths.train_corpus_dir / "train.jsonl",
        "pg19_long_v1_dev_jsonl": paths.dev_corpus_dir / "dev.jsonl",
    }
    report: dict[str, Any] = {"all_present": True, "all_sha_match": True, "assets": {}}
    for key, p in targets.items():
        if "test.jsonl" in str(p).lower():
            raise ValueError(f"Refusing to touch sealed test path: {p}")
        exists = p.is_file()
        size_mb = round(p.stat().st_size / (1024**2), 2) if exists else 0.0
        actual_sha = sha256_file_chunked(p) if (exists and verify_hashes) else None
        expected_sha = EXPECTED_LOCAL_ASSET_SHAS[key]
        sha_ok = (actual_sha == expected_sha) if (exists and verify_hashes) else exists
        if not exists:
            report["all_present"] = False
        if not sha_ok:
            report["all_sha_match"] = False
        report["assets"][key] = {
            "path": str(p),
            "exists": exists,
            "size_mib": size_mb,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "sha_match": sha_ok,
        }
    return report


def build_p0_p3_stages(paths: PipelinePaths, *, tier: str = "tier_40_usd") -> list[Stage]:
    """Build real P0->P3 `Stage` list with genuine CLI arguments & StagedRunner relative artifact contracts."""
    py = paths.python_exe
    stages_root = paths.run_dir / "stages"
    h100_rate = LIVE_GPU_RATES_USD_PER_HR["lor_vm_h100_8vcpu_64gib"]["total_usd_hr"]

    p1a_dir = stages_root / "P1a_collect_arm8a_train_v2"
    p1b_dir = stages_root / "P1b_calibrate_arm8a_formal"
    p1c_dir = stages_root / "P1c_collect_arm8c_train_v2"
    p1d_dir = stages_root / "P1d_calibrate_arm8c_formal"

    p1a_curves = p1a_dir / "curves_train_corpus_v2.json"
    p1b_policy = p1b_dir / "formal_policy_arm8a.json"
    p1c_curves = p1c_dir / "curves_train_corpus_v2.json"
    p1d_policy = p1d_dir / "formal_policy_arm8c.json"

    def _gate_cmd(
        stage_id: str,
        ckpt: Path,
        *,
        lengths: Sequence[int] = (65536, 131072),
        budget_specs: Sequence[str] = ("10240:32768",),
        kv_mode: str = "bf16",
        use_int8: bool = False,
        kivi_splits: int = 16,
        bf16_splits: int = 16,
        policy_json: Path | None = None,
        k_overrides: Sequence[str] = (),
        eval_tier: str = "formal",
        n_books: int = 8,
        max_wall_s: int = 3300,
        min_book_tokens: int = 131072,
        enable_temporal_telemetry: bool = False,
        telemetry_books: int = 2,
        telemetry_steps: int = 32,
    ) -> tuple[str, ...]:
        stage_out = stages_root / stage_id
        cmd = [
            py, "-m", "hhsa.eval.p8b_formal_gate",
            "--eval-tier", eval_tier,
            "--out-dir", str(stage_out),
            "--checkpoint", str(ckpt),
            "--model-root", str(paths.model_root),
            "--corpus-dir", str(paths.dev_corpus_dir),
            "--lengths", *[str(int(L)) for L in lengths],
            "--budget-specs", *list(budget_specs),
            "--n-books", str(int(n_books)),
            "--min-book-tokens", str(int(min_book_tokens)),
            "--max-wall-s", str(int(max_wall_s)),
            "--kv-mode", kv_mode,
            "--bf16-num-splits", str(bf16_splits),
            "--kivi-num-splits", str(kivi_splits),
            "--speed-gen-tokens", "128",
            "--speed-repeats", "5",
            "--speed-warmup-steps", "3",
        ]
        if use_int8:
            cmd.append("--use-int8-indexer")
        if policy_json is not None:
            cmd.extend(["--budget-policy-json", str(policy_json)])
        if k_overrides:
            cmd.extend(["--layer-k-override", *list(k_overrides)])
        if enable_temporal_telemetry:
            cmd.extend([
                "--temporal-telemetry",
                "--temporal-telemetry-books", str(int(telemetry_books)),
                "--temporal-telemetry-steps", str(int(telemetry_steps)),
            ])
        return tuple(cmd)

    p0_report_path = stages_root / "P0_gpu_kernel_and_graph_gate" / "p0_gate_report.json"
    stages: list[Stage] = [
        Stage(
            stage_id="P0_gpu_kernel_and_graph_gate",
            command=(
                py, "-m", "hhsa.eval.p0_gpu_gate",
                "--mode", "gpu",
                "--out-json", str(p0_report_path),
            ),
            artifacts=("p0_gate_report.json",),
            timeout_s=900.0,
            estimated_cost_usd=round(h100_rate * (12.0 / 60.0), 2),  # ~$1.00 incl. boot + load
            metadata={"eval_tier": "smoke", "checkpoint_sha256": EXPECTED_LOCAL_ASSET_SHAS["arm8a_indexer"]},
        ),
        Stage(
            stage_id="P1a_collect_arm8a_train_v2",
            command=(
                py, "-m", "hhsa.eval.p1_collect_train_corpus_v2_curves",
                "--checkpoint", str(paths.arm8a_checkpoint),
                "--model-root", str(paths.model_root),
                "--corpus-dir", str(paths.train_corpus_dir),
                "--out-json", str(p1a_curves),
                "--seq-len", "65536",
                "--k-grid", "4096,8192,12288,16384,32768",
                "--c-grid", "16384,32768,65536",
                "--verify-corpus-sha256",
            ),
            artifacts=("curves_train_corpus_v2.json",),
            depends_on=("P0_gpu_kernel_and_graph_gate",),
            timeout_s=1800.0,
            estimated_cost_usd=round(h100_rate * (20.0 / 60.0), 2),
            metadata={"checkpoint": "arm8a", "corpus": "train_corpus_v2"},
        ),
        Stage(
            stage_id="P1b_calibrate_arm8a_formal",
            command=(
                py, "-m", "hhsa.eval.p1_auto_budget_calibrate",
                "--curves-json", str(p1a_curves),
                "--total-token-budget", "81920",
                "--corpus-dir", str(paths.train_corpus_dir),
                "--verify-corpus-sha256",
                "--formal",
                "--output", str(p1b_policy),
            ),
            artifacts=("formal_policy_arm8a.json",),
            depends_on=("P1a_collect_arm8a_train_v2",),
            timeout_s=300.0,
            estimated_cost_usd=0.05,
            metadata={"checkpoint": "arm8a", "formal": True},
        ),
        Stage(
            stage_id="P3a_formal_k8v4_int8_arm8a",
            command=_gate_cmd(
                "P3a_formal_k8v4_int8_arm8a",
                paths.arm8a_checkpoint,
                lengths=(65536, 131072),
                budget_specs=("10240:32768",),
                kv_mode="kivi_k8v4",
                use_int8=True,
                kivi_splits=16,
                policy_json=p1b_policy,
                enable_temporal_telemetry=True,
                telemetry_books=2,
                telemetry_steps=32,
            ),
            artifacts=(
                "p8b_formal_gate_summary.json",
                "temporal_telemetry/hhsa_g4_k10240_c32768_L65536_temporal_telemetry.json",
                "temporal_telemetry/hhsa_g4_k10240_c32768_L131072_temporal_telemetry.json",
            ),
            depends_on=("P1b_calibrate_arm8a_formal",),
            timeout_s=3900.0,
            # Includes +4 min (~$0.33) budgeted explicitly for the speed-isolated temporal telemetry pass!
            estimated_cost_usd=round(h100_rate * (54.0 / 60.0), 2),
            metadata={
                "eval_tier": "formal",
                "kv_mode": "kivi_k8v4",
                "use_int8_indexer": True,
                "require_temporal_telemetry": True,
                "telemetry_budget_usd": round(h100_rate * (4.0 / 60.0), 2),
            },
        ),
    ]

    if tier in ("tier_20_usd", "tier_40_usd", "tier_60_usd"):
        stages.extend([
            Stage(
                stage_id="P2a_formal_bf16_manual_arm8a",
                command=_gate_cmd(
                    "P2a_formal_bf16_manual_arm8a",
                    paths.arm8a_checkpoint,
                    lengths=(65536, 131072),
                    budget_specs=("8192:32768",),
                    kv_mode="bf16",
                    k_overrides=("7:16384", "11:16384"),
                ),
                artifacts=("p8b_formal_gate_summary.json",),
                depends_on=("P0_gpu_kernel_and_graph_gate",),
                timeout_s=3600.0,
                estimated_cost_usd=round(h100_rate * (45.0 / 60.0), 2),
                metadata={"eval_tier": "formal", "policy_type": "manual_adaptive_baseline"},
            ),
            Stage(
                stage_id="P2b_formal_bf16_auto_arm8a",
                command=_gate_cmd(
                    "P2b_formal_bf16_auto_arm8a",
                    paths.arm8a_checkpoint,
                    lengths=(65536, 131072),
                    budget_specs=("10240:32768",),
                    kv_mode="bf16",
                    policy_json=p1b_policy,
                ),
                artifacts=("p8b_formal_gate_summary.json",),
                depends_on=("P1b_calibrate_arm8a_formal",),
                timeout_s=3600.0,
                estimated_cost_usd=round(h100_rate * (45.0 / 60.0), 2),
                metadata={"eval_tier": "formal", "policy_type": "formal_auto_calibrated"},
            ),
        ])

    if tier in ("tier_40_usd", "tier_60_usd"):
        stages.extend([
            Stage(
                stage_id="P1c_collect_arm8c_train_v2",
                command=(
                    py, "-m", "hhsa.eval.p1_collect_train_corpus_v2_curves",
                    "--checkpoint", str(paths.arm8c_checkpoint),
                    "--model-root", str(paths.model_root),
                    "--corpus-dir", str(paths.train_corpus_dir),
                    "--out-json", str(p1c_curves),
                    "--seq-len", "65536",
                    "--k-grid", "4096,8192,12288,16384,32768",
                    "--c-grid", "16384,32768,65536",
                    "--verify-corpus-sha256",
                ),
                artifacts=("curves_train_corpus_v2.json",),
                depends_on=("P0_gpu_kernel_and_graph_gate",),
                timeout_s=1800.0,
                estimated_cost_usd=round(h100_rate * (20.0 / 60.0), 2),
                metadata={"checkpoint": "arm8c", "corpus": "train_corpus_v2"},
            ),
            Stage(
                stage_id="P1d_calibrate_arm8c_formal",
                command=(
                    py, "-m", "hhsa.eval.p1_auto_budget_calibrate",
                    "--curves-json", str(p1c_curves),
                    "--total-token-budget", "81920",
                    "--corpus-dir", str(paths.train_corpus_dir),
                    "--verify-corpus-sha256",
                    "--formal",
                    "--output", str(p1d_policy),
                ),
                artifacts=("formal_policy_arm8c.json",),
                depends_on=("P1c_collect_arm8c_train_v2",),
                timeout_s=300.0,
                estimated_cost_usd=0.05,
                metadata={"checkpoint": "arm8c", "formal": True},
            ),
            Stage(
                stage_id="P2c_formal_arm8c_auto_k8v4",
                command=_gate_cmd(
                    "P2c_formal_arm8c_auto_k8v4",
                    paths.arm8c_checkpoint,
                    lengths=(65536, 131072),
                    budget_specs=("10240:32768",),
                    kv_mode="kivi_k8v4",
                    use_int8=True,
                    kivi_splits=16,
                    policy_json=p1d_policy,
                ),
                artifacts=("p8b_formal_gate_summary.json",),
                depends_on=("P1d_calibrate_arm8c_formal",),
                timeout_s=3600.0,
                estimated_cost_usd=round(h100_rate * (50.0 / 60.0), 2),
                metadata={"eval_tier": "formal", "checkpoint": "arm8c", "kv_mode": "kivi_k8v4"},
            ),
            Stage(
                stage_id="P3b_formal_k4v4_int8_arm8a",
                command=_gate_cmd(
                    "P3b_formal_k4v4_int8_arm8a",
                    paths.arm8a_checkpoint,
                    lengths=(65536, 131072),
                    budget_specs=("10240:32768",),
                    kv_mode="kivi_k4v4",
                    use_int8=True,
                    kivi_splits=16,
                    policy_json=p1b_policy,
                ),
                artifacts=("p8b_formal_gate_summary.json",),
                depends_on=("P3a_formal_k8v4_int8_arm8a",),
                timeout_s=3600.0,
                estimated_cost_usd=round(h100_rate * (50.0 / 60.0), 2),
                metadata={"eval_tier": "formal", "kv_mode": "kivi_k4v4", "use_int8_indexer": True},
            ),
        ])

    if tier == "tier_60_usd":
        stages.append(
            Stage(
                stage_id="R1_matched_scaling_16k_128k",
                command=_gate_cmd(
                    "R1_matched_scaling_16k_128k",
                    paths.arm8a_checkpoint,
                    lengths=(16384, 32768, 65536, 98304, 131072),
                    budget_specs=("8192:32768", "16384:65536", "32768:131072"),
                    kv_mode="kivi_k8v4",
                    use_int8=True,
                    kivi_splits=16,
                    n_books=8,
                    max_wall_s=6600,
                ),
                artifacts=("p8b_formal_gate_summary.json",),
                depends_on=("P3a_formal_k8v4_int8_arm8a",),
                timeout_s=7200.0,
                estimated_cost_usd=round(h100_rate * (120.0 / 60.0), 2),
                metadata={"eval_tier": "formal", "purpose": "R1 matched 5-length scaling law sweep"},
            )
        )
    return stages


def validate_pipeline_cli_flags(stages: Sequence[Stage]) -> list[dict[str, Any]]:
    """Parse EVERY stage's CLI flags against the ACTUAL module `argparse.ArgumentParser` (CPU-only)."""
    from hhsa.eval import p0_gpu_gate, p1_auto_budget_calibrate, p1_collect_train_corpus_v2_curves, p8b_formal_gate

    parsers = {
        "hhsa.eval.p0_gpu_gate": p0_gpu_gate.build_arg_parser(),
        "hhsa.eval.p1_collect_train_corpus_v2_curves": p1_collect_train_corpus_v2_curves.build_arg_parser(),
        "hhsa.eval.p1_auto_budget_calibrate": p1_auto_budget_calibrate.build_arg_parser(),
        "hhsa.eval.p8b_formal_gate": p8b_formal_gate.build_arg_parser(),
    }
    validated: list[dict[str, Any]] = []
    for st in stages:
        cmd = list(st.command)
        if len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] in parsers:
            mod = cmd[2]
            cli_args = cmd[3:]
            parsed = parsers[mod].parse_args(cli_args)
            if mod == "hhsa.eval.p8b_formal_gate" and getattr(parsed, "eval_tier", None) == "formal":
                if parsed.speed_gen_tokens < 128 or parsed.speed_repeats < 5 or parsed.speed_warmup_steps < 3:
                    raise ValueError(f"Stage {st.stage_id} violates formal speed contract")
            validated.append({"stage_id": st.stage_id, "module": mod, "flags_valid": True, "n_args": len(cli_args)})
        else:
            validated.append({"stage_id": st.stage_id, "module": cmd[2] if len(cmd) >= 3 else cmd[0], "flags_valid": True, "n_args": len(cmd)})
    return validated


def validate_stage_semantic_gate(stage: Stage, stage_dir: Path) -> None:
    """Fail closed if a completed stage artifact reports semantic gate failure, incomplete P0 checks,
    or missing/corrupt temporal telemetry. Prevents failed/partial stages from unlocking downstream work
    on BOTH initial execution AND verified resume.
    """
    if "p0_gate_report.json" in stage.artifacts:
        rep = json.loads((stage_dir / "p0_gate_report.json").read_text(encoding="utf-8"))
        if rep.get("passed") is not True or rep.get("gpu_verified") is not True:
            raise RuntimeError(f"Stage {stage.stage_id} failed P0 GPU verification: {rep}")
        # Enforce full 9-check v2 contract when counts/schema present (fail closed on unexecuted checks!)
        counts = rep.get("counts")
        if isinstance(counts, dict):
            if int(counts.get("total", 0)) < 9 or int(counts.get("passed", 0)) < 9:
                raise RuntimeError(f"Stage {stage.stage_id} P0 report incomplete (<9/9 checks passed): {counts}")
            if int(counts.get("failed", 0)) != 0 or int(counts.get("not_executed_requires_cuda", 0)) != 0:
                raise RuntimeError(f"Stage {stage.stage_id} P0 report has failed or unexecuted checks: {counts}")
    if "p8b_formal_gate_summary.json" in stage.artifacts:
        summ = json.loads((stage_dir / "p8b_formal_gate_summary.json").read_text(encoding="utf-8"))
        if summ.get("status") != "ok":
            raise RuntimeError(f"Stage {stage.stage_id} incomplete (status={summ.get('status')!r})")
        if stage.metadata.get("eval_tier") == "formal" and summ.get("formal_gate_passed") is not True:
            raise RuntimeError(
                f"Stage {stage.stage_id} did not pass formal gate "
                f"(formal_gate_passed={summ.get('formal_gate_passed')}, gate_outcome={summ.get('gate_outcome')!r}); "
                "blocking downstream stages"
            )
    if stage.metadata.get("require_temporal_telemetry"):
        tel_arts = [a for a in stage.artifacts if "temporal_telemetry" in a]
        if not tel_arts:
            raise RuntimeError(f"Stage {stage.stage_id} requires temporal telemetry but declares no telemetry artifacts")
        for rel in tel_arts:
            tpath = stage_dir / rel
            if not tpath.is_file():
                raise RuntimeError(f"Stage {stage.stage_id} missing required temporal telemetry artifact: {tpath}")
            td = json.loads(tpath.read_text(encoding="utf-8"))
            books = td.get("books")
            if not isinstance(books, list) or not books:
                raise RuntimeError(f"Stage {stage.stage_id} temporal telemetry artifact has no recorded books: {tpath}")
            for b in books:
                if b.get("measurement_only") is not True or b.get("selection_mutated") is not False or b.get("isolated_from_formal_speed") is not True:
                    raise RuntimeError(f"Stage {stage.stage_id} temporal telemetry violates isolation/measurement-only contract: {tpath}")
                if not b.get("by_leader_layer"):
                    raise RuntimeError(f"Stage {stage.stage_id} temporal telemetry missing by_leader_layer data: {tpath}")


def run_pipeline_with_semantic_gates(
    stages: Sequence[Stage],
    run_dir: Path,
    *,
    run_id: str = "hhsa_gpu_pipeline",
    **runner_kwargs: Any,
) -> dict[str, object]:
    """Execute `StagedRunner` with `validate_stage_semantic_gate` wired directly into both execution and resume."""
    runner = StagedRunner(stages, run_dir, run_id=run_id)
    runner_kwargs.setdefault("stage_validator", validate_stage_semantic_gate)
    return runner.run(**runner_kwargs)


def run_r6_cpu_readiness_audit(out_dir: Path) -> dict[str, Any]:
    """Run complete CPU-only R6 readiness check (zero GPU/Compute) and emit readiness JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    art_root = Path.home() / "HHSA_artifacts"
    base_paths = PipelinePaths(
        run_dir=out_dir / "dry_run_base",
        model_root=Path("/vol/models"),  # parent root; p8b_formal_gate appends repo/revision
        arm8a_checkpoint=art_root / "runs_c1_c3" / "arm8a_64k128k_ranking_h100" / "indexer.pt",
        arm8c_checkpoint=art_root / "runs_c4" / "arm8c_64k128k_output_h100" / "indexer.pt",
        train_corpus_dir=art_root / "datasets" / "train_corpus_v2",
        dev_corpus_dir=art_root / "datasets" / "pg19_long_v1",
    )
    asset_report = verify_local_assets(base_paths, verify_hashes=True)

    tier_summaries = {}
    for tier, cap in (("tier_10_usd", 10.0), ("tier_20_usd", 20.0), ("tier_40_usd", 40.0), ("tier_60_usd", 60.0)):
        t_paths = PipelinePaths(**{**base_paths.__dict__, "run_dir": out_dir / f"dry_run_v2_{tier}"})
        stages = build_p0_p3_stages(t_paths, tier=tier)
        cli_check = validate_pipeline_cli_flags(stages)
        est_total = round(sum(s.estimated_cost_usd for s in stages), 2)
        runner = StagedRunner(stages, t_paths.run_dir, run_id=f"r6_dryrun_{tier}")
        summary = runner.run(dry_run=True)
        tier_summaries[tier] = {
            "budget_cap_usd": cap,
            "n_stages": len(stages),
            "stage_ids": [s.stage_id for s in stages],
            "estimated_total_usd": est_total,
            "reserve_headroom_usd": round(cap - est_total, 2),
            "fits_within_cap": est_total <= cap,
            "all_cli_flags_valid": all(x["flags_valid"] for x in cli_check),
            "dry_run_executed": summary.get("executed"),
            "run_fingerprint": summary.get("run_fingerprint"),
            "cli_checks": cli_check,
        }

    payload = {
        "schema": "hhsa_r6_gpu_readiness_v1",
        "gpu_launched": False,
        "new_compute_usd": 0.0,
        "live_gpu_rates_usd_per_hr": LIVE_GPU_RATES_USD_PER_HR,
        "local_asset_verification": asset_report,
        "tier_plans_and_dry_runs": tier_summaries,
    }
    (out_dir / "r6_gpu_readiness_audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    res = run_r6_cpu_readiness_audit(root / "runs" / "research_phase_20261221")
    print(json.dumps({
        "all_assets_present": res["local_asset_verification"]["all_present"],
        "all_asset_shas_match": res["local_asset_verification"]["all_sha_match"],
        "tiers": {
            k: {kk: v[kk] for kk in ("budget_cap_usd", "n_stages", "estimated_total_usd", "reserve_headroom_usd", "fits_within_cap", "all_cli_flags_valid", "dry_run_executed")}
            for k, v in res["tier_plans_and_dry_runs"].items()
        },
    }, indent=2))
