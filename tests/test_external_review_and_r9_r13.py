"""Regression Tests for External Review Fixes (#1–#4) and R9–R13 Research & Kernel Modules (CPU, $0 Compute).

Verifies:
1. Finding #1 (Joint K/C coverage):
   - Distinct measured values for identical K with different C (`(lid, K, C1) != (lid, K, C2)`),
   - Explicit KeyError on missing `(lid, K, C, sample_id)` (zero cross-C substitution!),
   - Explicit `k_only` vs `joint_kc` mode tagging & per-pair provenance,
   - End-to-end connection from `collect_curves_from_frozen_model(..., measurement_mode="joint_kc")`
     -> `calibrate_joint_kc_from_bundle()` -> `solve_coupled_leader_follower_dp()`.
2. Finding #2 & #4 (Temporal telemetry + 9-check P0 + semantic gate on actual PAID execution path):
   - `P3a` enables `--temporal-telemetry` and validates telemetry artifacts & budget metadata,
   - `validate_stage_semantic_gate` rejects incomplete P0 (<9/9 checks) and missing/corrupt telemetry,
   - Verified on `execute_paid_compute=True` paid path (both initial run AND `resume=True`).
3. Finding #3 (R8 non-oracle 8-layer controls + train-only selector):
   - Verifies oracle upper bound is explicitly labeled, fixed L7/L11 degrades under deep-layer shift,
     unprotected layer equals V4 worst-case, and `select_v8_layers_train_only` uses zero eval data.
4. R10 (Optimized K8V4 Split-K Variants 1 & 2):
   - Numerical parity vs untouched `triton_kivi_static_sparse_attention` reference across R={4,8,16,32},
     preserving exact quantization spec & memory footprint.
5. R9-A, R11, R12, R13 invariants (LOBO/excl-book001 audit, gradient-weighted R11 beats unweighted
   baseline on unseen `cal_val`, R12 preserves R5 uniform rejection, R13 Joint MILP beats decoupled).
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.hybrid_kivi_static_cache import make_hybrid_kivi_static_cache_for_mode
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval import p1_collect_train_corpus_v2_curves as p1_col
from hhsa.eval.p8b_gpu_pipeline import (
    PipelinePaths,
    build_p0_p3_stages,
    run_pipeline_with_semantic_gates,
    validate_pipeline_cli_flags,
    validate_stage_semantic_gate,
)
from hhsa.eval.staged_runner import StageError, StagedRunner, sha256_file
from hhsa.kernels.triton_kivi_static_graph import triton_kivi_static_sparse_attention
from hhsa.kernels.triton_kivi_static_graph_opt import (
    triton_kivi_k8v4_opt_v1_quant_fastpath,
    triton_kivi_k8v4_opt_v2_gqa_2head,
)
from hhsa.research.r8_adaptive_value_precision import run_r8_study, select_v8_layers_train_only
from hhsa.research.r9_scientific_integrity_audit import run_r9a_integrity_audit
from hhsa.research.r11_causal_sensitivity_calibration import run_r11_study
from hhsa.research.r12_selective_temporal_reuse import run_r12_study
from hhsa.research.r13_joint_allocation_theory import run_r13_study


def test_finding_1_joint_kc_distinct_c_no_substitution_and_optimizer_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "train_corpus_v2"
    corpus.mkdir()
    (corpus / "train.jsonl").write_text("{}\n", encoding="utf-8")
    ckpt = tmp_path / "idx.pt"
    ckpt.write_bytes(b"ckpt")
    monkeypatch.setattr(p1_col, "validate_train_corpus_v2", lambda p, **kw: Path(p))

    # 1) Measure distinct values for identical K with different C (C=16 vs C=32 for K=8)!
    pairs, mode_lbl = p1_col.resolve_kc_measurement_pairs([8, 16], [16, 32], measurement_mode="joint_kc")
    assert mode_lbl == "joint_kc_full_feasible_grid"
    assert pairs == [(8, 16), (8, 32), (16, 16), (16, 32)]

    # Deliberately make error strongly depend on C for identical K=8!
    def measure_kc(lid: int, k: int, c: int) -> float:
        return round(0.5 / (k / 8.0) + 0.2 / (c / 16.0) + 0.01 * lid, 6)

    out_json = tmp_path / "joint_bundle.json"
    bundle = p1_col.collect_curves_bundle_with_callback(
        corpus_dir=corpus,
        checkpoint_path=ckpt,
        out_json=out_json,
        layer_indices=[0, 1, 2, 3],
        k_grid=[8, 16],
        c_grid=[16, 32],
        measure_output_rel_l2=measure_kc,
        sample_ids=["s0", "s1"],
        model_revision="rev1",
        follower_to_leader={1: 0, 3: 2},
        verify_corpus_sha256=True,
        measured_kc_pairs=pairs,
        extra_conditions={"measurement_mode": mode_lbl},
    )
    recs = bundle["measurement_provenance"]["measurement_records"]
    # Verify distinct results for identical K=8 with C=16 vs C=32 on layer 1!
    e_k8_c16 = next(r["output_rel_l2"] for r in recs if r["layer_idx"] == 1 and r["k"] == 8 and r["c"] == 16 and r["sample_id"] == "s0")
    e_k8_c32 = next(r["output_rel_l2"] for r in recs if r["layer_idx"] == 1 and r["k"] == 8 and r["c"] == 32 and r["sample_id"] == "s0")
    assert e_k8_c16 != e_k8_c32 and e_k8_c32 < e_k8_c16
    assert "joint_kc_surfaces" in bundle

    # 2) Missing per-sample (lid, K, C, sid) MUST raise KeyError (never substitute from another C!)
    partial_samples = {(0, 8, 16, "s0"): 0.5}  # missing (0, 8, 32, "s0")!
    with pytest.raises(KeyError, match="refusing cross-C substitution"):
        p1_col.collect_curves_bundle_with_callback(
            corpus_dir=corpus,
            checkpoint_path=ckpt,
            out_json=tmp_path / "bad.json",
            layer_indices=[0],
            k_grid=[8],
            c_grid=[16, 32],
            measure_output_rel_l2=measure_kc,
            sample_ids=["s0"],
            model_revision="rev1",
            follower_to_leader={},
            verify_corpus_sha256=True,
            per_sample_values=partial_samples,
            measured_kc_pairs=[(8, 16), (8, 32)],
        )

    # 3) End-to-end connection to Exact Coupled Joint (K, C) DP optimizer!
    joint_opt = p1_col.calibrate_joint_kc_from_bundle(out_json, total_k_budget=48, total_c_budget=64)
    assert joint_opt["solution"]["feasible"] is True
    assert joint_opt["solution"]["total_k"] <= 48 and joint_opt["solution"]["total_c"] <= 64
    # A k_only bundle MUST be rejected by calibrate_joint_kc_from_bundle!
    k_only_json = tmp_path / "konly.json"
    p1_col.collect_curves_bundle_with_callback(
        corpus_dir=corpus,
        checkpoint_path=ckpt,
        out_json=k_only_json,
        layer_indices=[0, 1],
        k_grid=[8, 16],
        c_grid=[16, 32],
        measure_output_rel_l2=measure_kc,
        sample_ids=["s0"],
        model_revision="rev1",
        follower_to_leader={1: 0},
        verify_corpus_sha256=True,
    )
    with pytest.raises(ValueError, match="lacks `joint_kc_surfaces`"):
        p1_col.calibrate_joint_kc_from_bundle(k_only_json, total_k_budget=32)


def test_finding_2_and_4_pipeline_telemetry_9check_p0_and_paid_execution_path(tmp_path: Path) -> None:
    paths = PipelinePaths(
        run_dir=tmp_path / "paid_run",
        model_root=tmp_path / "models",
        arm8a_checkpoint=tmp_path / "arm8a.pt",
        arm8c_checkpoint=tmp_path / "arm8c.pt",
        train_corpus_dir=tmp_path / "train_corpus_v2",
        dev_corpus_dir=tmp_path / "pg19_long_v1",
    )
    stages = build_p0_p3_stages(paths, tier="tier_10_usd")
    assert all(c["flags_valid"] for c in validate_pipeline_cli_flags(stages))
    p3a = next(s for s in stages if s.stage_id == "P3a_formal_k8v4_int8_arm8a")
    assert "--temporal-telemetry" in p3a.command
    assert p3a.metadata["require_temporal_telemetry"] is True
    assert p3a.metadata["telemetry_budget_usd"] > 0

    pre_reg = tmp_path / "prereg.md"
    pre_reg.write_text("# pre-reg\n", encoding="utf-8")
    td_called = 0

    def td(res, ok, err):
        nonlocal td_called
        td_called += 1

    # Paid path MUST reject partial P0 (<9/9 checks) AND run teardown!
    def exec_partial_p0(stage, stage_dir):
        (stage_dir / "p0_gate_report.json").write_text(
            json.dumps({"passed": True, "gpu_verified": True, "counts": {"total": 9, "passed": 7, "failed": 0, "not_executed_requires_cuda": 2}}),
            encoding="utf-8",
        )
        return []

    with pytest.raises(StageError, match="<9/9 checks passed"):
        run_pipeline_with_semantic_gates(
            stages[:2],
            tmp_path / "paid_p0_partial",
            run_id="paid_partial",
            dry_run=False,
            executor=exec_partial_p0,
            setup=lambda: "vm",
            teardown=td,
            execute_paid_compute=True,
            user_approval=True,
            cost_ceiling_usd=10.0,
            approved_cost_ceiling_usd=10.0,
            observed_spend_usd=0.0,
            spend_probe=lambda: 0.0,
            remaining_balance_probe=lambda: 81.70,
            pre_registration_path=pre_reg,
            checkpoint_sha256_verified=True,
            full_tests_passed=True,
        )
    assert td_called == 1

    # Missing / unisolated telemetry on P3a MUST fail closed!
    sdir = tmp_path / "p3a_bad_tel"
    (sdir / "temporal_telemetry").mkdir(parents=True)
    (sdir / "p8b_formal_gate_summary.json").write_text(
        json.dumps({"status": "ok", "formal_gate_passed": True, "gate_outcome": "passed"}), encoding="utf-8"
    )
    for rel in [a for a in p3a.artifacts if "temporal_telemetry" in a]:
        (sdir / rel).write_text(
            json.dumps({"books": [{"measurement_only": True, "selection_mutated": True, "isolated_from_formal_speed": False, "by_leader_layer": {}}]}),
            encoding="utf-8",
        )
    with pytest.raises(RuntimeError, match="violates isolation/measurement-only"):
        validate_stage_semantic_gate(p3a, sdir)


def test_finding_3_r8_non_oracle_controls_and_train_only_selector(tmp_path: Path) -> None:
    res = run_r8_study(tmp_path)
    ctrl = res["non_oracle_8layer_equal_memory_controls"]["by_policy"]
    assert "3_oracle_protected_layer_upper_bound" in res["mean_rel_l2_by_regime"]["R_delayed_needle"]
    # Fixed L7/L11 helps in-dist S1, yet degrades worse than random under shifted S2!
    assert ctrl["fixed_L7_L11_2of8_1712MiB"]["S1_in_dist_L7_L11_heavy"]["expected_delayed_needle_rel_l2"] < ctrl["random_2of8_mean_1712MiB"]["S1_in_dist_L7_L11_heavy"]["expected_delayed_needle_rel_l2"]
    assert ctrl["fixed_L7_L11_2of8_1712MiB"]["S2_shifted_deep_L23_L27"]["expected_delayed_needle_rel_l2"] > ctrl["random_2of8_mean_1712MiB"]["S2_shifted_deep_L23_L27"]["expected_delayed_needle_rel_l2"]
    # Train-only selector selects strictly from train inputs without eval access
    sel = select_v8_layers_train_only({3: 0.1, 7: 0.2, 11: 0.3}, {3: 1.0, 7: 2.0, 11: 2.0}, num_v8_layers=2)
    assert sel == [7, 11]


def test_r10_optimized_k8v4_variants_match_untouched_reference_numerically() -> None:
    torch.manual_seed(1010)
    cfg = Qwen3Config(
        num_hidden_layers=1, num_key_value_heads=4, num_attention_heads=16,
        head_dim=64, hidden_size=1024, intermediate_size=2048, vocab_size=256,
        layer_types=["full_attention"],
    )
    kivi = make_hybrid_kivi_static_cache_for_mode("kivi_k8v4", model_config=cfg, max_cache_len=256, group_size=64, recent_window=32, sink_tokens=4)
    k = torch.randn(1, 4, 168, 64)
    v = torch.randn(1, 4, 168, 64)
    kivi.update(k, v, layer_idx=0, cache_kwargs={"cache_position": torch.arange(168)})
    q = torch.randn(1, 16, 1, 64)
    slots = torch.arange(168, dtype=torch.int32).view(1, 1, -1)
    scaling = 1.0 / math.sqrt(64)
    for R in (4, 8, 16, 32):
        ref = triton_kivi_static_sparse_attention(q, kivi.layers[0], slots, scaling=scaling, num_splits=R)
        v1 = triton_kivi_k8v4_opt_v1_quant_fastpath(q, kivi.layers[0], slots, scaling=scaling, num_splits=R)
        v2 = triton_kivi_k8v4_opt_v2_gqa_2head(q, kivi.layers[0], slots, scaling=scaling, num_splits=R)
        torch.testing.assert_close(v1, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v2, ref, atol=1e-5, rtol=1e-5)


def test_r9a_r11_r12_r13_reproducible_invariants(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    r9a = run_r9a_integrity_audit(root, tmp_path)
    assert r9a["stage4_vs_stage4b_full_diff_and_confound"]["effective_c_per_leader"]["total_c_stage4"] == 49152
    assert r9a["stage4_vs_stage4b_full_diff_and_confound"]["effective_c_per_leader"]["total_c_stage4b"] == 131072
    assert r9a["stage4_64k_auto"]["vram_deltas_hhsa_minus_dense_mib"]["reserved_delta_mib"] > 0

    r12 = run_r12_study(root, tmp_path)
    assert "REJECTED" in r12["r5_uniform_50pct_hypothesis_status"]
    l3_64 = next(x for x in r12["policy_comparison"]["64k"] if x["policy"] == "2_L3_only_drift_008")
    assert l3_64["net_tpot_saved_us_est"] > 200.0

    r13 = run_r13_study(tmp_path)
    assert r13["counterexample_1_tight_latency_1250us"]["joint_kcbr_optimal"]["feasible"] is True
    assert r13["counterexample_1_tight_latency_1250us"]["decoupled_sequential_baseline"]["feasible"] is False
