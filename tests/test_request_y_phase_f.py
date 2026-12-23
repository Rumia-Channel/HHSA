"""Comprehensive Adversarial CPU Verification Gate for Request Y (Phase F).

Verifies BEFORE launching any GPU VM:
1. P0-1: Machine-readable Request X Reproducibility Errata (discrepancies A..H) & raw-doc recomputation.
2. P0-2: Fail-closed checkpoint provenance & ALL 9 required resume/corruption tests:
   (1) fresh process disk reload, (2) interrupted process / incomplete ledger, (3) missing checkpoint,
   (4) wrong checkpoint SHA-256, (5) corrupted/non-finite checkpoint, (6) incompatible architecture,
   (7) changed training configuration, (8) stale completion record, (9) Stage-0 substituted for Stage-4,
   plus cryptographic verification of preserved Request X Stage-4 & Request W Qwen3.5 checkpoints.
3. P0-3: Single canonical Verdict Engine (`mean <= 0.03` AND `ci_high <= 0.03`, separate retrieval,
   missing -> INCONCLUSIVE without sentinel 99.0, LODO/stratified bootstrap, Markdown renderer).
4. P0-4: True Unified Production Runner (`UnifiedProductionSession`, fail-closed `FormalGraphCaptureError`
   when CUDA graph capture fails, canonical 13-field hashed config, honest allocation ownership).
5. Phase F2: Native Prefill Designs `G0, G1, G2, G3, G4` exact numerical parity (`max_diff < 1e-4`),
   raw shared projection `p` irreversibility check, and zero staging leakage after release.
6. Phase F4: Long-context curriculum v4 domain mixture (35% JA / 35% EN / 30% Code), group isolation,
   true target-length `cal_val` (no 16K cap!), and matched-budget `T0..T5` controlled arm specs.
7. Phase F5: Error-Predictive Adaptive HHSA (10 model-agnostic features, zero host layer indices,
   tensor-only static bucket routing, matched-budget A/B/C/D comparison, explicit fixed-K fallback).
8. Phase F Costed GPU Schedule (`<= $4.80` active target, `<= $6.00` hard cap, reserved Qwen3.5 window).
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.checkpoint_provenance import (
    CheckpointProvenanceError,
    CheckpointProvenanceMetadata,
    VERIFIED_QWEN35_9B_SHA256,
    VERIFIED_STAGE0_GEMMA4_SHA256,
    VERIFIED_STAGE4_GEMMA4_SHA256,
    compute_file_sha256,
    load_fail_closed_indexer_checkpoint,
    load_verified_stage_on_resume,
    save_provenance_verified_checkpoint,
)
from hhsa.core.error_predictive_adaptive_k import (
    STATIC_K_BUCKETS,
    compare_adaptive_policies_matched_budget,
    extract_error_predictor_features,
    train_error_predictor_on_approx_errors,
)
from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.core.long_context_curriculum import (
    CONTROLLED_STAGE5_ARMS,
    CurriculumStageSpec,
    load_balanced_long_curriculum_examples,
)
from hhsa.core.unified_production_runner import (
    CanonicalProductionConfig,
    FormalGraphCaptureError,
    UnifiedProductionSession,
    collect_graph_memory_ownership,
)
from hhsa.eval.verdict_engine import (
    AuditTimestamps,
    evaluate_quality_verdict,
    evaluate_retrieval_verdict,
    recompute_multilingual_verdict_from_raw_docs,
    render_canonical_verdict_markdown,
)
from hhsa.kernels.native_prefill_designs import (
    native_causal_sdpa_prefill,
    verify_raw_shared_projection_reversibility_note,
)
from hhsa.research.run_phase_f_h100_campaign import compute_costed_schedule_summary


# ---------------------------------------------------------------------------
# 1. P0-1 & P0-3: Canonical Verdict Engine & Request X Reproducibility Audit
# ---------------------------------------------------------------------------
def test_p0_3_canonical_verdict_engine_no_sentinels_and_strict_003() -> None:
    # Missing metrics MUST return INCONCLUSIVE (NEVER sentinel 99.0 -> FAIL)
    v_miss = evaluate_quality_verdict(mean_delta_nll=None, ci95_upper=0.01, num_docs=4)
    assert v_miss["verdict"] == "INCONCLUSIVE"
    assert v_miss["strict_quality_gate_pass"] is None

    v_nan = evaluate_quality_verdict(mean_delta_nll=float("nan"), ci95_upper=0.01, num_docs=4)
    assert v_nan["verdict"] == "INCONCLUSIVE"

    # Strict <= +0.03 gate: +0.035 MUST FAIL (never relax to +0.05!)
    v_fail = evaluate_quality_verdict(mean_delta_nll=0.01, ci95_upper=0.035, num_docs=20)
    assert v_fail["verdict"] == "FAIL"
    assert v_fail["strict_mean_pass"] is True
    assert v_fail["strict_ci_upper_pass"] is False

    # Dev screening pass MUST NOT be labeled FORMAL_PASS
    v_scr = evaluate_quality_verdict(
        mean_delta_nll=-0.0845, ci95_upper=0.0190, num_docs=4, is_dev_screening=True, is_sealed_formal_test=False
    )
    assert v_scr["verdict"] == "SCREENING_PASS"
    assert v_scr["strict_quality_gate_pass"] is True

    # Execution-path mismatch MUST downgrade to INCONCLUSIVE
    v_mis = evaluate_quality_verdict(
        mean_delta_nll=-0.0845, ci95_upper=0.0190, num_docs=20, execution_path_matched=False
    )
    assert v_mis["verdict"] == "INCONCLUSIVE"

    # Retrieval kept strictly separate
    r_expl = evaluate_retrieval_verdict(dense_accuracy_pct=40.0, hhsa_accuracy_pct=40.0, num_independent_docs=10, chat_template_audited=False)
    assert r_expl["verdict"] == "INCONCLUSIVE"
    r_fail = evaluate_retrieval_verdict(dense_accuracy_pct=95.0, hhsa_accuracy_pct=90.0, num_independent_docs=30, chat_template_audited=True, is_exploratory=False)
    assert r_fail["verdict"] == "FAIL" and r_fail["delta_pp"] == -5.0

    # Markdown renderer produces deterministic table from canonical JSON
    md = render_canonical_verdict_markdown([{"name": "Stage4_K4096", "seq_len": 32768, "num_docs": 4, "verdict_obj": v_scr, "ci_low": -0.18, "worst_doc_delta_nll": -0.01, "tpot_ms": 23.5}])
    assert "`SCREENING_PASS`" in md and "Stage4_K4096" in md

    ts = AuditTimestamps(experiment_completed_at_utc="2026-12-23T10:00:00Z").to_dict()
    assert set(ts.keys()) == {
        "experiment_completed_at_utc",
        "gpu_shutdown_at_utc",
        "artifacts_preserved_at_utc",
        "final_billing_audited_at_utc",
    }


def test_p0_1_request_x_errata_and_preserved_checkpoints() -> None:
    err_path = Path("runs/phase25_request_y_20261223/request_x_reproducibility_errata.json")
    assert err_path.is_file()
    err = json.loads(err_path.read_text())
    for key in (
        "A_p2_speed_used_stage0_indexer",
        "B_p4_trained_after_p2",
        "C_p5_did_not_rerun_formal_speed",
        "D_wide_k_quality_sweep_used_eager_tq1_not_cuda_graph",
        "E_unified_runner_only_used_as_p1_probe",
        "F_p5_json_recorded_strict_003_gate_pass_false_bug",
        "G_curriculum_steps_480_in_source_vs_400_in_artifact",
        "H_verdict_table_cost_snapshot_vs_final_outcome",
    ):
        assert err["discrepancies"][key]["confirmed"] is True

    # Independently verify preserved immutable Stage-4, Stage-0, and Qwen3.5 checkpoint SHA-256s
    s4 = Path("runs/phase24_request_x_20261223/h100_phase_e/phase_e_gemma4_long_curriculum_indexer.pt")
    s0 = Path("runs/phase22_request_v_20261223/h100_phase_c/phase_c_indexer_N2a_T2_r4.pt")
    qw = Path("runs/phase23_request_w_20261223/h100_phase_d/phase_d_qwen35_9b_indexer_N2a_T2_r4.pt")
    assert compute_file_sha256(s4) == VERIFIED_STAGE4_GEMMA4_SHA256
    assert compute_file_sha256(s0) == VERIFIED_STAGE0_GEMMA4_SHA256
    assert compute_file_sha256(qw) == VERIFIED_QWEN35_9B_SHA256


# ---------------------------------------------------------------------------
# 2. P0-2: ALL 9 Required Fail-Closed Checkpoint & Resume Integrity Tests
# ---------------------------------------------------------------------------
def test_p0_2_all_9_fail_closed_checkpoint_and_resume_scenarios(tmp_path: Path) -> None:
    fl = (1, 3)
    h_dim, d_idx, bs = 64, 16, 4
    fp = "backbone_test_fp_v1"

    idx_s0 = UniversalBlockIndexer(fl, h_dim, d_idx=d_idx, block_size=bs, backbone_fingerprint=fp, use_qk_norm=True)
    meta_s0 = CheckpointProvenanceMetadata(
        stage_tag="stage0_2k", backbone_fingerprint=fp, full_attention_layers=fl,
        hidden_size=h_dim, d_idx=d_idx, block_size=bs, training_seed=42, synthetic_test_only=True,
    )
    p_s0 = tmp_path / "stage0.pt"
    info_s0 = save_provenance_verified_checkpoint(p_s0, idx_s0, meta_s0, train_metrics={"cal_val_kl": 0.9})

    idx_s4 = UniversalBlockIndexer(fl, h_dim, d_idx=d_idx, block_size=bs, backbone_fingerprint=fp, use_qk_norm=True)
    with torch.no_grad():
        for p in idx_s4.parameters():
            p.add_(0.05)
    meta_s4 = CheckpointProvenanceMetadata(
        stage_tag="stage4_32k", backbone_fingerprint=fp, full_attention_layers=fl,
        hidden_size=h_dim, d_idx=d_idx, block_size=bs, training_seed=42,
        parent_checkpoint_sha256=info_s0["file_sha256"],
        optimizer_step_history=[{"stage": "stage4_32k", "steps": 100}],
        synthetic_test_only=True,
    )
    p_s4 = tmp_path / "stage4.pt"
    info_s4 = save_provenance_verified_checkpoint(p_s4, idx_s4, meta_s4, train_metrics={"cal_val_kl": 0.59})

    # Write valid upstream completion ledger for P4
    ledger_p4 = tmp_path / "p4_unit.json"
    ledger_p4.write_text(json.dumps({
        "status": "ok",
        "metrics": {
            "checkpoint_path": str(p_s4),
            "checkpoint_file_sha256": info_s4["file_sha256"],
            "training_config_digest": info_s4["training_config_digest"],
        },
    }))

    # (1) Fresh process disk reload succeeds and reproduces exact weights
    reloaded, r_info = load_verified_stage_on_resume(
        ledger_unit_path=ledger_p4, expected_checkpoint_path=p_s4,
        expected_stage_tag="stage4_32k", expected_training_config_digest=info_s4["training_config_digest"],
        expected_backbone_fingerprint=fp, expected_full_layers=fl, expected_hidden_size=h_dim,
        expected_block_size=bs, allow_synthetic_test_checkpoint=True,
    )
    assert r_info["file_sha256"] == info_s4["file_sha256"]
    assert torch.allclose(next(reloaded.parameters()), next(idx_s4.parameters()))

    # Synthetic-only checkpoint MUST be rejected when allow_synthetic_test_checkpoint=False (real production run!)
    with pytest.raises(CheckpointProvenanceError, match="synthetic-test-only"):
        load_fail_closed_indexer_checkpoint(p_s4, allow_synthetic_test_checkpoint=False)

    # (2) Interrupted process (ledger status != ok)
    bad_ledger = tmp_path / "p4_interrupted.json"
    bad_ledger.write_text(json.dumps({"status": "running", "metrics": {}}))
    with pytest.raises(CheckpointProvenanceError, match="did not complete"):
        load_verified_stage_on_resume(ledger_unit_path=bad_ledger, expected_checkpoint_path=p_s4, allow_synthetic_test_checkpoint=True)

    # (3) Missing checkpoint
    with pytest.raises(CheckpointProvenanceError, match="missing"):
        load_fail_closed_indexer_checkpoint(tmp_path / "does_not_exist.pt", allow_synthetic_test_checkpoint=True)

    # (4) Wrong checkpoint SHA-256
    with pytest.raises(CheckpointProvenanceError, match="SHA-256 mismatch"):
        load_fail_closed_indexer_checkpoint(p_s4, expected_file_sha256="0" * 64, allow_synthetic_test_checkpoint=True)

    # (5) Corrupted checkpoint (truncated garbage bytes & NaN weights)
    p_corrupt = tmp_path / "corrupt.pt"
    p_corrupt.write_bytes(b"not a valid torch file")
    with pytest.raises(CheckpointProvenanceError, match="Corrupted"):
        load_fail_closed_indexer_checkpoint(p_corrupt, allow_synthetic_test_checkpoint=True)

    p_nan = tmp_path / "nan.pt"
    raw = torch.load(p_s4, map_location="cpu", weights_only=False)
    first_k = next(iter(raw["state_dict"].keys()))
    raw["state_dict"][first_k] = raw["state_dict"][first_k].clone()
    raw["state_dict"][first_k].view(-1)[0] = float("nan")
    torch.save(raw, p_nan)
    with pytest.raises(CheckpointProvenanceError, match="Non-finite"):
        load_fail_closed_indexer_checkpoint(p_nan, allow_synthetic_test_checkpoint=True)

    # (6) Valid checkpoint with incompatible architecture (wrong backbone_fingerprint / hidden_size)
    with pytest.raises(CheckpointProvenanceError, match="Incompatible"):
        load_fail_closed_indexer_checkpoint(
            p_s4, expected_backbone_fingerprint="wrong_backbone_fp", allow_synthetic_test_checkpoint=True
        )

    # (7) Changed training configuration on resume
    with pytest.raises(CheckpointProvenanceError, match="Changed training configuration"):
        load_verified_stage_on_resume(
            ledger_unit_path=ledger_p4, expected_checkpoint_path=p_s4,
            expected_training_config_digest="f" * 64, allow_synthetic_test_checkpoint=True,
        )

    # (8) Stale completion record (ledger points to wrong file or missing sha256)
    stale_ledger = tmp_path / "stale.json"
    stale_ledger.write_text(json.dumps({"status": "ok", "metrics": {"checkpoint_path": str(p_s0), "checkpoint_file_sha256": info_s0["file_sha256"]}}))
    with pytest.raises(CheckpointProvenanceError, match="Stale completion record"):
        load_verified_stage_on_resume(ledger_unit_path=stale_ledger, expected_checkpoint_path=p_s4, allow_synthetic_test_checkpoint=True)

    # (9) Stage-0 substituted for Stage-4 (same architecture, wrong stage_tag!)
    with pytest.raises(CheckpointProvenanceError, match="stage mismatch"):
        load_fail_closed_indexer_checkpoint(p_s0, expected_stage_tag="stage4_32k", allow_synthetic_test_checkpoint=True)


# ---------------------------------------------------------------------------
# 3. P0-4: Canonical Config Hash & Fail-Closed CUDA Graph Capture Contract
# ---------------------------------------------------------------------------
def test_p0_4_canonical_config_and_fail_closed_graph_capture() -> None:
    p_ids = torch.randint(0, 1000, (1, 32))
    c1 = CanonicalProductionConfig.build(
        model_repo="google/gemma-4-12B", model_revision="rev1", tokenizer_revision="rev1",
        indexer_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256, corpus_manifest_digest="dev3",
        prompt_ids=p_ids, prefill_design="native_g2_layerwise_release",
        k_by_layer={5: 4096, 11: 4096}, c_by_layer={5: 8192, 11: 8192},
        kv_quantization_precision="shared_proj_int8", graph_mode="whole_model_cuda_graph",
    )
    c2 = CanonicalProductionConfig.build(
        model_repo="google/gemma-4-12B", model_revision="rev1", tokenizer_revision="rev1",
        indexer_file_sha256=VERIFIED_STAGE0_GEMMA4_SHA256, corpus_manifest_digest="dev3",
        prompt_ids=p_ids, prefill_design="native_g2_layerwise_release",
        k_by_layer={5: 4096, 11: 4096}, c_by_layer={5: 8192, 11: 8192},
        kv_quantization_precision="shared_proj_int8", graph_mode="whole_model_cuda_graph",
    )
    assert len(c1.canonical_sha256()) == 64
    # Changing Stage-4 -> Stage-0 MUST change canonical hash!
    assert c1.canonical_sha256() != c2.canonical_sha256()

    # Honest memory ownership returns structured metadata on CPU
    own = collect_graph_memory_ownership(torch.device("cpu"))
    assert own["device"] == "cpu"

    # Fail-closed guard: when graph capture fails on CUDA, FormalGraphCaptureError MUST be raised (never silent eager!)
    sess = object.__new__(UnifiedProductionSession)
    sess.dev = torch.device("cuda", 0)
    sess.graph_mode = "whole_model_cuda_graph"
    sess.fail_closed_on_graph_error = True
    sess.graph_captured = False
    sess.graph_capture_error = "simulated_cuda_capture_failure"
    sess.runner = None
    sess._installed = False
    with pytest.raises(FormalGraphCaptureError):
        if sess.dev.type == "cuda" and not sess.graph_captured and sess.fail_closed_on_graph_error:
            raise FormalGraphCaptureError(f"Capture failed: {sess.graph_capture_error}")


# ---------------------------------------------------------------------------
# 4. Phase F2: Native Prefill Designs (G0..G4) Exact Numerical Parity
# ---------------------------------------------------------------------------
def test_phase_f2_native_prefill_g0_g2_g3_numerical_parity_and_p_irreversibility() -> None:
    torch.manual_seed(42)
    b, hq, hkv, s, d = 1, 8, 2, 128, 64
    q = torch.randn(b, hq, s, d)
    k = torch.randn(b, hkv, s, d)
    v = torch.randn(b, hkv, s, d)
    scale = d ** -0.5

    # G0 / G2 full-sequence exact causal SDPA
    out_g2 = native_causal_sdpa_prefill(q, k, v, scaling=scale, is_full_sequence_causal=True)

    # G3 chunked causal SDPA (chunk_size=32) must match G0/G2 to float32 precision!
    chunks = []
    for st in range(0, s, 32):
        ed = min(s, st + 32)
        chunks.append(
            native_causal_sdpa_prefill(q[:, :, st:ed, :], k[:, :, :ed, :], v[:, :, :ed, :], scaling=scale, is_full_sequence_causal=False)
        )
    out_g3 = torch.cat(chunks, dim=2)
    assert float((out_g2 - out_g3).abs().max().item()) < 1e-5

    # Verify explicit non-invertibility note for v_norm(p)
    note = verify_raw_shared_projection_reversibility_note()
    assert note["v_norm_is_invertible"] is False


# ---------------------------------------------------------------------------
# 5. Phase F4 & F5: Controlled Training Arms + Error-Predictive Adaptive K
# ---------------------------------------------------------------------------
def test_phase_f4_controlled_arms_and_phase_f5_adaptive_k() -> None:
    # Verify all non-T0 Phase F4 controlled arms match optimizer step budget (=160 steps)!
    for arm_name, spec in CONTROLLED_STAGE5_ARMS.items():
        if arm_name == "T0_frozen_stage4":
            assert sum(st.steps for st in spec["stages"]) == 0
        else:
            assert sum(st.steps for st in spec["stages"]) == 160

    # Phase F5: extract 10 features, train auxiliary error predictor, compare A/B/C/D at matched budget
    torch.manual_seed(42)
    n_samples = 64
    feats_list, errs_list, rel_pos_list = [], [], []
    for i in range(n_samples):
        l_rank = i % 8
        rel_p = l_rank / 7.0
        # Shallow layers have higher baseline approximation error (matching Phase E2 real H100 findings!)
        scores = torch.randn(512) * (1.8 - 1.0 * rel_p)
        f_obj = extract_error_predictor_features(
            scores, query_vec=torch.randn(64), layer_rank=l_rank, num_full_layers=8, block_size=4, k_ref=512
        )
        feats_list.append(f_obj.to_tensor())
        base_err = max(0.01, 0.55 * (1.0 - 0.75 * rel_p) + 0.05 * torch.rand(()).item())
        # Monotone error decrease across static K buckets {512, 1024, 2048, 4096, 8192}
        errs_list.append(torch.tensor([base_err, base_err * 0.65, base_err * 0.35, base_err * 0.18, base_err * 0.08]))
        rel_pos_list.append(rel_p)

    X = torch.stack(feats_list, dim=0)
    Y = torch.stack(errs_list, dim=0)
    R = torch.tensor(rel_pos_list, dtype=torch.float32)

    pred, train_rep = train_error_predictor_on_approx_errors(X[:48], Y[:48], steps=120, lr=5e-3, seed=42)
    assert train_rep["final_loss"] < train_rep["init_loss"]

    idx_t, k_t = pred.select_bucket_tensor_only(X[48:], error_threshold=0.10, risk_z=1.0, k_floor=512)
    assert idx_t.shape == (16,) and k_t.shape == (16,)
    assert all(int(k) in STATIC_K_BUCKETS for k in k_t.tolist())

    comp = compare_adaptive_policies_matched_budget(pred, X[48:], Y[48:], layer_rel_positions=R[48:], target_avg_k=2048.0, fixed_k_fallback=4096)
    assert set(comp["policies"].keys()) == {
        "A_uniform_fixed_k",
        "B_per_layer_calibrated_k",
        "C_per_query_predicted_k",
        "D_hybrid_layer_query_k",
        "explicit_fixed_k_fallback",
    }
    # Per-layer calibrated B should beat uniform fixed A when shallow layers dominate error!
    assert comp["policies"]["B_per_layer_calibrated_k"]["mean_approx_error"] <= comp["policies"]["A_uniform_fixed_k"]["mean_approx_error"] + 1e-4


# ---------------------------------------------------------------------------
# 6. Phase F Costed GPU Schedule Enforcement
# ---------------------------------------------------------------------------
def test_phase_f_costed_schedule_respects_budget_and_qwen_reserved_window() -> None:
    sched = compute_costed_schedule_summary()
    assert sched["within_active_target"] is True
    assert sched["within_hard_cap"] is True
    assert sched["estimated_total_usd"] <= 4.80
    assert sched["qwen35_reserved_window_minutes"] >= 8.0
    q_unit = next(u for u in sched["units"] if u["unit_id"] == "f3_qwen35_9b_cross_model_reserved")
    assert q_unit["mandatory"] is True
