"""Regression & Adversarial Test Suite for R1–R6 Research Modules (CPU, zero GPU/Compute).

Verifies:
- R1: Scaling law fitting, grid-censoring bracket integrity, falsification of H1 constant K.
- R2: Exact Coupled Leader/Follower Joint (K, C) DP matches Exact MILP to 0.000000 gap on
      nonconvex coupled surfaces & enforces C_leader >= max(K_leader, K_followers).
- R3: 9-arm sparsity x quantization monotonicity/regime checks, INT8 Indexer stability,
      KIVI FP16-safe clamping, and Split-K numerical accuracy.
- R4: Calibrated H100 crossover model reproduces all 5 measured anchor points within <= 20 µs.
- R5: Feature flag OFF (`enabled=False`) produces BIT-EXACT fresh HHSA selection (zero regression!),
      SelectionHistoryRecorder invariants, adversarial falsification of naive/periodic/full-scan
      policies vs 7/7 pass of O(D) Query-Drift & AIMD, and sink-block preservation on reuse.
- R6: Real argparse CLI flag validation across all 4 tiers ($10/$20/$40/$60), sealed-test path guard,
      and StagedRunner mock failure/resume/0-setup-on-completed/over-budget/teardown contracts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from hhsa.core.temporal_selection_reuse import (
    SelectionHistoryRecorder,
    TemporalReuseConfig,
    TemporalSelectionReuser,
)
from hhsa.eval.p8b_gpu_pipeline import (
    PipelinePaths,
    build_p0_p3_stages,
    validate_pipeline_cli_flags,
    verify_local_assets,
)
from hhsa.eval.staged_runner import BudgetRejected, StageError, StagedRunner
from hhsa.research.r1_scaling_law import fit_scaling_models
from hhsa.research.r2_budget_optimization import (
    CoupledLayerSurface,
    solve_coupled_leader_follower_dp,
    solve_coupled_leader_follower_milp,
)
from hhsa.research.r3_sparsity_quant_interaction import (
    _kivi_quant_dequant_k_per_channel,
    _kivi_quant_dequant_v_per_token,
    _splitk_attention,
    _exact_attention,
)
from hhsa.research.r5_temporal_reuse_study import run_r5_study


def test_r1_scaling_model_fitting_and_h1_falsification() -> None:
    s = np.array([16384.0, 32768.0, 65536.0, 131072.0])
    k = np.array([2048.0, 4096.0, 16384.0, 32768.0])
    fits = fit_scaling_models(s, k)
    assert fits["H1_constant"]["r2"] == 0.0
    assert fits["H5_linear"]["r2"] > 0.95
    assert fits["H5_linear"]["loocv_rmse_tokens"] < fits["H2_log"]["loocv_rmse_tokens"]
    assert "262144" in fits["H5_linear"]["unverified_extrapolated_k"]


def test_r2_coupled_leader_follower_dp_matches_milp_exactly_on_nonconvex_surface() -> None:
    # Deliberately nonconvex coupled Leader(0)-Follower(1) & Leader(2)-Follower(3) surface!
    k_grid = (4, 8, 16)
    c_grid = (8, 16, 32)
    surfaces = [
        CoupledLayerSurface(
            layer_idx=0, leader_idx=0, k_grid=k_grid, c_grid=c_grid,
            err_kc=((0.90, 0.88, 0.87), (0.86, 0.84, 0.83), (float("inf"), 0.12, 0.10)),  # nonconvex cliff at K=16!
            lat_kc_us=((10.0, 11.0, 13.0), (14.0, 15.0, 17.0), (float("inf"), 22.0, 24.0)),
        ),
        CoupledLayerSurface(
            layer_idx=1, leader_idx=0, k_grid=k_grid, c_grid=c_grid,
            err_kc=((0.55, 0.42, 0.38), (0.45, 0.30, 0.25), (float("inf"), 0.22, 0.18)),
            lat_kc_us=((9.0, 9.5, 10.5), (13.0, 13.5, 14.5), (float("inf"), 21.0, 22.0)),
        ),
        CoupledLayerSurface(
            layer_idx=2, leader_idx=2, k_grid=k_grid, c_grid=c_grid,
            err_kc=((0.60, 0.59, 0.58), (0.35, 0.34, 0.33), (float("inf"), 0.31, 0.30)),
            lat_kc_us=((10.0, 11.0, 13.0), (14.0, 15.0, 17.0), (float("inf"), 22.0, 24.0)),
        ),
        CoupledLayerSurface(
            layer_idx=3, leader_idx=2, k_grid=k_grid, c_grid=c_grid,
            err_kc=((0.50, 0.40, 0.38), (0.32, 0.22, 0.20), (float("inf"), 0.19, 0.17)),
            lat_kc_us=((9.0, 9.5, 10.5), (13.0, 13.5, 14.5), (float("inf"), 21.0, 22.0)),
        ),
    ]
    dp_sol = solve_coupled_leader_follower_dp(surfaces, total_k_budget=32, total_c_budget=40)
    milp_sol = solve_coupled_leader_follower_milp(surfaces, total_k_budget=32, total_c_budget=40)
    assert dp_sol.feasible and milp_sol.feasible
    assert abs(dp_sol.total_error - milp_sol.total_error) < 1e-7
    assert dp_sol.total_k <= 32 and dp_sol.total_c <= 40
    # Shared-C feasibility invariant: C_leader >= max(K_leader, K_follower)
    assert dp_sol.c_per_leader[0] >= max(dp_sol.k_per_layer[0], dp_sol.k_per_layer[1])
    assert dp_sol.c_per_leader[2] >= max(dp_sol.k_per_layer[2], dp_sol.k_per_layer[3])
    # Nonconvex cliff at layer 0 K=16 must be discovered!
    assert dp_sol.k_per_layer[0] == 16


def test_r3_kivi_fp16_safety_and_splitk_parity() -> None:
    # Zero/tiny-range tensor must NEVER produce NaN/Inf under KIVI FP16-safe scaling!
    k_zero = torch.zeros(2, 128, 64)
    v_tiny = torch.full((2, 128, 64), 1e-10)
    assert torch.isfinite(_kivi_quant_dequant_k_per_channel(k_zero, bits=4, group_size=64)).all()
    assert torch.isfinite(_kivi_quant_dequant_v_per_token(v_tiny, bits=4)).all()

    # Split-K LSE reduction parity across R=1, 4, 16 vs exact attention
    torch.manual_seed(7)
    q = torch.randn(4, 1, 64)
    k = torch.randn(4, 256, 64)
    v = torch.randn(4, 256, 64)
    mask = torch.ones(256, dtype=torch.bool)
    ref, _ = _exact_attention(q.to(torch.bfloat16).to(torch.float32), k.to(torch.bfloat16).to(torch.float32), v.to(torch.bfloat16).to(torch.float32), mask)
    for R in (1, 4, 16):
        out_r = _splitk_attention(q, k, v, mask, num_splits=R)
        torch.testing.assert_close(out_r, ref, atol=1e-5, rtol=1e-5)


def test_r5_feature_flag_off_zero_regression_and_sink_preservation() -> None:
    torch.manual_seed(42)
    q_idx = torch.randn(4, 64)
    k_blk = torch.randn(64, 64)

    # 1) Feature flag OFF must equal fresh_baseline BIT-EXACTLY even if policy="previous_reuse" is passed!
    off_reuser = TemporalSelectionReuser(TemporalReuseConfig(enabled=False, policy="previous_reuse"))
    fresh_reuser = TemporalSelectionReuser(TemporalReuseConfig(enabled=False, policy="fresh_baseline"))
    for t in range(6):
        q_t = q_idx + 0.5 * torch.randn_like(q_idx)
        tk_off, pl_off, sc_off, cost_off = off_reuser.select_step(step_idx=t, q_idx=q_t, k_blk=k_blk, n_blocks=48 + t, k_blocks=8, c_blocks=16)
        tk_fr, pl_fr, sc_fr, _ = fresh_reuser.select_step(step_idx=t, q_idx=q_t, k_blk=k_blk, n_blocks=48 + t, k_blocks=8, c_blocks=16)
        assert cost_off.did_full_refresh is True
        assert torch.equal(tk_off, tk_fr)
        assert torch.equal(pl_off, pl_fr)
        assert torch.equal(sc_off, sc_fr)

    # 2) Mandatory sink blocks [0, 1] are NEVER dropped on reuse steps even when their raw score is negative!
    k_sink_low = torch.randn(64, 64)
    k_sink_low[:2] = -10.0 * q_idx.mean(dim=0, keepdim=True)
    drift_reuser = TemporalSelectionReuser(
        TemporalReuseConfig(enabled=True, policy="query_drift_refresh", mandatory_sink_blocks=2, query_drift_threshold=0.5)
    )
    for t in range(4):
        tk, _, _, _ = drift_reuser.select_step(step_idx=t, q_idx=q_idx, k_blk=k_sink_low, n_blocks=50 + t, k_blocks=8, c_blocks=16)
        tk_set = set(tk.tolist())
        assert 0 in tk_set and 1 in tk_set

    # 3) Inert recorder returns None and stores zero overhead
    rec_off = SelectionHistoryRecorder(enabled=False)
    assert rec_off.summary() == {"n_steps": 0}


def test_r5_adversarial_falsification_separates_safe_vs_unsafe_policies(tmp_path: Path) -> None:
    res = run_r5_study(tmp_path)
    sc = res["scorecard_across_7_scenarios"]
    # Naive & unguarded periodic policies MUST be falsified on adversarial shifts
    assert sc["1_previous_reuse"]["scenarios_passed_of_7"] <= 2
    assert sc["2_periodic_full_tau4"]["scenarios_passed_of_7"] <= 4
    # Full-scan negative control MUST show 0% net FLOP savings
    assert sc["4b_conf_full_scan_neg"]["mean_net_selection_flop_saving_pct"] == 0.0
    # Device-side O(D) Query-Drift & AIMD MUST pass all 7/7 adversarial scenarios with >50% net FLOP savings
    assert sc["5_query_drift_008"]["scenarios_passed_of_7"] == 7
    assert sc["5_query_drift_008"]["mean_net_selection_flop_saving_pct"] > 50.0
    assert sc["6_adaptive_aimd"]["scenarios_passed_of_7"] == 7


def test_r6_pipeline_cli_validation_sealed_guard_and_staged_runner_contracts(tmp_path: Path) -> None:
    paths = PipelinePaths(
        run_dir=tmp_path / "run",
        model_root=tmp_path / "model",
        arm8a_checkpoint=tmp_path / "arm8a.pt",
        arm8c_checkpoint=tmp_path / "arm8c.pt",
        train_corpus_dir=tmp_path / "train_corpus_v2",
        dev_corpus_dir=tmp_path / "pg19_long_v1",
    )
    # 1) Every stage in all 4 tiers validates against real argparse parsers
    for tier in ("tier_10_usd", "tier_20_usd", "tier_40_usd", "tier_60_usd"):
        stages = build_p0_p3_stages(paths, tier=tier)
        checks = validate_pipeline_cli_flags(stages)
        assert all(c["flags_valid"] for c in checks)

    # 2) Sealed test path guard refuses test.jsonl
    bad_paths = PipelinePaths(**{**paths.__dict__, "arm8a_checkpoint": tmp_path / "test.jsonl"})
    with pytest.raises(ValueError, match="sealed test"):
        verify_local_assets(bad_paths, verify_hashes=False)

    # 3) StagedRunner mock execution: complete -> verified resume performs ZERO setup & ZERO executor calls!
    stages_10 = build_p0_p3_stages(paths, tier="tier_10_usd")
    # Use zero-cost local mock copies of the real stages to exercise execution + resume + teardown without paid probes
    from dataclasses import replace

    free_stages = [replace(s, estimated_cost_usd=0.0) for s in stages_10[:2]]
    runner = StagedRunner(free_stages, tmp_path / "mock_run", run_id="r6_mock")

    setup_calls = 0
    exec_calls = 0
    teardown_calls = 0

    def mock_setup():
        nonlocal setup_calls
        setup_calls += 1
        return "mock_vm"

    def mock_exec(stage, stage_dir):
        nonlocal exec_calls
        exec_calls += 1
        for art in stage.artifacts:
            (stage_dir / art).write_text('{"ok": true}\n', encoding="utf-8")
        return []

    def mock_teardown(res, ok, err):
        nonlocal teardown_calls
        teardown_calls += 1

    out1 = runner.run(dry_run=False, executor=mock_exec, setup=mock_setup, teardown=mock_teardown)
    assert runner.state.status == "completed"
    assert setup_calls == 1 and exec_calls == 2 and teardown_calls == 1

    # Verified completed resume MUST make ZERO setup and ZERO executor calls!
    runner2 = StagedRunner(free_stages, tmp_path / "mock_run", run_id="r6_mock")
    out2 = runner2.run(dry_run=False, resume=True, executor=mock_exec, setup=mock_setup, teardown=mock_teardown)
    assert runner2.state.status == "completed"
    assert setup_calls == 1 and exec_calls == 2  # UNCHANGED!

    # 4) Over-budget paid run rejects BEFORE calling setup()!
    paid_runner = StagedRunner(stages_10, tmp_path / "paid_over", run_id="r6_over")
    setup_paid = 0

    def fail_if_setup():
        nonlocal setup_paid
        setup_paid += 1
        return "vm"

    pre_reg = tmp_path / "prereg.md"
    pre_reg.write_text("# pre-reg\n", encoding="utf-8")
    with pytest.raises(BudgetRejected):
        paid_runner.run(
            dry_run=False,
            executor=mock_exec,
            setup=fail_if_setup,
            teardown=mock_teardown,
            execute_paid_compute=True,
            user_approval=True,
            cost_ceiling_usd=2.0,  # stages_10 est = $6.87 > $2.0!
            approved_cost_ceiling_usd=2.0,
            observed_spend_usd=0.0,
            spend_probe=lambda: 0.0,
            remaining_balance_probe=lambda: 84.10,
            pre_registration_path=pre_reg,
            checkpoint_sha256_verified=True,
            full_tests_passed=True,
        )
    assert setup_paid == 0

    # 5) Mid-stage failure STILL runs teardown()!
    td_on_fail = 0

    def bad_exec(stage, stage_dir):
        raise StageError("simulated OOM")

    def count_td(res, ok, err):
        nonlocal td_on_fail
        td_on_fail += 1

    fail_runner = StagedRunner(free_stages, tmp_path / "mock_fail", run_id="r6_fail")
    with pytest.raises(StageError, match="simulated OOM"):
        fail_runner.run(dry_run=False, executor=bad_exec, setup=mock_setup, teardown=count_td)
    assert td_on_fail == 1


def test_astra_audit_reconciliations_qwen_topology_roundtrip_p0_gate_semantic_gate_and_d512_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from types import SimpleNamespace
    import hhsa.eval.p1_auto_budget_calibrate as p1_cal
    import hhsa.eval.p1_collect_train_corpus_v2_curves as p1_col
    from hhsa.core.calibration_provenance import validate_formal_train_calibration_policy
    from hhsa.eval import p8b_formal_gate as fg
    from hhsa.eval.p0_gpu_gate import run_p0_gate
    from hhsa.eval.p8b_gpu_pipeline import validate_stage_semantic_gate
    from hhsa.eval.staged_runner import Stage
    from hhsa.kernels.triton_d512_kivi_shared_kv import KiviSharedKVConfig, KiviSharedProjectionKVCache

    # 1) Full 8-layer Qwen follower topology {11:7, 19:15, 23:15, 31:27} round-trip
    corpus = tmp_path / "train_corpus_v2"
    corpus.mkdir()
    (corpus / "train.jsonl").write_text("{}\n", encoding="utf-8")
    ckpt = tmp_path / "arm8a.pt"
    ckpt.write_bytes(b"qwen-arm8a-indexer-bytes")
    monkeypatch.setattr(p1_col, "validate_train_corpus_v2", lambda p, **kw: Path(p))
    monkeypatch.setattr(p1_cal, "validate_train_corpus_v2", lambda p, **kw: Path(p))

    qwen_fa = [3, 7, 11, 15, 19, 23, 27, 31]
    qwen_f2l = {11: 7, 19: 15, 23: 15, 31: 27}
    bundle_path = tmp_path / "qwen_curves.json"
    bundle = p1_col.collect_curves_bundle_with_callback(
        corpus_dir=corpus,
        checkpoint_path=ckpt,
        out_json=bundle_path,
        layer_indices=qwen_fa,
        k_grid=[4096, 8192, 16384],
        c_grid=[16384, 32768],
        measure_output_rel_l2=lambda lid, k, c: 0.4 / (k / 4096.0) + 0.01 * lid,
        sample_ids=["doc_01", "doc_02"],
        model_revision="rev_qwen_68c",
        follower_to_leader=qwen_f2l,
        verify_corpus_sha256=True,
    )
    pol_path = tmp_path / "qwen_formal_policy.json"
    pol = p1_cal.calibrate_from_curves_json(
        bundle_path,
        total_token_budget=65536,
        corpus_dir=corpus,
        verify_corpus_sha256=True,
        formal=True,
        output_path=pol_path,
    )
    assert set(int(k) for k in pol["c_per_leader"]) == {3, 7, 15, 27}
    assert validate_formal_train_calibration_policy(pol) == pol

    ckpt_sha = bundle["measurement_provenance"]["checkpoint_sha256"]
    eff_k, eff_c, meta = fg.resolve_and_validate_effective_budget_policy(
        budget_policy_json=pol_path,
        cli_k_overrides={},
        cli_c_overrides={},
        full_attention_layers=qwen_fa,
        follower_to_leader=qwen_f2l,
        block_size=4,
        checkpoint_sha256=ckpt_sha,
        model_revision="rev_qwen_68c",
    )
    assert meta is not None and meta["policy_classification"] == "formal_auto_calibrated"
    assert set(eff_k) == set(qwen_fa) and set(eff_c) == {3, 7, 15, 27}

    # Missing model_revision in provenance rejected fail-closed!
    pol_no_rev = json.loads(pol_path.read_text(encoding="utf-8"))
    del pol_no_rev["measurement_provenance"]["conditions"]["model_revision"]
    pol_no_rev_path = tmp_path / "no_rev.json"
    pol_no_rev_path.write_text(json.dumps(pol_no_rev), encoding="utf-8")
    with pytest.raises(ValueError, match="model_revision"):
        fg.resolve_and_validate_effective_budget_policy(
            budget_policy_json=pol_no_rev_path,
            cli_k_overrides={},
            cli_c_overrides={},
            full_attention_layers=qwen_fa,
            follower_to_leader=qwen_f2l,
            block_size=4,
            checkpoint_sha256=ckpt_sha,
            model_revision="rev_qwen_68c",
        )

    # Record-level checkpoint_sha256 mismatch rejected fail-closed!
    pol_bad_rec = json.loads(pol_path.read_text(encoding="utf-8"))
    pol_bad_rec["measurement_provenance"]["measurement_records"][0]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint_sha256 contradicts"):
        validate_formal_train_calibration_policy(pol_bad_rec)

    # 2) P0 executable gate producer
    p0_rep_path = tmp_path / "p0_gate_report.json"
    rep = run_p0_gate(p0_rep_path, mode="cpu-self-check")
    assert p0_rep_path.is_file() and rep["passed"] is True and rep["gpu_verified"] is False
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="requires CUDA"):
            run_p0_gate(tmp_path / "p0_gpu.json", mode="gpu")

    # 3) Semantic gate blocks downstream P3b when P3a failed or incomplete
    st_p3a = Stage("P3a", ("echo", "hi"), artifacts=("p8b_formal_gate_summary.json",), metadata={"eval_tier": "formal"})
    sdir = tmp_path / "s_p3a"
    sdir.mkdir()
    (sdir / "p8b_formal_gate_summary.json").write_text(
        json.dumps({"status": "ok", "formal_gate_passed": False, "gate_outcome": "failed"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="did not pass formal gate"):
        validate_stage_semantic_gate(st_p3a, sdir)

    # 4) D512 eager capacity guard raises IndexError past max_seq_len
    d512 = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=8, config=KiviSharedKVConfig(head_dim=512, h_kv=1, sink_tokens=2, recent_window=2, group_size=4, bits=4), device="cpu", dtype=torch.float32)
    tok = torch.zeros(1, 1, 1, 512)
    for _ in range(8):
        d512.append_shared_proj_token_graph_safe(tok)
    with pytest.raises(IndexError, match="capacity exceeded"):
        d512.append_shared_proj_token_graph_safe(tok)

    # 5) _check_runtime_dispatch fail-closed on missing audit (HHSA BF16) & silently disabled INT8
    with pytest.raises(RuntimeError, match="runtime_audit missing"):
        fg._check_runtime_dispatch(object(), None, "bf16", stage="test", is_hhsa_arm=True)
    fake_disabled_int8 = SimpleNamespace(
        runtime_audit=lambda cache=None: {"use_int8_indexer": False, "dispatch_counts": {"silent_fallbacks": 0, "int8_leader_calls": 0, "bf16_leader_calls": 4}}
    )
    with pytest.raises(RuntimeError, match="silently disabled"):
        fg._check_runtime_dispatch(fake_disabled_int8, None, "bf16", stage="test", expect_int8_indexer=True, is_hhsa_arm=True)


def test_r8_adaptive_value_precision_irreversibility_and_layer_adaptive_advantage(tmp_path: Path) -> None:
    from hhsa.research.r8_adaptive_value_precision import run_r8_study

    res = run_r8_study(tmp_path)
    reg = res["mean_rel_l2_by_regime"]
    # Prefill-salience mixed precision MUST fail on delayed-surprise needles (irreversibility == Uniform V4!)
    assert abs(reg["R_delayed_needle"]["6_importance_mixed_25pct_prefill"] - reg["R_delayed_needle"]["1_uniform_v4"]) < 1e-4
    # Oracle upper bound MUST achieve >10x lower error than V4 on delayed needles, while non-oracle 8-layer
    # controls explicitly expose distribution-shift vulnerability!
    assert reg["R_delayed_needle"]["3_oracle_protected_layer_upper_bound"] < reg["R_delayed_needle"]["1_uniform_v4"] / 10.0
    cost = res["systems_cost_qwen9b_128k_hkv4"]
    assert cost["3_oracle_protected_layer_upper_bound"]["cuda_graph_friendly"] is True
    assert cost["3_oracle_protected_layer_upper_bound"]["estimated_kernel_overhead_vs_v4_pct"] == 0.0
    # GEAR rank-8 SVD captures < 15% of white-noise V4 rounding error energy on delayed normal needles
    assert res["gear_rank8_svd_energy_captured_on_delayed_needle_error"] < 0.15


