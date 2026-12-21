"""Pre-GPU unit, parity, and safety regression tests for R24–R31 (CPU-only verification before H100 launch)."""

from __future__ import annotations

import pytest
import torch

from hhsa.eval.p8b_formal_gate import build_arg_parser
from hhsa.eval.r25_kernel_profiler_bench import run_edge_case_suites
from hhsa.eval.r26_exact_topk_bench import run_ten_correctness_checks
from hhsa.kernels.triton_l3_temporal_reuse import L3TemporalReuseConfig, L3TemporalReuseState
from hhsa.research.r31_confirmatory_study_design import build_r31_confirmatory_protocol


def test_r25_cpu_edge_case_fallback_and_dispatcher() -> None:
    """Verify R25 edge-case harness runs cleanly on CPU with finite outputs and zero errors."""
    res = run_edge_case_suites(torch.device("cpu"))
    assert res["all_passed"] is True
    assert len(res["cases"]) == 5


def test_r26_all_exact_topk_modes_match_torch_topk_on_cpu() -> None:
    """Verify all R26 exact modes pass set-equality, tie-breaking, negative, duplicate, boundary, and leader/follower checks on CPU."""
    res = run_ten_correctness_checks(torch.device("cpu"))
    assert res["all_exact_passed"] is True
    assert res["checks"]["8_segregated_approx_recall_audit"]["is_exact"] is False


def test_r28_l3_temporal_reuse_forbids_other_layers_and_protects_recent_tokens() -> None:
    """R28 must strictly forbid L7/L15/L27 expansion, gate cosine drift, force periodic refresh, and patch recent tokens."""
    for forbidden in (7, 15, 27):
        with pytest.raises(ValueError, match="ONLY L3"):
            L3TemporalReuseConfig(enabled=True, target_layer=forbidden).validate()

    cfg = L3TemporalReuseConfig(enabled=True, target_layer=3, cosine_drift_threshold=0.08, max_reuse_interval=3, recent_window_blocks=2)
    st = L3TemporalReuseState(h_idx=4, d_idx=16, device=torch.device("cpu"), cfg=cfg)
    q0 = torch.randn(4, 16)
    # Step 0: must refresh (skip=0)
    assert int(st.evaluate_step_device(q0).item()) == 0
    # Steps 1, 2, 3 with identical q0: must reuse (skip=1)
    assert int(st.evaluate_step_device(q0).item()) == 1
    assert int(st.evaluate_step_device(q0).item()) == 1
    assert int(st.evaluate_step_device(q0).item()) == 1
    # Step 4 hits max_reuse_interval=3: MUST force periodic refresh (skip=0)!
    assert int(st.evaluate_step_device(q0).item()) == 0
    # Large drift orthogonal query: MUST force drift refresh (skip=0)!
    q_orth = -q0
    assert int(st.evaluate_step_device(q_orth).item()) == 0

    # Verify recent-token patching updates tail slots during reuse
    st.skip_flag.fill_(1)
    slots = torch.zeros((1, 1, 32), dtype=torch.int32)
    st.patch_recent_tokens_inplace(slots, torch.tensor([500]), block_size=4)
    assert slots.view(-1)[-8:].tolist() == list(range(493, 501))


def test_r24_r29_cli_feature_flags_preserve_frozen_defaults() -> None:
    """Default CLI flags must preserve exact b8834d1 frozen baselines."""
    parser = build_arg_parser()
    defaults = parser.parse_args(["--out-dir", "/tmp/default_check"])
    assert defaults.kivi_kernel_variant == "ref"
    assert defaults.topk_mode == "torch_topk"
    assert defaults.l3_temporal_reuse is False
    assert defaults.strict_explicit_budgets is False

    # Verify new R25/R26/R28 flags parse cleanly
    new_args = parser.parse_args([
        "--out-dir", "/tmp/new_check",
        "--kivi-kernel-variant", "r25_gqa4_d128",
        "--topk-mode", "exact_triton_radix_hist",
        "--l3-temporal-reuse",
        "--strict-explicit-budgets",
    ])
    assert new_args.kivi_kernel_variant == "r25_gqa4_d128"
    assert new_args.topk_mode == "exact_triton_radix_hist"
    assert new_args.l3_temporal_reuse is True


def test_r31_clustered_retrieval_dependence_proves_5x50_insufficient_and_50x5_sufficient() -> None:
    p = build_r31_confirmatory_protocol()
    assert p["sealed_test_status"].startswith("STRICTLY SEALED")
    c5 = p["clustered_retrieval_dependence_analysis"]["r22_naive_5docs_x_50trials"]["by_icc"]["rho_0.05"]
    c50 = p["clustered_retrieval_dependence_analysis"]["recommended_50docs_x_5trials"]["by_icc"]["rho_0.05"]
    assert c5["certifies_2pp_margin_at_0_errors"] is False
    assert c50["certifies_2pp_margin_at_0_errors"] is True
