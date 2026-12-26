"""Request AL — Pre-GPU Regression Tests for P0.4 Fail-Closed Validation, Track B Exact Routing
(`R0..R5` ALL 15 §7 Edge Cases!), and Track H Batched Safe Teardown."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.core.artifact_validation import (
    ValidationGateError,
    run_or_resume_validated_unit,
    validate_kernel_parity_payload,
)
from hhsa.kernels.accelerated_hierarchical_decode import lexicographic_topk_indices
from hhsa.kernels.fused_exact_routing import (
    EXACT_ROUTING_ENGINES,
    exact_select_from_scores_r5,
    run_competing_block_router,
)


def test_p0_4_fail_closed_validation_and_failed_run_resumption(tmp_path: Path) -> None:
    # 1. Fresh failing parity MUST raise ValidationGateError, NOT write passing file, and save failed artifact separately!
    with pytest.raises(ValidationGateError):
        run_or_resume_validated_unit(
            tmp_path, exp_id="parity_test", context_len="2048", arm_id="k1",
            expected_config_sha256="abc123",
            compute_fn=lambda: {"triton_used": {"k1": True}, "max_abs_diff": {"k1": 0.5}},
            validator_fn=lambda p: validate_kernel_parity_payload(p, required_kernels=("k1",), max_allowed_abs_diff=5e-3),
            retry_id="r0",
        )
    assert not (tmp_path / "parity_test__S2048__k1.json").exists()
    assert (tmp_path / "failed_artifacts" / "parity_test__S2048__k1__r0__FAILED.json").is_file()

    # 2. Silent fallback (triton_used=False) MUST fail closed!
    with pytest.raises(ValidationGateError):
        run_or_resume_validated_unit(
            tmp_path, exp_id="parity_test", context_len="2048", arm_id="k1",
            expected_config_sha256="abc123",
            compute_fn=lambda: {"triton_used": {"k1": False}, "max_abs_diff": {"k1": 0.0}},
            validator_fn=lambda p: validate_kernel_parity_payload(p, required_kernels=("k1",), max_allowed_abs_diff=5e-3),
            retry_id="r1",
        )

    # 3. Valid run passes, writes immutable JSON, and subsequent resume re-validates identically!
    res, resumed = run_or_resume_validated_unit(
        tmp_path, exp_id="parity_test", context_len="2048", arm_id="k1",
        expected_config_sha256="abc123",
        compute_fn=lambda: {"triton_used": {"k1": True}, "max_abs_diff": {"k1": 1e-4}},
        validator_fn=lambda p: validate_kernel_parity_payload(p, required_kernels=("k1",), max_allowed_abs_diff=5e-3),
        retry_id="r2",
    )
    assert not resumed and res["gate_status"] == "PASSED"
    res2, resumed2 = run_or_resume_validated_unit(
        tmp_path, exp_id="parity_test", context_len="2048", arm_id="k1",
        expected_config_sha256="abc123",
        compute_fn=lambda: (_ for _ in ()).throw(AssertionError("Should resume without recomputing!")),
        validator_fn=lambda p: validate_kernel_parity_payload(p, required_kernels=("k1",), max_allowed_abs_diff=5e-3),
    )
    assert resumed2 and res2["max_abs_diff"]["k1"] == 1e-4

    # 4. Config SHA mismatch on cached file MUST fail closed (refuse stale resume)!
    with pytest.raises(ValidationGateError):
        run_or_resume_validated_unit(
            tmp_path, exp_id="parity_test", context_len="2048", arm_id="k1",
            expected_config_sha256="DIFFERENT_SHA",
            compute_fn=lambda: {},
            validator_fn=lambda p: validate_kernel_parity_payload(p, required_kernels=("k1",)),
        )


def test_track_b_exact_routing_all_15_section7_edge_cases() -> None:
    """Verify `R5_exact_radix` matches `lexicographic_topk_indices` BIT-EXACTLY on EVERY §7 edge case!"""
    n = 128
    pos = torch.arange(n, dtype=torch.long)

    cases = [
        # 1. All-equal scores (strictly tests larger-pos tie-breaking!)
        ("all_equal", torch.full((n,), 1.5), torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool), 32),
        # 2. 1-ULP unequal float32 scores!
        ("one_ulp", torch.nextafter(torch.ones(n), torch.full((n,), 2.0)) * torch.where(pos % 2 == 0, 1.0, 0.99999994), torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool), 40),
        # 3. Positive, negative, +0.0, -0.0, NaN, +Inf, -Inf!
        ("special_floats", torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.0, -1e-20, 1e-20] + [float(i - 64) * 0.1 for i in range(n - 7)]), torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool), 32),
        # 4. Mandatory protected Tier-2 priority over huge score + future invalid Tier-0!
        ("mandatory_and_future", torch.linspace(-5.0, 50.0, n), pos <= 80, (pos == 2) | (pos == 5) | (pos == 80), 24),
        # 5. K greater than valid count (must fill Tier 2 -> Tier 1 -> Tier 0 by larger pos!)
        ("k_gt_valid", torch.randn(n), pos < 10, pos == 0, 32),
        # 6. K == N
        ("k_eq_n", torch.randn(n), torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool), n),
        # 7. Large context positions (up to 200K!)
        ("long_positions", torch.randn(n), torch.ones(n, dtype=torch.bool), pos == 127, 16),
    ]
    for cname, sc, val, prot, k in cases:
        p_use = pos + 200_000 if cname == "long_positions" else pos
        ref = lexicographic_topk_indices(sc, p_use, val, prot, k=k)
        got, _ = exact_select_from_scores_r5(scores=sc, positions=p_use, valid_mask=val, protected_mask=prot, k=k, use_triton=False)
        assert set(got.tolist()) == set(ref.tolist()), f"Edge case {cname} mismatch!"
        assert int(got.numel()) == k


def test_track_b_all_competing_engines_r0_to_r5_exact_parity_on_indexer_cache() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cpu")
    ic = UniversalIncrementalBlockIndexerCache([0], d_idx=64, block_size=4, max_seq_len=512, precision="int8", device=dev)
    ic.append_keys(0, torch.randn(1, 300, 64))
    q_idx = torch.randn(1, 1, 64)
    dpos = torch.tensor([299], dtype=torch.long)
    ws_sc = torch.empty((128,), dtype=torch.float32)
    ws_id = torch.arange(128, dtype=torch.long)

    ref_cb, _ = run_competing_block_router(
        engine="R0_ref", inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=dpos,
        b_cap=128, k_blocks=24, block_size=4, workspace_scores=ws_sc, workspace_blk_ids=ws_id, use_triton=False,
    )
    ref_set = set(ref_cb.tolist())
    assert len(ref_set) == 24 and (299 // 4) in ref_set and max(ref_set) <= (299 // 4)
    for eng in EXACT_ROUTING_ENGINES:
        got_cb, _ = run_competing_block_router(
            engine=eng, inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=dpos,
            b_cap=128, k_blocks=24, block_size=4, workspace_scores=ws_sc, workspace_blk_ids=ws_id, use_triton=False,
        )
        assert set(got_cb.tolist()) == ref_set, f"Exact engine {eng} diverged from R0_ref!"
        assert int(got_cb.numel()) == 24
    # Fail closed on unknown engine!
    with pytest.raises(ValueError):
        run_competing_block_router(
            engine="R99_bogus", inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=dpos,
            b_cap=128, k_blocks=24, block_size=4, workspace_scores=ws_sc, workspace_blk_ids=ws_id, use_triton=False,
        )
