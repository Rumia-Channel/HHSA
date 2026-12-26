"""Request AL Track F — Independent Unit & Invariant Tests for Hippocampal Token Retention (HTR)."""

from __future__ import annotations

import torch

from hhsa.core.hippocampal_retention import (
    BoundedRetentionPool,
    adaptive_retention_gate,
    compute_causal_ema_novelty,
    compute_htr_metrics,
    exact_fixed_budget_merge,
    neighborhood_gap_candidates,
    temporally_stratified_pool,
)


def test_bounded_retention_pool_memory_reset_and_snapshot() -> None:
    pool = BoundedRetentionPool.allocate(1024, device="cpu")
    acc = pool.memory_accounting()
    assert acc["theoretical_raw_16B_metadata_bytes"] == 1024 * 16
    assert acc["actual_pytorch_tensor_bytes"] == 1024 * 16
    assert acc["allocator_512B_aligned_bytes"] >= acc["actual_pytorch_tensor_bytes"]
    pool.block_id[0] = 42
    pool.novelty[0] = 1.25
    pool.count = 1
    snap = pool.snapshot()
    pool.reset()
    assert pool.count == 0 and pool.active_block_ids() == []
    pool.restore(snap)
    assert pool.count == 1 and pool.active_block_ids() == [42]


def test_causal_ema_novelty_edge_cases_and_no_future_leakage() -> None:
    z = torch.randn((32, 16))
    z[5] = 0.0                  # zero norm
    z[9, 0] = float("nan")      # non-finite
    z[12, 0] = float("inf")     # infinity
    nov1 = compute_causal_ema_novelty(z, beta=0.99)
    assert torch.isfinite(nov1).all()
    assert float(nov1[0].item()) == 0.0  # cold start
    assert float(nov1[5].item()) == 0.0 and float(nov1[9].item()) == 0.0 and float(nov1[12].item()) == 0.0
    # Strict causality: mutating future block 20 MUST NOT change novelty of blocks 0..19!
    z2 = z.clone()
    z2[20:] = torch.randn((12, 16)) * 100.0
    nov2 = compute_causal_ema_novelty(z2, beta=0.99)
    assert torch.allclose(nov1[:20], nov2[:20])


def test_exact_fixed_budget_merge_dedup_backfill_causality_and_disabled_parity() -> None:
    ord_rk = list(range(1, 50))
    # Protected includes duplicates of mandatory (0), future block (99), and duplicates of ord_rk!
    prot_rk = [0, 99, 1, 2, 40, 41]
    mand = [0, 48, 49]
    fin, added = exact_fixed_budget_merge(
        ordinary_ranked=ord_rk, protected_ranked=prot_rk, mandatory_blocks=mand,
        c_budget=16, repair_quota=4, max_valid_block=49,
    )
    assert len(fin) == 16 and len(set(fin)) == 16
    assert all(m in fin for m in mand)
    assert all(0 <= b <= 49 for b in fin)  # zero future leakage!
    assert added == [40, 41]  # only 2 unique non-overlapping protected blocks -> other 2 slots auto-backfilled!

    # Disabled path parity (repair_quota=0)
    fin_off, add_off = exact_fixed_budget_merge(
        ordinary_ranked=ord_rk, protected_ranked=prot_rk, mandatory_blocks=mand,
        c_budget=16, repair_quota=0, max_valid_block=49,
    )
    assert add_off == [] and fin_off == [0, 48, 49] + list(range(1, 14))


def test_h13_gap_repair_h15_adaptive_gate_and_metrics_null_denominators() -> None:
    # Gap repair detects isolated missing block 6949 when 6948 & 6950 are present (zero hardcoding!)
    sel = {10, 12, 50, 52}
    sc = torch.linspace(0.0, 1.0, 64)
    gaps = neighborhood_gap_candidates(sel, sc, max_valid_block=63, mode="two_sided_gap1")
    assert set(gaps) == {11, 51} and gaps[0] == 51  # ranked by higher query score!

    # Adaptive gate: high overlap triggers enable; zero overlap falls back to False
    g_hi = adaptive_retention_gate(set(range(30)), set(range(25)), universe_size=512, z_threshold=1.5)
    g_lo = adaptive_retention_gate(set(range(30)), set(range(200, 225)), universe_size=512, z_threshold=1.5)
    assert g_hi["enable_retention"] is True and g_lo["enable_retention"] is False

    # Undefined denominators MUST return None (never silently 1.0!)
    masses = torch.full((64,), 1.0 / 64.0)
    m_empty = compute_htr_metrics(baseline_set={1, 2}, final_set={1, 2}, protected_selected=set(), evidence_set={1, 2}, block_masses=masses)
    assert m_empty["MER"] is None and m_empty["PUC"] is None and m_empty["ER"] == 1.0

    # Temporally stratified pool stays bounded and causal
    tp = temporally_stratified_pool(max_valid_block=255, pool_capacity=32, scheme="logarithmic", seed=7)
    assert len(tp) == 32 and len(set(tp)) == 32 and max(tp) <= 255
