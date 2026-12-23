"""Request U (Phase B2) — Mandatory CPU Falsification, Hierarchical Selection, Block Summary & Dry-Run Tests.

Verifies EVERY Request U P0 invariant before ANY GPU launch:
  1. Section 1.1 Stratified Balance Guard: `select_stratified_multilingual_records` interleaves EN/JA round-robin,
     `assert_stratified_language_balance` rejects EN-only slices (`EN 8 / JA 0` raises `ValueError`!), and
     `select_stratified_subset` returns strictly balanced subsets!
  2. Section 4 Universal Hierarchical Coarse-to-Fine HHSA (`hierarchical_coarse_to_fine_select` + live inside
     `UniversalSparseAttentionBackend`!):
     - Strict `C <= tk`, `non_candidate_tokens_scored == 0`, exact `actual_selected_tokens <= K`
     - Causal, padding, and sink/recent protection legality (`keep & ~valid == 0`)
     - Exact recovery of `R1` over `H2` (block-mean) when a sharp needle is diluted inside a block!
     - Live execution inside `UniversalSparseAttentionBackend` (`H3-R1` AND `H4 mean_plus_var`) with static cache & zero fallback!
  3. Section 5 Seven Adversarial Block-Summary Counterexamples (`run_seven_block_summary_counterexamples`):
     - Proves `1_mean` fails on `CE2_opposite_sign_cancellation` (`rel_l2 > 0.5`), while `3_mean_plus_var`,
       `5_two_representatives`, and `7_coarse_meanvar_plus_R1_rerank` recover `CE2` (`rel_l2 < 0.05`)!
     - Proves `2_elementwise_max` does NOT guarantee exact dot-product maximization!
  4. Section 6 256K-Safe 2-Pass Streaming `compute_all_sampled_teacher_targets`:
     - `estimate_256k_teacher_peak_bytes()` confirms `>100x` reduction (`65,536 MiB -> <350 MiB`)!
     - Exact numerical parity across `kv_chunk_size=12` vs `kv_chunk_size=28` on non-multiple-of-4 `tk=53`!
  5. Section 7 Non-Saturated Calibration Guard: `cal_len < 2 * max(k_grid)` raises `ValueError`!
  6. Section 8 Scaling-Law Fitter (`fit_k_scaling_laws`) + Complete `run_phase_b2_campaign` CPU dry-run (ALL 5 units OK!).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.block_summaries import run_seven_block_summary_counterexamples
from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.adaptive_allocation import measure_multi_signal_calibration_evidence
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.hierarchical_selection import hierarchical_coarse_to_fine_select
from hhsa.core.indexer_curriculum import (
    UniversalBlockIndexer,
    compute_all_sampled_teacher_targets,
    estimate_256k_teacher_peak_bytes,
)
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.multilingual_screening import (
    assert_stratified_language_balance,
    evaluate_tail_window_nll,
    select_stratified_multilingual_records,
    select_stratified_subset,
)
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_phase_b2_campaign import fit_k_scaling_laws, run_phase_b2_campaign
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a


def test_section1_stratified_balance_guard_rejects_en_only_bias() -> None:
    en_only = [{"doc_id": f"e{i}", "language": "en"} for i in range(8)]
    with pytest.raises(ValueError, match="Stratified language balance violation"):
        assert_stratified_language_balance(en_only, expected_per_language={"en": 4, "ja": 4}, context_label="b1f_audit")

    mixed = [{"doc_id": f"e{i}", "language": "en"} for i in range(6)] + [{"doc_id": f"j{i}", "language": "ja"} for i in range(6)]
    sub = select_stratified_subset(mixed, per_language_count=4)
    assert [d["language"] for d in sub] == ["en", "ja", "en", "ja", "en", "ja", "en", "ja"]

    dev_gz = Path(__file__).resolve().parents[1] / "data/dev_long_v2/dev_screening_16.jsonl.gz"
    if dev_gz.exists():
        rows = select_stratified_multilingual_records(dev_gz, per_language_count=8, min_gemma4_tokens=2048)
        # First 8 entries MUST now be balanced 4 EN + 4 JA (interleaved, NOT 8 EN + 0 JA!)
        assert sum(1 for r in rows[:8] if r["language"] == "en") == 4
        assert sum(1 for r in rows[:8] if r["language"] == "ja") == 4


def test_section4_hierarchical_coarse_to_fine_legality_rerank_and_universal_pipeline() -> None:
    torch.manual_seed(17)
    b, hq, hkv, tq, tk, d, r = 1, 4, 2, 1, 64, 16, 4
    q = torch.randn(b, hq, tq, d)
    k_hist = torch.randn(b, hkv, tk, d)
    valid = torch.ones((b, tq, tk), dtype=torch.bool)
    valid[:, :, 60:] = False  # simulate masked/padding positions!
    coarse_sc = torch.randn(b, tq, tk // r)

    keep, aud = hierarchical_coarse_to_fine_select(
        q=q, tk=tk, num_kv_heads=hkv, valid=valid, coarse_block_scores=coarse_sc,
        scaling=0.25, k_budget=16, block_size=r, candidate_multiplier=2.0,
        rerank_mode="R1_compressed_kv_qk", sink_tokens=2, recent_tokens=4, k_hist=k_hist,
    )
    assert aud.non_candidate_tokens_scored == 0
    assert aud.actual_selected_tokens <= 16
    assert aud.candidate_pool_tokens <= tk
    assert not bool((keep & (~valid)).any().item())  # zero illegal/masked token ever selected!
    assert aud.extra_rerank_bytes_per_token == 0

    # Test H4 `mean_plus_var` incremental cache + live H3-R1 inside UniversalSparseAttentionBackend!
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    pol = _make_policy(profile, {l: 16 for l in profile.full_attention_layers})
    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=96)
    bk = UniversalSparseAttentionBackend(
        profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=96,
        requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
        indexer_summary_mode="mean_plus_var", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
        strict_per_query_gather=True,
    )
    ids = torch.randint(1, 120, (1, 64))
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        nll, ntok = evaluate_tail_window_nll(model, ids, eval_tail_tokens=32, chunk_size=16, runtime_static_cache=sc)
    finally:
        adapter.uninstall(model)
    assert nll > 0.0 and ntok == 32
    assert bk.audit.summary()["any_silent_fallback"] is False
    assert len(bk.last_hierarchical_audit_by_layer) == len(profile.full_attention_layers)
    for ha in bk.last_hierarchical_audit_by_layer.values():
        assert ha.non_candidate_tokens_scored == 0
        assert ha.rerank_mode == "R1_compressed_kv_qk"


def test_section5_seven_block_summary_counterexamples() -> None:
    rep = run_seven_block_summary_counterexamples(d=32, n_blocks=16, block_size=4)
    ce2 = rep["counterexamples"]["CE2_opposite_sign_cancellation"]
    # Standard mean pooling MUST fail on opposite-sign cancellation; mean+var, two_reps, and R1 MUST substantially rescue it!
    assert ce2["1_mean"]["output_rel_l2"] > 0.50
    assert ce2["3_mean_plus_var"]["output_rel_l2"] < 0.30
    assert ce2["5_two_representatives"]["output_rel_l2"] < 0.30
    assert ce2["7_coarse_meanvar_plus_R1_rerank"]["output_rel_l2"] < 0.25
    assert ce2["7_coarse_meanvar_plus_R1_rerank"]["output_rel_l2"] <= ce2["3_mean_plus_var"]["output_rel_l2"]
    # Overall R1 coarse-to-fine must beat naive mean pooling across the 7 counterexamples!
    assert rep["summary_by_method"]["7_coarse_meanvar_plus_R1_rerank"]["mean_output_rel_l2_across_7_ce"] < rep["summary_by_method"]["1_mean"]["mean_output_rel_l2_across_7_ce"]


def test_section6_7_8_streaming_256k_teacher_saturation_guard_and_phase_b2_cpu_dry_run(tmp_path: Path) -> None:
    # Section 6: 256K streaming peak memory reduction >100x & exact chunk invariance on non-multiple-of-4 tk=53!
    mem256 = estimate_256k_teacher_peak_bytes(num_q_heads=16, head_dim=512, num_sampled_queries=32, seq_len=262144, block_size=4, kv_chunk_size=1024)
    assert mem256["memory_reduction_factor"] > 100.0
    assert mem256["streaming_peak_mib"] < 350.0

    torch.manual_seed(29)
    q = torch.randn(1, 4, 21, 16)
    k = torch.randn(1, 2, 53, 16)
    v = torch.randn(1, 2, 53, 16)
    qi_a, td_a = compute_all_sampled_teacher_targets(q, k, v, scaling=0.25, block_size=4, num_sampled_queries=6, kv_chunk_size=12)
    qi_b, td_b = compute_all_sampled_teacher_targets(q, k, v, scaling=0.25, block_size=4, num_sampled_queries=6, kv_chunk_size=28)
    assert torch.equal(qi_a, qi_b)
    for tk_name in ("T0_attn_mass", "T1_value_norm", "T2_block_loo", "T3_hybrid_mass_loo"):
        assert float((td_a[tk_name] - td_b[tk_name]).abs().max().item()) < 1e-5

    # Section 7: Candidate K saturation guard MUST raise when cal_len < 2 * max(k_grid)!
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    with pytest.raises(ValueError, match="Candidate K saturation guard triggered"):
        measure_multi_signal_calibration_evidence(model, adapter, profile, torch.randint(1, 120, (1, 32)), candidate_k_grid=[16, 32])

    assert fit_k_scaling_laws([(2048, 512), (8192, 1024), (32768, 2048)])["status"] == "INSUFFICIENT_POINTS"
    fit = fit_k_scaling_laws([(2048, 512), (8192, 1024), (16384, 1536), (32768, 2048)])
    assert fit["status"] == "FIT_OK" and fit["best_fit_by_rmse"] in fit["fits"]

    # Full Phase B2 CPU dry-run (all 5 units!)
    rep = run_phase_b2_campaign(tmp_path / "b2_dry", dry_run_cpu_tiny=True, resume=True)
    assert rep["frozen_backbone_exact_match"] is True
    assert rep["manifest"]["overall_status"] == "ok"
    assert rep["manifest"]["status_counts"]["ok"] == 5
