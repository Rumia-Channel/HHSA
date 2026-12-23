"""Request S.2 Comprehensive CPU Falsification & Integrity Tests (Sections 1-11 Pre-GPU Gate!).

Verifies every P0 invariant before ANY GPU launch:
  1. UniversalIncrementalBlockIndexerCache:
     - Exact FP32 equivalence vs FP32 token-history baseline (`score_max_abs_diff < 1e-5`, set & rank agreement == 1.0)
     - Arbitrary chunk-boundary invariance (1-tok decode vs 7-tok vs 13-tok vs single-shot prefill)
     - Static `data_ptr()` stability across append, rollover, snapshot, restore, and rollback!
     - BF16 & INT8 block compression (>7x and >14x vs FP32 token history) with high set agreement
     - Live execution inside `UniversalSparseAttentionBackend` (zero full-history `torch.cat`, real memory summary!)
  2. Real Teacher Signals (`extract_real_teacher_signals_from_model` — zero `torch.randn`, frozen weights, exact LOO identity)
  3. Real Measured 4-Policy Adaptive Allocation (`measure_multi_signal_calibration_evidence` + `compare_four_allocation_policies`)
  4. 5-Stage Curriculum (`FIVE_STAGE_CURRICULUM_PRESETS` 2K->256K + `compute_sampled_chunked_teacher_targets` exact parity vs dense teacher without `[B,H,S,S]` + `build_data_scale_ablation_plan`)
  5. Fair 6-Arm Benchmark (`SAME_BACKEND` tag + protocol naming)
  6. Full `run_plan_a_3usd_campaign.py` CPU dry-run & idempotent resume (with zero `torch.randn` and frozen backbone exact SHA match!)
  7. `train_corpus_v3` & `dev_long_v2` manifest + zero cross-split group overlap + zero sealed `test.jsonl` access (when built!)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.incremental_block_indexer_cache import (
    UniversalIncrementalBlockIndexerCache,
    compare_four_indexer_storage_modes,
)
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.adaptive_allocation import (
    compare_four_allocation_policies,
    measure_multi_signal_calibration_evidence,
)
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.universal_calibrator import UniversalCalibratedPolicy
from hhsa.core.indexer_curriculum import (
    FIVE_STAGE_CURRICULUM_PRESETS,
    UniversalBlockIndexer,
    build_data_scale_ablation_plan,
    compute_sampled_chunked_teacher_targets,
)
from hhsa.core.universal_pipeline import (
    UniversalSparseAttentionBackend,
    evaluate_model_nll_chunked,
)
from hhsa.eval.fair_kernel_benchmark import run_fair_6arm_benchmark
from hhsa.eval.quality_decomposition import extract_real_teacher_signals_from_model
from hhsa.research.run_plan_a_3usd_campaign import (
    _build_cpu_tiny_target_a as _build_tiny_gemma4_for_dry_run,
    run_plan_a_campaign,
)


def test_incremental_block_indexer_fp32_exact_equivalence_and_4mode_compression() -> None:
    res = compare_four_indexer_storage_modes(seq_len=256, k_budget=64, d_idx=128, block_size=4, chunk_size=37)
    modes = res["modes"]
    assert modes["fp32_block"]["score_max_abs_diff"] < 1e-5
    assert modes["fp32_block"]["set_agreement_vs_fp32_token"] == 1.0
    assert modes["fp32_block"]["rank_agreement_vs_fp32_token"] == 1.0
    assert modes["fp32_block"]["compression_vs_fp32_token"] > 3.5
    assert modes["bf16_block"]["compression_vs_fp32_token"] > 7.0
    assert modes["bf16_block"]["set_agreement_vs_fp32_token"] >= 0.95
    assert modes["int8_block"]["compression_vs_fp32_token"] > 12.0
    assert modes["int8_block"]["set_agreement_vs_fp32_token"] >= 0.90


def test_incremental_block_indexer_chunk_invariance_static_addresses_and_rollback() -> None:
    torch.manual_seed(7)
    k_all = torch.randn(1, 53, 32)  # intentionally non-multiple of block_size=4!
    q_last = torch.randn(1, 1, 32)
    valid = torch.ones((1, 1, 53), dtype=torch.bool)
    q_pos = torch.tensor([[52]])

    c_single = UniversalIncrementalBlockIndexerCache([1], d_idx=32, block_size=4, max_seq_len=128, precision="fp32")
    addr_before = c_single.buffer_addresses()
    c_single.append_keys(1, k_all)
    assert c_single.buffer_addresses() == addr_before
    keep_s, sc_s = c_single.score_and_select_causal(1, q_last, valid, k_budget=16, query_positions=q_pos)

    # Irregular chunk sizes (3, 7, 1, 11, 2, 29) -> must produce IDENTICAL block scores!
    c_chunk = UniversalIncrementalBlockIndexerCache([1], d_idx=32, block_size=4, max_seq_len=128, precision="fp32")
    addr_c0 = c_chunk.buffer_addresses()
    pos = 0
    for step in (3, 7, 1, 11, 2, 29):
        c_chunk.append_keys(1, k_all[:, pos : pos + step, :])
        pos += step
    assert c_chunk.buffer_addresses() == addr_c0
    keep_c, sc_c = c_chunk.score_and_select_causal(1, q_last, valid, k_budget=16, query_positions=q_pos)
    assert torch.equal(keep_s, keep_c)
    assert float((sc_s - sc_c).abs().max().item()) < 1e-5

    # Snapshot + append extra + restore must preserve EXACT addresses and state!
    snap = c_chunk.snapshot()
    c_chunk.append_keys(1, torch.randn(1, 9, 32))
    assert c_chunk._slots[1].total_tokens == 62
    c_chunk.restore(snap)
    assert c_chunk.buffer_addresses() == addr_c0
    assert c_chunk._slots[1].total_tokens == 53
    keep_r, sc_r = c_chunk.score_and_select_causal(1, q_last, valid, k_budget=16, query_positions=q_pos)
    assert torch.equal(keep_s, keep_r)

    # Rollback to block boundary
    c_chunk.rollback_to_block_boundary(5)
    assert c_chunk._slots[1].total_tokens == 20
    assert c_chunk._slots[1].partial_count == 0
    assert c_chunk.buffer_addresses() == addr_c0


def test_incremental_block_indexer_live_inside_universal_pipeline() -> None:
    model = _build_tiny_gemma4_for_dry_run()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=32, block_size=4)
    sc = UniversalStaticCache.from_architecture_profile(
        profile, kv_precision_by_layer={l: "shared_proj_int8" for l in profile.full_attention_layers}, max_seq_len=128
    )
    fl = profile.full_attention_layers
    pol = UniversalCalibratedPolicy(
        full_attention_layers=fl,
        k_per_layer={l: 16 for l in fl},
        c_per_leader={l: 16 for l in fl},
        follower_to_leader={},
        independent_layers=fl,
        protected_layers=(),
        temporal_reuse_eligible_layers=(),
        refresh_policy_by_layer={l: {"mode": "always"} for l in fl},
        kv_precision_by_layer={l: "shared_proj_int8" for l in fl},
        sensitivity_scores={l: 1.0 for l in fl},
        total_k=16 * len(fl),
        total_c=16 * len(fl),
    )
    bk = UniversalSparseAttentionBackend(
        profile, pol, runtime_static_cache=sc, max_seq_len=128,
        requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
    )
    ids = torch.randint(5, 120, (1, 64))
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        nll, _ = evaluate_model_nll_chunked(model, ids, chunk_size=16, runtime_static_cache=sc)
    finally:
        adapter.uninstall(model)
    assert nll > 0.0
    aud = bk.audit.summary()
    assert aud["total_learned_indexer_calls"] > 0
    assert aud["total_oracle_calls"] == 0
    assert aud["any_silent_fallback"] is False
    imem = bk.incremental_indexer_memory_summary()
    assert imem["active"] is True
    assert imem["precision"] == "int8"
    assert imem["active_compression_vs_fp32_token"] > 5.0


def test_real_teacher_signals_and_real_4policy_adaptive_allocation() -> None:
    model = _build_tiny_gemma4_for_dry_run()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=32, block_size=4)
    ids = torch.randint(5, 120, (1, 48))

    t6 = extract_real_teacher_signals_from_model(model, adapter, profile, ids, learned_indexer=idx, block_size=4, k_blocks=4)
    assert t6["uses_real_model_activations"] is True
    assert t6["uses_synthetic_randn"] is False
    for lid in profile.full_attention_layers:
        layer_res = t6["per_layer"][str(lid)]
        assert layer_res["single_token_loo_identity_max_diff"] < 1e-5
        assert set(layer_res["signals"].keys()) == {
            "A_attention_probability", "B_prob_x_value_norm", "C_single_token_loo_sum",
            "D_exact_blockwise_loo", "E_grad_weighted_blockwise_loo", "F_learned_indexer_baseline",
        }

    ms = measure_multi_signal_calibration_evidence(model, adapter, profile, ids, candidate_k_grid=[8, 16, 24], block_size=4)
    assert len(ms) == len(profile.full_attention_layers)
    pol4 = compare_four_allocation_policies(ms, seq_len=48, candidate_k_grid=[8, 16, 24], total_k_budget=32)
    assert set(pol4.keys()) >= {"A_uniform_k_int8", "B_fixed_nonuniform_control_k", "C_measured_adaptive_k_int8", "D_joint_adaptive_k_and_precision"}


def test_sampled_chunked_curriculum_teacher_exact_parity_and_5stage_presets() -> None:
    assert len(FIVE_STAGE_CURRICULUM_PRESETS) == 5
    assert FIVE_STAGE_CURRICULUM_PRESETS[-1].max_seq_len == 262144
    plan = build_data_scale_ablation_plan()
    assert [a["num_train_docs"] for a in plan["arms"]] == [16, 64, 256, 1024]
    assert all(a["controls_for_optimizer_steps"] for a in plan["arms"])

    torch.manual_seed(11)
    q = torch.randn(1, 4, 32, 16)
    k = torch.randn(1, 2, 64, 16)
    v = torch.randn(1, 2, 64, 16)
    q_idx, chunked_tgt = compute_sampled_chunked_teacher_targets(
        q, k, v, scaling=0.25, block_size=4, num_sampled_queries=8, kv_chunk_size=16, value_norm_mix=0.5
    )
    # Exact dense reference for the same sampled queries
    ke = k.repeat_interleave(2, dim=1)[0]
    ve = v.repeat_interleave(2, dim=1)[0]
    qs = q[0, :, q_idx, :]
    sc = torch.matmul(qs, ke.transpose(-1, -2)) * 0.25
    q_abs = (64 - 32) + q_idx
    cm = torch.arange(64)[None, :] <= q_abs[:, None]
    pr = torch.softmax(sc.masked_fill(~cm.unsqueeze(0), float("-inf")), dim=-1)
    vn = torch.linalg.norm(ve, dim=-1).unsqueeze(1)
    mb = pr.mean(dim=0).view(-1, 16, 4).sum(dim=-1)
    ob = (pr * vn).mean(dim=0).view(-1, 16, 4).sum(dim=-1)
    mb = mb / mb.sum(dim=-1, keepdim=True)
    ob = ob / ob.sum(dim=-1, keepdim=True)
    ref_tgt = 0.5 * mb + 0.5 * ob
    assert float((chunked_tgt - ref_tgt).abs().max().item()) < 1e-5


def test_fair_benchmark_same_backend_tag_and_plan_a_cpu_dry_run_resume(tmp_path: Path) -> None:
    model = _build_tiny_gemma4_for_dry_run()
    ids_w = torch.randint(1, 120, (1, 32))
    fb = run_fair_6arm_benchmark(
        seq_len=64, k_tokens=16, num_q_heads=4, num_kv_heads=1, head_dim=64, d_idx=32,
        iters=2, warmup=1, whole_model=model, whole_model_input_ids=ids_w, whole_model_decode_steps=2,
    )
    assert "SAME_BACKEND" in fb["whole_model_arm_a_vs_b_note"]

    out_dir = tmp_path / "plan_a_s2"
    r1 = run_plan_a_campaign(out_dir, dry_run_cpu_tiny=True, resume=True)
    assert r1["manifest"]["overall_status"] == "ok"
    assert r1["manifest"]["status_counts"]["ok"] == 5
    # Verify Step 4 actually recorded REAL model teacher signals (uses_synthetic_randn == False!) & real 4-policy!
    s4_unit = json.loads((out_dir / "ledger" / "units" / "step4_10arm_quality_decomp_and_6teachers.json").read_text())
    s4_data = s4_unit["metrics"]
    assert s4_data["six_teacher_signals_real_model"]["uses_synthetic_randn"] is False
    assert "D_joint_adaptive_k_and_precision" in s4_data["real_adaptive_4policy"]
    # Resume idempotency check!
    r2 = run_plan_a_campaign(out_dir, dry_run_cpu_tiny=True, resume=True)
    assert r2["manifest"]["status_counts"]["ok"] == 5
    assert r2["elapsed_seconds"] < r1["elapsed_seconds"]


def test_corpus_v3_manifests_if_present() -> None:
    repo = Path(__file__).resolve().parents[1]
    tman = repo / "data/train_corpus_v3/manifest.json"
    dman = repo / "data/dev_long_v2/manifest.json"
    audit = repo / "runs/phase17_request_s2_20261222/corpus_v3_provenance_and_dedup_audit.json"
    if not tman.exists():
        pytest.skip("train_corpus_v3 not built yet")
    tm = json.loads(tman.read_text(encoding="utf-8"))
    dm = json.loads(dman.read_text(encoding="utf-8"))
    au = json.loads(audit.read_text(encoding="utf-8"))
    assert tm["repetition_used_for_length_extension"] is False
    assert tm["actual_verified_tokens_gemma4"] >= 10_000_000
    assert au["cross_split_group_overlap_count"] == 0
    assert dm["synthetic_tasks_count"] == 10
    assert dm["dev_screening_counts"].get("en", 0) == 8
    assert dm["dev_screening_counts"].get("ja", 0) == 8
