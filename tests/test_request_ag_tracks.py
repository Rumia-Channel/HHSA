"""Request AG — Comprehensive Pre-GPU CPU Regression & Adversarial Test Suite.

Covers:
  - P0-2.5: Memory accounting separates signed `allocator_reserved_delta_mib` from nonnegative `cuda_graph_private_pool_mib`.
  - P0-2.6: Consolidated AE+AF machine-readable backlog schema & valid status labels.
  - Track A: Exact Asymmetric Whitened Q/K SVD Theorem (matches Eckart-Young bound, beats Key PCA >100x on misaligned Q/K),
             Margin-Based Candidate Recall Guarantee, and ALL 7/7 proxy-disagreement counterexamples.
  - Track B: Common model-independent calibration interface `fit_attention_aware_projection` across P0..P7.
  - Track G: Genuine Multi-Request Independent Batched Universal HHSA (`BatchedUniversalHHSAManager`) with
             distinct non-block-aligned prompt lengths, staggered EOS completion, per-request reset isolation,
             CSA2 leader-follower sharing, asymmetric (A_q, B_k) projection, and EXACT element-by-element
             (`b = 0..B-1`) parity against standalone `B = 1` execution!
"""

from __future__ import annotations

import pytest
import torch

from hhsa.cache.batched_universal_hhsa import BatchedUniversalHHSAManager
from hhsa.core.memory_accounting import collect_authoritative_session_memory_mib
from hhsa.theory.request_ag_calibration_and_theory import (
    build_consolidated_ae_af_backlog,
    fit_attention_aware_projection,
    verify_track_a_asymmetric_theorem_and_7_counterexamples,
)


def test_p0_2_5_memory_accounting_nonnegative_graph_pool() -> None:
    # Negative signed allocator delta is preserved separately, while physical graph pool MUST remain NOT_MEASURED or >= 0!
    m = collect_authoritative_session_memory_mib(
        static_cache=None, backend=None, indexer=None, device=torch.device("cpu"),
        allocator_reserved_delta_mib=-1500.0,
        cuda_graph_private_pool_mib="NOT_MEASURED",
    )
    assert m["allocator_reserved_delta_mib"] == -1500.0
    assert m["cuda_graph_private_pool_mib"] == "NOT_MEASURED"
    assert m["cuda_graph_pool_delta_mib"] == "NOT_MEASURED"

    with pytest.raises(ValueError, match="nonnegative"):
        collect_authoritative_session_memory_mib(
            static_cache=None, backend=None, indexer=None, device=torch.device("cpu"),
            cuda_graph_private_pool_mib=-42.0,
        )


def test_p0_2_6_consolidated_backlog_schema() -> None:
    bl = build_consolidated_ae_af_backlog()
    allowed = {"COMPLETE", "PARTIAL", "NOT_RUN", "INCONCLUSIVE", "BLOCKED", "SUPERSEDED"}
    assert bl["total_items"] >= 8
    for it in bl["items"]:
        assert it["status"] in allowed


def test_track_a_asymmetric_theorem_margin_bound_and_7_counterexamples() -> None:
    res = verify_track_a_asymmetric_theorem_and_7_counterexamples()
    av = res["asymmetric_theorem_verification"]
    assert av["p6_matches_eckart_young_bound"] is True
    assert av["p2_over_p6_error_ratio"] > 500.0
    assert res["margin_recall_guarantee_verified"] is True
    assert res["proxy_counterexamples_proven"] == 7
    assert res["proxy_counterexamples_total"] == 7


def test_track_b_common_calibration_interface_all_methods() -> None:
    g = torch.Generator().manual_seed(11)
    q = torch.randn((64, 32), generator=g, dtype=torch.float64)
    k = torch.randn((128, 32), generator=g, dtype=torch.float64)
    for meth in (
        "P0_raw_key_mean", "P1_random_proj", "P2_key_pca", "P3_query_pca",
        "P4_joint_qk_pca", "P5_query_cov_weighted", "P6_asymmetric_whitened_qk_svd",
        "P7_supervised_lowrank_reg",
    ):
        a, b = fit_attention_aware_projection(q, k, method=meth, rank=16)  # type: ignore[arg-type]
        exp_r = 32 if meth == "P0_raw_key_mean" else 16
        assert a.shape == (32, exp_r) and b.shape == (32, exp_r)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()


def test_track_g_genuine_multi_request_batched_hhsa_exact_b1_parity_and_isolation() -> None:
    """Validate EVERY batch item (0..3) with distinct non-aligned lengths, CSA2, asymmetric (A,B), staggered EOS, and reset isolation!"""
    torch.manual_seed(2026)
    layers = (0, 1, 2, 3)
    f2l = {1: 0, 3: 2}  # 2 leaders (0, 2), 2 followers (1, 3)
    hq, hkv, d = 8, 2, 16
    d_tot = hkv * d
    a_proj = {l: torch.randn(d_tot, 12) for l in (0, 2)}
    b_proj = {l: torch.randn(d_tot, 12) for l in (0, 2)}

    # 4 genuinely distinct requests with NON-BLOCK-ALIGNED prompt lengths!
    prompt_lens = [29, 47, 35, 52]
    req_k_pf = [{l: torch.randn(hkv, sl, d) for l in layers} for sl in prompt_lens]
    req_v_pf = [{l: torch.randn(hkv, sl, d) for l in layers} for sl in prompt_lens]

    # 3 decode steps of distinct Q/K/V per request
    n_steps = 3
    step_q = [[{l: torch.randn(1, hq, 1, d) for l in layers} for _ in range(4)] for _ in range(n_steps)]
    step_k = [[{l: torch.randn(1, hkv, 1, d) for l in layers} for _ in range(4)] for _ in range(n_steps)]
    step_v = [[{l: torch.randn(1, hkv, 1, d) for l in layers} for _ in range(4)] for _ in range(n_steps)]

    # 1. Run genuine B=4 batched manager (mark slot 2 finished after step 0 -> staggered EOS!)
    mgr = BatchedUniversalHHSAManager(
        full_layers=layers, max_batch_size=4, max_seq_len=96,
        num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
        block_size=4, k_budget=16, candidate_multiplier=2.0,
        sink_tokens=4, recent_tokens=8,
        follower_to_leader=f2l, a_query_proj=a_proj, b_key_proj=b_proj,
    )
    assert set(mgr.blk_keys_i8.keys()) == {0, 2}  # Leader-only allocation!
    for b_i in range(4):
        mgr.prefill_request(b_i, req_k_pf[b_i], req_v_pf[b_i])

    batched_outs = []
    for st_i in range(n_steps):
        if st_i == 1:
            mgr.mark_finished(2)  # Staggered EOS completion on request 2!
        qb = {l: torch.cat([step_q[st_i][b_i][l] for b_i in range(4)], dim=0) for l in layers}
        kb = {l: torch.cat([step_k[st_i][b_i][l] for b_i in range(4)], dim=0) for l in layers}
        vb = {l: torch.cat([step_v[st_i][b_i][l] for b_i in range(4)], dim=0) for l in layers}
        batched_outs.append(mgr.decode_step_batch(slot_indices=[0, 1, 2, 3], q_by_layer=qb, k_by_layer=kb, v_by_layer=vb, scaling=d**-0.5))

    # Verify request 2 froze cleanly after EOS (step 1 & 2 outputs == 0, seq_len frozen at 35+1=36!)
    assert mgr.slots[2].seq_len == prompt_lens[2] + 1
    assert torch.equal(batched_outs[1][3][2], torch.zeros_like(batched_outs[1][3][2]))
    assert torch.equal(batched_outs[2][3][2], torch.zeros_like(batched_outs[2][3][2]))

    # 2. Verify EVERY active batch item (b_i in 0, 1, 3 across ALL steps & b_i=2 at step 0) matches standalone B=1!
    for b_i in range(4):
        ref = BatchedUniversalHHSAManager(
            full_layers=layers, max_batch_size=1, max_seq_len=96,
            num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
            block_size=4, k_budget=16, candidate_multiplier=2.0,
            sink_tokens=4, recent_tokens=8,
            follower_to_leader=f2l, a_query_proj=a_proj, b_key_proj=b_proj,
        )
        ref.prefill_request(0, req_k_pf[b_i], req_v_pf[b_i])
        max_st = 1 if b_i == 2 else n_steps
        for st_i in range(max_st):
            o_ref = ref.decode_step_batch(
                slot_indices=[0], q_by_layer=step_q[st_i][b_i], k_by_layer=step_k[st_i][b_i], v_by_layer=step_v[st_i][b_i], scaling=d**-0.5,
            )
            for l in layers:
                max_diff = float((batched_outs[st_i][l][b_i : b_i + 1] - o_ref[l]).abs().max().item())
                assert max_diff <= 1e-6, f"Batch item {b_i} step {st_i} layer {l} parity diff={max_diff} > 1e-6!"

    # 3. Verify per-request reset isolation: resetting slot 1 MUST NOT modify slot 0's KV or block cache!
    s0_k_before = mgr.k_cache[0][0].clone()
    s0_bk_before = mgr.blk_keys_i8[0][0].clone()
    mgr.reset_request(1)
    assert mgr.slots[1].seq_len == 0
    assert torch.equal(mgr.k_cache[0][0], s0_k_before)
    assert torch.equal(mgr.blk_keys_i8[0][0], s0_bk_before)
